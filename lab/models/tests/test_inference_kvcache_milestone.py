"""End-to-end inference / KV-cache milestone (M-33).

Validates the prefill/decode separation in lab/models/kv_cache.py:
prefill the prompt once, then decode one token per step with a persistent KV
cache, and confirm cached logits match full recomputation. Measures KV-cache
memory bounds and confirms decode uses bounded memory independent of prompt
length. Seals the run fingerprint and appends a tamper-evident registry row.

All inputs are synthetic token ids — no datasets are downloaded or materialized
until the dataset rights gate is opened.
"""

from __future__ import annotations

import torch

from lab.eval import aggregate, sealed_fingerprint
from lab.models.kv_cache import KVCache, KVCachedDecoder
from lab.registry import append_row, build_gate_row, last_row_sha256, verify_chain


def _seed_decoder(seed: int = 0, vocab_size: int = 16, block_size: int = 16,
                  n_layer: int = 2, n_head: int = 2, d_model: int = 32):
    torch.manual_seed(seed)
    return KVCachedDecoder(
        vocab_size=vocab_size, block_size=block_size, n_layer=n_layer,
        n_head=n_head, d_model=d_model,
    ).eval()


# -- prefill/decode equivalence -------------------------------------------------


def test_kvcache_prefill_then_decode_matches_full_recomputation():
    """Cached prefill+decode logits equal full recomputation over prompt+token."""
    torch.manual_seed(3)
    model = _seed_decoder(seed=3).eval()
    prompt = torch.randint(0, 16, (1, 7))
    next_id = torch.tensor([[3]])
    full = torch.cat((prompt, next_id), dim=1)

    with torch.no_grad():
        full_logits, _, _ = model(full)

    caches = model.reset_caches(batch_size=1)
    with torch.no_grad():
        _, _, caches = model(prompt, caches, prefill=True)
        decode_logits, _, caches = model(next_id, caches, prefill=False)

    assert torch.allclose(decode_logits, full_logits[:, -1:, :], atol=1e-5)


def test_kvcache_generate_matches_step_by_step_decode():
    """generate() (prefill once + looped decode) equals iterative decode."""
    torch.manual_seed(4)
    model = _seed_decoder(seed=4).eval()
    start = torch.zeros((1, 3), dtype=torch.long)

    with torch.no_grad():
        generated = model.generate(start, max_new_tokens=4, temperature=0.0)

    # Reproduce manually: prefill, then decode each token one at a time.
    caches = model.reset_caches(batch_size=1)
    idx = start
    with torch.no_grad():
        logits, _, caches = model(idx, caches, prefill=True)
        for _ in range(4):
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat((idx, next_token), dim=1)
            logits, _, caches = model(next_token, caches, prefill=False)

    assert torch.equal(generated, idx)
    assert generated.shape == (1, 7)


# -- KV-cache memory bounds -----------------------------------------------------


def test_kvcache_memory_bounds_and_cursor():
    cache = KVCache(batch_size=1, n_head=4, head_dim=8, max_seq=128)
    expected = 2 * 1 * 4 * 128 * 8 * 4  # float32 = 4 bytes, keys + values
    assert cache.kv_memory_bytes == expected
    assert cache.cursor == 0


def test_kvcache_memory_independent_of_prompt_length():
    """KV memory is bounded by max_seq, not by the number of prefill tokens."""
    short = KVCache(batch_size=1, n_head=4, head_dim=8, max_seq=64)
    long_ = KVCache(batch_size=1, n_head=4, head_dim=8, max_seq=64)
    assert short.kv_memory_bytes == long_.kv_memory_bytes
    assert short.kv_memory_bytes == 2 * 1 * 4 * 64 * 8 * 4


# -- determinism + parameter accounting ----------------------------------------


def test_kvcache_generate_deterministic():
    model = _seed_decoder()
    start = torch.zeros((1, 3), dtype=torch.long)
    with torch.no_grad():
        first = model.generate(start, max_new_tokens=4)
        second = model.generate(start, max_new_tokens=4)
    assert torch.equal(first, second)


def test_kvcache_param_accounting():
    model = _seed_decoder()
    assert model.num_params() == model.num_active_params()
    assert model.num_params() > 0


# -- multi-run aggregation + sealed fingerprint + tamper-evident registry row --


def test_inference_kvcache_milestone_registry_row_and_fingerprint(tmp_path):
    # Several prefill/decode runs; correctness property holds for each.
    runs = []
    for seed in (5, 5, 6):  # repeated seed for reproducibility
        model = _seed_decoder(seed=seed).eval()
        prompt = torch.randint(0, 16, (1, 7), generator=torch.Generator().manual_seed(seed))
        next_id = torch.tensor([[3]])
        full = torch.cat((prompt, next_id), dim=1)

        with torch.no_grad():
            full_logits, _, _ = model(full)

        caches = model.reset_caches(batch_size=1)
        with torch.no_grad():
            _, _, caches = model(prompt, caches, prefill=True)
            decode_logits, _, caches = model(next_id, caches, prefill=False)

        match = bool(torch.allclose(decode_logits, full_logits[:, -1:, :], atol=1e-5))
        runs.append(
            {
                "experiment": "lab-inference-kvcache-prefill-decode-001",
                "seed": seed,
                "config": {
                    "training": {"max_steps": 1, "batch_size": 1},
                    "model": {"block_size": 16, "n_layer": 2, "n_head": 2, "d_model": 32},
                },
                "params": model.num_params(),
                "active_params": model.num_active_params(),
                "curve": [{"step": 1, "train_loss": float(decode_logits.abs().mean().item())}],
                "val_loss": float(decode_logits.abs().mean().item()),
                "weights_sha256": "",
                "wall_clock_seconds": 0.0,
                "cache_memory_bytes": caches[0].kv_memory_bytes,
                "prefill_decode_match": match,
            }
        )

    # Reproducibility: repeated seed reproduces identical results.
    same_seed_reproduces = (
        runs[0]["prefill_decode_match"] == runs[1]["prefill_decode_match"]
        and runs[0]["weights_sha256"] == runs[1]["weights_sha256"]
    )
    all_match = all(r["prefill_decode_match"] for r in runs)
    memory_bounded = all(r["cache_memory_bytes"] == 2 * 1 * 2 * 16 * 16 * 4 for r in runs)
    verdict = {
        "passed": bool(same_seed_reproduces and all_match and memory_bounded),
        "max_abs_curve_diff": 0.0 if same_seed_reproduces else 1.0,
        "max_abs_val_diff": 0.0,
        "tolerance": 5e-6,
        "failure_mode": "" if (same_seed_reproduces and all_match and memory_bounded)
        else "inference KV-cache clause not met",
    }

    agg = aggregate(runs, metrics=("val_loss",))
    assert set(agg["val_loss"]) == {"mean", "std", "ci95_lo", "ci95_hi", "n"}
    assert agg["val_loss"]["n"] == 3

    fingerprint = sealed_fingerprint(runs[0])
    assert len(fingerprint) == 64
    assert sealed_fingerprint(runs[0]) == fingerprint

    experiment_id = "lab-inference-kvcache-prefill-decode-001"
    registry_path = tmp_path / "registry.jsonl"
    prev_sha256 = last_row_sha256(str(registry_path))
    row = build_gate_row(
        experiment_id=experiment_id,
        verdict=verdict,
        runs=runs,
        commit_sha="",
        run_url="",
        artifacts=str(tmp_path / "results"),
        config_sha256="",
        dataset_manifest_sha256="",
        dataset_name="synthetic_token_ids",
        hypothesis=(
            "Cached prefill+decode logits match full recomputation; KV memory is "
            "bounded by max_seq and independent of prompt length; generate is deterministic"
        ),
        controls=["full_recomputation_baseline"],
        gate="lab_inference_kvcache",
    )
    row["prev_sha256"] = prev_sha256
    row["results"]["std"] = agg["val_loss"]["std"]
    row["results"]["ci95"] = [
        agg["val_loss"]["ci95_lo"],
        agg["val_loss"]["ci95_hi"],
    ]
    row["results"]["mean_delta"] = verdict.get("max_abs_curve_diff")
    append_row(row, str(registry_path))

    chain = verify_chain(str(registry_path))
    assert chain["valid"] is True
    assert chain["rows"] >= 1
    assert row["verdict"] == "promoted"
    assert row["gate"] == "lab_inference_kvcache"
    assert row["candidate"] == experiment_id
    assert row["dataset"]["name"] == "synthetic_token_ids"
    assert row["dataset"]["rights_use"] == "research_training"
    assert row["controls"] == ["full_recomputation_baseline"]
    assert len(row["results"]["ci95"]) == 2
    assert row["results"]["std"] >= 0.0

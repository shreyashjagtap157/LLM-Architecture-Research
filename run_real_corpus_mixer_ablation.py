"""Real-corpus matched mixer ablation: dense vs GQA vs MLA on TinyStories.

The GQA/MLA mixers were previously tested only on the synthetic markov corpus.
This runs all three at identical depth/width/head count, corpus, step budget and
seeds on the approved TinyStories revision, and reports quality plus the
serving properties each lever targets (parameter count, KV bytes per position,
decode tokens/sec).

Arms:
  dense : multi-head attention (control)
  gqa   : grouped-query attention, n_kv_head=1
  mla   : multi-head latent attention, d_c=96

Honesty note (§5.4): matched-dim ablation on a 1.84M-parameter character model.
A result is evidence for this scale and corpus, not a general superiority claim.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Reuses the approved-corpus loader and the resource guards (GPU-only,
# 2-core affinity, below-normal priority, 512 MB data budget).
from run_real_corpus_tinystories import (
    BATCH,
    BLOCK,
    MAX_TEMP_C,
    STEPS,
    _apply_cpu_limits,
    _load_real_corpus,
    _nvidia_smi,
)

import torch

from lab.config import LabConfig
from lab.experiment import run_experiment
from lab.models import build_model

OUTPUT_DIR = Path("runs/real-corpus-mixers")
D_MODEL = 192
N_HEAD = 6
N_KV_HEAD = 1
D_C = 96
KV_BYTES = {
    "dense": 2 * D_MODEL * 4,                      # K + V, all heads
    "gqa": 2 * N_KV_HEAD * (D_MODEL // N_HEAD) * 4,  # K + V, shared KV head
    "mla": D_C * 4,                                # shared latent per position
}


def _config(family: str, device: str = "cuda", steps: int = STEPS) -> LabConfig:
    model = {
        "family": family,
        "block_size": BLOCK,
        "n_layer": 4,
        "n_head": N_HEAD,
        "d_model": D_MODEL,
        "dropout": 0.0,
    }
    if family == "gqa":
        model["n_kv_head"] = N_KV_HEAD
    if family == "mla":
        model["d_c"] = D_C
    return LabConfig(
        name=f"lab-real-mixer-{family}",
        seed=7,
        model=model,
        training={
            "max_steps": steps,
            "batch_size": BATCH,
            "lr": 3e-3,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "log_every": max(1, steps // 20),
            "eval_batches": 20,
            "checkpoint_every": max(1, steps // 4),
            "require_gpu": False if device == "cpu" else True,
        },
        data={
            "kind": "tinystories-real",
            "vocab_size": 76,
            "source": "roneneldan/TinyStories",
            "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            "subset": True,
        },
        eval={"metrics": ["val_loss"]},
        resources={"max_steps": steps, "device": device, "max_host_ram_mb": 512},
        tags=["real-corpus", "tinystories", device, "mixer-ablation", family],
        dependencies={},
    )


def _decode_tokens_per_sec(record: dict, family: str, vocab_size: int,
                           device: str = "cuda") -> float:
    """Greedy decode 100 tokens from a 1-token prompt (same path for all arms)."""
    model = build_model(_config(family, device=device), vocab_size, seed=7).to(
        device).eval()
    state = torch.load(record["checkpoint_path"], map_location=device,
                       weights_only=False)
    model.load_state_dict(state["model"])
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    with torch.no_grad():
        model.generate(idx, 10)  # warm-up
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model.generate(idx, 100)
        if device == "cuda":
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    del model, state
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return 100 / elapsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default="dense,gqa,mla",
                        help="comma-separated subset of dense,gqa,mla")
    parser.add_argument("--seeds", default="7,8,7",
                        help="comma-separated seeds (repeat one for Gate 1)")
    parser.add_argument("--out", default=str(OUTPUT_DIR), help="output directory")
    parser.add_argument("--steps", type=int, default=STEPS,
                        help="max training steps (override for lighter CPU runs)")
    parser.add_argument("--cpu", action="store_true",
                        help="run on CPU instead of GPU (battery-safe mode)")
    args = parser.parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = Path(args.out)
    steps = args.steps
    use_cpu = args.cpu
    if not arms or any(a not in KV_BYTES for a in arms):
        parser.error(f"arms must be a subset of {sorted(KV_BYTES)}")

    if use_cpu:
        os.environ["LAB_FORCE_CPU"] = "1"  # ensure get_device() returns CPU
        _apply_cpu_limits()
        corpus = _load_real_corpus()
        device = "cpu"
        print(f"CPU mode (battery): torch threads={torch.get_num_threads()}")
    else:
        if not torch.cuda.is_available():
            print("REFUSED: CUDA not available. CPU execution is disabled unless --cpu.")
            return 1
        _apply_cpu_limits()
        corpus = _load_real_corpus()
        device = "cuda"
        temp = _nvidia_smi("temperature.gpu")
        if temp and float(temp[0]) > MAX_TEMP_C - 5:
            print(f"ABORT: GPU at {temp[0]} C, close to {MAX_TEMP_C} C cap")
            return 1
        print(f"GPU mode: {torch.cuda.get_device_name(0)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"corpus: {len(corpus.train)} train / {len(corpus.val)} val chars | "
          f"arms {arms} | seeds {seeds} | steps {steps} | device {device}")

    summary: dict[str, dict] = {}
    for family in arms:
        print(f"\n=== {family} ===")
        result = run_experiment(
            _config(family, device=device, steps=steps),
            corpus=corpus,
            seeds=seeds,
            output_dir=out_dir / family,
            registry_path=out_dir / family / "registry.jsonl",
            hypothesis=(
                f"{family} matches the dense control's val_loss at matched "
                "depth/width/heads on TinyStories while changing KV-cache size "
                "(ablation, no superiority claim)"
            ),
            controls=[f"lab-real-mixer-{'dense' if family != 'dense' else 'gqa'}"],
            gate="lab_real_corpus_mixer_ablation",
            experiment_id=f"lab-real-mixer-{family}-001",
        )
        agg = result["aggregate"]["val_loss"]
        record = result["run_records"][0]
        speed = _decode_tokens_per_sec(record, family, corpus.vocab_size, device=device)
        summary[family] = {
            "params": record["params"],
            "val_loss_mean": agg["mean"],
            "val_loss_std": agg["std"],
            "val_loss_ci95_lo": agg["ci95_lo"],
            "val_loss_ci95_hi": agg["ci95_hi"],
            "kv_bytes_per_position": KV_BYTES[family],
            "decode_tokens_per_sec": round(speed, 1),
            "registry_chain_valid": result["registry_chain_valid"],
            "gate1_verdict": result.get("verdict"),
        }
        if device == "cuda":
            torch.cuda.empty_cache()
            time.sleep(5)  # let the laptop GPU cool between arms

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("\n[Summary]")
    print(f"{'arm':6} {'params':>10} {'val_loss':>9} {'KV B/pos':>9} {'tok/s':>7}")
    for family, row in summary.items():
        print(f"{family:6} {row['params']:>10,} {row['val_loss_mean']:>9.4f} "
              f"{row['kv_bytes_per_position']:>9} {row['decode_tokens_per_sec']:>7.1f}")
    print(f"\nSaved: {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

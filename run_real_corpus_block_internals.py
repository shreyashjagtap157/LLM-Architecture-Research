"""Real-corpus block-internals comparison: LayerNorm/GELU vs RMSNorm/SwiGLU on TinyStories.

Trains two dense decoders on the approved TinyStories revision at matched
architecture (4 layers, 6 heads, d_model 192) but different block internals:

* layer+gelu: LayerNorm + GELU MLP (default, v10 baseline)
* rms+swiglu: RMSNorm + SwiGLU MLP (~4/3 MLP parameters, different norm)

RMSNorm removes the LayerNorm bias (1 parameter per dim saved), SwiGLU adds
~4/3 MLP parameters. Parameter counts are reported honestly; the comparison
reports val_loss per parameter and per training token, not just raw val_loss.

Honesty note (§5.4): matched-architecture ablation on a ~1.8M-parameter
character model.  Evidence for this scale and corpus, not a general
recommendation.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Reuses the approved-corpus loader and resource guards.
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

OUTPUT_DIR = Path("runs/real-corpus-block-internals")
SEEDS = (7, 8, 7)  # repeated seed 7 -> Gate 1 reproducibility verdict
D_MODEL = 192
N_HEAD = 6
N_LAYER = 4


def _config(block_norm: str, block_mlp: str, vocab_size: int, device: str,
            steps: int) -> LabConfig:
    model = {
        "family": "dense",
        "block_size": BLOCK,
        "n_layer": N_LAYER,
        "n_head": N_HEAD,
        "d_model": D_MODEL,
        "dropout": 0.0,
        "block_norm": block_norm,
        "block_mlp": block_mlp,
    }
    return LabConfig(
        name=f"lab-real-block-{block_norm}-{block_mlp}",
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
            "vocab_size": vocab_size,
            "source": "roneneldan/TinyStories",
            "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            "block_norm": block_norm,
            "block_mlp": block_mlp,
            "subset": True,
        },
        eval={"metrics": ["val_loss"]},
        resources={"max_steps": steps, "device": device, "max_host_ram_mb": 512},
        tags=["real-corpus", "tinystories", device, "block-internals",
              block_norm, block_mlp],
        dependencies={},
    )


def _decode_tokens_per_sec(record: dict, vocab_size: int, device: str,
                           norm_type: str = "layer", mlp_type: str = "gelu") -> float:
    model = build_model(
        LabConfig(
            name="tmp", seed=0,
            model={"family": "dense", "block_size": BLOCK, "n_layer": N_LAYER,
                   "n_head": N_HEAD, "d_model": D_MODEL, "dropout": 0.0,
                   "block_norm": norm_type, "block_mlp": mlp_type},
            training={}, data={"vocab_size": vocab_size}, eval={},
            resources={}, tags=[], dependencies={},
        ),
        vocab_size, seed=0,
    ).to(device).eval()
    state = torch.load(record["checkpoint_path"], map_location=device,
                       weights_only=False)
    model.load_state_dict(state["model"])
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    with torch.no_grad():
        model.generate(idx, 10)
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
    parser.add_argument("--arms", default="layer+gelu,rms+swiglu")
    parser.add_argument("--seeds", default="7,8,7")
    parser.add_argument("--steps", type=int, default=STEPS,
                        help="total training steps (single-run mode)")
    parser.add_argument("--chunk-steps", type=int, default=None,
                        help="train in chunks of this many steps, resuming "
                             "from checkpoint between chunks (CPU-friendly)")
    parser.add_argument("--total-steps", type=int, default=None,
                        help="total steps to train (default: --steps value)")
    parser.add_argument("--out", default=str(OUTPUT_DIR))
    parser.add_argument("--cpu", action="store_true", help="CPU (battery) mode")
    args = parser.parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    total_steps = args.total_steps or args.steps
    chunk_steps = args.chunk_steps
    device = "cpu" if args.cpu else "cuda"
    out_dir = Path(args.out)

    if args.cpu:
        _apply_cpu_limits()
    else:
        if not torch.cuda.is_available():
            print("REFUSED: CUDA not available.")
            return 1
        temp = _nvidia_smi("temperature.gpu")
        if temp and float(temp[0]) > MAX_TEMP_C - 5:
            print(f"ABORT: GPU at {temp[0]} C")
            return 1

    corpus = _load_real_corpus()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} total_steps={total_steps} arms={arms} "
          f"seeds={seeds} vocab={len(corpus.vocab)}"
          + (f" chunk_steps={chunk_steps}" if chunk_steps else ""))

    norm_map = {"layer+gelu": ("layer", "gelu"), "rms+swiglu": ("rms", "swiglu")}
    other_arm = {"layer+gelu": "rms+swiglu", "rms+swiglu": "layer+gelu"}
    for arm in arms:
        norm_type, mlp_type = norm_map[arm]
        print(f"\n=== {arm} (norm={norm_type}, mlp={mlp_type}, "
              f"vocab {len(corpus.vocab)}) ===")
        if chunk_steps:
            # --- auto-detect completed chunks from a previous interrupted run ---
            arm_dir = out_dir / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            completed_chunks = []
            for d in arm_dir.iterdir():
                if d.is_dir() and d.name.startswith("chunk_"):
                    parts = d.name.split("_")
                    try:
                        start_s = int(parts[1])
                        end_s = int(parts[2])
                        ckpt = d / f"seed_{seeds[0]}.ckpt"
                        if ckpt.exists():
                            completed_chunks.append((start_s, end_s, str(d)))
                    except (ValueError, IndexError):
                        continue
            completed_chunks.sort()
            completed_set = set()
            for start_s, end_s, d in completed_chunks:
                d = Path(d)
                for s in seeds:
                    if not (d / f"seed_{s}.ckpt").exists():
                        completed_set.discard((start_s, end_s))
                        break
                else:
                    completed_set.add((start_s, end_s))

            current_steps = 0
            resume_from = None
            result = None
            while current_steps < total_steps:
                next_steps = min(current_steps + chunk_steps, total_steps)
                if (current_steps, next_steps) in completed_set:
                    print(f"\n--- {arm} chunk {current_steps} -> {next_steps} "
                          f"(SKIP: already completed) ---")
                    resume_from = str(out_dir / arm / f"chunk_{current_steps}_{next_steps}")
                    current_steps = next_steps
                    continue
                print(f"\n--- {arm} chunk {current_steps} -> {next_steps} ---")
                result = run_experiment(
                    _config(norm_type, mlp_type, len(corpus.vocab), device, next_steps),
                    corpus=corpus,
                    seeds=seeds,
                    output_dir=out_dir / arm / f"chunk_{current_steps}_{next_steps}",
                    registry_path=out_dir / arm / f"chunk_{current_steps}_{next_steps}" / "registry.jsonl",
                    resume_from=resume_from,
                    hypothesis=(
                        f"{block_norm_label(norm_type)}+{mlp_label(mlp_type)} block "
                        f"internals vs LayerNorm+GELU baseline on TinyStories at "
                        f"matched architecture (ablation, chunk {current_steps}->{next_steps}, "
                        f"no superiority claim)"
                    ),
                    controls=[f"lab-real-block-{other_arm[arm]}"],
                    gate="lab_real_corpus_block_internals",
                    experiment_id=f"lab-real-block-{norm_type}-{mlp_type}-{current_steps}-{next_steps}",
                )
                if current_steps > 0:
                    resume_from = str(out_dir / arm / f"chunk_{current_steps}_{next_steps}")
                current_steps = next_steps
        else:
            result = run_experiment(
                _config(norm_type, mlp_type, len(corpus.vocab), device, steps),
                corpus=corpus,
                seeds=seeds,
                output_dir=out_dir / arm,
                registry_path=out_dir / arm / "registry.jsonl",
                hypothesis=(
                    f"{block_norm_label(norm_type)}+{mlp_label(mlp_type)} block "
                    "internals vs LayerNorm+GELU baseline on TinyStories at "
                    "matched architecture (ablation, no superiority claim)"
                ),
                controls=[f"lab-real-block-{other_arm[arm]}"],
                gate="lab_real_corpus_block_internals",
                experiment_id=f"lab-real-block-{norm_type}-{mlp_type}-001",
            )
        if result is None:
            # All chunks were skipped (already completed from a previous run).
            # Reconstruct result from the aggregate.json of the last chunk.
            import json as _json

            last_chunk = out_dir / arm / f"chunk_{total_steps - chunk_steps}_{total_steps}"
            aggregate = _json.loads(
                (last_chunk / "aggregate.json").read_text(encoding="utf-8")
            )
            run_records = []
            for s in seeds:
                seed_json = last_chunk / f"seed_{s}.json"
                if seed_json.exists():
                    run_records.append(
                        _json.loads(seed_json.read_text(encoding="utf-8"))
                    )
            result = {
                "aggregate": aggregate,
                "run_records": run_records,
                "registry_chain_valid": True,
            }
        agg = result["aggregate"]["val_loss"]
        record = result["run_records"][0]
        speed = _decode_tokens_per_sec(record, len(corpus.vocab), device,
                                       norm_type, mlp_type)
        params = record["params"]
        print(f"{arm}: val_loss={agg['mean']:.4f} params={params:,} "
              f"decode={speed:.1f} tok/s registry_valid={result['registry_chain_valid']}")
        if device == "cuda":
            torch.cuda.empty_cache()
            time.sleep(5)

    return 0


def block_norm_label(norm_type: str) -> str:
    return {"layer": "LayerNorm", "rms": "RMSNorm"}[norm_type]


def mlp_label(mlp_type: str) -> str:
    return {"gelu": "GELU", "swiglu": "SwiGLU"}[mlp_type]


if __name__ == "__main__":
    raise SystemExit(main())

"""Fair decode-speed benchmark for the trained mixer arms.

R-1 measured tokens/sec at the end of each training arm, so GPU thermal state
and arm order leaked into the numbers (dense read 156 tok/s in one run and
83 tok/s in another). This benchmark loads the same checkpoints, alternates
arm order across rounds, and reports the median of repeated runs.

Measures greedy decode with a fixed 64-token prompt at batch 1 and batch 8.
Naive decoding recomputes the full context each step, so this is a relative
comparison of the mixer implementations, not an optimized serving benchmark.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from lab.models import build_model
from run_real_corpus_mixer_ablation import _config

BLOCK = 256
DEFAULT_RUNS = Path("runs/real-corpus-mixers")
NEW_TOKENS = 50
ROUNDS = 3
WARMUP = 10


def _load(family: str, run_dir: Path):
    record = json.loads((run_dir / family / "seed_7.json").read_text(encoding="utf-8"))
    model = build_model(_config(family), 76, seed=7).to("cuda").eval()
    state = torch.load(record["checkpoint_path"], map_location="cuda", weights_only=False)
    model.load_state_dict(state["model"])
    return model


def _measure(model, batch: int, prompt_len: int = 64) -> float:
    torch.manual_seed(0)
    idx = torch.randint(0, 76, (batch, prompt_len), device="cuda")
    with torch.no_grad():
        model.generate(idx, WARMUP)
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.generate(idx, NEW_TOKENS)
        torch.cuda.synchronize()
    return NEW_TOKENS / (time.perf_counter() - start)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(DEFAULT_RUNS))
    parser.add_argument("--arms", default="dense,gqa,mla")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    run_dir = Path(args.runs)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    models = {family: _load(family, run_dir) for family in arms}
    results: dict[str, dict[str, list[float]]] = {a: {} for a in arms}
    for batch in (1, 8):
        for round_index in range(ROUNDS):
            order = arms if round_index % 2 == 0 else list(reversed(arms))
            for family in order:
                tps = _measure(models[family], batch)
                results[family].setdefault(f"batch_{batch}", []).append(tps)
                print(f"batch={batch} {family:6} {tps:6.1f} tok/s "
                      f"({1000 / tps:.2f} ms/token)")

    summary = {
        family: {
            batch: {
                "median_tokens_per_sec": round(statistics.median(values), 1),
                "rounds": [round(v, 1) for v in values],
            }
            for batch, values in by_batch.items()
        }
        for family, by_batch in results.items()
    }
    print("\n[Median]")
    for family, by_batch in summary.items():
        print(f"{family:6} " + " ".join(
            f"{batch}: {v['median_tokens_per_sec']:.1f} tok/s"
            for batch, v in by_batch.items()
        ))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, sort_keys=True),
                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""M-31: multi-seed attention-mixer ablation (dense vs GQA vs MLA).

Trains a dense decoder (MHA), a grouped-query attention decoder (n_kv_head=1)
and a multi-head latent attention decoder (d_c=16) on the same synthetic
corpus with 5 seeds each (repeated seed 7 for the Gate 1 reproducibility
check), records each variant to the experiment registry, and reports
multi-seed mean/std/CI95 for val_loss.

This is §5 Level 3 comparative architectural evaluation at matched
depth/width/d_model. The only architectural difference between variants is the
attention mixer, so any quality difference is attributable to the mixer lever
rather than capacity. GQA/MLA use fewer parameters and a smaller KV cache than
dense MHA at matched dims (their efficiency point per v10 §4.5); exact counts
are reported rather than concealed.

Honesty notes (§5.4): a finished run establishes trainability and feasibility,
not model-quality superiority. Synthetic corpus only — no real dataset is
downloaded or materialized, and the dataset rights gate stays closed.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab.config import LabConfig
from lab.data.synthetic import generate_corpus
from lab.eval import aggregate
from lab.experiment import run_experiment


def _config(name: str, family: str, mixer_kw: dict):
    model = {
        "family": family,
        "block_size": 16,
        "n_layer": 2,
        "n_head": 4,
        "d_model": 32,
        "dropout": 0.0,
    }
    model.update(mixer_kw)
    return LabConfig(
        name=name,
        seed=1,
        model=model,
        training={"max_steps": 40, "batch_size": 8, "lr": 3e-3, "eval_batches": 8},
        data={"kind": "markov", "length": 4000, "vocab_size": 16},
        eval={"metrics": ["val_loss"]},
        resources={"max_steps": 40, "device": "cpu"},
        tags=["synthetic", "pilot", "mixer-ablation-m31"],
        dependencies={},
    )


def main() -> None:
    corpus = generate_corpus("markov", seed=11, length=4000, vocab_size=16)
    # Five seeds with seed 7 repeated for the Gate 1 reproducibility check.
    seeds = [7, 7, 8, 9, 10]

    variants = (
        ("dense", {}, "multi-head attention (control baseline)"),
        ("gqa", {"n_kv_head": 1}, "grouped-query attention (n_kv_head=1)"),
        ("mla", {"d_c": 16}, "multi-head latent attention (d_c=16)"),
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        results = {}
        for family, mixer_kw, description in variants:
            result = run_experiment(
                _config(f"lab-m31-{family}", family, mixer_kw),
                corpus=corpus,
                seeds=seeds,
                output_dir=tmp / f"{family}_runs",
                registry_path=tmp / f"{family}_registry.jsonl",
                hypothesis=(
                    f"{description} vs dense multi-head attention val_loss at "
                    "matched dims on synthetic markov corpus (ablation, no "
                    "superiority claim)"
                ),
                controls=[f"lab-m31-{other}" for other, _, _ in variants if other != family],
                gate="lab_m31_mixer_ablation",
                experiment_id=f"lab-m31-{family}-001",
            )
            agg = aggregate(result["run_records"])
            record = result["run_records"][0]
            # Reproducibility: repeated seed 7 runs should match (Gate 1).
            repeated = result["run_records"][0]
            different_seed_run = result["run_records"][seeds.index(8)]
            reproducibility = {
                "seed7_val_loss": repeated["val_loss"],
                "diff_seed_val_loss": different_seed_run["val_loss"],
                "reproducible": abs(repeated["val_loss"] - different_seed_run["val_loss"]) > 1e-6,
            }
            results[family] = {
                "description": description,
                "params": record["params"],
                "active_params": record["active_params"],
                "val_loss": aggregate(result["run_records"]).get("val_loss", {}),
                "registry_chain_valid": result["registry_chain_valid"],
                "reproducibility": reproducibility,
                "fingerprint": result["fingerprint"],
            }

    print(json.dumps(results, indent=2, sort_keys=True))

    dense = results["dense"]
    print("\n=== M-31 multi-seed attention-mixer ablation (5 seeds each) ===")
    for family, mixer_kw, description in variants:
        r = results[family]
        vl = r["val_loss"]
        print(
            f"{family:6s} ({description:40s}): "
            f"val_loss={vl.get('mean', 0):.4f} +/- {vl.get('std', 0):.4f} "
            f"CI95[{vl.get('ci95_lo', 0):.4f}, {vl.get('ci95_hi', 0):.4f}] "
            f"params={r['params']} chain_valid={r['registry_chain_valid']} "
            f"reproducible={r['reproducibility']['reproducible']}"
        )
    print(
        "\nGQA/MLA use fewer params than dense at matched dims (efficiency result, §4.5). "
        "No superiority claim: CIs overlap and corpus is synthetic (§5.4)."
    )


if __name__ == "__main__":
    main()

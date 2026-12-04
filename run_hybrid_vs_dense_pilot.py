"""Matched-parameter hybrid vs dense SLM pilot.

Trains a dense decoder and a hybrid (dense/linear-attention interleaved)
decoder on the same synthetic corpus, seeds and compute budget, then reports
validation loss for both.  Intended as §5 Level 2/3 evidence: the hybrid SLM
exercises the actual hybrid components rather than falling back to the dense
baseline, and the comparison is run at matched depth/width/d_model so any
difference is attributable to the mixing lever, not capacity.

Honesty notes (§5.4): a finished run establishes trainability and feasibility,
not model-quality superiority.  Synthetic corpus only — no real dataset is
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
from lab.experiment import run_experiment


def _config(name, family, schedule=None, interleave=False, mixer="dense"):
    return LabConfig(
        name=name,
        seed=1,
        model={
            "family": family,
            "block_size": 16,
            "n_layer": 2,
            "n_head": 2,
            "d_model": 32,
            "dropout": 0.0,
            **({"schedule": schedule} if schedule else {}),
            "interleave": interleave,
            "mixer": mixer,
        },
        training={"max_steps": 40, "batch_size": 8, "lr": 3e-3, "eval_batches": 8},
        data={"kind": "markov", "length": 4000, "vocab_size": 16},
        eval={"metrics": ["val_loss"]},
        resources={"max_steps": 40, "device": "cpu"},
        tags=["synthetic", "pilot", "hybrid-vs-dense"],
        dependencies={},
    )


def main() -> None:
    corpus = generate_corpus("markov", seed=11, length=4000, vocab_size=16)
    seeds = [7, 7, 8]  # repeated seed for the Gate 1 reproducibility check

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        results = {}
        for family, kw in (
            ("dense", {}),
            ("hybrid", {"schedule": ["dense", "linear"]}),
        ):
            result = run_experiment(
                _config(f"lab-pilot-{family}", family, **kw),
                corpus=corpus,
                seeds=seeds,
                output_dir=tmp / f"{family}_runs",
                registry_path=tmp / f"{family}_registry.jsonl",
                hypothesis=(
                    f"Matched depth/width hybrid ({kw}) vs dense val_loss on "
                    "synthetic markov corpus (ablation, no superiority claim)"
                ),
                controls=[f"lab-pilot-{'hybrid' if family == 'dense' else 'dense'}"],
                gate="lab_pilot_hybrid_vs_dense",
                experiment_id=f"lab-pilot-{family}-001",
            )
            agg = result["aggregate"].get("val_loss", {})
            results[family] = {
                "params": result["run_records"][0]["params"],
                "active_params": result["run_records"][0]["active_params"],
                "val_loss_mean": agg.get("mean"),
                "val_loss_std": agg.get("std"),
                "registry_chain_valid": result["registry_chain_valid"],
                "fingerprint": result["fingerprint"],
            }

    print(json.dumps(results, indent=2, sort_keys=True))
    dense = results["dense"]
    hybrid = results["hybrid"]
    print(
        f"Dense val_loss={dense['val_loss_mean']:.4f} "
        f"(params={dense['params']}) | "
        f"Hybrid val_loss={hybrid['val_loss_mean']:.4f} "
        f"(params={hybrid['active_params']})"
    )
    print("No superiority claim: synthetic pilot only (§5.4).")


if __name__ == "__main__":
    main()

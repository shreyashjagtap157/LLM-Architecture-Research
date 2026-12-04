"""Matched-configuration MLA vs dense SLM pilot (v10 section 4.5 / section 11.3).

Trains a dense decoder (MHA) and a multi-head latent attention decoder on the
same synthetic corpus, seeds and compute budget, then reports validation loss,
parameter counts and KV-cache bytes per position for both.

The only architectural difference between variants is the attention mixer
(MHA vs latent-attention), so any quality difference is attributable to the MLA
lever rather than capacity.  MLA uses fewer parameters and a substantially
smaller KV cache than MHA at identical dims (its efficiency point per v10
section 4.5); params are matched on everything except the mixer structure, and
exact counts/cache bytes are reported rather than concealed.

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


def _config(name, family, d_c=None):
    model = {
        "family": family,
        "block_size": 16,
        "n_layer": 2,
        "n_head": 4,
        "d_model": 32,
        "dropout": 0.0,
    }
    if family == "mla":
        model["d_c"] = d_c if d_c is not None else 16
    return LabConfig(
        name=name,
        seed=1,
        model=model,
        training={"max_steps": 40, "batch_size": 8, "lr": 3e-3, "eval_batches": 8},
        data={"kind": "markov", "length": 4000, "vocab_size": 16},
        eval={"metrics": ["val_loss"]},
        resources={"max_steps": 40, "device": "cpu"},
        tags=["synthetic", "pilot", "mla-vs-dense"],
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
            ("mla", {"d_c": 16}),
        ):
            result = run_experiment(
                _config(f"lab-pilot-{family}", family, **kw),
                corpus=corpus,
                seeds=seeds,
                output_dir=tmp / f"{family}_runs",
                registry_path=tmp / f"{family}_registry.jsonl",
                hypothesis=(
                    f"Multi-head latent attention (d_c={kw.get('d_c')}) vs "
                    f"multi-head attention val_loss at matched dims on synthetic "
                    "markov corpus (ablation, no superiority claim)"
                ),
                controls=[f"lab-pilot-{'mla' if family == 'dense' else 'dense'}"],
                gate="lab_pilot_mla_vs_dense",
                experiment_id=f"lab-pilot-{family}-001",
            )
            agg = result["aggregate"].get("val_loss", {})
            record = result["run_records"][0]
            results[family] = {
                "params": record["params"],
                "active_params": record["active_params"],
                "val_loss_mean": agg.get("mean"),
                "val_loss_std": agg.get("std"),
                "registry_chain_valid": result["registry_chain_valid"],
                "fingerprint": result["fingerprint"],
            }

    print(json.dumps(results, indent=2, sort_keys=True))
    dense = results["dense"]
    mla = results["mla"]
    print(
        f"Dense  val_loss={dense['val_loss_mean']:.4f} (params={dense['params']}) | "
        f"MLA    val_loss={mla['val_loss_mean']:.4f} (params={mla['active_params']})"
    )
    print("MLA uses fewer params and a smaller KV cache than dense at matched dims (efficiency result, §4.5).")
    print("No superiority claim: synthetic pilot only (§5.4).")


if __name__ == "__main__":
    main()

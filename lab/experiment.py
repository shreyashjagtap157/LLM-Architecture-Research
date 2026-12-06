"""End-to-end reproducible experiment harness.

Ties together the versioned config (``lab.config``), deterministic training
(``lab.train.run``), seeded evaluation/aggregation (``lab.eval``), sealed
fingerprinting (``lab.eval.sealed_fingerprint``) and the append-only tamper
evident registry (``lab.registry``) into a single reproducible experiment:

    config  ->  N seeded training runs  ->  aggregate (mean/std/CI95)
                                            -> sealed fingerprint
                                            -> registry row (append-only)

Every run record is written to disk; the registry row chains to the previous
row, so mutating any byte breaks the chain. All inputs are synthetic — no
corpus is downloaded or materialized until the dataset rights gate is opened.

This is the independent-replay entry point: given the same config, model
factory, corpus and seeds, a re-run produces identical records and the same
registry fingerprints.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn

from lab.config import LabConfig
from lab.data.synthetic import SyntheticCorpus
from lab.eval import aggregate, sealed_fingerprint
from lab.models import build_model
from lab.registry import append_row, build_gate_row, verify_chain
from lab.telemetry import Telemetry, record_event, timed, telemetry_context
from lab.train.run import train_run
from lab.train.verify import verify


def git_commit_sha() -> str:
    """Return the current git commit SHA, or empty string if unavailable."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def run_experiment(
    config: LabConfig,
    *,
    corpus: SyntheticCorpus,
    seeds: List[int],
    output_dir: str | Path,
    model_factory: Optional[Callable[[int], nn.Module]] = None,
    registry_path: str = "experiments/registry.jsonl",
    hypothesis: str = "",
    controls: Optional[List[str]] = None,
    gate: str = "lab_reproducibility",
    experiment_id: Optional[str] = None,
    telemetry: Optional[Telemetry] = None,
    resume_from: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one reproducible experiment across multiple seeds.

    Args:
        config: frozen, hashed experiment configuration.
        corpus: synthetic in-memory corpus (train/val/test splits).
        seeds: master seeds; one training run per seed. To verify the
            reproducibility gate, include the same seed twice plus a different
            seed (e.g. ``[0, 0, 1]``).
        output_dir: directory for run records, aggregate and fingerprint.
        model_factory: ``seed -> nn.Module``. Defaults to a small dense
            decoder seeded by ``seed`` and sized to ``corpus.vocab_size``.
        registry_path: append-only ledger path (default experiments/registry.jsonl).
        hypothesis: one-line hypothesis under test, recorded in the registry.
        controls: list of control experiment ids for the registry row.
        gate: gate name recorded in the registry row.
        experiment_id: explicit experiment id; defaults to the config name.
        telemetry: optional telemetry instance.
        resume_from: optional checkpoint path to resume training from. If set,
            each seed's run resumes from its corresponding checkpoint file
            (``seed_{seed}.json.ckpt`` next to ``output``).

    Returns:
        A dict with keys:
            ``run_records``: list of per-seed train run records
            ``aggregate``: mean/std/CI95 across seeds (lab.eval.aggregate)
            ``fingerprint``: sealed SHA-256 of the key metrics
            ``registry_row``: the appended registry row
            ``registry_chain_valid``: whether the ledger chain still verifies
    """
    if model_factory is None:
        vocab_size = corpus.vocab_size

        def _default_factory(seed: int) -> nn.Module:
            from lab.models import build_model

            return build_model(config, vocab_size, seed)

        model_factory = _default_factory

    if not seeds:
        raise ValueError("seeds must be a non-empty list")
    if len(set(seeds)) < 2:
        raise ValueError("at least two distinct seeds are required for a meaningful experiment")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    config_sha256 = config.sha256()
    experiment_id = experiment_id or config.name

    record_event(
        telemetry,
        "lab.experiment.start",
        fields={
            "experiment_id": experiment_id,
            "config_name": config.name,
            "config_sha256": config_sha256,
            "seeds": list(seeds),
            "dataset_name": corpus.kind,
            "gate": gate,
        },
    )

    # -- one training run per seed -------------------------------------------
    run_records: List[Dict[str, Any]] = []
    for seed in seeds:
        with telemetry_context(
            run_id=f"{experiment_id}:seed={seed}",
            experiment_id=experiment_id,
            component="lab.experiment",
            session_id=config.name,
        ):
            model = model_factory(seed)
            # Build a config with resume_from set if resuming from a checkpoint.
            run_config = config
            if resume_from is not None:
                resume_path = Path(resume_from) / f"seed_{seed}.json.ckpt"
                run_config = LabConfig(
                    version=config.version,
                    name=config.name,
                    seed=config.seed,
                    model=config.model,
                    training=dict(config.training, resume_from=str(resume_path)),
                    data=config.data,
                    eval=config.eval,
                    resources=config.resources,
                    tags=config.tags,
                    dependencies=config.dependencies,
                )
            record = train_run(
                config=run_config,
                model=model,
                corpus=corpus,
                seed=seed,
                output=output / f"seed_{seed}.json",
                telemetry=telemetry,
            )
            run_records.append(record)

    # -- aggregate across seeds (mean, std, CI95) ---------------------------
    agg = aggregate(run_records)

    record_event(
        telemetry,
        "lab.experiment.aggregate",
        fields={
            "experiment_id": experiment_id,
            "n_seeds": len(run_records),
            "val_loss_mean": agg.get("val_loss", {}).get("mean"),
            "val_loss_std": agg.get("val_loss", {}).get("std"),
            "ci95_lo": agg.get("val_loss", {}).get("ci95_lo"),
            "ci95_hi": agg.get("val_loss", {}).get("ci95_hi"),
        },
    )

    # -- sealed fingerprint of the key metrics -------------------------------
    fingerprint = sealed_fingerprint(run_records[0])

    # -- reproducibility verdict (Gate 1) when a repeated seed is present ---
    verdict: Dict[str, Any] = {"passed": False, "failure_mode": "no repeated seed to verify"}
    if len(seeds) >= 3 and len(set(seeds)) < len(seeds):
        # find a seed that appears at least twice
        from collections import Counter

        counts = Counter(seeds)
        repeated = next(s for s, c in counts.items() if c >= 2)
        different = next(s for s in seeds if s != repeated)
        idx_repeated = [i for i, s in enumerate(seeds) if s == repeated]
        a1, a2 = run_records[idx_repeated[0]], run_records[idx_repeated[1]]
        b = run_records[seeds.index(different)]
        verdict = verify(a1, a2, b)

    record_event(
        telemetry,
        "lab.experiment.verdict",
        fields={
            "experiment_id": experiment_id,
            "gate": gate,
            "passed": bool(verdict.get("passed")),
            "failure_mode": verdict.get("failure_mode"),
            "max_abs_curve_diff": verdict.get("max_abs_curve_diff"),
        },
    )

    # -- registry row (append-only, tamper-evident chain) --------------------
    # Compute prev_sha256 from the actual registry path so the chain links
    # correctly even when a non-default ledger is used. build_gate_row ignores
    # an explicitly-passed None (it falls back to the default path), so we set
    # prev_sha256 on the row afterwards — None is a valid genesis value that
    # verify_chain accepts.
    from lab.registry import last_row_sha256

    prev_sha256 = last_row_sha256(registry_path)

    row = build_gate_row(
        experiment_id=experiment_id,
        verdict=verdict,
        runs=run_records,
        commit_sha=git_commit_sha(),
        run_url="",
        artifacts=str(output),
        config_sha256=config_sha256,
        dataset_manifest_sha256=run_records[0]["dataset_manifest_sha256"],
        dataset_name=corpus.kind,
        hypothesis=hypothesis,
        controls=controls,
        gate=gate,
    )
    row["prev_sha256"] = prev_sha256
    # fill in the CI95 / std fields that build_gate_row stubs at 0 / []
    row["results"]["std"] = agg.get("val_loss", {}).get("std", 0.0)
    row["results"]["ci95"] = [
        agg.get("val_loss", {}).get("ci95_lo", 0.0),
        agg.get("val_loss", {}).get("ci95_hi", 0.0),
    ]
    row["results"]["mean_delta"] = verdict.get("max_abs_curve_diff")
    append_row(row, registry_path)

    chain = verify_chain(registry_path)

    record_event(
        telemetry,
        "lab.experiment.registry_row",
        fields={
            "experiment_id": experiment_id,
            "gate": gate,
            "registry_path": registry_path,
            "chain_valid": chain["valid"],
        },
    )

    # -- write aggregate + fingerprint to disk -------------------------------
    (output / "aggregate.json").write_text(
        json.dumps(agg, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output / "fingerprint.txt").write_text(fingerprint + "\n", encoding="utf-8")

    record_event(
        telemetry,
        "lab.experiment.end",
        fields={
            "experiment_id": experiment_id,
            "gate": gate,
            "n_runs": len(run_records),
            "registry_chain_valid": chain["valid"],
            "fingerprint": fingerprint,
        },
    )

    return {
        "run_records": run_records,
        "aggregate": agg,
        "fingerprint": fingerprint,
        "registry_row": row,
        "registry_chain_valid": chain["valid"],
    }

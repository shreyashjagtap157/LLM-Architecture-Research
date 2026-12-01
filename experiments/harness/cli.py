"""Single entry point for experiment runs.

    make experiment CONFIG=path/to/config.json SEED=20261118 OUT=results/local/run.json

Equivalent direct calls:

    python -m experiments.harness.cli train  --config CONFIG --seed N --output RUN.json
    python -m experiments.harness.cli verify --a1 RUN --a2 RUN --b RUN --out VERDICT.json
    python -m experiments.harness.cli record --verdict VERDICT --a1 RUN --a2 RUN --b RUN
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cmd_train(args: argparse.Namespace) -> int:
    from .config import ExperimentConfig
    from .train import train_run

    config = ExperimentConfig.load(args.config)
    record = train_run(config, seed=args.seed, output=args.output, text_path=args.text_path)
    print(
        json.dumps(
            {
                "output": args.output,
                "seed": record["seed"],
                "params": record["params"],
                "val_loss": record["val_loss"],
                "weights_sha256": record["weights_sha256"],
                "wall_clock_seconds": record["wall_clock_seconds"],
            },
            sort_keys=True,
        )
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from .verify import verify

    verdict = verify(
        _load(args.a1),
        _load(args.a2),
        _load(args.b),
        tolerance=args.tolerance,
        min_seed_effect=args.min_seed_effect,
    )
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(verdict, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return 0 if verdict["passed"] else 1


def _cmd_record(args: argparse.Namespace) -> int:
    from . import registry

    if Path(args.verdict).exists():
        verdict = _load(args.verdict)
    else:
        verdict = {"passed": False, "failure_mode": "verification produced no verdict"}
    runs = [_load(args.a1), _load(args.a2), _load(args.b)]
    row = registry.build_gate_row(
        experiment_id=args.experiment_id,
        verdict=verdict,
        runs=runs,
        commit_sha=args.commit,
        run_url=args.run_url,
        artifacts=args.artifacts,
    )
    registry.append_row(row, args.registry)
    print(json.dumps(row, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="experiments.harness.cli", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train one run and write its record")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--seed", type=int, required=True)
    train_parser.add_argument("--output", required=True)
    train_parser.add_argument("--text-path", default=None)
    train_parser.set_defaults(func=_cmd_train)

    verify_parser = subparsers.add_parser("verify", help="decide the Gate 1 clause")
    verify_parser.add_argument("--a1", required=True)
    verify_parser.add_argument("--a2", required=True)
    verify_parser.add_argument("--b", required=True)
    verify_parser.add_argument("--out", required=True)
    verify_parser.add_argument("--tolerance", type=float, default=5e-6)
    verify_parser.add_argument("--min-seed-effect", type=float, default=1e-3)
    verify_parser.set_defaults(func=_cmd_verify)

    record_parser = subparsers.add_parser("record", help="append a registry row for a gate run")
    record_parser.add_argument("--experiment-id", required=True)
    record_parser.add_argument("--verdict", required=True)
    record_parser.add_argument("--a1", required=True)
    record_parser.add_argument("--a2", required=True)
    record_parser.add_argument("--b", required=True)
    record_parser.add_argument("--commit", default="")
    record_parser.add_argument("--run-url", default="")
    record_parser.add_argument("--artifacts", default="")
    record_parser.add_argument("--registry", default="experiments/registry.jsonl")
    record_parser.set_defaults(func=_cmd_record)

    return parser


def main(argv: list | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

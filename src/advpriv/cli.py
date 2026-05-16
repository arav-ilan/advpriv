"""
advpriv.cli
===========

Command-line interface.

Usage examples
--------------
Run the full experiment with the bundled offline (mock) backend::

    python -m advpriv.cli run --config configs/default.yaml

Run a quick 30-comment smoke test::

    python -m advpriv.cli run --config configs/default.yaml --limit 30

Generate only the synthetic dataset and write it to JSONL::

    python -m advpriv.cli make-dataset --out data/processed/synth.jsonl
"""

from __future__ import annotations

import argparse
import sys

from advpriv.config import load_config
from advpriv.data import load_dataset
from advpriv.pipeline import AnonymizationPipeline
from advpriv.schema import dump_jsonl
from advpriv.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


def _cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.experiment_name:
        config.experiment_name = args.experiment_name
    pipeline = AnonymizationPipeline(config)
    result = pipeline.run(limit=args.limit)
    print("\n" + "=" * 70)
    print(result.summary())
    print("=" * 70)
    print(f"Artefacts written to: {result.artefact_dir}")
    if result.utility:
        print(f"Utility proxies (LLM+PII): {result.utility}")
    return 0


def _cmd_make_dataset(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    comments = load_dataset(config.dataset)
    dump_jsonl(comments, args.out)
    logger.info("Wrote %d comments -> %s", len(comments), args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="advpriv",
        description="Adversarial Perturbation for Privacy Preservation "
        "in Text Inputs.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the full experiment.")
    run_p.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to a YAML config file.",
    )
    run_p.add_argument(
        "--experiment-name",
        default=None,
        help="Override the experiment name from the config.",
    )
    run_p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the number of comments processed (smoke testing).",
    )
    run_p.set_defaults(func=_cmd_run)

    ds_p = sub.add_parser(
        "make-dataset", help="Materialise the dataset to JSONL."
    )
    ds_p.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to a YAML config file.",
    )
    ds_p.add_argument(
        "--out",
        default="data/processed/dataset.jsonl",
        help="Output JSONL path.",
    )
    ds_p.set_defaults(func=_cmd_make_dataset)

    return parser


def main(argv: "list[str] | None" = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    import logging

    configure_logging(level=getattr(logging, args.log_level))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

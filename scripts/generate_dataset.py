#!/usr/bin/env python
"""
generate_dataset.py
===================

Materialise the deterministic synthetic dataset to a JSONL file.

The framework can generate its synthetic dataset on the fly, but freezing it
to disk is useful for (a) inspecting the data, (b) re-using the *exact* same
data across many runs, and (c) keeping a stable benchmark artefact alongside
results.

This is a thin, dependency-light wrapper around the same code path used by
``advpriv make-dataset`` (:func:`advpriv.data.loaders.load_dataset` with a
synthetic source), exposed as a standalone script so it can be run without
the console entry point installed.

Usage
-----
    python scripts/generate_dataset.py [--config CONFIG] [--out PATH]
                                       [--profiles N] [--comments N]
                                       [--seed N]

Examples
--------
    # Default: use configs/default.yaml's dataset settings.
    python scripts/generate_dataset.py --out data/processed/dataset.jsonl

    # Override size / seed without touching the config.
    python scripts/generate_dataset.py --out data/processed/big.jsonl \\
        --profiles 100 --comments 525 --seed 1234

Because the generator is seeded, the output file is byte-stable across
machines for a fixed (profiles, comments, seed) triple. See docs/DATASET.md
for the JSONL schema and for swapping in the real Staab et al. (2024) data.
"""

from __future__ import annotations

import argparse
import os
import sys

# Make the src/ layout importable when run directly from the repo root,
# before any `pip install -e .`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from advpriv.config import DatasetConfig, load_config  # noqa: E402
from advpriv.data.loaders import load_dataset  # noqa: E402
from advpriv.schema import dump_jsonl  # noqa: E402
from advpriv.utils.logging import get_logger  # noqa: E402

logger = get_logger("generate_dataset")


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="generate_dataset.py",
        description="Materialise the synthetic dataset to JSONL.",
    )
    p.add_argument(
        "--config",
        default="configs/default.yaml",
        help="YAML config providing default dataset settings "
        "(default: configs/default.yaml).",
    )
    p.add_argument(
        "--out",
        default="data/processed/dataset.jsonl",
        help="Output JSONL path (default: data/processed/dataset.jsonl).",
    )
    p.add_argument(
        "--profiles",
        type=int,
        default=None,
        help="Override number of profiles.",
    )
    p.add_argument(
        "--comments",
        type=int,
        default=None,
        help="Override total number of comments.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the random seed.",
    )
    return p


def main(argv: "list[str] | None" = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    # Start from the config's dataset settings, then apply CLI overrides.
    try:
        cfg = load_config(args.config)
        ds_cfg = cfg.dataset
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(
            "Could not load %s (%s); falling back to synthetic defaults.",
            args.config,
            exc,
        )
        ds_cfg = DatasetConfig(loader="synthetic")

    if args.profiles is not None:
        ds_cfg.num_profiles = args.profiles
    if args.comments is not None:
        ds_cfg.num_comments = args.comments
    if args.seed is not None:
        ds_cfg.random_seed = args.seed

    # Force synthetic generation regardless of the config's loader: this
    # script's job is to *produce* a dataset file, not consume an existing one.
    ds_cfg.loader = "synthetic"

    logger.info(
        "Generating synthetic dataset (profiles=%s, comments=%s, seed=%s)",
        ds_cfg.num_profiles,
        ds_cfg.num_comments,
        ds_cfg.random_seed,
    )

    comments = load_dataset(ds_cfg)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    dump_jsonl(list(comments), args.out)
    logger.info("Wrote %d comments to %s", len(comments), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

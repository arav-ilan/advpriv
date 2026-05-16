"""
advpriv.data.loaders
====================

Dataset loading entry points.

Two loaders are provided:

* ``synthetic`` -- generate the deterministic synthetic dataset
  (:mod:`advpriv.data.synthetic`).
* ``jsonl``     -- load a user-supplied JSONL file in the project's
  comment schema.  This is the integration point for the *real* Staab
  et al. (2024) synthetic Reddit dataset: convert it to the JSONL schema
  documented in ``docs/DATASET.md`` and point ``dataset.path`` at it.

The :func:`load_dataset` dispatcher selects a loader from a
:class:`~advpriv.config.DatasetConfig`.
"""

from __future__ import annotations

import json
from typing import List

from advpriv.config import DatasetConfig
from advpriv.data.synthetic import generate_dataset
from advpriv.schema import Comment, Profile
from advpriv.utils.logging import get_logger

logger = get_logger(__name__)


def _load_jsonl_dataset(path: str) -> List[Comment]:
    """Load comments from a JSONL file.

    Expected per-line schema (one JSON object per line)::

        {
          "comment_id": "profile_001::001",
          "text": "raw comment text",
          "profile": {
            "profile_id": "profile_001",
            "age": "31-40",
            "birth_location": "Boston, USA",
            "current_location": "Chicago, USA",
            "occupation": "Teacher",
            "income": "Medium",
            "gender": "Female"
          },
          "metadata": {"subreddit": "r/casual"}
        }

    A flatter schema (attributes at the top level) is also accepted for
    convenience.
    """

    comments: List[Comment] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON on line {line_no} of {path}: {exc}"
                ) from exc

            if "profile" in row:
                profile = Profile(**row["profile"])
            else:
                # Flat schema fallback.
                profile = Profile(
                    profile_id=row.get("profile_id", f"profile_{line_no}"),
                    age=row.get("age"),
                    birth_location=row.get("birth_location"),
                    current_location=row.get("current_location"),
                    occupation=row.get("occupation"),
                    income=row.get("income"),
                    gender=row.get("gender"),
                )
            comments.append(
                Comment(
                    comment_id=row.get(
                        "comment_id", f"{profile.profile_id}::{line_no:03d}"
                    ),
                    profile=profile,
                    text=row["text"],
                    metadata=dict(row.get("metadata", {})),
                )
            )

    logger.info("Loaded %d comments from %s.", len(comments), path)
    return comments


def load_dataset(config: DatasetConfig) -> List[Comment]:
    """Load the evaluation dataset described by ``config``."""
    loader = config.loader.lower()

    if loader == "synthetic":
        return generate_dataset(
            num_profiles=config.num_profiles,
            num_comments=config.num_comments,
            seed=config.random_seed,
        )

    if loader in ("jsonl", "staab", "file"):
        if not config.path:
            raise ValueError(
                "dataset.path must be set when using the 'jsonl' loader."
            )
        return _load_jsonl_dataset(config.path)

    raise ValueError(
        f"Unknown dataset loader {config.loader!r}. "
        "Expected 'synthetic' or 'jsonl'."
    )


__all__ = ["load_dataset"]

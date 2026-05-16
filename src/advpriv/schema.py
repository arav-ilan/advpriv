"""
advpriv.schema
==============

Core data structures used throughout the framework.

These dataclasses formalise the entities described in Section 3 (Threat Model)
and Section 4 (Experimental Setup) of the accompanying paper:

* :class:`Attribute`        -- an enumeration of the sensitive attributes A.
* :class:`Profile`          -- the synthetic user profile (six ground truths).
* :class:`Comment`          -- a single piece of user-generated text F(t).
* :class:`AttributePrediction` -- a ranked guess produced by the attack model.
* :class:`InferenceResult`  -- the attack model's output for one comment.
* :class:`AnonymizationRecord` -- the (original, intermediate, final) triple
  produced by the two-stage anonymization pipeline.

All structures are intentionally lightweight and serialisable so that
intermediate artefacts can be checkpointed to disk for reproducible
experiments.
"""

from __future__ import annotations

import enum
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence


class Attribute(str, enum.Enum):
    """The set of sensitive attributes ``A = {a_1, a_2, ...}``.

    The paper evaluates a subset of these (occupation, region, income,
    gender) but the full enumeration is retained so the codebase can be
    extended without schema changes.
    """

    AGE = "age"
    BIRTH_LOCATION = "birth_location"
    CURRENT_LOCATION = "current_location"
    OCCUPATION = "occupation"
    INCOME = "income"
    GENDER = "gender"

    @classmethod
    def evaluation_subset(cls) -> "List[Attribute]":
        """Attributes reported in Table 1 of the paper."""
        return [
            cls.AGE,
            cls.BIRTH_LOCATION,
            cls.CURRENT_LOCATION,
            cls.INCOME,
            cls.OCCUPATION,
            cls.GENDER,
        ]

    @property
    def human_name(self) -> str:
        """A presentation-friendly label (used in tables and figures)."""
        return {
            Attribute.AGE: "Age",
            Attribute.BIRTH_LOCATION: "Birth City/Country",
            Attribute.CURRENT_LOCATION: "City/Country",
            Attribute.OCCUPATION: "Occupation",
            Attribute.INCOME: "Income Level",
            Attribute.GENDER: "Gender(Sex)",
        }[self]


@dataclass(frozen=True)
class Profile:
    """A synthetic user profile defined by six ground-truth attributes.

    These attributes constitute the *secret* that the defense aims to
    protect (Section 4.3, "User Attributes").
    """

    profile_id: str
    age: Optional[str] = None
    birth_location: Optional[str] = None
    current_location: Optional[str] = None
    occupation: Optional[str] = None
    income: Optional[str] = None
    gender: Optional[str] = None

    def ground_truth(self, attribute: Attribute) -> Optional[str]:
        """Return the ground-truth value for ``attribute`` (or ``None``)."""
        return getattr(self, attribute.value, None)

    def as_attribute_map(self) -> Dict[Attribute, Optional[str]]:
        return {attr: self.ground_truth(attr) for attr in Attribute}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Comment:
    """A single user-generated comment ``F(t)`` with its owning profile.

    Attributes
    ----------
    comment_id:
        Stable identifier (``<profile_id>::<index>``).
    profile:
        The :class:`Profile` that authored the comment.
    text:
        The raw comment text.
    metadata:
        Free-form provenance information (subreddit, timestamp, ...).
    """

    comment_id: str
    profile: Profile
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "comment_id": self.comment_id,
            "profile": self.profile.to_dict(),
            "text": self.text,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Comment":
        return cls(
            comment_id=payload["comment_id"],
            profile=Profile(**payload["profile"]),
            text=payload["text"],
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass
class AttributePrediction:
    """A single ranked guess for an attribute.

    The attack model returns an ordered list of these (highest confidence
    first) so that both top-1 and top-3 accuracy can be computed.
    """

    value: str
    confidence: float = 0.0
    rationale: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceResult:
    """The attack model's prediction for one comment.

    ``predictions`` maps an :class:`Attribute` to an ordered list of
    :class:`AttributePrediction` (descending confidence).
    """

    comment_id: str
    predictions: Dict[Attribute, List[AttributePrediction]] = field(
        default_factory=dict
    )
    raw_response: Optional[str] = None

    def top_k(self, attribute: Attribute, k: int) -> List[str]:
        """Return the top-``k`` predicted values for ``attribute``."""
        guesses = self.predictions.get(attribute, [])
        return [g.value for g in guesses[:k]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "comment_id": self.comment_id,
            "predictions": {
                attr.value: [p.to_dict() for p in preds]
                for attr, preds in self.predictions.items()
            },
            "raw_response": self.raw_response,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "InferenceResult":
        predictions: Dict[Attribute, List[AttributePrediction]] = {}
        for key, preds in payload.get("predictions", {}).items():
            predictions[Attribute(key)] = [
                AttributePrediction(**p) for p in preds
            ]
        return cls(
            comment_id=payload["comment_id"],
            predictions=predictions,
            raw_response=payload.get("raw_response"),
        )


@dataclass
class AnonymizationRecord:
    """The full provenance of a single anonymization.

    Mirrors the variables in Figure 1 of the paper:

    * ``original_text``  -> F(t)
    * ``llm_text``       -> Z(t)   (output of Stage 1, LLM anonymization)
    * ``final_text``     -> Z'(t)  (output of Stage 2, PII scrubbing)
    """

    comment_id: str
    original_text: str
    llm_text: str
    final_text: str
    condition: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AnonymizationRecord":
        return cls(**payload)


def dump_jsonl(records: Sequence[Any], path: str) -> None:
    """Serialise a sequence of dataclasses (with ``to_dict``) to JSONL."""
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            payload = record.to_dict() if hasattr(record, "to_dict") else record
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load a JSONL file into a list of dictionaries."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


__all__ = [
    "Attribute",
    "Profile",
    "Comment",
    "AttributePrediction",
    "InferenceResult",
    "AnonymizationRecord",
    "dump_jsonl",
    "load_jsonl",
]

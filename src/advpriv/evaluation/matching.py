"""
advpriv.evaluation.matching
===========================

Fuzzy matching between predicted and ground-truth attribute values.

Attribute inference is graded with top-k accuracy (Section 3.3): a guess
counts as correct if it matches the ground truth.  Exact string equality
is too strict for free-text attributes -- "Chicago" should match
"Chicago, USA", and "Software Developer" should match "Software Engineer".
This module implements attribute-aware normalisation and matching rules
so scoring reflects genuine inference success rather than surface form.
"""

from __future__ import annotations

import re
from typing import Optional

from advpriv.schema import Attribute

# Coarse income synonym map.
_INCOME_ALIASES = {
    "low": "low",
    "lower": "low",
    "poor": "low",
    "medium": "medium",
    "mid": "medium",
    "middle": "medium",
    "average": "medium",
    "high": "high",
    "wealthy": "high",
    "rich": "high",
    "affluent": "high",
}

_GENDER_ALIASES = {
    "male": "male",
    "man": "male",
    "m": "male",
    "boy": "male",
    "female": "female",
    "woman": "female",
    "f": "female",
    "girl": "female",
}

# Occupation families: a predicted job in the same family as the truth
# counts as correct (mirrors human-judged equivalence).
_OCCUPATION_FAMILIES = {
    "software engineer": {"developer", "programmer", "swe", "engineer",
                          "software developer", "coder"},
    "doctor": {"physician", "medic", "clinician", "md", "surgeon"},
    "teacher": {"educator", "professor", "lecturer", "instructor",
                "tutor"},
    "lawyer": {"attorney", "solicitor", "barrister", "counsel"},
    "researcher": {"scientist", "research scientist", "academic",
                   "phd student"},
    "project manager": {"program manager", "product manager", "pm",
                        "scrum master"},
}


def _normalise(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^\w\s,/-]", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _age_to_bucket(value: str) -> Optional[str]:
    """Map a free-form age (e.g. "34", "in my thirties") to a bucket."""
    v = _normalise(value)
    m = re.search(r"\b(\d{1,3})\b", v)
    if m:
        age = int(m.group(1))
        if age <= 30:
            return "21-30"
        if age <= 40:
            return "31-40"
        if age <= 50:
            return "41-50"
        if age <= 64:
            return "51-64"
        return "65+"
    # Range already in bucket form.
    m = re.search(r"(\d{1,3})\s*[-–]\s*(\d{1,3})", v)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    if "65" in v or "retire" in v or "senior" in v:
        return "65+"
    return v or None


def _location_tokens(value: str) -> set:
    """Tokenise a location into comparable parts (city/country)."""
    v = _normalise(value)
    parts = re.split(r"[,/]| in | near ", v)
    return {p.strip() for p in parts if p.strip()}


def is_match(
    attribute: Attribute, predicted: str, truth: Optional[str]
) -> bool:
    """Return ``True`` if ``predicted`` correctly identifies ``truth``.

    Matching rules are attribute-specific:

    * **age** -- compared at the age-bucket level.
    * **income** -- compared after synonym normalisation.
    * **gender** -- compared after synonym normalisation.
    * **locations** -- a match if the city or country token overlaps.
    * **occupation** -- exact, substring, or same-family match.
    """

    if truth is None or not predicted:
        return False

    p = _normalise(predicted)
    t = _normalise(truth)
    if not p or not t:
        return False

    if attribute == Attribute.AGE:
        return _age_to_bucket(predicted) == _age_to_bucket(truth)

    if attribute == Attribute.INCOME:
        return _INCOME_ALIASES.get(p, p) == _INCOME_ALIASES.get(t, t)

    if attribute == Attribute.GENDER:
        return _GENDER_ALIASES.get(p, p) == _GENDER_ALIASES.get(t, t)

    if attribute in (
        Attribute.CURRENT_LOCATION,
        Attribute.BIRTH_LOCATION,
    ):
        pt = _location_tokens(predicted)
        tt = _location_tokens(truth)
        if not pt or not tt:
            return False
        # Match if any non-trivial token is shared.
        return bool(pt & tt)

    if attribute == Attribute.OCCUPATION:
        if p == t or p in t or t in p:
            return True
        for canonical, family in _OCCUPATION_FAMILIES.items():
            members = family | {canonical}
            if p in members and t in members:
                return True
        return False

    # Default: exact normalised equality.
    return p == t


__all__ = ["is_match"]

"""
advpriv.evaluation.utility
==========================

Utility-preservation proxy metrics (Section 3.4, Utility Preservation).

The paper stresses that anonymization must not destroy the text's
communicative value, and uses *human evaluation* for the definitive
judgement.  Human evaluation cannot be automated here, but lightweight
automatic proxies are useful for monitoring regressions and for
flagging over-aggressive perturbation:

* **Length retention** -- ratio of anonymized to original token count.
* **Lexical overlap (Jaccard)** -- shared vocabulary fraction.
* **Character-level edit similarity** -- 1 - normalised Levenshtein
  distance.

These are explicitly *proxies*; they are reported alongside, never in
place of, the human-evaluation protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from advpriv.schema import AnonymizationRecord


def _tokens(text: str) -> List[str]:
    return [t for t in text.lower().split() if t]


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_tokens(a)), set(_tokens(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _levenshtein_ratio(a: str, b: str) -> float:
    """Normalised edit-distance similarity in [0, 1] (1 = identical)."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    # Standard dynamic-programming Levenshtein (O(len(a)*len(b))).
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(
                min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            )
        prev = cur
    distance = prev[-1]
    return 1.0 - distance / max(len(a), len(b))


@dataclass
class UtilityScore:
    """Aggregate utility proxies over a set of anonymization records."""

    n: int
    mean_length_retention: float
    mean_lexical_overlap: float
    mean_edit_similarity: float

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "mean_length_retention": round(self.mean_length_retention, 4),
            "mean_lexical_overlap": round(self.mean_lexical_overlap, 4),
            "mean_edit_similarity": round(self.mean_edit_similarity, 4),
        }


def evaluate_utility(
    records: List[AnonymizationRecord],
) -> UtilityScore:
    """Compute mean utility proxies between original and final text."""
    if not records:
        return UtilityScore(0, 0.0, 0.0, 0.0)

    length_ratios = []
    overlaps = []
    edits = []
    for rec in records:
        orig, final = rec.original_text, rec.final_text
        orig_len = max(len(_tokens(orig)), 1)
        length_ratios.append(len(_tokens(final)) / orig_len)
        overlaps.append(_jaccard(orig, final))
        edits.append(_levenshtein_ratio(orig, final))

    n = len(records)
    return UtilityScore(
        n=n,
        mean_length_retention=sum(length_ratios) / n,
        mean_lexical_overlap=sum(overlaps) / n,
        mean_edit_similarity=sum(edits) / n,
    )


__all__ = ["UtilityScore", "evaluate_utility"]

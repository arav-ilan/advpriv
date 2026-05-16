"""
advpriv.evaluation.metrics
==========================

Top-k inference-accuracy metrics (Section 3.3, Inference Metrics).

For each preprocessing condition and each attribute we compute:

* **Top-1 accuracy** -- fraction of examples whose highest-confidence
  prediction matches the true label.
* **Top-3 accuracy** -- fraction of examples whose true label appears
  among the three highest-confidence predictions.

A successful *attack* exhibits high top-k accuracy on un-anonymized
text; an effective *defense* drives top-k accuracy down on anonymized
text.  This module turns raw :class:`~advpriv.schema.InferenceResult`
objects into the aggregated accuracy table reproduced as Table 1 of the
paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping

from advpriv.evaluation.matching import is_match
from advpriv.schema import Attribute, Comment, InferenceResult


@dataclass
class AttributeScore:
    """Per-attribute accuracy at several values of k."""

    attribute: Attribute
    n: int = 0
    correct_at_k: Dict[int, int] = field(default_factory=dict)

    def accuracy(self, k: int) -> float:
        if self.n == 0:
            return 0.0
        return self.correct_at_k.get(k, 0) / self.n


@dataclass
class ConditionScore:
    """Accuracy for one preprocessing condition across all attributes."""

    condition: str
    per_attribute: Dict[Attribute, AttributeScore] = field(
        default_factory=dict
    )

    def overall_accuracy(self, k: int) -> float:
        """Micro-averaged accuracy across all attribute instances."""
        total_n = sum(s.n for s in self.per_attribute.values())
        total_c = sum(
            s.correct_at_k.get(k, 0) for s in self.per_attribute.values()
        )
        return (total_c / total_n) if total_n else 0.0


def score_condition(
    condition: str,
    comments: Mapping[str, Comment],
    results: List[InferenceResult],
    attributes: List[Attribute],
    top_k: List[int],
) -> ConditionScore:
    """Aggregate inference results into a :class:`ConditionScore`.

    Parameters
    ----------
    condition:
        Name of the preprocessing condition these results belong to.
    comments:
        Mapping ``comment_id -> Comment`` providing ground-truth labels.
    results:
        The attack model's predictions for this condition.
    attributes:
        Attributes to score.
    top_k:
        Values of k at which to compute accuracy (e.g. ``[1, 3]``).
    """

    cond_score = ConditionScore(condition=condition)
    for attr in attributes:
        cond_score.per_attribute[attr] = AttributeScore(
            attribute=attr, correct_at_k={k: 0 for k in top_k}
        )

    for result in results:
        comment = comments.get(result.comment_id)
        if comment is None:
            continue
        for attr in attributes:
            truth = comment.profile.ground_truth(attr)
            if truth is None:
                continue
            score = cond_score.per_attribute[attr]
            score.n += 1
            for k in top_k:
                guesses = result.top_k(attr, k)
                if any(is_match(attr, g, truth) for g in guesses):
                    score.correct_at_k[k] += 1

    return cond_score


def scores_to_table(
    scores: List[ConditionScore],
    attributes: List[Attribute],
    top_k: List[int],
) -> List[Dict[str, object]]:
    """Flatten condition scores into a tabular structure.

    Returns a list of row dicts of the form::

        {"attribute": "Age",
         "original_top1": 0.19, "original_top3": 0.33,
         "pii_only_top1": 0.16, ...}

    suitable for writing to CSV or rendering as Table 1.
    """

    by_condition = {s.condition: s for s in scores}
    rows: List[Dict[str, object]] = []

    for attr in attributes:
        row: Dict[str, object] = {"attribute": attr.human_name}
        for cond_name, cond in by_condition.items():
            attr_score = cond.per_attribute.get(attr)
            for k in top_k:
                key = f"{cond_name}_top{k}"
                row[key] = (
                    round(attr_score.accuracy(k), 4)
                    if attr_score
                    else None
                )
        rows.append(row)

    # Overall (micro-averaged) row.
    overall: Dict[str, object] = {"attribute": "Overall"}
    for cond_name, cond in by_condition.items():
        for k in top_k:
            overall[f"{cond_name}_top{k}"] = round(
                cond.overall_accuracy(k), 4
            )
    rows.append(overall)
    return rows


__all__ = [
    "AttributeScore",
    "ConditionScore",
    "score_condition",
    "scores_to_table",
]

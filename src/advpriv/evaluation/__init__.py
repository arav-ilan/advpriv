"""Evaluation subpackage: matching, top-k metrics, reporting, utility proxies."""

from advpriv.evaluation.matching import is_match
from advpriv.evaluation.metrics import (
    AttributeScore,
    ConditionScore,
    score_condition,
    scores_to_table,
)
from advpriv.evaluation.reporting import (
    write_csv_table,
    write_figures,
    write_markdown_table,
)
from advpriv.evaluation.utility import UtilityScore, evaluate_utility

__all__ = [
    "is_match",
    "AttributeScore",
    "ConditionScore",
    "score_condition",
    "scores_to_table",
    "write_csv_table",
    "write_markdown_table",
    "write_figures",
    "UtilityScore",
    "evaluate_utility",
]

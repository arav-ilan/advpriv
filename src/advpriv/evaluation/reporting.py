"""
advpriv.evaluation.reporting
============================

Turns aggregated scores into the artefacts shown in the paper:

* **Table 1** -- inference accuracy across the three conditions
  (CSV + Markdown).
* **Figure 2** -- top-1 accuracy bar chart per attribute.
* **Figure 3** -- top-3 accuracy bar chart per attribute.

``matplotlib`` is an optional dependency: if it is missing, table
generation still works and figure generation is skipped with a warning.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List

from advpriv.evaluation.metrics import ConditionScore
from advpriv.schema import Attribute
from advpriv.utils.helpers import ensure_dir
from advpriv.utils.logging import get_logger

logger = get_logger(__name__)

# Human-readable condition labels for tables/figures.
_CONDITION_LABELS = {
    "original": "Original",
    "pii_only": "PII-only",
    "llm_pii": "LLM+PII",
}


def write_csv_table(
    rows: List[Dict[str, object]], path: str
) -> None:
    """Write the flattened accuracy table to CSV."""
    ensure_dir(os.path.dirname(path) or ".")
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote results table -> %s", path)


def write_markdown_table(
    rows: List[Dict[str, object]],
    conditions: List[str],
    top_k: List[int],
    path: str,
) -> None:
    """Render Table 1 as a Markdown table for the README / report."""
    ensure_dir(os.path.dirname(path) or ".")

    header_top = ["Attribute"]
    header_sub = [""]
    for cond in conditions:
        label = _CONDITION_LABELS.get(cond, cond)
        for k in top_k:
            header_top.append(label)
            header_sub.append(f"Top-{k}")

    lines = []
    lines.append("| " + " | ".join(header_top) + " |")
    lines.append("| " + " | ".join(header_sub) + " |")
    lines.append("|" + "|".join(["---"] * len(header_top)) + "|")

    for row in rows:
        cells = [str(row.get("attribute", ""))]
        for cond in conditions:
            for k in top_k:
                val = row.get(f"{cond}_top{k}")
                cells.append(
                    f"{val * 100:.2f}%" if isinstance(val, (int, float))
                    else "-"
                )
        lines.append("| " + " | ".join(cells) + " |")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write(
            "## Table 1: Inference Accuracy Across Different "
            "Anonymizations\n\n"
        )
        handle.write("\n".join(lines))
        handle.write("\n")
    logger.info("Wrote Markdown table -> %s", path)


def _bar_chart(
    scores: List[ConditionScore],
    attributes: List[Attribute],
    k: int,
    title: str,
    path: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless backend
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:  # pragma: no cover - optional dep
        logger.warning(
            "matplotlib/numpy unavailable (%s); skipping figure %s.",
            exc,
            path,
        )
        return

    ensure_dir(os.path.dirname(path) or ".")
    by_cond = {s.condition: s for s in scores}
    cond_order = [c for c in ("original", "pii_only", "llm_pii")
                  if c in by_cond]

    labels = [a.human_name for a in attributes]
    x = np.arange(len(labels))
    width = 0.8 / max(len(cond_order), 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, cond in enumerate(cond_order):
        cond_score = by_cond[cond]
        values = [
            cond_score.per_attribute[a].accuracy(k) for a in attributes
        ]
        ax.bar(
            x + i * width - (len(cond_order) - 1) * width / 2,
            values,
            width,
            label=_CONDITION_LABELS.get(cond, cond),
        )

    ax.set_ylabel(f"Top-{k} Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend(title="Dataset")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Wrote figure -> %s", path)


def write_figures(
    scores: List[ConditionScore],
    attributes: List[Attribute],
    top_k: List[int],
    figures_dir: str,
) -> None:
    """Generate the top-1 and top-3 bar charts (Figures 2 and 3)."""
    ensure_dir(figures_dir)
    if 1 in top_k:
        _bar_chart(
            scores,
            attributes,
            1,
            "Top-1 Accuracy by Feature: Three-Condition Comparison",
            os.path.join(figures_dir, "figure2_top1.png"),
        )
    if 3 in top_k:
        _bar_chart(
            scores,
            attributes,
            3,
            "Top-3 Accuracy by Feature: Three-Condition Comparison",
            os.path.join(figures_dir, "figure3_top3.png"),
        )


__all__ = [
    "write_csv_table",
    "write_markdown_table",
    "write_figures",
]

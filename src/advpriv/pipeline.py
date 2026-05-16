"""
advpriv.pipeline
================

End-to-end orchestration of the experiment.

:class:`AnonymizationPipeline` wires together every component:

1. Load the dataset (:mod:`advpriv.data`).
2. Build the LLM clients for the defense and the attack
   (:mod:`advpriv.llm`).
3. For every preprocessing condition (``original``, ``pii_only``,
   ``llm_pii``) anonymize each comment (:mod:`advpriv.anonymization`)
   and run the inference attack (:mod:`advpriv.attack`).
4. Score predictions with top-k metrics (:mod:`advpriv.evaluation`).
5. Persist artefacts: per-condition anonymization records, raw attack
   responses, the aggregated accuracy table, figures, and a run
   manifest capturing the exact configuration.

The pipeline is deliberately checkpoint-friendly: every intermediate
artefact is written to disk so a run can be inspected, audited, or
resumed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from advpriv.anonymization import (
    LLMAnonymizer,
    PresidioScrubber,
    TwoStageAnonymizer,
)
from advpriv.anonymization.two_stage import CONDITION_LLM_PII
from advpriv.attack import InferenceAttack
from advpriv.config import PipelineConfig
from advpriv.data import load_dataset
from advpriv.evaluation import (
    ConditionScore,
    evaluate_utility,
    score_condition,
    scores_to_table,
    write_csv_table,
    write_figures,
    write_markdown_table,
)
from advpriv.llm import build_llm_client
from advpriv.schema import (
    AnonymizationRecord,
    Attribute,
    Comment,
    InferenceResult,
    dump_jsonl,
)
from advpriv.utils.helpers import ResponseCache, ensure_dir, set_global_seed, timer
from advpriv.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    """Aggregated outputs of a pipeline run."""

    experiment_name: str
    condition_scores: List[ConditionScore]
    table_rows: List[Dict[str, object]]
    utility: Dict[str, object] = field(default_factory=dict)
    artefact_dir: str = ""

    def summary(self) -> str:
        """A compact human-readable summary of headline numbers."""
        lines = [f"Experiment: {self.experiment_name}", ""]
        for row in self.table_rows:
            lines.append(str(row))
        return "\n".join(lines)


class AnonymizationPipeline:
    """Runs the full anonymization + attack + evaluation experiment."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        set_global_seed(config.seed)

        self._attributes: List[Attribute] = [
            Attribute(a) for a in config.evaluation.attributes
        ]
        self._top_k: List[int] = list(config.evaluation.top_k)

        cache_dir = ensure_dir(config.cache_dir)
        self._cache = ResponseCache(cache_dir)

        # Build LLM clients (defense + attack).
        self._anon_client = build_llm_client(
            config.anonymization_llm, self._cache
        )
        self._attack_client = build_llm_client(
            config.attack_llm, self._cache
        )

        # Components.
        self._llm_anonymizer = LLMAnonymizer(self._anon_client)
        self._presidio = PresidioScrubber(config.presidio)
        self._two_stage = TwoStageAnonymizer(
            self._llm_anonymizer, self._presidio
        )
        self._attack = InferenceAttack(
            self._attack_client,
            attributes=self._attributes,
            top_n=max(self._top_k) if self._top_k else 3,
        )

        self._artefact_dir = ensure_dir(
            os.path.join(config.output_dir, config.experiment_name)
        )

    # ------------------------------------------------------------------ #
    def run(self, limit: Optional[int] = None) -> PipelineResult:
        """Execute the experiment.

        Parameters
        ----------
        limit:
            Optional cap on the number of comments processed (useful for
            smoke tests and cost control during development).
        """

        with timer("dataset.load"):
            comments = load_dataset(self.config.dataset)
        if limit is not None:
            comments = comments[:limit]
        comment_index: Dict[str, Comment] = {
            c.comment_id: c for c in comments
        }
        logger.info("Evaluating %d comments.", len(comments))

        condition_scores: List[ConditionScore] = []
        all_records: List[AnonymizationRecord] = []

        for condition in self.config.evaluation.conditions:
            logger.info("=== Condition: %s ===", condition)
            records, results = self._run_condition(condition, comments)
            all_records.extend(records)

            score = score_condition(
                condition=condition,
                comments=comment_index,
                results=results,
                attributes=self._attributes,
                top_k=self._top_k,
            )
            condition_scores.append(score)
            self._persist_condition(condition, records, results)

        table_rows = scores_to_table(
            condition_scores, self._attributes, self._top_k
        )

        # Utility proxies on the strongest condition (LLM+PII) if present.
        llm_pii_records = [
            r for r in all_records if r.condition == CONDITION_LLM_PII
        ]
        utility = (
            evaluate_utility(llm_pii_records).to_dict()
            if llm_pii_records
            else {}
        )

        self._persist_outputs(condition_scores, table_rows, utility)

        return PipelineResult(
            experiment_name=self.config.experiment_name,
            condition_scores=condition_scores,
            table_rows=table_rows,
            utility=utility,
            artefact_dir=self._artefact_dir,
        )

    # ------------------------------------------------------------------ #
    def _run_condition(
        self, condition: str, comments: List[Comment]
    ) -> "tuple[List[AnonymizationRecord], List[InferenceResult]]":
        records: List[AnonymizationRecord] = []
        results: List[InferenceResult] = []

        for i, comment in enumerate(comments, 1):
            record = self._two_stage.process(comment, condition)
            records.append(record)
            result = self._attack.infer(
                comment.comment_id, record.final_text
            )
            results.append(result)
            if i % 50 == 0:
                logger.info(
                    "[%s] processed %d/%d comments",
                    condition,
                    i,
                    len(comments),
                )
        return records, results

    # ------------------------------------------------------------------ #
    def _persist_condition(
        self,
        condition: str,
        records: List[AnonymizationRecord],
        results: List[InferenceResult],
    ) -> None:
        cond_dir = ensure_dir(
            os.path.join(self._artefact_dir, condition)
        )
        dump_jsonl(
            records, os.path.join(cond_dir, "anonymization.jsonl")
        )
        dump_jsonl(
            results, os.path.join(cond_dir, "predictions.jsonl")
        )

    def _persist_outputs(
        self,
        condition_scores: List[ConditionScore],
        table_rows: List[Dict[str, object]],
        utility: Dict[str, object],
    ) -> None:
        tables_dir = ensure_dir(
            os.path.join(self._artefact_dir, "tables")
        )
        write_csv_table(
            table_rows,
            os.path.join(tables_dir, "table1_inference_accuracy.csv"),
        )
        write_markdown_table(
            table_rows,
            self.config.evaluation.conditions,
            self._top_k,
            os.path.join(tables_dir, "table1_inference_accuracy.md"),
        )

        if self.config.evaluation.make_figures:
            write_figures(
                condition_scores,
                self._attributes,
                self._top_k,
                os.path.join(self._artefact_dir, "figures"),
            )

        manifest = {
            "experiment_name": self.config.experiment_name,
            "config": self.config.to_dict(),
            "presidio_fallback": self._presidio.using_fallback,
            "utility_proxies": utility,
        }
        with open(
            os.path.join(self._artefact_dir, "manifest.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
        logger.info("Run manifest written -> %s", self._artefact_dir)


__all__ = ["AnonymizationPipeline", "PipelineResult"]

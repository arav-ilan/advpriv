"""
advpriv.anonymization.two_stage
===============================

The two-stage anonymization pipeline that ties Stage 1 (LLM) and Stage 2
(Presidio) together and realises the three preprocessing *conditions*
defined in Section 4.4 of the paper:

* ``original`` -- raw comment, no anonymization (skip Figure 1 entirely).
* ``pii_only`` -- comment processed solely by Presidio (no LLM).
* ``llm_pii``  -- comment anonymized by the LLM, then scrubbed by Presidio.

The orchestrator returns an :class:`~advpriv.schema.AnonymizationRecord`
capturing F(t), Z(t) and Z'(t) so the full provenance of every transformed
comment is reproducible and auditable.
"""

from __future__ import annotations

from typing import Optional

from advpriv.anonymization.llm_anonymizer import LLMAnonymizer
from advpriv.anonymization.presidio_scrubber import PresidioScrubber
from advpriv.schema import AnonymizationRecord, Comment
from advpriv.utils.logging import get_logger

logger = get_logger(__name__)

#: Canonical names of the supported preprocessing conditions.
CONDITION_ORIGINAL = "original"
CONDITION_PII_ONLY = "pii_only"
CONDITION_LLM_PII = "llm_pii"

VALID_CONDITIONS = (
    CONDITION_ORIGINAL,
    CONDITION_PII_ONLY,
    CONDITION_LLM_PII,
)


class TwoStageAnonymizer:
    """Applies a named preprocessing condition to a comment."""

    def __init__(
        self,
        llm_anonymizer: Optional[LLMAnonymizer],
        presidio: PresidioScrubber,
    ):
        self._llm = llm_anonymizer
        self._presidio = presidio

    def process(
        self, comment: Comment, condition: str
    ) -> AnonymizationRecord:
        """Run ``comment`` through the requested ``condition``.

        Parameters
        ----------
        comment:
            The comment to transform.
        condition:
            One of :data:`VALID_CONDITIONS`.

        Returns
        -------
        AnonymizationRecord
            Provenance triple (original / intermediate / final) plus
            diagnostics.
        """

        if condition not in VALID_CONDITIONS:
            raise ValueError(
                f"Unknown condition {condition!r}. "
                f"Expected one of {VALID_CONDITIONS}."
            )

        original = comment.text
        diagnostics = {
            "presidio_fallback": self._presidio.using_fallback,
        }

        if condition == CONDITION_ORIGINAL:
            return AnonymizationRecord(
                comment_id=comment.comment_id,
                original_text=original,
                llm_text=original,
                final_text=original,
                condition=condition,
                diagnostics=diagnostics,
            )

        if condition == CONDITION_PII_ONLY:
            final = self._presidio.scrub(original)
            return AnonymizationRecord(
                comment_id=comment.comment_id,
                original_text=original,
                llm_text=original,  # LLM not used in this condition
                final_text=final,
                condition=condition,
                diagnostics=diagnostics,
            )

        # condition == CONDITION_LLM_PII
        if self._llm is None:
            raise RuntimeError(
                "The 'llm_pii' condition requires an LLM anonymizer, "
                "but none was provided."
            )
        z_t = self._llm.anonymize_comment(comment)
        z_prime = self._presidio.scrub(z_t)
        diagnostics["llm_chars"] = len(z_t)
        diagnostics["final_chars"] = len(z_prime)
        return AnonymizationRecord(
            comment_id=comment.comment_id,
            original_text=original,
            llm_text=z_t,
            final_text=z_prime,
            condition=condition,
            diagnostics=diagnostics,
        )


__all__ = [
    "TwoStageAnonymizer",
    "CONDITION_ORIGINAL",
    "CONDITION_PII_ONLY",
    "CONDITION_LLM_PII",
    "VALID_CONDITIONS",
]

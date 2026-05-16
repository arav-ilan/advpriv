"""
advpriv.anonymization.llm_anonymizer
====================================

Stage 1 of the defense: LLM-based semantic anonymization.

Given the raw comment ``F(t)`` and (optionally) the author's protected
attributes, the anonymization LLM is prompted with ``S'`` to produce the
intermediate text ``Z(t)``.  The LLM is instructed to remove explicit PII
and subtly perturb the remaining text via paraphrasing, synonym
substitution and minor edits, while preserving semantic content
(Section 4.3, "Stage 1 - LLM-based Anonymization").
"""

from __future__ import annotations

from typing import Optional

from advpriv.llm import ChatMessage, LLMClient
from advpriv.prompts import build_anonymization_messages
from advpriv.schema import Comment, Profile
from advpriv.utils.logging import get_logger

logger = get_logger(__name__)


class LLMAnonymizer:
    """Wraps an :class:`~advpriv.llm.LLMClient` as a text anonymizer."""

    def __init__(self, client: LLMClient):
        self._client = client

    @staticmethod
    def _attribute_hints(profile: Optional[Profile]) -> str:
        """Render the author's ground-truth attributes for the prompt.

        These are supplied to the model *only* so it knows what to mask;
        the prompt explicitly forbids echoing them.  When no profile is
        available an empty hint is used (fully blind anonymization).
        """

        if profile is None:
            return ""
        parts = []
        for label, value in (
            ("age", profile.age),
            ("birth location", profile.birth_location),
            ("current location", profile.current_location),
            ("occupation", profile.occupation),
            ("income", profile.income),
            ("gender", profile.gender),
        ):
            if value:
                parts.append(f"  - {label}: {value}")
        return "\n".join(parts)

    @staticmethod
    def _strip_marker(text: str) -> str:
        """Remove the ``REWRITE:`` sentinel the prompt asks the model to emit."""
        cleaned = text.strip()
        for marker in ("REWRITE:", "Rewrite:", "REWRITE\n"):
            if cleaned.startswith(marker):
                cleaned = cleaned[len(marker):].strip()
                break
        return cleaned

    def anonymize_text(
        self, text: str, profile: Optional[Profile] = None
    ) -> str:
        """Anonymize a raw string, returning the intermediate text ``Z(t)``."""
        messages = build_anonymization_messages(
            text=text,
            attribute_hints=self._attribute_hints(profile),
        )
        response = self._client.complete(
            [ChatMessage(**m) for m in messages]
        )
        z_t = self._strip_marker(response.text)
        if not z_t:
            # Fail safe: never return an empty document. If the model
            # produced nothing usable, fall back to the original text so
            # downstream stages (Presidio) can still operate.
            logger.warning(
                "Anonymization LLM returned empty output; "
                "falling back to original text."
            )
            return text
        return z_t

    def anonymize_comment(self, comment: Comment) -> str:
        """Anonymize a :class:`~advpriv.schema.Comment`'s text."""
        return self.anonymize_text(comment.text, comment.profile)


__all__ = ["LLMAnonymizer"]

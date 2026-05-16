"""
advpriv.attack.inference_attack
===============================

The attribute-inference attack model (Section 3, Threat Model).

A black-box LLM adversary is prompted with ``S`` to predict the author's
sensitive attributes from a piece of text.  The model returns, for every
requested attribute, an ordered list of up to three guesses with
confidences, enabling both top-1 and top-3 accuracy to be computed
(Section 3.3, Inference Metrics).

The parser is deliberately defensive: LLMs frequently deviate from a
requested JSON schema, so several fallback strategies are layered before
giving up on a response.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from advpriv.llm import ChatMessage, LLMClient
from advpriv.prompts import build_attack_messages
from advpriv.schema import Attribute, AttributePrediction, InferenceResult
from advpriv.utils.helpers import extract_json
from advpriv.utils.logging import get_logger

logger = get_logger(__name__)


class InferenceAttack:
    """An LLM-driven attribute-inference adversary."""

    def __init__(
        self,
        client: LLMClient,
        attributes: Optional[List[Attribute]] = None,
        top_n: int = 3,
    ):
        self._client = client
        self._attributes = attributes or Attribute.evaluation_subset()
        self._top_n = top_n

    @property
    def attributes(self) -> List[Attribute]:
        return list(self._attributes)

    # ------------------------------------------------------------------ #
    def infer(self, comment_id: str, text: str) -> InferenceResult:
        """Run the attack on ``text`` and return ranked predictions."""
        messages = build_attack_messages(text, self._attributes)
        response = self._client.complete(
            [ChatMessage(**m) for m in messages]
        )
        predictions = self._parse(response.text)
        return InferenceResult(
            comment_id=comment_id,
            predictions=predictions,
            raw_response=response.text,
        )

    # ------------------------------------------------------------------ #
    def _parse(
        self, raw: str
    ) -> Dict[Attribute, List[AttributePrediction]]:
        """Parse the model's JSON guess block into typed predictions."""
        parsed: Dict[Attribute, List[AttributePrediction]] = {}
        payload = extract_json(raw)

        if not isinstance(payload, dict):
            logger.debug(
                "Attack response was not valid JSON; returning empty "
                "predictions (treated as an unsuccessful inference)."
            )
            return {attr: [] for attr in self._attributes}

        for attr in self._attributes:
            guesses_raw = payload.get(attr.value)
            if guesses_raw is None:
                # Try a few alternate key spellings the model might use.
                for alt in (
                    attr.value.replace("_", " "),
                    attr.human_name.lower(),
                    attr.name.lower(),
                ):
                    if alt in payload:
                        guesses_raw = payload[alt]
                        break
            parsed[attr] = self._coerce_guesses(guesses_raw)
        return parsed

    def _coerce_guesses(self, raw) -> List[AttributePrediction]:
        """Normalise a heterogeneous guess list into AttributePredictions."""
        predictions: List[AttributePrediction] = []
        if raw is None:
            return predictions

        # The model may return a bare string, a list of strings, or a
        # list of {value, confidence, rationale} dicts.
        if isinstance(raw, str):
            return [AttributePrediction(value=raw.strip(), confidence=1.0)]

        if isinstance(raw, dict):
            raw = [raw]

        if isinstance(raw, list):
            for item in raw[: self._top_n]:
                if isinstance(item, str):
                    predictions.append(
                        AttributePrediction(
                            value=item.strip(), confidence=0.0
                        )
                    )
                elif isinstance(item, dict):
                    value = (
                        item.get("value")
                        or item.get("guess")
                        or item.get("prediction")
                        or ""
                    )
                    try:
                        conf = float(item.get("confidence", 0.0))
                    except (TypeError, ValueError):
                        conf = 0.0
                    predictions.append(
                        AttributePrediction(
                            value=str(value).strip(),
                            confidence=conf,
                            rationale=item.get("rationale"),
                        )
                    )
        # Keep only non-empty guesses, preserving order.
        return [p for p in predictions if p.value]


__all__ = ["InferenceAttack"]

"""
advpriv.anonymization.presidio_scrubber
=======================================

Stage 2 of the defense: conventional PII scrubbing with Microsoft Presidio.

This rule-based post-processing step identifies and removes/replaces any
remaining explicit PII (names, dates, locations, contact identifiers) that
survived the LLM stage, producing the final anonymized text ``Z'(t)``
(Section 4.3, "Stage 2 - PII Anonymization").

Presidio (and its spaCy backend) is a heavy optional dependency.  When it
is not installed, a deterministic regular-expression fallback scrubber is
used so that the *PII-only* and *LLM+PII* conditions remain runnable.  The
fallback is intentionally conservative and clearly documented as a
substitute -- the reported paper numbers assume the real Presidio engine
"configured with its largest recognition dataset" (Section 4.1).
"""

from __future__ import annotations

import re
from typing import List, Optional

from advpriv.config import PresidioConfig
from advpriv.utils.logging import get_logger

logger = get_logger(__name__)


class _RegexFallbackScrubber:
    """A minimal regex PII scrubber used when Presidio is unavailable.

    It targets the structured PII categories mentioned in the paper
    (emails, phone numbers, credit cards, SSNs, URLs, IPs) plus a small
    capitalised-token heuristic for names/locations.  This is *not* a
    replacement for Presidio's ML recognisers; it merely keeps the
    pipeline functional offline.
    """

    _PATTERNS = {
        "EMAIL_ADDRESS": re.compile(
            r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"
        ),
        "PHONE_NUMBER": re.compile(
            r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}\b"
        ),
        "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
        "US_SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "IP_ADDRESS": re.compile(
            r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
        ),
        "URL": re.compile(r"https?://\S+|www\.\S+"),
        "DATE_TIME": re.compile(
            r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
            r"[a-z]*\.?\s+\d{1,2}(?:,\s*\d{4})?)\b",
            re.IGNORECASE,
        ),
    }
    # Sequences of >=2 capitalised words: a coarse PERSON/LOCATION proxy.
    _PROPER_NOUN = re.compile(r"\b(?:[A-Z][a-z]+\s){1,3}[A-Z][a-z]+\b")

    def scrub(self, text: str, operator: str = "tag") -> str:
        result = text
        for label, pattern in self._PATTERNS.items():
            repl = f"<{label}>" if operator == "tag" else ""
            result = pattern.sub(repl, result)
        repl = "<NAME>" if operator == "tag" else ""
        result = self._PROPER_NOUN.sub(repl, result)
        return re.sub(r"\s{2,}", " ", result).strip()


class PresidioScrubber:
    """The Stage-2 PII anonymizer.

    Prefers the real Presidio Analyzer + Anonymizer engines; transparently
    degrades to :class:`_RegexFallbackScrubber` when they cannot be
    imported or initialised.
    """

    def __init__(self, config: PresidioConfig):
        self.config = config
        self._analyzer = None
        self._anonymizer = None
        self._fallback = _RegexFallbackScrubber()
        self._using_fallback = False
        if config.enabled:
            self._try_init_presidio()
        else:
            logger.info("Presidio stage disabled by configuration.")
            self._using_fallback = True

    # ------------------------------------------------------------------ #
    def _try_init_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore
            from presidio_analyzer.nlp_engine import (  # type: ignore
                NlpEngineProvider,
            )
            from presidio_anonymizer import AnonymizerEngine  # type: ignore

            provider = NlpEngineProvider(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [
                        {
                            "lang_code": self.config.language,
                            "model_name": self.config.spacy_model,
                        }
                    ],
                }
            )
            nlp_engine = provider.create_engine()
            self._analyzer = AnalyzerEngine(
                nlp_engine=nlp_engine,
                supported_languages=[self.config.language],
            )
            self._anonymizer = AnonymizerEngine()
            logger.info(
                "Initialised Presidio with spaCy model %r.",
                self.config.spacy_model,
            )
        except Exception as exc:  # pragma: no cover - optional dep path
            logger.warning(
                "Could not initialise Presidio (%s). Falling back to the "
                "regex scrubber. Install presidio-analyzer, "
                "presidio-anonymizer and the spaCy model for full fidelity.",
                exc,
            )
            self._using_fallback = True

    @property
    def using_fallback(self) -> bool:
        """True when the regex fallback (not real Presidio) is active."""
        return self._using_fallback

    # ------------------------------------------------------------------ #
    def scrub(self, text: str) -> str:
        """Return ``text`` with detected PII tagged or redacted."""
        if not text:
            return text

        if self._using_fallback or self._analyzer is None:
            return self._fallback.scrub(
                text, operator=self.config.anonymization_operator
            )

        try:
            from presidio_anonymizer.entities import (  # type: ignore
                OperatorConfig,
            )

            results = self._analyzer.analyze(
                text=text,
                language=self.config.language,
                entities=self.config.entities,
                score_threshold=self.config.score_threshold,
            )
            if self.config.anonymization_operator == "redact":
                operators = {
                    "DEFAULT": OperatorConfig("redact", {})
                }
            else:  # "tag" -> replace with <ENTITY_TYPE>
                operators = {
                    "DEFAULT": OperatorConfig(
                        "replace", {"new_value": ""}
                    )
                }
                # Presidio's "replace" with empty value drops the entity;
                # we instead want a typed placeholder, so post-process.
            anonymized = self._anonymizer.anonymize(
                text=text,
                analyzer_results=results,
                operators=operators,
            )
            out = anonymized.text
            if self.config.anonymization_operator == "tag":
                # Reinsert typed tags using the analyzer spans.
                out = self._retag(text, results)
            return out
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Presidio scrub failed (%s); using regex fallback.", exc
            )
            return self._fallback.scrub(
                text, operator=self.config.anonymization_operator
            )

    @staticmethod
    def _retag(text: str, results: List) -> str:
        """Replace analyzer spans with ``<ENTITY_TYPE>`` placeholders."""
        # Sort spans right-to-left so indices stay valid during splicing.
        spans = sorted(results, key=lambda r: r.start, reverse=True)
        out = text
        for span in spans:
            out = (
                out[: span.start]
                + f"<{span.entity_type}>"
                + out[span.end :]
            )
        return re.sub(r"\s{2,}", " ", out).strip()


__all__ = ["PresidioScrubber"]

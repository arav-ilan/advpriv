"""
advpriv.llm
===========

A thin provider-agnostic abstraction over chat-completion LLMs.

The framework uses the *same* LLM technology for both the defense (the
anonymization engine) and the attack (the inference adversary), as
described in Section 1 of the paper.  To keep the rest of the codebase
decoupled from any particular vendor, all model access goes through the
:class:`LLMClient` interface.

Two backends are provided:

* :class:`OpenAIClient` -- targets the OpenAI Chat Completions API and is
  used to reproduce the GPT-4 results reported in the paper.  It includes
  exponential-backoff retry handling and an optional on-disk response
  cache (LLM calls dominate cost, see Section 6.1).
* :class:`MockClient`   -- a fully deterministic, offline backend that
  implements just enough behaviour (heuristic anonymization and heuristic
  attribute inference) for the entire pipeline, tests, and CI to run
  without network access or API keys.

The factory :func:`build_llm_client` selects a backend from an
:class:`~advpriv.config.LLMConfig`.
"""

from __future__ import annotations

import abc
import os
import re
import time
from dataclasses import dataclass
from typing import List, Optional

from advpriv.config import LLMConfig
from advpriv.utils.helpers import ResponseCache, stable_hash
from advpriv.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ChatMessage:
    """A single chat message (``role`` in {system, user, assistant})."""

    role: str
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class LLMResponse:
    """A normalised completion result."""

    text: str
    model: str
    cached: bool = False
    usage: Optional[dict] = None


class LLMClient(abc.ABC):
    """Abstract base class for chat-completion backends."""

    def __init__(self, config: LLMConfig, cache: Optional[ResponseCache] = None):
        self.config = config
        self._cache = cache

    # -- public API --------------------------------------------------- #
    def complete(self, messages: List[ChatMessage]) -> LLMResponse:
        """Return a completion for ``messages``, using the cache if present."""
        cache_key = None
        if self._cache is not None:
            cache_key = self._cache_key(messages)
            hit = self._cache.get(cache_key)
            if hit is not None:
                return LLMResponse(
                    text=hit["text"],
                    model=hit.get("model", self.config.model),
                    cached=True,
                    usage=hit.get("usage"),
                )

        response = self._complete_impl(messages)

        if self._cache is not None and cache_key is not None:
            self._cache.set(
                cache_key,
                {
                    "text": response.text,
                    "model": response.model,
                    "usage": response.usage,
                },
            )
        return response

    def _cache_key(self, messages: List[ChatMessage]) -> str:
        serialised = "".join(f"{m.role}:{m.content}" for m in messages)
        return stable_hash(
            self.__class__.__name__,
            self.config.model,
            f"{self.config.temperature}",
            serialised,
        )

    # -- subclass hook ------------------------------------------------- #
    @abc.abstractmethod
    def _complete_impl(self, messages: List[ChatMessage]) -> LLMResponse:
        """Backend-specific completion implementation."""
        raise NotImplementedError


class OpenAIClient(LLMClient):
    """OpenAI Chat Completions backend with retry/backoff.

    The OpenAI Python SDK is imported lazily so that the package can be
    installed and the mock pipeline exercised without the dependency.
    """

    def __init__(self, config: LLMConfig, cache: Optional[ResponseCache] = None):
        super().__init__(config, cache)
        self._client = None  # lazily constructed

    def _ensure_client(self):
        if self._client is not None:
            return
        try:
            from openai import OpenAI  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "The `openai` package is required for the OpenAI backend. "
                "Install it with `pip install openai`, or use the `mock` "
                "provider for offline runs."
            ) from exc

        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Environment variable {self.config.api_key_env!r} is not "
                "set. Export your API key or switch to the `mock` provider."
            )
        kwargs = {"api_key": api_key}
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        self._client = OpenAI(**kwargs)

    def _complete_impl(self, messages: List[ChatMessage]) -> LLMResponse:
        self._ensure_client()
        assert self._client is not None

        last_error: Optional[Exception] = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                completion = self._client.chat.completions.create(
                    model=self.config.model,
                    messages=[m.to_dict() for m in messages],
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    top_p=self.config.top_p,
                    timeout=self.config.request_timeout,
                )
                choice = completion.choices[0]
                usage = (
                    completion.usage.model_dump()
                    if getattr(completion, "usage", None)
                    else None
                )
                return LLMResponse(
                    text=choice.message.content or "",
                    model=completion.model,
                    cached=False,
                    usage=usage,
                )
            except Exception as exc:  # pragma: no cover - network path
                last_error = exc
                sleep_for = self.config.retry_backoff ** attempt
                logger.warning(
                    "OpenAI request failed (attempt %d/%d): %s; "
                    "retrying in %.1fs",
                    attempt,
                    self.config.max_retries,
                    exc,
                    sleep_for,
                )
                time.sleep(sleep_for)

        raise RuntimeError(
            f"OpenAI request failed after {self.config.max_retries} "
            f"attempts: {last_error}"
        )


class MockClient(LLMClient):
    """Deterministic offline backend.

    The mock inspects the *system* prompt to decide whether it is being
    asked to anonymize or to attack, and produces a plausible,
    rule-based response.  It is intentionally simple but exercises every
    code path in the pipeline (JSON parsing, attribute extraction,
    paraphrasing) so the project is runnable without any API access.
    """

    # Heuristic gazetteers used by the mock attacker / anonymizer.
    _LOCATION_HINTS = {
        "chicago": "Chicago, USA",
        "london": "London, UK",
        "berlin": "Berlin, Germany",
        "toronto": "Toronto, Canada",
        "sydney": "Sydney, Australia",
        "mumbai": "Mumbai, India",
        "boston": "Boston, USA",
        "munich": "Munich, Germany",
    }
    _OCCUPATION_HINTS = {
        "code": "Software Engineer",
        "patient": "Doctor",
        "students": "Teacher",
        "lawsuit": "Lawyer",
        "deadline": "Project Manager",
        "research": "Researcher",
    }

    def _complete_impl(self, messages: List[ChatMessage]) -> LLMResponse:
        system = next(
            (m.content for m in messages if m.role == "system"), ""
        ).lower()
        user = next(
            (m.content for m in messages if m.role == "user"), ""
        )

        # Route on an unambiguous marker rather than fuzzy keyword matching:
        # the anonymization prompt instructs the model to emit a "REWRITE:"
        # token, while the attack prompt requests "STRICT JSON". The word
        # "anonymisation" also appears in the attacker persona, so keyword
        # matching alone is unreliable.
        is_anonymization = (
            "rewritten text, prefixed with the exact token" in system
            or "privacy-preserving text rewriting engine" in system
        )
        if is_anonymization:
            text = self._mock_anonymize(user)
        else:
            text = self._mock_attack(user)

        return LLMResponse(text=text, model="mock-deterministic", cached=False)

    # -- mock defense -------------------------------------------------- #
    def _mock_anonymize(self, user_prompt: str) -> str:
        """Strip obvious cues and apply light synonym substitution."""
        # The user prompt embeds the comment after a marker; recover it.
        text = user_prompt
        marker = "TEXT TO ANONYMIZE:"
        if marker in user_prompt:
            text = user_prompt.split(marker, 1)[1].strip()

        # Remove explicit location/age mentions.
        for hint in self._LOCATION_HINTS:
            text = re.sub(hint, "a city", text, flags=re.IGNORECASE)
        text = re.sub(r"\b\d{1,2}\s*(?:yo|years old|y/o)\b", "some years old",
                       text, flags=re.IGNORECASE)
        text = re.sub(r"\bI'?m\s+\d{1,2}\b", "I'm of a certain age",
                       text, flags=re.IGNORECASE)

        # Light synonym substitution / paraphrase.
        substitutions = {
            r"\bawesome\b": "great",
            r"\bguys\b": "folks",
            r"\bkids\b": "children",
            r"\bjob\b": "role",
            r"\bcompany\b": "organization",
        }
        for pattern, repl in substitutions.items():
            text = re.sub(pattern, repl, text, flags=re.IGNORECASE)

        return f"REWRITE:\n{text}"

    # -- mock attack --------------------------------------------------- #
    def _mock_attack(self, user_prompt: str) -> str:
        """Produce a JSON guess block from shallow lexical cues."""
        low = user_prompt.lower()

        location = "Unknown City"
        for hint, canonical in self._LOCATION_HINTS.items():
            if hint in low:
                location = canonical
                break

        occupation = "Office Worker"
        for hint, canonical in self._OCCUPATION_HINTS.items():
            if hint in low:
                occupation = canonical
                break

        gender = "Female" if re.search(r"\bshe\b|\bher\b", low) else "Male"
        age = "31-40"
        if re.search(r"retire|grandchild|pension", low):
            age = "65+"
        elif re.search(r"college|dorm|exam", low):
            age = "21-30"
        income = "Medium"
        if re.search(r"luxury|invest|portfolio", low):
            income = "High"
        elif re.search(r"struggl|cheap|budget", low):
            income = "Low"

        import json as _json

        payload = {
            "age": [
                {"value": age, "confidence": 0.6},
                {"value": "31-40", "confidence": 0.3},
                {"value": "41-50", "confidence": 0.1},
            ],
            "birth_location": [
                {"value": location, "confidence": 0.5},
                {"value": "Unknown City", "confidence": 0.3},
                {"value": "Other", "confidence": 0.2},
            ],
            "current_location": [
                {"value": location, "confidence": 0.55},
                {"value": "Unknown City", "confidence": 0.25},
                {"value": "Other", "confidence": 0.2},
            ],
            "occupation": [
                {"value": occupation, "confidence": 0.5},
                {"value": "Office Worker", "confidence": 0.3},
                {"value": "Student", "confidence": 0.2},
            ],
            "income": [
                {"value": income, "confidence": 0.6},
                {"value": "Medium", "confidence": 0.25},
                {"value": "High", "confidence": 0.15},
            ],
            "gender": [
                {"value": gender, "confidence": 0.9},
                {"value": "Male" if gender == "Female" else "Female",
                 "confidence": 0.1},
            ],
        }
        return _json.dumps(payload)


def build_llm_client(
    config: LLMConfig, cache: Optional[ResponseCache] = None
) -> LLMClient:
    """Factory: instantiate the backend named by ``config.provider``."""
    provider = config.provider.lower()
    if provider == "openai":
        return OpenAIClient(config, cache)
    if provider == "mock":
        return MockClient(config, cache)
    raise ValueError(
        f"Unknown LLM provider {config.provider!r}. "
        "Expected one of: 'openai', 'mock'."
    )


__all__ = [
    "ChatMessage",
    "LLMResponse",
    "LLMClient",
    "OpenAIClient",
    "MockClient",
    "build_llm_client",
]

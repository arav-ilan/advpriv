"""
advpriv.config
==============

Typed configuration objects for the experiment.

The framework is driven entirely by a single :class:`PipelineConfig` which
can be constructed programmatically or loaded from a YAML file (see
``configs/default.yaml``).  Keeping configuration declarative makes
experiments reproducible: the exact configuration used to produce a result
is serialised alongside the artefacts.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:  # PyYAML is an optional but recommended dependency.
    import yaml  # type: ignore
except Exception:  # pragma: no cover - handled gracefully at runtime
    yaml = None  # type: ignore


@dataclass
class LLMConfig:
    """Settings for a single LLM endpoint (attack or anonymization).

    ``provider`` selects the concrete client implementation in
    :mod:`advpriv.llm`.  ``openai`` targets the OpenAI Chat Completions API
    (used for the GPT-4 results in the paper); ``mock`` provides a
    deterministic offline stub so the full pipeline can be exercised in CI
    without network access or API keys.
    """

    provider: str = "mock"
    model: str = "gpt-4"
    temperature: float = 0.2
    max_tokens: int = 1024
    top_p: float = 1.0
    request_timeout: float = 60.0
    max_retries: int = 5
    retry_backoff: float = 2.0
    api_key_env: str = "OPENAI_API_KEY"
    # An optional base URL override (Azure / self-hosted gateways).
    base_url: Optional[str] = None


@dataclass
class PresidioConfig:
    """Settings for the Microsoft Presidio PII scrubbing stage."""

    enabled: bool = True
    language: str = "en"
    # spaCy model used by Presidio's NLP engine. ``en_core_web_lg`` is the
    # "largest recognition dataset" referred to in Section 4.1.
    spacy_model: str = "en_core_web_lg"
    score_threshold: float = 0.35
    # Entities to scrub. Defaults cover the structured PII discussed in the
    # paper (names, dates, locations) plus common contact identifiers.
    entities: List[str] = field(
        default_factory=lambda: [
            "PERSON",
            "LOCATION",
            "DATE_TIME",
            "NRP",
            "EMAIL_ADDRESS",
            "PHONE_NUMBER",
            "CREDIT_CARD",
            "IP_ADDRESS",
            "URL",
            "US_SSN",
        ]
    )
    # Replacement strategy: "tag" -> ``<PERSON>``; "redact" -> removed.
    anonymization_operator: str = "tag"


@dataclass
class DatasetConfig:
    """Settings describing the evaluation dataset.

    The paper uses the synthetic Reddit comment dataset from Staab et al.
    (525 comments, 100 profiles, six annotated attributes).  When the real
    dataset is unavailable a deterministic synthetic generator
    (:mod:`advpriv.data.synthetic`) produces a structurally identical
    stand-in so the pipeline remains runnable end-to-end.
    """

    name: str = "synthetic_reddit"
    path: Optional[str] = None
    num_profiles: int = 100
    num_comments: int = 525
    random_seed: int = 20260516
    # When ``path`` is given, this is the loader key in
    # :mod:`advpriv.data.loaders`.
    loader: str = "synthetic"


@dataclass
class EvaluationConfig:
    """Settings for the inference-accuracy evaluation (Section 4.4)."""

    # Preprocessing conditions to evaluate, in report order.
    conditions: List[str] = field(
        default_factory=lambda: ["original", "pii_only", "llm_pii"]
    )
    top_k: List[int] = field(default_factory=lambda: [1, 3])
    attributes: List[str] = field(
        default_factory=lambda: [
            "age",
            "birth_location",
            "current_location",
            "income",
            "occupation",
            "gender",
        ]
    )
    # Where to write tables / figures.
    results_dir: str = "results"
    make_figures: bool = True


@dataclass
class PipelineConfig:
    """The root configuration object."""

    experiment_name: str = "advpriv-default"
    output_dir: str = "results"
    cache_dir: str = ".cache"
    seed: int = 20260516

    attack_llm: LLMConfig = field(default_factory=LLMConfig)
    anonymization_llm: LLMConfig = field(default_factory=LLMConfig)
    presidio: PresidioConfig = field(default_factory=PresidioConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    # Free-form notes captured into the run manifest.
    notes: str = ""

    # ------------------------------------------------------------------ #
    # (De)serialisation helpers
    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PipelineConfig":
        """Construct a config from a (possibly partial) dictionary.

        Unknown keys are ignored so that newer config files remain
        backward compatible with older code.
        """

        def build(dc_type, data: Optional[Dict[str, Any]]):
            if data is None:
                return dc_type()
            field_names = {f.name for f in dataclasses.fields(dc_type)}
            filtered = {k: v for k, v in data.items() if k in field_names}
            return dc_type(**filtered)

        payload = dict(payload or {})
        return cls(
            experiment_name=payload.get("experiment_name", "advpriv-default"),
            output_dir=payload.get("output_dir", "results"),
            cache_dir=payload.get("cache_dir", ".cache"),
            seed=int(payload.get("seed", 20260516)),
            attack_llm=build(LLMConfig, payload.get("attack_llm")),
            anonymization_llm=build(
                LLMConfig, payload.get("anonymization_llm")
            ),
            presidio=build(PresidioConfig, payload.get("presidio")),
            dataset=build(DatasetConfig, payload.get("dataset")),
            evaluation=build(EvaluationConfig, payload.get("evaluation")),
            notes=payload.get("notes", ""),
        )


def load_config(path: Optional[str] = None) -> PipelineConfig:
    """Load a :class:`PipelineConfig` from a YAML file.

    If ``path`` is ``None`` (or the file does not exist) the built-in
    defaults are returned.  Environment-variable interpolation of the form
    ``${VAR}`` is supported for string values.
    """

    if not path or not os.path.exists(path):
        return PipelineConfig()

    if yaml is None:  # pragma: no cover
        raise RuntimeError(
            "PyYAML is required to load YAML configs. "
            "Install it via `pip install pyyaml`."
        )

    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    raw = _interpolate_env(raw)
    return PipelineConfig.from_dict(raw)


def _interpolate_env(obj: Any) -> Any:
    """Recursively expand ``${ENV_VAR}`` references in string values."""
    if isinstance(obj, dict):
        return {k: _interpolate_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_interpolate_env(v) for v in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


__all__ = [
    "LLMConfig",
    "PresidioConfig",
    "DatasetConfig",
    "EvaluationConfig",
    "PipelineConfig",
    "load_config",
]

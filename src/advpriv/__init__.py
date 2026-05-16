"""
advpriv
=======

Adversarial Perturbation for Privacy Preservation in Text Inputs.

This package implements a lightweight, model-agnostic framework that leverages
large language models (LLMs) both as *defense tools* and as *attack simulators*
to mitigate attribute inference attacks against user-generated text.

The pipeline operates in two stages:

1. **Defensive Anonymization** (:mod:`advpriv.anonymization`)
   An off-the-shelf LLM is prompted to produce a semantically faithful
   anonymized version of the text, removing explicit PII and subtly perturbing
   semantic content through paraphrasing, synonym substitution and minor edits.
   A conventional PII scrubber (Presidio) is layered on top to catch residual
   entities.

2. **Attack Simulation** (:mod:`advpriv.attack`)
   A second LLM acts as the adversary, predicting sensitive attributes from
   text. By comparing predictions on original versus anonymized inputs we
   measure defense effectiveness via top-k inference metrics.

Reference
---------
Aravind Ilango. *Adversarial Perturbation for Privacy Preservation in Text
Inputs.* University of Illinois, 2026.

The threat model and evaluation protocol follow Staab et al. (2024),
"Beyond Memorization: Violating Privacy via Inference with Large Language
Models."
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Aravind Ilango"
__license__ = "MIT"

from advpriv.config import PipelineConfig, load_config
from advpriv.pipeline import AnonymizationPipeline, PipelineResult

__all__ = [
    "__version__",
    "__author__",
    "__license__",
    "PipelineConfig",
    "load_config",
    "AnonymizationPipeline",
    "PipelineResult",
]

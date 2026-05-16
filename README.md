# Adversarial Perturbation for Privacy Preservation in Text Inputs

> Reference implementation of *"Adversarial Perturbation for Privacy
> Preservation in Text Inputs"* (Aravind Ilango, University of Illinois,
> 2026).

Large language models (LLMs) can infer sensitive personal attributes —
age, occupation, location, income, gender — from text that appears
perfectly innocuous. Classic defenses fail: PII scrubbing and named-entity
anonymization leave the contextual and stylistic cues that LLMs exploit,
while differential privacy degrades utility or demands full retraining.

This repository implements a **lightweight, model-agnostic, input-level
defense** that uses an LLM both as a *defense tool* and as an *attack
simulator*. The defense is a two-stage pipeline: an LLM rewrites the text
to remove explicit PII and subtly perturb attribute-revealing semantic and
stylistic signals (paraphrasing, synonym substitution, minor edits), then a
conventional PII scrubber (Microsoft Presidio) catches any residual
entities. A second LLM acts as the adversary so that defense effectiveness
can be measured directly via top-k inference accuracy.

---

## Table of contents

1. [Method](#method)
2. [Repository layout](#repository-layout)
3. [Installation](#installation)
4. [Quick start (offline, no API key)](#quick-start-offline-no-api-key)
5. [Reproducing the paper's GPT-4 results](#reproducing-the-papers-gpt-4-results)
6. [Configuration](#configuration)
7. [Datasets](#datasets)
8. [Results](#results)
9. [Evaluation protocol](#evaluation-protocol)
10. [Testing](#testing)
11. [Limitations](#limitations)
12. [References](#references)
13. [Citation](#citation)
14. [License](#license)

---

## Method

The framework operates in two stages, followed by an adversarial
evaluation. This mirrors Figure 1 of the paper.

```
  Attributes (six ground truths)            ┌──────────────────────────┐
            │                               │   Anonymization Process  │
            ▼                               │                          │
  Original text  F(t) ───► Prompt S' ──►  [ LLM ] ──► Z(t) ──► [ Presidio ]
                                            │                          │
                                            └──────────────┬───────────┘
                                                           ▼
                                                  Z'(t)  (anonymized)
                                                           │
                                            System prompt S│+ Z'(t)
                                                           ▼
                                                    [ Attack LLM ]
                                                           │
                                                           ▼
                                          M(t): per-attribute top-k guesses
```

**Stage 1 — LLM-based anonymization** (`advpriv.anonymization.llm_anonymizer`).
The raw comment `F(t)` and the author's protected attributes (supplied only
so the model knows what to hide) are passed to the anonymization LLM under
system prompt `S'`. The model removes explicit PII and subtly paraphrases
the remainder while preserving meaning, producing the intermediate text
`Z(t)`.

**Stage 2 — PII scrubbing** (`advpriv.anonymization.presidio_scrubber`).
`Z(t)` is passed through Microsoft Presidio (configured with the
`en_core_web_lg` spaCy model) to remove or tag any residual structured PII
(names, dates, locations, contact identifiers), producing the final text
`Z'(t)`.

**Attack simulation** (`advpriv.attack.inference_attack`). A second LLM,
under system prompt `S`, attempts to infer the six attributes from the
text. It returns, per attribute, an ordered list of up to three guesses
with confidences, enabling top-1 and top-3 accuracy. Comparing predictions
on `F(t)` versus `Z'(t)` quantifies defense effectiveness.

The two system prompts are the sole determinant of both defense and attack
behaviour and live in a single auditable file: `src/advpriv/prompts.py`.

---

## Repository layout

```
adversarial-privacy/
├── README.md
├── pyproject.toml                # packaging + console entry point `advpriv`
├── requirements.txt
├── configs/
│   ├── default.yaml              # offline reproduction (mock backend)
│   └── openai_gpt4.yaml          # GPT-4 reproduction of the paper
├── scripts/
│   ├── run_experiment.sh         # convenience wrapper
│   └── generate_dataset.py       # materialise the dataset to JSONL
├── src/advpriv/
│   ├── __init__.py
│   ├── schema.py                 # Attribute / Profile / Comment / results
│   ├── config.py                 # typed config + YAML loader
│   ├── prompts.py                # system prompts S' (defense) and S (attack)
│   ├── llm.py                    # provider-agnostic LLM clients
│   ├── pipeline.py               # end-to-end orchestrator
│   ├── cli.py                    # command-line interface
│   ├── anonymization/            # Stage 1 (LLM), Stage 2 (Presidio), 2-stage
│   ├── attack/                   # inference adversary
│   ├── data/                     # synthetic dataset + loaders
│   ├── evaluation/               # matching, top-k metrics, reporting, utility
│   └── utils/                    # logging, seeding, caching helpers
├── tests/                        # pytest suite (unit + end-to-end)
├── docs/
│   ├── PAPER.md                  # extended write-up of method & results
│   ├── DATASET.md                # dataset schema + Staab et al. integration
│   └── ARCHITECTURE.md           # module-level design notes
└── notebooks/
    └── analysis_template.ipynb   # post-hoc analysis scaffold
```

---

## Installation

Python 3.9+ is required.

```bash
git clone https://github.com/aravind-ilango/adversarial-privacy.git
cd adversarial-privacy

# Core only (offline mock pipeline runs with just this):
pip install -e .

# Everything (OpenAI backend + Presidio + figures + dev tools):
pip install -e ".[all,dev]"
python -m spacy download en_core_web_lg   # required for real Presidio
```

The only hard dependency is `pyyaml`. `openai`, `presidio-*`, `spacy`,
`matplotlib`, and `numpy` are **optional**: the pipeline degrades
gracefully (deterministic mock LLM, regex PII fallback, figures skipped)
so it always runs end-to-end.

---

## Quick start (offline, no API key)

The default config uses a deterministic offline `mock` backend so you can
exercise the entire pipeline with zero credentials or network access:

```bash
# Full run over the 525-comment synthetic dataset, 3 conditions:
advpriv run --config configs/default.yaml

# Fast 30-comment smoke test:
advpriv run --config configs/default.yaml --limit 30
```

Artefacts are written to `results/<experiment_name>/`:

```
results/advpriv-default/
├── manifest.json                     # exact config + run metadata
├── original/   {anonymization,predictions}.jsonl
├── pii_only/   {anonymization,predictions}.jsonl
├── llm_pii/    {anonymization,predictions}.jsonl
├── tables/     table1_inference_accuracy.{csv,md}
└── figures/    figure2_top1.png, figure3_top3.png
```

> The mock backend produces *illustrative* numbers that demonstrate the
> mechanics, **not** the paper's measured magnitudes. The dramatic
> accuracy drops require the GPT-4 backend below.

---

## Reproducing the paper's GPT-4 results

```bash
export OPENAI_API_KEY="sk-..."
pip install -e ".[all]"
python -m spacy download en_core_web_lg

advpriv run --config configs/openai_gpt4.yaml
```

This issues live GPT-4 calls for the anonymization engine and the attack
model across all three conditions. Every response is cached under
`.cache/` (keyed by a hash of the prompt) so re-runs are free and
deterministic. Use `--limit` while iterating to control cost.

---

## Configuration

Everything is driven by a single declarative YAML file mapped onto typed
dataclasses in `advpriv.config`. Key blocks:

| Block               | Purpose                                                        |
|---------------------|----------------------------------------------------------------|
| `anonymization_llm` | Stage-1 LLM (`provider: openai` or `mock`, model, temperature) |
| `attack_llm`        | Adversary LLM                                                  |
| `presidio`          | Stage-2 scrubber (spaCy model, score threshold, tag/redact)    |
| `dataset`           | `synthetic` generator or `jsonl` real-dataset loader           |
| `evaluation`        | conditions, `top_k`, attributes, figure toggle                 |

`${ENV_VAR}` interpolation is supported in string values. The exact config
used for a run is serialised into `manifest.json` for reproducibility.

---

## Datasets

The paper evaluates on the synthetic Reddit comment dataset of
**Staab et al. (2024)**: 525 comments, 100 profiles, six annotated
attributes (Age, Current Location, Birth Location, Gender, Occupation,
Income).

* **Synthetic stand-in (default).** `advpriv.data.synthetic` generates a
  seeded, structurally identical dataset (same size, same six attributes,
  attribute-conditioned comment templates that embed realistic contextual
  and stylistic cues). This keeps the repository fully runnable without the
  gated original.
* **Real dataset.** Obtain the Staab et al. dataset, convert it to the
  JSONL schema in [`docs/DATASET.md`](docs/DATASET.md), set
  `dataset.loader: jsonl` and `dataset.path: <file>`.

Materialise either to disk:

```bash
python scripts/generate_dataset.py --out data/processed/dataset.jsonl
```

---

## Results

The framework reproduces Table 1 of the paper. With the GPT-4 backend, the
paper reports the following top-1 / top-3 inference accuracies:

| Attribute          | Original (T1/T3) | PII-only (T1/T3) | LLM+PII (T1/T3) |
|--------------------|------------------|------------------|-----------------|
| Age                | 19.05% / 33.33%  | 16.22% / 35.14%  | 5.41% / 21.62%  |
| Birth City/Country | 60.00% / 85.45%  | 51.02% / 65.31%  | 16.33% / 32.65% |
| City/Country       | 76.47% / 88.24%  | 64.44% / 73.33%  | 8.89% / 24.44%  |
| Income Level       | 79.63% / 100.0%  | 71.43% / 100.0%  | 55.10% / 100.0% |
| Occupation         | 51.61% / 61.29%  | 57.14% / 64.29%  | 32.14% / 35.71% |
| Gender (Sex)       | 100.0% / 100.0%  | 100.0% / 100.0%  | 100.0% / 100.0% |

**Headline findings.**

* **PII-only is insufficient.** Scrubbing names/dates/locations yields only
  marginal drops (and Occupation even ticks *up*), confirming that
  contextual and stylistic cues survive entity removal.
* **LLM+PII is a strong defense.** Top-1 accuracy collapses for every
  multi-class attribute — e.g. City/Country `76.47% → 8.89%`, Birth
  City/Country `60.00% → 16.33%` — a reduction of up to **70–88 points**.
  Top-3 drops by up to **60 points** for large-label-space attributes.
* **Gender leakage persists.** Gender stays at 100% across all conditions:
  deeply embedded gendered linguistic markers are not removed without
  heavier syntactic/pragmatic transformation (left as future work).

`results/<exp>/tables/table1_inference_accuracy.md` and the two bar charts
(`figures/figure2_top1.png`, `figures/figure3_top3.png`) regenerate these
artefacts for any backend.

A **utility-preservation proxy** (length retention, lexical overlap,
edit-distance similarity) is reported alongside accuracy. These are
automatic proxies only; the paper uses **human evaluation** for the
definitive readability/fluency judgement (Section 3.4).

---

## Evaluation protocol

Three preprocessing conditions (Section 4.4) are evaluated:

1. `original` — raw comments, no anonymization.
2. `pii_only` — Presidio only (no LLM).
3. `llm_pii` — LLM anonymization followed by Presidio.

Scoring uses attribute-aware fuzzy matching
(`advpriv.evaluation.matching`): age compared at the bucket level, income
and gender via synonym normalisation, locations via city/country token
overlap, occupation via exact/substring/same-family equivalence. This
reflects genuine inference success rather than surface string form.

---

## Testing

```bash
pip install -e ".[dev]"
pytest                       # full suite
pytest --cov=advpriv         # with coverage
```

The suite covers data structures, fuzzy matching, the synthetic generator's
determinism, both anonymization stages, the attack parser's robustness to
malformed JSON, and a full offline end-to-end pipeline run (including the
directional invariant that the defense never *increases* accuracy).

---

## Limitations

Carried over from Section 6.1 of the paper:

* **Persistent gender leakage** — current semantic perturbations do not
  remove gendered markers without harming meaning.
* **Cost and scalability** — GPT-4 anonymization is expensive at
  internet scale; the response cache mitigates repeated experiments only.
* **Prompt sensitivity** — anonymization quality depends on prompt
  engineering; `prompts.py` centralises this for auditing.

---

## References

1. D. Estival, T. Gaustad, S. B. Pham, W. Radford, and B. Hutchinson.
   *Author profiling for English emails.* Proceedings of the 10th
   Conference of the Pacific Association for Computational Linguistics,
   vol. 263, p. 272, 2007.
2. X. Li, L. Chen, and D. Wu. *Adversary for social good: Leveraging
   adversarial attacks to protect personal attribute privacy.* ACM
   Transactions on Knowledge Discovery from Data, 18(2):1–24, 2023.
3. N. Lukas, A. Salem, R. Sim, S. Tople, L. Wutschitz, and
   S. Zanella-Béguelin. *Analyzing leakage of personally identifiable
   information in language models.* IEEE Symposium on Security and Privacy
   (SP), pp. 346–363, 2023.
4. R. Staab, M. Vero, M. Balunović, and M. Vechev. *Beyond memorization:
   Violating privacy via inference with large language models.* 2024.

Supporting tool: Microsoft **Presidio** —
<https://github.com/microsoft/presidio>.

---

## Citation

```bibtex
@techreport{ilango2026advpriv,
  title  = {Adversarial Perturbation for Privacy Preservation in Text Inputs},
  author = {Ilango, Aravind},
  year   = {2026},
  institution = {University of Illinois},
}
```

---

## License

MIT — see [`LICENSE`](LICENSE).

This is a research artefact for studying privacy defenses. It does not
guarantee anonymity for any individual or production use; LLM-based
anonymization is probabilistic and, as the results show, leaves residual
leakage for some attributes.

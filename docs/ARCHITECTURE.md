# Architecture

This document describes the internal design of `advpriv`: how the modules fit
together, the data flow, and the design principles behind the codebase. It is
aimed at someone extending or auditing the framework. For the *scientific*
write-up see [`PAPER.md`](PAPER.md); for the data schema see
[`DATASET.md`](DATASET.md).

---

## 1. Design principles

1. **Faithfulness to the paper.** Every variable in Figure 1 — `F(t)`, `S'`,
   `Z(t)`, `Z'(t)`, `S`, `M(t)` — has a named counterpart in the code. Module
   docstrings cite the paper sections they implement.
2. **Runs anywhere, with or without keys.** The only hard dependency is
   `pyyaml`. Every heavyweight dependency (`openai`, `presidio`, `spacy`,
   `matplotlib`, `numpy`) is optional and degrades gracefully, so the full
   pipeline executes offline and in CI.
3. **Provider-agnostic LLM access.** A single abstract client interface
   isolates the rest of the system from any specific provider. Swapping GPT-4
   for another backend is one config change.
4. **Reproducibility by construction.** Seeded data generation, a typed
   config surface, and a `manifest.json` per run (config + seed + dataset
   hash + library versions) make every result regenerable.
5. **Defensive at every boundary.** Network calls retry with backoff; model
   JSON is parsed tolerantly; a missing optional dependency triggers a
   documented fallback rather than a crash.

---

## 2. Package layout

```
src/advpriv/
├── schema.py            data structures (paper entities)
├── config.py            typed config + YAML loader (${ENV} interpolation)
├── prompts.py           system prompts S' (defense) and S (attack)
├── llm.py               provider-agnostic LLM clients (OpenAI + Mock)
├── pipeline.py          end-to-end orchestrator
├── cli.py               `advpriv` command-line interface
├── anonymization/
│   ├── llm_anonymizer.py    Stage 1  (LLM, prompt S')
│   ├── presidio_scrubber.py Stage 2  (Presidio + regex fallback)
│   └── two_stage.py         the three conditions
├── attack/
│   └── inference_attack.py  the simulated adversary (prompt S)
├── data/
│   ├── synthetic.py         seeded synthetic dataset generator
│   └── loaders.py           synthetic + JSONL dispatch
├── evaluation/
│   ├── matching.py          attribute-aware fuzzy match
│   ├── metrics.py           top-1 / top-3 scoring
│   ├── reporting.py         CSV / Markdown tables + figures
│   └── utility.py           automatic utility proxies
└── utils/
    ├── logging.py           logger + global seeding
    └── helpers.py           JSON extraction, caching, hashing, timers
```

---

## 3. Data flow

```
                ┌────────────────────────── config.py ──────────────────────────┐
                │ PipelineConfig (LLM / Presidio / Dataset / Evaluation)         │
                └───────────────────────────────┬───────────────────────────────┘
                                                 │
            data/loaders.py                      ▼
   synthetic | jsonl  ───────────►  List[Comment]  (schema.py)
                                                 │
                                                 ▼
                                  anonymization/two_stage.py
                       ┌─────────────┬─────────────┬─────────────┐
                       │  original   │  pii_only   │  llm_pii    │
                       │   F(t)      │ Presidio    │ S'→LLM→Pres │
                       └─────────────┴─────────────┴─────────────┘
                                                 │  AnonymizationRecord
                                                 ▼
                                   attack/inference_attack.py
                                   (LLM under prompt S) → InferenceResult
                                                 │
                                                 ▼
                                       evaluation/metrics.py
                                  (matching.py → top-1 / top-3)
                                                 │
                                                 ▼
                                      evaluation/reporting.py
                          results/<exp>/  {jsonl, csv, md, png, manifest.json}
```

Orchestrated by `pipeline.AnonymizationPipeline.run()`, which returns a
`PipelineResult` whose `.summary()` renders the headline table.

---

## 4. Key modules

### `schema.py`
Lightweight, serialisable dataclasses: `Attribute` (enum with `human_name`
and `evaluation_subset`), `Profile`, `Comment`, `AttributePrediction`,
`InferenceResult`, `AnonymizationRecord`, plus `dump_jsonl` / `load_jsonl`.
Serialisability is what makes every intermediate artefact checkpointable.

### `config.py`
Frozen typed dataclasses (`LLMConfig`, `PresidioConfig`, `DatasetConfig`,
`EvaluationConfig`, `PipelineConfig`). `load_config()` reads YAML and performs
`${ENV_VAR}` interpolation so secrets (the OpenAI key) never live in files.

### `prompts.py`
The single source of truth for behaviour. `ANONYMIZATION_SYSTEM_PROMPT` is
`S'`; `build_attack_system_prompt()` builds `S` for a chosen attribute set.
Centralisation makes the paper's "prompt-quality dependency" limitation
auditable in one place. The Stage-1 prompt emits a sentinel token so its
output is unambiguously machine-detectable.

### `llm.py`
`LLMClient` ABC with two implementations:
- `OpenAIClient` — real GPT-4, retry + exponential backoff, used only when
  `openai` is installed and a key is configured.
- `MockClient` — deterministic offline backend. It routes a prompt to
  "anonymize" vs "attack" behaviour using **unambiguous literal markers** from
  the anonymization system prompt (the sentinel instruction and the engine
  identity line), *not* fuzzy keywords. This precision is deliberate: an
  earlier fuzzy-keyword router misrouted attack prompts because the attack
  persona also contains the substring "anonymis". Do not reintroduce
  keyword-based routing.

`build_llm_client()` is the factory selecting the backend from config.

### `anonymization/`
- `llm_anonymizer.LLMAnonymizer` — Stage 1; builds messages via
  `prompts.build_anonymization_messages`, strips the sentinel, returns `Z(t)`.
- `presidio_scrubber.PresidioScrubber` — Stage 2; Presidio when available,
  else `_RegexFallbackScrubber` (emails, phones, card-like digits, simple
  name/location patterns) — conservative and documented as weaker.
- `two_stage.TwoStageAnonymizer` — assembles the three conditions
  (`CONDITION_ORIGINAL`, `CONDITION_PII_ONLY`, `CONDITION_LLM_PII`).

### `attack/inference_attack.py`
`InferenceAttack` drives an LLM under `S` and parses ranked guesses with
`utils.helpers.extract_json`. Unparseable output → empty prediction counted as
a miss, so one bad generation neither crashes the run nor inflates accuracy.

### `data/`
`synthetic.generate_dataset` — seeded, attribute-conditioned templates,
structurally identical to Staab et al. `loaders.load_dataset` dispatches on
`DatasetConfig.loader` (`synthetic` | `jsonl`).

### `evaluation/`
- `matching.is_match` — attribute-aware fuzzy equality (normalisation,
  abbreviation/synonym tolerance, location/occupation aware).
- `metrics` — `score_condition`, `scores_to_table` (top-1 / top-3 per
  attribute and overall).
- `reporting` — `write_csv_table`, `write_markdown_table`, `write_figures`
  (matplotlib; skipped with a warning if unavailable).
- `utility` — automatic proxies (length ratio, lexical overlap,
  edit-distance similarity); proxies only, not a human-eval substitute.

### `utils/`
`logging` (configured logger, `set_global_seed`) and `helpers`
(`extract_json`, `ResponseCache`, `stable_hash`, `timer`, `ensure_dir`).

---

## 5. Extension points

| Goal | Where |
|------|-------|
| Add an LLM provider | new `LLMClient` subclass in `llm.py` + factory branch |
| Add a sensitive attribute | extend `Attribute` enum (+ prompt descriptions) |
| Change anonymization behaviour | edit `S'` in `prompts.py` only |
| Strengthen Stage 2 | swap recognisers in `presidio_scrubber.py` |
| Use real data | implement JSONL per `DATASET.md`, set `loader: jsonl` |
| New metric | add to `evaluation/metrics.py`, surface via `reporting.py` |
| Tighten utility checks | extend `evaluation/utility.py` |

---

## 6. Testing

`tests/` contains a `pytest` suite at three levels:

- `test_core.py` — schema, config, prompts, matching, helpers.
- `test_pipeline_components.py` — anonymization stages, attack parsing,
  metrics, mock-client routing (the regression test for the routing fix).
- `test_end_to_end.py` — full offline pipeline on a tiny synthetic slice,
  asserting artefacts and table shape.

`pyproject.toml` sets `pythonpath = src`, so the suite runs from the repo root
with a bare `pytest`. All tests pass offline with no API keys.

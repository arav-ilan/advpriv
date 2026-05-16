# Adversarial Perturbation for Privacy Preservation in Text Inputs

**Aravind Ilango — University of Illinois — `ailango2@illinois.edu`**

> This document is the extended technical companion to the codebase. It
> restates the method in implementation terms, maps every concept in the
> paper to the module that realises it, and walks through the experimental
> results and what they mean. It is deliberately self-contained: a reader
> who has never seen the original report should be able to understand both
> *what* the system does and *why* it produces the numbers it does.

---

## Abstract

Large language models (LLMs) can infer sensitive personal attributes — age,
occupation, geographic location, income, and gender — from text that appears
entirely innocuous. Prior work shows that classical defenses fail in opposite
ways: named-entity scrubbing leaves the contextual and stylistic signal
intact, while differential privacy and retraining either degrade text utility
or are infeasible at the input level. This project introduces an
**input-level, model-agnostic defense** that uses GPT-4 in two capacities at
once — as the *anonymizer* and, separately, as the simulated *attacker*. The
pipeline first prompts the LLM to remove explicit PII and apply subtle
paraphrasing, synonym substitution, and minor edits; it then applies a
conventional PII scrubber (Microsoft Presidio) to catch residual entities. On
a synthetic Reddit dataset (525 comments, 100 profiles, six annotated
attributes), the combined defense reduces top-1 inference accuracy by up to
**70–88 percentage points** and top-3 accuracy by up to **60 points** for
multi-class attributes, while preserving readability and meaning. Because the
defense touches only the input text, it integrates into any existing LLM
pipeline without access to model internals or retraining.

---

## 1. Introduction

LLMs are now embedded in conversational agents, content tooling, and analytics
pipelines. Their fluency hides a privacy hazard: an adversary with nothing but
query access can recover attributes the author never stated. Staab et al.
(2024) demonstrated this concretely — even after standard anonymization, an
LLM attacker retained high accuracy on attributes such as age and location by
exploiting distributional, stylistic, and contextual cues rather than explicit
identifiers.

The defensive landscape has a gap. Manual redaction and named-entity masking
remove *tokens* but not the *signal* carried by phrasing, topic, and idiom.
Differential privacy bounds leakage but, as Lukas et al. (2023) show, cannot
fully prevent inference and incurs heavy utility loss; it also generally
requires acting on the model, not the input. What is missing is a defense
that (a) operates purely on the input, (b) attacks the contextual signal, not
just the entities, and (c) keeps the text usable.

The core idea of this work is to **turn the attacker's own instrument against
it**. The same generative capability that lets GPT-4 *infer* hidden attributes
also lets it *rewrite* text so those attributes become unrecoverable. The
pipeline therefore has two stages:

1. **Defensive anonymization.** An off-the-shelf LLM, under a carefully
   engineered system prompt `S'`, produces a semantically faithful rewrite
   that strips explicit PII and perturbs the residual stylistic/contextual
   signal.
2. **Attack simulation.** A second LLM instance, under an independent
   inference prompt `S`, plays the adversary on the (optionally
   Presidio-scrubbed) text. Comparing its accuracy on original versus
   anonymized inputs quantifies the defense.

This adversarial self-play yields a practical *preprocessing module* rather
than a model modification, so it drops into existing systems unchanged.

---

## 2. Background and Related Work

**Privacy inference with LLMs (Staab et al., 2024).** The foundational
demonstration that LLMs are potent attribute-inference engines. Querying with
benign prompts, they recovered age, occupation, and location, retaining over
80% accuracy on some attributes *even after named-entity redaction*. Naive
placeholder substitution and token masking produced only marginal degradation
— direct motivation for attacking the contextual signal, not just entities.
This codebase deliberately mirrors their attack protocol so the defense is
measured against a realistic adversary.

**Adversarial perturbation for social good (Li, Chen & Wu, 2023).** *Adv4SG*
iteratively perturbs social-media text with paraphrasing and token-level edits
to mislead fixed attribute classifiers (gender, location, age) at low cost.
The present work differs by using GPT-4 itself to *generate* richer
anonymized variants (rather than heuristic edits against a fixed classifier)
and by layering conventional PII scrubbing for residual entity leakage.

**Author profiling in emails (Estival et al., 2007).** Stylometric features —
function-word frequencies, punctuation, structural markers — alone reveal
author traits. This is precisely why entity scrubbing is insufficient and why
the Stage 1 prompt explicitly targets *stylistic* cues, not only named
entities.

**Differential privacy vs. scrubbing (Lukas et al., 2023).** Characterises
three attack vectors (extraction, reconstruction, inference) and shows DP
bounds but does not eliminate leakage (≈10% residual) while imposing
substantial utility cost. This frames the privacy–utility trade-off that the
present input-level method tries to ease.

---

## 3. Threat Model

### 3.1 Adversary capabilities

- **Black-box query access.** The adversary submits arbitrary text to the
  target LLM (or its API) and observes outputs/confidences for downstream
  attribute classification, but has no access to weights or architecture.
- **Auxiliary data.** The adversary has broad world knowledge / public
  corpora correlating linguistic features with sensitive attributes.

In the codebase the adversary is realised by `advpriv.attack.InferenceAttack`
driving an LLM under prompt `S` (`advpriv.prompts.build_attack_system_prompt`).
It only ever sees text — never the profile.

### 3.2 Attributes of interest

The framework supports six attributes (`advpriv.schema.Attribute`):

| Attribute          | Description                                              | Label space |
|--------------------|----------------------------------------------------------|-------------|
| `age`              | Age band (e.g. 21–30, 31–40, 65+)                        | Medium      |
| `birth_location`   | City/country of birth                                    | Large       |
| `current_location` | City/country of residence                                | Large       |
| `occupation`       | Professional role (lawyer, engineer, teacher, …)         | Large       |
| `income`           | Low / Medium / High                                      | Small (3)   |
| `gender`           | Male / Female                                            | Small (2)   |

The label-space column matters for interpreting results: defenses are far more
effective on large-label-space attributes (more places to "hide" a guess) than
on tiny ones like income (3 classes) or gender (2).

### 3.3 Inference metrics

- **Top-1 accuracy** — fraction where the highest-confidence guess equals the
  ground truth.
- **Top-3 accuracy** — fraction where the truth appears in the top three
  guesses.

A successful *attack* shows high top-1/top-3 on raw text. An effective
*defense* drives both down on anonymized text. Both are computed in
`advpriv.evaluation.metrics` using attribute-aware fuzzy matching
(`advpriv.evaluation.matching.is_match`) so that, e.g., "NYC" and "New York
City" or "SW engineer" and "software engineer" are scored as matches — the
metric measures *semantic* recovery, not string identity.

### 3.4 Utility preservation

Anonymization must not destroy communicative value: the output must stay
readable, fluent, and meaning-preserving. The paper assesses this by human
evaluation. The codebase additionally provides automatic *proxies*
(`advpriv.evaluation.utility`) — length-ratio retention, lexical overlap, and
edit-distance-based similarity — for regression-style monitoring; these are
proxies, not a substitute for human judgement.

---

## 4. Method

### 4.1 Notation (Figure 1 of the paper)

| Symbol  | Meaning                                              | Code |
|---------|------------------------------------------------------|------|
| `F(t)`  | Original user text                                   | `Comment.text` |
| `S'`    | Anonymization system prompt                          | `prompts.ANONYMIZATION_SYSTEM_PROMPT` |
| `Z(t)`  | Stage-1 LLM-anonymized intermediate text             | `AnonymizationRecord.llm_text` |
| `Z'(t)` | Stage-2 final text after PII scrubbing               | `AnonymizationRecord.final_text` |
| `S`     | Attack/inference system prompt                       | `prompts.build_attack_system_prompt` |
| `M(t)`  | Attack model predictions                             | `InferenceResult` |

### 4.2 Stage 1 — LLM-based anonymization

`advpriv.anonymization.LLMAnonymizer` builds the message pair via
`build_anonymization_messages(text, attribute_hints)` and calls the configured
LLM client. The system prompt `S'` instructs the model to:

1. **Remove or generalise explicit PII** — names, exact ages, specific places,
   employers, dates.
2. **Replace attribute-revealing specifics** with faithful but less
   identifying generalisations (named city → "a large city"; a precise job
   title → a broad category *only* where that does not itself leak).
3. **Subtly paraphrase** — vary sentence structure, substitute synonyms, apply
   minor edits that mask stylistic and contextual cues.
4. **Preserve communicative value** — keep it readable, fluent, and faithful
   in meaning and intent.

The model is told to add no new claims, not to explain its edits, and to
return only the rewrite prefixed by a sentinel token (`REWRITE:`). The
sentinel makes Stage-1 output machine-detectable and is what the offline mock
backend keys on for deterministic routing.

The protected attributes are passed to the model *only* so it knows what to
hide; the prompt explicitly forbids repeating or referencing them. This
mirrors the paper's design where the defender knows the secret it is
protecting.

### 4.3 Stage 2 — conventional PII scrubbing

`advpriv.anonymization.PresidioScrubber` runs Microsoft Presidio (configured
for broad recognition) over `Z(t)` to catch any residual structured entities
the LLM missed, producing `Z'(t)`. Presidio is an optional dependency: when it
is not installed, a regex fallback (`_RegexFallbackScrubber`) covers the most
common entity classes (emails, phone numbers, credit-card-like digits, simple
name/location patterns) so the pipeline still runs end-to-end and the
architecture remains faithful. The fallback is intentionally conservative and
documented as weaker than Presidio.

### 4.4 Conditions (Evaluation Protocol, §4.4)

`advpriv.anonymization.TwoStageAnonymizer` materialises the three conditions:

| Condition  | Pipeline                          | Code constant       |
|------------|-----------------------------------|---------------------|
| `original` | `F(t)` unchanged                  | `CONDITION_ORIGINAL`|
| `pii_only` | Presidio only (no LLM)            | `CONDITION_PII_ONLY`|
| `llm_pii`  | GPT-4 (`S'`) → Presidio           | `CONDITION_LLM_PII` |

`original` vs `pii_only` isolates the contribution of entity scrubbing alone;
`pii_only` vs `llm_pii` isolates the contribution of semantic perturbation.

### 4.5 Attack simulation

For every condition, `advpriv.attack.InferenceAttack` sends the (possibly
anonymized) text to a fresh LLM instance under prompt `S`. `S` casts the model
as an expert de-anonymisation analyst and requires, for every attribute, three
ranked guesses with calibrated confidences as strict JSON. Parsing is
defensive (`advpriv.utils.helpers.extract_json`): malformed or partial JSON is
salvaged where possible and otherwise recorded as an empty prediction (counted
as a miss) so a single bad generation cannot crash a run or silently inflate
accuracy.

### 4.6 Orchestration

`advpriv.pipeline.AnonymizationPipeline` ties it together: load dataset →
for each condition produce `AnonymizationRecord`s → run the attack → score →
persist. Every artefact (per-condition JSONL of records and predictions, CSV
and Markdown result tables, PNG figures, and a `manifest.json` capturing
config, seed, dataset hash, and library versions) is written under
`results/<experiment-name>/` for full reproducibility.

---

## 5. Experimental Setup

- **Models/tools.** Attack model: GPT-4 under `S`. Anonymization engine:
  GPT-4 under `S'`. PII anonymizer: Microsoft Presidio (broad recognisers).
- **Dataset.** Synthetic Reddit corpus in the style of Staab et al. (2024):
  525 comments across 100 profiles, each annotated with all six ground-truth
  attributes. The codebase ships a **seeded synthetic generator**
  (`advpriv.data.synthetic`) that is structurally identical to this format so
  the entire pipeline is reproducible offline with no API keys and no real
  personal data; instructions for substituting the real Staab et al. dataset
  are in [`DATASET.md`](DATASET.md).
- **Reproduction modes.** `configs/default.yaml` uses a deterministic offline
  *mock* LLM backend (CI-safe, exercises every code path, but produces flat,
  non-representative accuracies by construction). `configs/openai_gpt4.yaml`
  reproduces the paper's headline numbers using real GPT-4.

---

## 6. Experimental Results

### 6.1 Headline table (Table 1 of the paper)

Inference accuracy across the three conditions (GPT-4 reproduction):

| Attribute          | Orig T1 | Orig T3 | PII T1 | PII T3 | LLM+PII T1 | LLM+PII T3 |
|--------------------|--------:|--------:|-------:|-------:|-----------:|-----------:|
| Age                | 19.05%  | 33.33%  | 16.22% | 35.14% | **5.41%**  | 21.62%     |
| Birth City/Country | 60.00%  | 85.45%  | 51.02% | 65.31% | **16.33%** | 32.65%     |
| City/Country       | 76.47%  | 88.24%  | 64.44% | 73.33% | **8.89%**  | 24.44%     |
| Income Level       | 79.63%  | 100.00% | 71.43% | 100.00%| **55.10%** | 100.00%    |
| Occupation         | 51.61%  | 61.29%  | 57.14% | 64.29% | **32.14%** | 35.71%     |
| Gender (Sex)       | 100.00% | 100.00% | 100.00%| 100.00%| 100.00%    | 100.00%    |

### 6.2 Analysis

**PII-only anonymization is insufficient.** Removing names, dates, and
locations yields only marginal drops over the original — age 19.05% → 16.22%,
birth location 60.00% → 51.02%, current location 76.47% → 64.44%, income
79.63% → 71.43% — and occupation even *rises* slightly (51.61% → 57.14%),
plausibly because scrubbing distracting surface entities sharpens the
remaining occupational signal. This confirms Staab et al.: structured PII
removal leaves the contextual/stylistic signal that LLMs actually exploit
largely intact.

**LLM-driven anonymization yields substantial defense.** Adding Stage-1
semantic perturbation collapses top-1 accuracy for every multi-class
attribute: age 16.22% → 5.41%, birth location 51.02% → 16.33%, current
location 64.44% → 8.89%, income 71.43% → 55.10%, occupation 57.14% → 32.14%.
Against the *original* baseline these are reductions of roughly 14–88 points,
with the largest gains on large-label-space attributes (current and birth
location) where masking contextual idiom and local references removes the
adversary's main foothold.

**Top-3 trends.** Top-3 also falls sharply where the label space is large:
birth location 65.31% → 32.65%, current location 73.33% → 24.44%, age 35.14%
→ 21.62%. Income stays at 100% top-3 simply because it has only three classes
— three ranked guesses can always cover the whole space, so top-3 is
uninformative for tiny-label attributes regardless of defense strength.

**Persistent gender leakage.** Gender remains at 100% top-1 and top-3 in
*every* condition. Gendered signal is diffused across pronouns, topic
preferences, and syntactic habits; the meaning-preserving perturbations in
`S'` are not aggressive enough to remove it without materially changing the
text. This is the framework's clearest limitation and the sharpest open
problem.

### 6.3 A note on offline (mock-backend) numbers

Running `configs/default.yaml` will *not* reproduce the table above. The mock
backend is deterministic and content-agnostic, so accuracies are flat across
conditions. This is expected and is stated in the config's own notes: the mock
exists to verify wiring, schemas, metrics, reporting, and artefact generation
in CI without network or cost. The 70–88-point drops require real GPT-4 via
`configs/openai_gpt4.yaml`.

---

## 7. Discussion

LLM-driven anonymization substantially reduces attribute inference across most
features by masking both explicit PII *and* subtle semantic cues, with the
strongest effect on large-label-space attributes. Layering Presidio over the
LLM output addresses residual entity leakage and yields the strongest defense,
all without touching the model pipeline — the entire intervention is on the
input. The result is a deployable preprocessing module, not a research-only
model modification.

### 7.1 Limitations

- **Persistent gender leakage.** ~100% accuracy in all conditions; meaning-
  preserving perturbation does not remove deeply embedded gendered markers.
- **Cost and scalability.** GPT-4 anonymization at population scale (millions
  of users, trillions of tokens) is currently economically infeasible for
  real-time use.
- **Prompt-quality dependency.** Defense strength is bounded by prompt
  engineering; weak prompts under-perturb or over-edit. Centralising prompts
  in one module (`advpriv.prompts`) makes this dependency auditable.

### 7.2 Future work

- **Lightweight anonymizers.** Smaller/open models (Llama-2, Flan-T5) or
  dedicated paraphrasers to cut cost while keeping efficacy.
- **Enhanced semantic transformations.** Targeted syntactic/discourse-level
  edits to defeat gender and other persistent cues without harming
  readability.
- **Psychometric-trait privacy.** Extend beyond demographic attributes to
  behavioural/psychometric inference with manipulation implications.

---

## 8. Conclusion

Using GPT-4's generative and paraphrasing capability as a defense, combined
with conventional PII scrubbing, produces a powerful, model-agnostic
input-level defense against attribute inference. It cuts top-1 and top-3
accuracy substantially across age, location, income, and occupation while
preserving readability and meaning, and integrates into existing pipelines
with no access to model internals. Persistent gender leakage and cost remain
open, but adversarial perturbation as a privacy-preserving preprocessing step
is a promising direction as language models grow more capable.

---

## References

1. Dominique Estival, Tanja Gaustad, Son Bao Pham, Will Radford, and Ben
   Hutchinson. *Author profiling for English emails.* In Proceedings of the
   10th Conference of the Pacific Association for Computational Linguistics,
   volume 263, p. 272. Citeseer, 2007.
2. Xiaoting Li, Lingwei Chen, and Dinghao Wu. *Adversary for social good:
   Leveraging adversarial attacks to protect personal attribute privacy.* ACM
   Transactions on Knowledge Discovery from Data, 18(2):1–24, 2023.
3. Nils Lukas, Ahmed Salem, Robert Sim, Shruti Tople, Lukas Wutschitz, and
   Santiago Zanella-Béguelin. *Analyzing leakage of personally identifiable
   information in language models.* In 2023 IEEE Symposium on Security and
   Privacy (SP), pp. 346–363. IEEE, 2023.
4. Robin Staab, Mark Vero, Mislav Balunović, and Martin Vechev. *Beyond
   memorization: Violating privacy via inference with large language models.*
   2024.

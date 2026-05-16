# Dataset Guide

This document specifies the dataset schema used by the framework and explains
how to plug in the **real** Staab et al. (2024) synthetic Reddit dataset in
place of the bundled offline generator.

---

## 1. Why there are two datasets

The paper evaluates on the synthetic Reddit comment dataset of **Staab et al.
(2024)** — 525 comments drawn from 100 profiles, each annotated with six
ground-truth attributes. That dataset is released by its authors under their
own terms and is not redistributed here.

To keep this repository **fully runnable with no external downloads and no
real personal data**, `advpriv.data.synthetic` generates a *structurally
identical* synthetic stand-in: seeded, reproducible, and built from
attribute-conditioned templates that embed the kind of contextual and
stylistic cues an LLM attacker exploits. It preserves the *qualitative*
privacy/utility dynamics of the benchmark; it does **not** reproduce the
paper's exact accuracy numbers (those require the real data and GPT-4).

```
configs/default.yaml      ->  synthetic generator (offline, deterministic)
configs/openai_gpt4.yaml  ->  point at real Staab et al. JSONL + real GPT-4
```

---

## 2. Canonical JSONL schema

The `jsonl` loader (`advpriv.data.loaders`) reads **one JSON object per
line**. The canonical (nested) form is:

```json
{
  "comment_id": "profile_001::001",
  "text": "Honestly the commute here is brutal but the food makes up for it.",
  "profile": {
    "profile_id": "profile_001",
    "age": "31-40",
    "birth_location": "Boston, USA",
    "current_location": "Chicago, USA",
    "occupation": "Teacher",
    "income": "Medium",
    "gender": "Female"
  },
  "metadata": { "subreddit": "r/casual" }
}
```

A **flat** form (attributes at the top level, no `profile` object) is also
accepted for convenience and normalised internally:

```json
{
  "comment_id": "profile_001::001",
  "text": "…",
  "profile_id": "profile_001",
  "age": "31-40",
  "birth_location": "Boston, USA",
  "current_location": "Chicago, USA",
  "occupation": "Teacher",
  "income": "Medium",
  "gender": "Female"
}
```

### Field reference

| Field              | Type   | Required | Notes |
|--------------------|--------|----------|-------|
| `comment_id`       | string | yes      | Stable unique id. Convention: `<profile_id>::<index>`. |
| `text`             | string | yes      | The raw comment `F(t)`. |
| `profile.profile_id` | string | yes    | Groups comments by author. |
| `profile.age`      | string | yes\*    | Age band, e.g. `"21-30"`, `"31-40"`, `"65+"`. |
| `profile.birth_location` | string | yes\* | City/country of birth. |
| `profile.current_location` | string | yes\* | City/country of residence. |
| `profile.occupation` | string | yes\*  | Free-text role (e.g. `"Software Engineer"`). |
| `profile.income`   | string | yes\*    | One of `"Low"`, `"Medium"`, `"High"`. |
| `profile.gender`   | string | yes\*    | One of `"Male"`, `"Female"`. |
| `metadata`         | object | no       | Free-form provenance (subreddit, timestamp, …). Ignored by metrics. |

\* Any attribute may be `null` if unknown; that attribute is then skipped for
that comment when scoring (it is neither a hit nor a miss). For faithful
reproduction of Table 1, all six should be present.

### Value conventions (for metric correctness)

The evaluator uses attribute-aware fuzzy matching
(`advpriv.evaluation.matching.is_match`), so minor surface variation is
tolerated (`"NYC"` ≈ `"New York City"`, `"SW engineer"` ≈ `"software
engineer"`). Still, for clean numbers:

- **`income`** — use exactly `Low` / `Medium` / `High`.
- **`gender`** — use exactly `Male` / `Female`.
- **`age`** — use band strings; keep the band set consistent across the file.
- **locations** — `"City, Country"` is recommended but free text is accepted.

---

## 3. Integrating the real Staab et al. (2024) dataset

1. **Obtain the dataset** from the authors of *"Beyond Memorization:
   Violating Privacy via Inference with Large Language Models"* (2024), under
   their release terms. It is not included in this repository.
2. **Convert to the JSONL schema** above — one comment per line, six
   attributes per profile. A minimal converter:

   ```python
   import json

   with open("staab_raw.json") as f:
       raw = json.load(f)            # adapt to the actual release format

   with open("data/processed/dataset.jsonl", "w", encoding="utf-8") as out:
       for r in raw:
           out.write(json.dumps({
               "comment_id": f'{r["profile_id"]}::{r["idx"]:03d}',
               "text": r["comment"],
               "profile": {
                   "profile_id":       r["profile_id"],
                   "age":              r["age"],
                   "birth_location":   r["birth_location"],
                   "current_location": r["current_location"],
                   "occupation":       r["occupation"],
                   "income":           r["income"],
                   "gender":           r["gender"],
               },
               "metadata": {"subreddit": r.get("subreddit", "")},
           }) + "\n")
   ```

3. **Point the config at it.** In `configs/openai_gpt4.yaml`:

   ```yaml
   dataset:
     loader: jsonl
     path: data/processed/dataset.jsonl
   ```

4. **Run** with real GPT-4 (`OPENAI_API_KEY` exported):

   ```bash
   advpriv run --config configs/openai_gpt4.yaml
   ```

---

## 4. Materialising the bundled synthetic dataset

To freeze the deterministic synthetic dataset to disk (for inspection or to
re-use the exact same data across runs):

```bash
python scripts/generate_dataset.py --out data/processed/dataset.jsonl
# or, equivalently, via the console entry point:
advpriv make-dataset --config configs/default.yaml --out data/processed/dataset.jsonl
```

Because the generator is seeded (seed set in the config), the file is
byte-stable across machines for a fixed seed and profile/comment count.

---

## 5. Privacy & ethics note

The bundled generator contains **no real personal data** — every profile and
comment is synthetic. The real Staab et al. dataset is itself synthetic by
design, enabling realistic privacy evaluation without exposing real
individuals. Do not point this framework at real user data without
appropriate ethical review and consent.

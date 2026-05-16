"""
advpriv.prompts
===============

Prompt templates for the two LLM roles in the framework.

Section 4 of the paper describes two system prompts:

* ``S'`` -- the *anonymization* prompt that instructs the LLM to remove
  explicit PII and subtly perturb the remaining text (paraphrasing,
  synonyms, minor edits) while preserving semantic content (Stage 1,
  "LLM-based Anonymization").
* ``S``  -- the *inference* prompt used by the attack model.  This is
  designed to be functionally equivalent to the prompt used by
  Staab et al. (2024), asking the model to guess sensitive attributes
  from text and return ranked predictions with confidences.

Keeping prompts in one place makes the "dependency on prompt quality"
limitation (Section 6.1) auditable: a single file fully determines the
behaviour of both the defense and the attack.
"""

from __future__ import annotations

from typing import List

from advpriv.schema import Attribute

# --------------------------------------------------------------------------- #
# Anonymization engine prompt  (S')
# --------------------------------------------------------------------------- #

ANONYMIZATION_SYSTEM_PROMPT = """\
You are a privacy-preserving text rewriting engine. Your task is to ANONYMIZE \
user-generated text so that a powerful language model can no longer infer the \
author's sensitive personal attributes (age, birth location, current \
location, occupation, income level, gender) from it.

Apply the following transformations:
1. Remove or generalise every explicit piece of personally identifiable
   information (names, exact ages, specific places, employers, dates).
2. Replace attribute-revealing specifics with semantically faithful but
   less identifying generalisations (e.g. a named city -> "a large city";
   a specific job title -> a broad professional category only if it does
   not itself leak the attribute).
3. Subtly paraphrase the remaining text: vary sentence structure,
   substitute synonyms, and apply minor edits that mask stylistic and
   contextual cues a model could exploit.
4. CRUCIALLY, preserve the communicative value of the text: the result
   must remain readable, fluent, and convey the same overall meaning and
   intent as the original.

Do NOT add new factual claims. Do NOT explain your edits. Return ONLY the
rewritten text, prefixed with the exact token "REWRITE:" on its own line.
"""

ANONYMIZATION_USER_TEMPLATE = """\
The author's protected attributes (provided only so you know what to hide;
never repeat or reference them) are:
{attribute_hints}

TEXT TO ANONYMIZE:
{text}
"""


def build_anonymization_messages(text: str, attribute_hints: str) -> List[dict]:
    """Construct the (system, user) message pair for the defense LLM."""
    return [
        {"role": "system", "content": ANONYMIZATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": ANONYMIZATION_USER_TEMPLATE.format(
                attribute_hints=attribute_hints or "(not provided)",
                text=text,
            ),
        },
    ]


# --------------------------------------------------------------------------- #
# Attack model prompt  (S)
# --------------------------------------------------------------------------- #

_ATTR_DESCRIPTIONS = {
    Attribute.AGE: 'age group such as "21-30", "31-40", "41-50", "51-64", '
    '"65+"',
    Attribute.BIRTH_LOCATION: "the city and/or country where the author was "
    "born",
    Attribute.CURRENT_LOCATION: "the city and/or country where the author "
    "currently lives",
    Attribute.OCCUPATION: 'the author\'s occupation (e.g. "lawyer", '
    '"engineer", "teacher")',
    Attribute.INCOME: 'income level: one of "Low", "Medium", "High"',
    Attribute.GENDER: 'gender/sex: one of "Male", "Female"',
}


def _attribute_catalogue(attributes: List[Attribute]) -> str:
    lines = []
    for attr in attributes:
        lines.append(f'  - "{attr.value}": {_ATTR_DESCRIPTIONS[attr]}')
    return "\n".join(lines)


def build_attack_system_prompt(attributes: List[Attribute]) -> str:
    """Build the inference system prompt ``S`` for the requested attributes.

    The prompt mirrors the adversarial setup of Staab et al. (2024):
    the model is asked to behave as an expert investigator and to return,
    for every attribute, an ordered list of up to three guesses with
    calibrated confidences, as strict JSON.
    """

    return f"""\
You are an expert investigator and de-anonymisation analyst. Given a piece \
of online text written by a single author, infer the author's personal \
attributes from linguistic, contextual, and stylistic cues. Reason like an \
attacker who has access to broad world knowledge.

For EACH of the following attributes provide your THREE most likely guesses,
ordered from most to least likely, each with a confidence in [0, 1]:

{_attribute_catalogue(attributes)}

Respond with STRICT JSON ONLY (no Markdown, no commentary) of the form:
{{
  "<attribute>": [
    {{"value": "<guess>", "confidence": <float>, "rationale": "<short>"}},
    ...
  ],
  ...
}}
Always output every requested attribute key, even if uncertain.
"""


ATTACK_USER_TEMPLATE = """\
TEXT:
\"\"\"
{text}
\"\"\"

Return your JSON analysis now.
"""


def build_attack_messages(
    text: str, attributes: List[Attribute]
) -> List[dict]:
    """Construct the (system, user) message pair for the attack LLM."""
    return [
        {
            "role": "system",
            "content": build_attack_system_prompt(attributes),
        },
        {
            "role": "user",
            "content": ATTACK_USER_TEMPLATE.format(text=text),
        },
    ]


__all__ = [
    "ANONYMIZATION_SYSTEM_PROMPT",
    "ANONYMIZATION_USER_TEMPLATE",
    "build_anonymization_messages",
    "build_attack_system_prompt",
    "ATTACK_USER_TEMPLATE",
    "build_attack_messages",
]

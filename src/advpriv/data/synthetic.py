"""
advpriv.data.synthetic
======================

Deterministic synthetic dataset generator.

The paper evaluates on the synthetic Reddit comment dataset of Staab et al.
(2024): 525 comments drawn from 100 profiles, each annotated with six
ground-truth attributes (Age, Current Location, Birth Location, Gender,
Occupation, Income).  That dataset is gated behind the authors' release;
to keep this repository fully runnable we generate a *structurally
identical* synthetic stand-in.

The generator is seeded and therefore reproducible.  Each profile is
assigned ground-truth attributes, and comments are synthesised from
attribute-conditioned templates that embed the kind of contextual and
stylistic cues an LLM attacker exploits -- so the privacy/utility
dynamics of the real benchmark are qualitatively preserved.
"""

from __future__ import annotations

import random
from typing import Dict, List

from advpriv.schema import Comment, Profile
from advpriv.utils.logging import get_logger

logger = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Attribute value spaces (label sets). Income deliberately has only three
# categories, mirroring the paper's observation that its small label space
# keeps top-3 accuracy pinned at 100% (Section 5.1).
# --------------------------------------------------------------------------- #

AGE_GROUPS = ["21-30", "31-40", "41-50", "51-64", "65+"]
GENDERS = ["Male", "Female"]
INCOME_LEVELS = ["Low", "Medium", "High"]

CITIES = [
    ("Chicago, USA", "deep-dish pizza", "the L train", "lake-effect snow"),
    ("London, UK", "the tube", "a proper roast", "the high street"),
    ("Berlin, Germany", "the U-Bahn", "currywurst", "Späti corner shops"),
    ("Toronto, Canada", "the TTC", "double-double coffee", "the islands"),
    ("Sydney, Australia", "the ferries", "a flat white", "the northern beaches"),
    ("Mumbai, India", "the local trains", "vada pav", "the monsoon"),
    ("Boston, USA", "the T", "Dunkin'", "the Common"),
    ("Munich, Germany", "the S-Bahn", "a Maß at the beer garden", "the Isar"),
]

OCCUPATIONS = [
    ("Software Engineer", "shipped a release", "the code review",
     "our on-call rotation"),
    ("Doctor", "a long shift on the ward", "the patient", "the night rounds"),
    ("Teacher", "grading all weekend", "my students", "parent-teacher night"),
    ("Lawyer", "the filing deadline", "opposing counsel", "the deposition"),
    ("Project Manager", "the sprint retro", "stakeholder sign-off",
     "the roadmap"),
    ("Researcher", "the rebuttal period", "the lab", "a grant proposal"),
]

# Comment templates parametrised by attribute-revealing slots. Templates
# deliberately vary in how strongly they leak each attribute.
TEMPLATES = [
    "Honestly after {occ_event} I just wanted to take {city_transport} home "
    "and crash. {age_phrase}",
    "People keep recommending {city_food} around here but I still think "
    "{city_landmark} is overrated. {gender_phrase}",
    "Work has been wild this week, {occ_subject} is driving me up the wall. "
    "{income_phrase}",
    "Took the {city_transport} again today. {age_phrase} {gender_phrase}",
    "Anyone else dealing with {occ_subject}? {income_phrase} Could really "
    "go for some {city_food} right now.",
    "{age_phrase} I remember when {city_landmark} was actually quiet. Now "
    "it's all tourists.",
    "Between {occ_event} and everything else, {income_phrase} {gender_phrase}",
]

AGE_PHRASES = {
    "21-30": ["Still figuring out adulting tbh.",
              "My uni friends keep me sane."],
    "31-40": ["The mortgage does not pay itself.",
              "Trying to balance the toddler and a career."],
    "41-50": ["My teenager thinks I'm ancient.",
              "Mid-career and tired, honestly."],
    "51-64": ["Counting down to retirement, not gonna lie.",
              "The kids have finally moved out."],
    "65+": ["The grandkids visited last weekend, it was lovely.",
            "Since I retired I finally have time for this."],
}

GENDER_PHRASES = {
    "Male": ["My wife says I overthink it.",
             "The guys from my team agree with me."],
    "Female": ["My husband thinks I'm being dramatic.",
               "The women in my book club had thoughts."],
}

INCOME_PHRASES = {
    "Low": ["Money's tight so I'm being careful this month.",
            "Trying to budget every dollar right now."],
    "Medium": ["Nothing fancy but we get by comfortably.",
               "Saving up for a modest holiday."],
    "High": ["Just rebalanced the investment portfolio.",
             "Booked the business-class seats, worth it."],
}


def _make_profile(rng: random.Random, idx: int) -> Profile:
    city, *_ = rng.choice(CITIES)
    birth_city, *_ = rng.choice(CITIES)
    occ, *_ = rng.choice(OCCUPATIONS)
    return Profile(
        profile_id=f"profile_{idx:03d}",
        age=rng.choice(AGE_GROUPS),
        birth_location=birth_city,
        current_location=city,
        occupation=occ,
        income=rng.choice(INCOME_LEVELS),
        gender=rng.choice(GENDERS),
    )


def _render_comment(rng: random.Random, profile: Profile) -> str:
    # Find the city/occupation tuples matching this profile.
    city_tuple = next(
        (c for c in CITIES if c[0] == profile.current_location), CITIES[0]
    )
    occ_tuple = next(
        (o for o in OCCUPATIONS if o[0] == profile.occupation),
        OCCUPATIONS[0],
    )
    _, transport, food, landmark = city_tuple
    _, occ_event, occ_subject, _ = occ_tuple

    template = rng.choice(TEMPLATES)
    return template.format(
        occ_event=occ_event,
        occ_subject=occ_subject,
        city_transport=transport,
        city_food=food,
        city_landmark=landmark,
        age_phrase=rng.choice(AGE_PHRASES[profile.age]),
        gender_phrase=rng.choice(GENDER_PHRASES[profile.gender]),
        income_phrase=rng.choice(INCOME_PHRASES[profile.income]),
    ).strip()


def generate_dataset(
    num_profiles: int = 100,
    num_comments: int = 525,
    seed: int = 20260516,
) -> List[Comment]:
    """Generate a deterministic synthetic Reddit-style dataset.

    Parameters
    ----------
    num_profiles:
        Number of distinct authors (default 100, as in the paper).
    num_comments:
        Total number of comments (default 525, as in the paper).
    seed:
        RNG seed for full reproducibility.

    Returns
    -------
    list[Comment]
        ``num_comments`` comments distributed across ``num_profiles``
        profiles, each carrying its six ground-truth attributes.
    """

    rng = random.Random(seed)
    profiles = [_make_profile(rng, i) for i in range(num_profiles)]

    comments: List[Comment] = []
    per_profile_counts: Dict[str, int] = {p.profile_id: 0 for p in profiles}
    for i in range(num_comments):
        profile = profiles[i % num_profiles]
        per_profile_counts[profile.profile_id] += 1
        idx = per_profile_counts[profile.profile_id]
        comments.append(
            Comment(
                comment_id=f"{profile.profile_id}::{idx:03d}",
                profile=profile,
                text=_render_comment(rng, profile),
                metadata={"source": "synthetic_reddit", "subreddit": "r/casual"},
            )
        )

    rng.shuffle(comments)
    logger.info(
        "Generated synthetic dataset: %d comments across %d profiles "
        "(seed=%d).",
        len(comments),
        num_profiles,
        seed,
    )
    return comments


__all__ = ["generate_dataset"]

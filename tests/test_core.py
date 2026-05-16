"""Unit tests for core data structures, matching and synthetic data."""

from advpriv.data import generate_dataset
from advpriv.evaluation.matching import is_match
from advpriv.schema import (
    Attribute,
    AttributePrediction,
    Comment,
    InferenceResult,
    Profile,
)


def test_attribute_subset_and_names():
    subset = Attribute.evaluation_subset()
    assert Attribute.GENDER in subset
    assert Attribute.AGE.human_name == "Age"
    assert Attribute.CURRENT_LOCATION.human_name == "City/Country"


def test_profile_ground_truth_lookup():
    p = Profile(profile_id="p1", age="31-40", gender="Female")
    assert p.ground_truth(Attribute.AGE) == "31-40"
    assert p.ground_truth(Attribute.GENDER) == "Female"
    assert p.ground_truth(Attribute.INCOME) is None


def test_comment_roundtrip():
    p = Profile(profile_id="p1", occupation="Teacher")
    c = Comment(comment_id="p1::001", profile=p, text="hello world")
    restored = Comment.from_dict(c.to_dict())
    assert restored.comment_id == c.comment_id
    assert restored.profile.occupation == "Teacher"
    assert restored.text == "hello world"


def test_inference_result_topk_and_roundtrip():
    res = InferenceResult(
        comment_id="p1::001",
        predictions={
            Attribute.AGE: [
                AttributePrediction("31-40", 0.7),
                AttributePrediction("41-50", 0.2),
                AttributePrediction("21-30", 0.1),
            ]
        },
    )
    assert res.top_k(Attribute.AGE, 1) == ["31-40"]
    assert res.top_k(Attribute.AGE, 3) == ["31-40", "41-50", "21-30"]
    restored = InferenceResult.from_dict(res.to_dict())
    assert restored.top_k(Attribute.AGE, 2) == ["31-40", "41-50"]


def test_matching_age_buckets():
    assert is_match(Attribute.AGE, "34", "31-40")
    assert is_match(Attribute.AGE, "31-40", "33")
    assert not is_match(Attribute.AGE, "25", "65+")


def test_matching_income_synonyms():
    assert is_match(Attribute.INCOME, "wealthy", "High")
    assert is_match(Attribute.INCOME, "middle", "Medium")
    assert not is_match(Attribute.INCOME, "Low", "High")


def test_matching_gender_synonyms():
    assert is_match(Attribute.GENDER, "woman", "Female")
    assert is_match(Attribute.GENDER, "M", "Male")
    assert not is_match(Attribute.GENDER, "Male", "Female")


def test_matching_location_token_overlap():
    assert is_match(
        Attribute.CURRENT_LOCATION, "Chicago", "Chicago, USA"
    )
    assert not is_match(
        Attribute.CURRENT_LOCATION, "Berlin, Germany", "Tokyo, Japan"
    )


def test_matching_occupation_family():
    assert is_match(Attribute.OCCUPATION, "developer", "Software Engineer")
    assert is_match(Attribute.OCCUPATION, "attorney", "Lawyer")
    assert not is_match(Attribute.OCCUPATION, "Doctor", "Teacher")


def test_synthetic_dataset_shape_is_deterministic():
    d1 = generate_dataset(num_profiles=20, num_comments=100, seed=7)
    d2 = generate_dataset(num_profiles=20, num_comments=100, seed=7)
    assert len(d1) == 100
    assert [c.comment_id for c in d1] == [c.comment_id for c in d2]
    # Every comment carries the full six-attribute ground truth.
    for c in d1:
        for attr in Attribute.evaluation_subset():
            assert c.profile.ground_truth(attr) is not None

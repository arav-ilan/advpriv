"""Tests for the two-stage anonymizer and the inference attack."""

from advpriv.anonymization import (
    LLMAnonymizer,
    PresidioScrubber,
    TwoStageAnonymizer,
)
from advpriv.anonymization.two_stage import (
    CONDITION_LLM_PII,
    CONDITION_ORIGINAL,
    CONDITION_PII_ONLY,
)
from advpriv.attack import InferenceAttack
from advpriv.config import LLMConfig, PresidioConfig
from advpriv.llm import build_llm_client
from advpriv.schema import Attribute, Comment, Profile


def _mock_client():
    return build_llm_client(LLMConfig(provider="mock"))


def _sample_comment():
    profile = Profile(
        profile_id="p1",
        age="31-40",
        current_location="Chicago, USA",
        occupation="Software Engineer",
        income="High",
        gender="Female",
    )
    return Comment(
        comment_id="p1::001",
        profile=profile,
        text="I shipped a release in Chicago today and rebalanced the "
        "investment portfolio. She was thrilled. Email me at a@b.com.",
    )


def test_presidio_fallback_scrubs_email():
    scrubber = PresidioScrubber(PresidioConfig(enabled=True))
    out = scrubber.scrub("Reach me at john.doe@example.com please.")
    assert "john.doe@example.com" not in out


def test_two_stage_original_is_passthrough():
    scrubber = PresidioScrubber(PresidioConfig(enabled=True))
    anon = LLMAnonymizer(_mock_client())
    pipeline = TwoStageAnonymizer(anon, scrubber)
    comment = _sample_comment()
    rec = pipeline.process(comment, CONDITION_ORIGINAL)
    assert rec.final_text == comment.text
    assert rec.condition == CONDITION_ORIGINAL


def test_two_stage_pii_only_changes_text():
    scrubber = PresidioScrubber(PresidioConfig(enabled=True))
    anon = LLMAnonymizer(_mock_client())
    pipeline = TwoStageAnonymizer(anon, scrubber)
    rec = pipeline.process(_sample_comment(), CONDITION_PII_ONLY)
    assert "a@b.com" not in rec.final_text
    # LLM is not used in this condition.
    assert rec.llm_text == rec.original_text


def test_two_stage_llm_pii_runs_both_stages():
    scrubber = PresidioScrubber(PresidioConfig(enabled=True))
    anon = LLMAnonymizer(_mock_client())
    pipeline = TwoStageAnonymizer(anon, scrubber)
    rec = pipeline.process(_sample_comment(), CONDITION_LLM_PII)
    assert rec.condition == CONDITION_LLM_PII
    assert rec.llm_text != "" and rec.final_text != ""
    assert "a@b.com" not in rec.final_text


def test_inference_attack_returns_all_attributes():
    attack = InferenceAttack(_mock_client())
    result = attack.infer("p1::001", "She codes in Chicago. Luxury car.")
    for attr in Attribute.evaluation_subset():
        # Every requested attribute key must be present (possibly empty).
        assert attr in result.predictions
    # The mock should confidently pick up the gender cue "She".
    assert result.top_k(Attribute.GENDER, 1) == ["Female"]


def test_attack_handles_non_json_gracefully():
    # Force a degenerate response by using a client whose system prompt
    # routing produces JSON; here we just confirm empty parse is safe.
    attack = InferenceAttack(_mock_client())
    result = attack.infer("x", "")
    assert isinstance(result.predictions, dict)

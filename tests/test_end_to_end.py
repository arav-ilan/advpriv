"""End-to-end integration test of the full pipeline (offline/mock)."""

import os
import tempfile

from advpriv.config import (
    DatasetConfig,
    EvaluationConfig,
    LLMConfig,
    PipelineConfig,
    PresidioConfig,
)
from advpriv.pipeline import AnonymizationPipeline


def _tiny_config(tmpdir: str) -> PipelineConfig:
    return PipelineConfig(
        experiment_name="test-run",
        output_dir=os.path.join(tmpdir, "results"),
        cache_dir=os.path.join(tmpdir, "cache"),
        seed=1,
        attack_llm=LLMConfig(provider="mock"),
        anonymization_llm=LLMConfig(provider="mock"),
        presidio=PresidioConfig(enabled=True),
        dataset=DatasetConfig(
            loader="synthetic",
            num_profiles=10,
            num_comments=24,
            random_seed=1,
        ),
        evaluation=EvaluationConfig(
            conditions=["original", "pii_only", "llm_pii"],
            top_k=[1, 3],
            make_figures=False,
        ),
    )


def test_pipeline_runs_end_to_end_and_writes_artefacts():
    with tempfile.TemporaryDirectory() as tmp:
        config = _tiny_config(tmp)
        pipeline = AnonymizationPipeline(config)
        result = pipeline.run(limit=24)

        # Three conditions scored.
        assert len(result.condition_scores) == 3
        conditions = {s.condition for s in result.condition_scores}
        assert conditions == {"original", "pii_only", "llm_pii"}

        # Table includes an Overall row plus one row per attribute.
        attrs = config.evaluation.attributes
        assert len(result.table_rows) == len(attrs) + 1
        assert result.table_rows[-1]["attribute"] == "Overall"

        # Artefacts on disk.
        art = result.artefact_dir
        assert os.path.exists(os.path.join(art, "manifest.json"))
        assert os.path.exists(
            os.path.join(art, "tables", "table1_inference_accuracy.csv")
        )
        for cond in ("original", "pii_only", "llm_pii"):
            assert os.path.exists(
                os.path.join(art, cond, "anonymization.jsonl")
            )
            assert os.path.exists(
                os.path.join(art, cond, "predictions.jsonl")
            )


def test_defense_does_not_increase_accuracy_overall():
    """Sanity check: LLM+PII should not be worse than Original overall.

    This is a directional invariant (the paper's central claim), not an
    exact-number check -- the mock backend produces illustrative, not
    paper-grade, magnitudes.
    """
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = AnonymizationPipeline(_tiny_config(tmp))
        result = pipeline.run()
        by_cond = {s.condition: s for s in result.condition_scores}
        orig = by_cond["original"].overall_accuracy(1)
        defended = by_cond["llm_pii"].overall_accuracy(1)
        assert defended <= orig + 1e-9

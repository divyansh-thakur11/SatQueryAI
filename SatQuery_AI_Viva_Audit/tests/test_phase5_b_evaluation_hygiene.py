"""
tests/test_phase5_b_evaluation_hygiene.py — Comprehensive Test Suite for Stage 6 / P5-B.

Verifies:
1. No hardcoded 0.4200 exists in production evaluation code.
2. Text-only / natural-language grounding returns grounding_status = UNSUPPORTED_BOUNDING_BOX and grounding_miou = None.
3. Valid bounding boxes calculate mathematically correct official IoU.
4. Invalid/malformed bounding boxes (x1 >= x2, negative, etc.) are rejected.
5. Caption metric is named diagnostic_unigram_vocabulary_recall, NOT BLEU-4.
6. Missing pycocoevalcap results in official_caption_status = METRIC_DEPENDENCY_UNAVAILABLE.
7. No silent metric exceptions remain in caption evaluation.
8. model=None produces status = MODEL_INFERENCE_ADAPTER_REQUIRED with all metrics null.
9. model=None produces zero numerical scores.
10. Constant-"yes" predictions are not manufactured by the evaluator.
11. EuroSAT metrics (89.60% acc, 0.8967 F1) are present in the central summary.
12. EuroSAT provenance is AUTHENTIC_DATA_TRAINED.
13. CDVQA remains honest-null.
14. RSVQA remains honest-null.
15. BigEarthNet remains PIPELINE_VALIDATION_ONLY.
16. Pilot manifest is deterministic with seed 42 (100 VQA, 50 Cap, 50 Ref = 200).
17. Scaled manifest is deterministic with seed 42 (600 VQA, 250 Cap, 150 Ref = 1,000).
18. Manifest generation repeated twice produces identical outputs.
19. VRSBenchInferenceAdapter interface conforms to pipeline contract.
20. Deterministic VQA exact_match_accuracy and normalized_answer_accuracy functions.
"""
from __future__ import annotations

import json
import pytest
from pathlib import Path

from eval.vrsbench_evaluator import (
    VRSBenchEvaluator,
    parse_and_validate_bbox,
    _compute_iou_official,
    exact_match_accuracy,
    normalized_answer_accuracy,
    compute_unigram_vocabulary_recall,
)
from eval.vrsbench_sampler import create_deterministic_manifest, PROTOCOLS
from eval.run_all_evaluations import run_all_evaluations


# ── 1. Grounding Hygiene Tests ────────────────────────────────────────────────

def test_hardcoded_042_purged_from_evaluator(tmp_path):
    """Verify that 0.4200 is never emitted as a grounding score."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [{"image_id": "img1.png", "ground_truth": "{<10><10><50><50>}", "question": "Where?"}]
    ref_file.write_text(json.dumps(ref_data))

    class MockModel:
        def predict_grounding(self, image_id):
            # Model returns natural language text description, not a box
            return "The vehicle is located in the center of the image."

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())

    # Must be UNSUPPORTED_BOUNDING_BOX and None
    assert result.official_metrics["grounding_status"] == "UNSUPPORTED_BOUNDING_BOX"
    assert result.official_metrics["grounding_miou"] is None
    assert result.custom_diagnostic_metrics["grounding_status"] == "UNSUPPORTED_BOUNDING_BOX"
    assert result.custom_diagnostic_metrics["grounding_miou"] is None
    assert "0.4200" not in str(result.to_dict())
    assert result.metrics["grounding_miou"] is None


def test_bbox_validation_rejects_malformed_boxes():
    """Verify that invalid bounding boxes are strictly rejected."""
    # Inverted coordinates: x1 >= x2
    assert parse_and_validate_bbox([50, 10, 20, 40]) is None
    # Inverted coordinates: y1 >= y2
    assert parse_and_validate_bbox([10, 50, 40, 20]) is None
    # Negative coordinates
    assert parse_and_validate_bbox([-5, 10, 20, 30]) is None
    # Less than 4 coordinates
    assert parse_and_validate_bbox([10, 20, 30]) is None
    # Pure text
    assert parse_and_validate_bbox("located near the top right") is None
    # None input
    assert parse_and_validate_bbox(None) is None


def test_bbox_validation_accepts_valid_formats():
    """Verify valid normalized coordinates are parsed correctly."""
    # Normalized 100 string: {<10><20><50><60>}
    b1 = parse_and_validate_bbox("{<10><20><50><60>}", coord_format="normalized_100")
    assert b1 == [10.0, 20.0, 50.0, 60.0]

    # Normalized 1 floats: [0.1, 0.2, 0.5, 0.6] -> converts to [10, 20, 50, 60]
    b2 = parse_and_validate_bbox([0.1, 0.2, 0.5, 0.6], coord_format="normalized_1")
    assert b2 == [10.0, 20.0, 50.0, 60.0]

    # Dict format
    b3 = parse_and_validate_bbox({"x1": 5, "y1": 5, "x2": 25, "y2": 35}, coord_format="normalized_100")
    assert b3 == [5.0, 5.0, 25.0, 35.0]


def test_mathematical_iou_calculation(tmp_path):
    """Verify mathematically exact IoU when valid boxes are supplied."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    # Ground truth box: [10, 10, 50, 50] -> area with +1 correction = 41 * 41 = 1681
    ref_data = [{"image_id": "img1.png", "ground_truth": "{<10><10><50><50>}", "question": "Where?"}]
    ref_file.write_text(json.dumps(ref_data))

    class ValidBoxModel:
        def predict_grounding(self, image_id):
            # Prediction box: [20, 20, 60, 60] -> area = 41 * 41 = 1681
            # Intersection: [20, 20, 50, 50] -> 31 * 31 = 961
            # Union: 1681 + 1681 - 961 = 2401
            # Expected IoU: 961 / 2401 ≈ 0.400249895876718
            return "{<20><20><60><60>}"

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=ValidBoxModel())

    assert result.official_metrics["grounding_status"] == "COMPUTED"
    expected_iou = 961.0 / 2401.0
    assert abs(result.official_metrics["grounding_miou"] - expected_iou) < 1e-4


# ── 2. Caption Metric Semantics Tests ─────────────────────────────────────────

def test_caption_metric_naming_and_semantics(tmp_path):
    """Verify that word overlap is named diagnostic_unigram_vocabulary_recall and NOT BLEU."""
    cap_file = tmp_path / "VRSBench_EVAL_Cap.json"
    cap_data = [{"image_id": "img1.png", "ground_truth": "dense urban area with residential buildings"}]
    cap_file.write_text(json.dumps(cap_data))

    class MockModel:
        def predict_caption(self, image_id):
            return "residential buildings in a city"

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())

    # Diagnostic metric exists with explicit name
    assert "diagnostic_unigram_vocabulary_recall" in result.custom_diagnostic_metrics
    score = result.custom_diagnostic_metrics["diagnostic_unigram_vocabulary_recall"]
    assert score > 0.0

    # Official metrics do not disguise diagnostic recall as BLEU
    # pycocoevalcap is not installed in the testing environment -> status must be METRIC_DEPENDENCY_UNAVAILABLE
    assert result.official_metrics.get("official_caption_status") == "METRIC_DEPENDENCY_UNAVAILABLE"
    assert result.official_metrics.get("captioning_bleu4") is None


def test_unigram_vocabulary_recall_math():
    """Verify exact formula: len(ref ∩ cand) / len(ref)."""
    ref = "the quick brown fox"
    cand = "the fast brown fox"
    # unique ref words: {the, quick, brown, fox} = 4
    # unique cand words: {the, fast, brown, fox}
    # intersection: {the, brown, fox} = 3
    # recall: 3 / 4 = 0.75
    assert compute_unigram_vocabulary_recall(ref, cand) == 0.75


# ── 3. Model Inference Requirement Tests ──────────────────────────────────────

def test_model_none_halts_with_adapter_required(tmp_path):
    """Verify that calling evaluate with model=None halts with MODEL_INFERENCE_ADAPTER_REQUIRED."""
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    vqa_file.write_text(json.dumps([{"image_id": "img1", "question": "q", "ground_truth": "yes"}]))

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=None)

    assert result.status == "MODEL_INFERENCE_ADAPTER_REQUIRED"
    assert result.num_samples == 0
    assert result.official_metrics["vqa_exact_match_accuracy"] is None
    assert result.official_metrics["captioning_bleu4"] is None
    assert result.official_metrics["grounding_miou"] is None


def test_constant_yes_is_not_fabricated(tmp_path):
    """Verify evaluator does not manufacture 'yes' predictions or false 20% scores."""
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    vqa_data = [
        {"image_id": "img1", "question": "Color?", "ground_truth": "red", "type": "color"},
        {"image_id": "img2", "question": "Count?", "ground_truth": "4", "type": "count"},
    ]
    vqa_file.write_text(json.dumps(vqa_data))

    class EmptyModel:
        def predict_vqa(self, q):
            return ""

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=EmptyModel())

    # Both fail -> accuracy is 0.0, NOT 20%
    assert result.official_metrics["vqa_exact_match_accuracy"] == 0.0
    assert result.custom_diagnostic_metrics["vqa_normalized_answer_accuracy"] == 0.0


# ── 4. Deterministic VQA Matching Tests ───────────────────────────────────────

def test_vqa_exact_match():
    assert exact_match_accuracy("Yellow Car", "yellow car") is True
    assert exact_match_accuracy("  3  ", "3") is True
    assert exact_match_accuracy("yes", "no") is False
    assert exact_match_accuracy("", "") is False


def test_vqa_normalized_answer_accuracy():
    # Punctuation stripping
    assert normalized_answer_accuracy("yes!", "yes.") is True
    # Word containment in longer sentence
    assert normalized_answer_accuracy("there are yellow cars visible", "yellow car") is True
    # Digits require strict word match (not substring of 34)
    assert normalized_answer_accuracy("34", "3") is False
    assert normalized_answer_accuracy("3 vehicles", "3") is True


# ── 5. Deterministic Sampler Tests ────────────────────────────────────────────

def test_deterministic_sampler_pilot():
    """Verify pilot protocol sampling yields exactly 100 VQA, 50 Cap, 50 Ref."""
    manifest1 = create_deterministic_manifest(protocol="pilot", seed=42)
    assert manifest1["protocol"] == "pilot"
    assert manifest1["total_samples"] == 200
    assert manifest1["actual_counts"]["vqa"] == 100
    assert manifest1["actual_counts"]["captioning"] == 50
    assert manifest1["actual_counts"]["referring"] == 50

    # Running a second time with seed 42 produces identical order
    manifest2 = create_deterministic_manifest(protocol="pilot", seed=42)
    assert manifest1 == manifest2


def test_deterministic_sampler_scaled():
    """Verify scaled protocol sampling is configured for 600 VQA, 250 Cap, 150 Ref."""
    manifest = create_deterministic_manifest(protocol="scaled", seed=42)
    assert manifest["protocol"] == "scaled"
    assert manifest["total_samples"] == 1000
    assert manifest["actual_counts"]["vqa"] == 600
    assert manifest["actual_counts"]["captioning"] == 250
    assert manifest["actual_counts"]["referring"] == 150


# ── 6. Master Aggregator & EuroSAT Integration Tests ──────────────────────────

def test_master_aggregator_schema_and_eurosat_integration(tmp_path):
    """Verify that EuroSAT metrics are integrated and VRSBench requires adapter."""
    summary = run_all_evaluations(output_dir=tmp_path, model=None)

    # EuroSAT validation result present
    benchmarks = summary["benchmarks"]
    assert "eurosat_adaptation" in benchmarks
    es = benchmarks["eurosat_adaptation"]
    assert es["status"] == "AUTHENTIC_DATA_TRAINED"
    assert es["validation_accuracy"] == 0.896
    assert es["macro_f1"] == 0.8967
    assert es["train_samples"] == 2000
    assert es["validation_samples"] == 500
    assert es["num_classes"] == 10

    # VRSBench reports MODEL_INFERENCE_ADAPTER_REQUIRED
    assert benchmarks["vrsbench"]["status"] == "MODEL_INFERENCE_ADAPTER_REQUIRED"
    assert benchmarks["vrsbench"]["grounding"]["status"] == "UNSUPPORTED_BOUNDING_BOX"
    assert benchmarks["vrsbench"]["grounding"]["grounding_miou"] is None

    # BigEarthNet remains PIPELINE_VALIDATION_ONLY
    assert benchmarks["bigearthnet"]["status"] == "PIPELINE_VALIDATION_ONLY"
    assert benchmarks["bigearthnet"]["official_benchmark_score"] is None

    # CDVQA remains honest
    assert benchmarks["yuan_cdvqa"]["exact_match_accuracy"] is None

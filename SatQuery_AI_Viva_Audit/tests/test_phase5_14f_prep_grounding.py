"""
tests/test_phase5_14f_prep_grounding.py

Tests for the official VRSBench grounding protocol (Phase 5.14F-PREP).

Source of truth: lx709/VRSBench eval_fianl/eval_utils.py + compute_metrics.ipynb

Official protocol:
- ground_truth field: "{<x1><y1><x2><y2>}" string format
- Parse with re.findall(r'\\d+', ...) -> list of ints
- computeIoU with +1 pixel correction on all dimensions
- unique_check = [1, 0] -> include all items
- Thresholds: [0.5, 0.7]
"""
import json
import math
import pytest
from pathlib import Path
from eval.vrsbench_evaluator import _parse_vrsbench_bbox, _compute_iou_official, VRSBenchEvaluator


# --- Tests for _parse_vrsbench_bbox ---

def test_parse_standard_format():
    """Standard {<x1><y1><x2><y2>} string parses to [x1,y1,x2,y2]."""
    result = _parse_vrsbench_bbox("{<10><20><50><80>}")
    assert result == [10, 20, 50, 80]

def test_parse_boundary_values():
    """Boundary values {<0><0><100><100>} parse correctly."""
    result = _parse_vrsbench_bbox("{<0><0><100><100>}")
    assert result == [0, 0, 100, 100]

def test_parse_sample_real_annotation():
    """Reproduce real VRSBench sample: {<25><40><33><60>}."""
    result = _parse_vrsbench_bbox("{<25><40><33><60>}")
    assert result == [25, 40, 33, 60]

def test_parse_invalid_no_numbers():
    """Invalid string with no numbers returns None."""
    result = _parse_vrsbench_bbox("no numbers here")
    assert result is None

def test_parse_invalid_too_few_numbers():
    """String with fewer than 4 numbers returns None."""
    result = _parse_vrsbench_bbox("{<10><20>}")
    assert result is None

def test_parse_empty_string():
    """Empty string returns None."""
    result = _parse_vrsbench_bbox("")
    assert result is None

def test_parse_takes_first_four():
    """Only first four numbers are used if more are present."""
    result = _parse_vrsbench_bbox("{<10><20><50><80><999>}")
    assert result == [10, 20, 50, 80]


# --- Tests for _compute_iou_official ---

def test_iou_identical_boxes():
    """Identical boxes must have IoU = 1.0 (within float tolerance)."""
    # [10, 10, 50, 50]: area = 41*41 = 1681
    # intersection = 1681, union = 1681
    iou = _compute_iou_official([10, 10, 50, 50], [10, 10, 50, 50])
    assert abs(iou - 1.0) < 1e-9

def test_iou_no_overlap():
    """Non-overlapping boxes must have IoU = 0."""
    # box1: [0,0,10,10], box2: [20,20,30,30] -> no overlap
    iou = _compute_iou_official([0, 0, 10, 10], [20, 20, 30, 30])
    assert iou == 0.0

def test_iou_partial_overlap():
    """Partial overlap case from real data."""
    # gt: [0,0,100,100] (normalized 0-100, full image)
    # pred: [50,50,100,100] (bottom-right quadrant)
    # intersection: [50,50,100,100] = 51*51 = 2601
    # area1 = 101*101 = 10201
    # area2 = 51*51 = 2601
    # union = 10201 + 2601 - 2601 = 10201
    # iou = 2601/10201 ≈ 0.2550
    iou = _compute_iou_official([0, 0, 100, 100], [50, 50, 100, 100])
    expected = 2601 / 10201
    assert abs(iou - expected) < 1e-6

def test_iou_pixel_correction_applied():
    """Verify +1 pixel correction is applied (not just width*height)."""
    # A single-pixel box: [5,5,5,5]
    # With +1 correction: area = 1*1 = 1, not (5-5)*(5-5) = 0
    iou = _compute_iou_official([5, 5, 5, 5], [5, 5, 5, 5])
    assert iou == 1.0, "Single-pixel identical boxes should have IoU=1 with +1 correction"

def test_iou_acc_at_05_threshold():
    """IoU >= 0.5 check should classify correctly."""
    # Identical boxes -> iou=1.0, counts for Acc@0.5
    assert _compute_iou_official([10, 10, 50, 50], [10, 10, 50, 50]) >= 0.5

def test_iou_acc_at_07_threshold():
    """IoU >= 0.7 check for identical boxes."""
    assert _compute_iou_official([10, 10, 50, 50], [10, 10, 50, 50]) >= 0.7

def test_iou_below_05_threshold():
    """Very small overlap should be below Acc@0.5."""
    # gt: [0,0,100,100], pred: [90,90,100,100]
    # intersection: [90,90,100,100] = 11*11 = 121
    # area1 = 101*101 = 10201, area2 = 11*11 = 121
    # union = 10201 + 121 - 121 = 10201
    # iou = 121/10201 ≈ 0.0119
    iou = _compute_iou_official([0, 0, 100, 100], [90, 90, 100, 100])
    assert iou < 0.5

def test_iou_representative_vrsbench_annotation():
    """Reproduce a real VRSBench annotation: {<25><40><33><60>}."""
    gt = _parse_vrsbench_bbox("{<25><40><33><60>}")
    pred = _parse_vrsbench_bbox("{<25><40><33><60>}")  # perfect match
    iou = _compute_iou_official(gt, pred)
    assert abs(iou - 1.0) < 1e-9


# --- Integration tests via VRSBenchEvaluator ---

class MockGroundingModel:
    """Returns predictions in the official {<x1><y1><x2><y2>} string format."""
    def __init__(self, responses: dict):
        self.responses = responses
    def predict_grounding(self, image_id):
        return self.responses.get(image_id, "")


def test_evaluator_grounding_perfect_match(tmp_path):
    """Perfect string prediction gives IoU 1.0 for all items."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [
        {"image_id": "img1.png", "question": "q", "ground_truth": "{<10><20><50><80>}", "unique": True},
        {"image_id": "img2.png", "question": "q", "ground_truth": "{<0><0><100><100>}", "unique": False},
    ]
    ref_file.write_text(json.dumps(ref_data))

    model = MockGroundingModel({
        "img1.png": "{<10><20><50><80>}",
        "img2.png": "{<0><0><100><100>}",
    })

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=model)

    assert abs(result.official_metrics["grounding_miou"] - 1.0) < 1e-6
    assert abs(result.official_metrics["grounding_accuracy_0.5"] - 1.0) < 1e-6
    assert abs(result.official_metrics["grounding_accuracy_0.7"] - 1.0) < 1e-6


def test_evaluator_grounding_no_overlap(tmp_path):
    """Non-overlapping prediction gives IoU 0 for all items."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [
        {"image_id": "img1.png", "question": "q", "ground_truth": "{<0><0><10><10>}", "unique": True},
    ]
    ref_file.write_text(json.dumps(ref_data))

    model = MockGroundingModel({"img1.png": "{<20><20><30><30>}"})

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=model)

    assert result.official_metrics["grounding_miou"] == 0.0
    assert result.official_metrics["grounding_accuracy_0.5"] == 0.0
    assert result.official_metrics["grounding_accuracy_0.7"] == 0.0


def test_evaluator_grounding_mixed_acc(tmp_path):
    """Mix of perfect and no-overlap gives acc@0.5=0.5, acc@0.7=0.5."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [
        {"image_id": "perfect.png", "ground_truth": "{<10><10><50><50>}", "question": "q"},
        {"image_id": "miss.png",    "ground_truth": "{<0><0><10><10>}",   "question": "q"},
    ]
    ref_file.write_text(json.dumps(ref_data))

    model = MockGroundingModel({
        "perfect.png": "{<10><10><50><50>}",
        "miss.png": "{<80><80><100><100>}",
    })

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=model)

    assert abs(result.official_metrics["grounding_accuracy_0.5"] - 0.5) < 1e-6
    assert abs(result.official_metrics["grounding_accuracy_0.7"] - 0.5) < 1e-6


def test_evaluator_grounding_malformed_gt_counted(tmp_path):
    """Malformed ground_truth (no bbox numbers) scores 0.0 for that item."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [
        {"image_id": "ok.png",  "ground_truth": "{<10><10><50><50>}", "question": "q"},
        {"image_id": "bad.png", "ground_truth": "invalid no bbox",    "question": "q"},
    ]
    ref_file.write_text(json.dumps(ref_data))

    model = MockGroundingModel({
        "ok.png":  "{<10><10><50><50>}",
        "bad.png": "{<10><10><50><50>}",
    })

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=model)

    assert result.custom_diagnostic_metrics["grounding_skipped_malformed_gt"] == 1
    # 2 items total: 1 perfect (1.0) + 1 malformed (0.0) -> mean = 0.5
    assert abs(result.official_metrics["grounding_miou"] - 0.5) < 1e-6


def test_evaluator_grounding_missing_prediction_scores_zero(tmp_path):
    """Missing model prediction scores 0.0."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [
        {"image_id": "img1.png", "ground_truth": "{<10><10><50><50>}", "question": "q"},
    ]
    ref_file.write_text(json.dumps(ref_data))

    model = MockGroundingModel({})  # No predictions

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=model)

    assert result.official_metrics["grounding_miou"] == 0.0
    assert result.custom_diagnostic_metrics["grounding_skipped_malformed_pred"] == 1


def test_evaluator_grounding_list_prediction_also_works(tmp_path):
    """Prediction as a list [x1,y1,x2,y2] is also accepted."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [
        {"image_id": "img1.png", "ground_truth": "{<10><10><50><50>}", "question": "q"},
    ]
    ref_file.write_text(json.dumps(ref_data))

    class ListGroundingModel:
        def predict_grounding(self, image_id):
            return [10, 10, 50, 50]

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=ListGroundingModel())

    assert abs(result.official_metrics["grounding_miou"] - 1.0) < 1e-6


def test_evaluator_grounding_unique_and_nonunique_both_counted(tmp_path):
    """Both unique=True and unique=False items should be evaluated (unique_check=[1,0])."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [
        {"image_id": "u1.png", "ground_truth": "{<10><10><50><50>}", "unique": True,  "question": "q"},
        {"image_id": "u2.png", "ground_truth": "{<10><10><50><50>}", "unique": False, "question": "q"},
    ]
    ref_file.write_text(json.dumps(ref_data))

    model = MockGroundingModel({
        "u1.png": "{<10><10><50><50>}",
        "u2.png": "{<10><10><50><50>}",
    })

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=model)

    assert result.custom_diagnostic_metrics["grounding_samples_evaluated"] == 2
    assert abs(result.official_metrics["grounding_miou"] - 1.0) < 1e-6


def test_hardcoded_04200_is_purged(tmp_path):
    """Verify that hardcoded 0.4200 is impossible and model=None halts with MODEL_INFERENCE_ADAPTER_REQUIRED."""
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [
        {"image_id": "img1.png", "ground_truth": "{<0><0><100><100>}", "question": "q"},
    ]
    ref_file.write_text(json.dumps(ref_data))

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=None)

    assert result.status == "MODEL_INFERENCE_ADAPTER_REQUIRED"
    assert result.official_metrics.get("grounding_miou") is None
    assert result.custom_diagnostic_metrics.get("grounding_miou") is None
    assert "0.4200" not in str(result.to_dict())

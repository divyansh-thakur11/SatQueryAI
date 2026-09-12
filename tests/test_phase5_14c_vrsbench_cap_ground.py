import pytest
from pathlib import Path
import json
from eval.vrsbench_evaluator import VRSBenchEvaluator

def test_caption_multiple_references(tmp_path):
    cap_file = tmp_path / "VRSBench_EVAL_Cap.json"
    cap_data = [{"image_id": "img1", "ground_truth": "a red car. a fast car."}]
    cap_file.write_text(json.dumps(cap_data))
    
    class MockModel:
        def predict_caption(self, image_id): return "a red fast car"
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["captioning_samples_evaluated"] == 1
    # gt: a, red, car., a, fast, car. -> set(a, red, car., fast)
    # pred: a, red, fast, car -> set(a, red, fast, car)
    assert result.custom_diagnostic_metrics["custom_diagnostic_captioning_overlap_score"] > 0.0

def test_caption_missing_or_empty(tmp_path):
    cap_file = tmp_path / "VRSBench_EVAL_Cap.json"
    cap_data = [{"image_id": "img1"}] # missing
    cap_file.write_text(json.dumps(cap_data))
    
    class MockModel:
        def predict_caption(self, image_id): return ""
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["custom_diagnostic_captioning_overlap_score"] == 0.0

def test_grounding_valid_iou(tmp_path):
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    # Uses real VRSBench schema: ground_truth is a string
    ref_data = [{"image_id": "img1", "ground_truth": "{<10><10><50><50>}", "question": "q"}]
    ref_file.write_text(json.dumps(ref_data))
    
    class MockModel:
        def predict_grounding(self, image_id): return "{<20><20><60><60>}"
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    
    # Using official +1 pixel correction:
    # gt:   [10,10,50,50] -> area = 41*41 = 1681
    # pred: [20,20,60,60] -> area = 41*41 = 1681
    # intersect: [20,20,50,50] -> max(0, 50-20+1)*max(0, 50-20+1) = 31*31 = 961
    # union = 1681 + 1681 - 961 = 2401
    # IoU = 961 / 2401 ≈ 0.40025
    iou = result.custom_diagnostic_metrics["custom_diagnostic_grounding_miou_computed"]
    assert abs(iou - (961 / 2401)) < 1e-4

def test_grounding_zero_area_and_invalid(tmp_path):
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    # Single pixel gt box: {<10><10><10><10>} -> no useful area but parseable
    ref_data = [{"image_id": "img1", "ground_truth": "{<10><10><10><10>}", "question": "q"}]
    ref_file.write_text(json.dumps(ref_data))
    
    class MockModel:
        # Return a non-overlapping box so IoU stays 0
        def predict_grounding(self, image_id): return "{<50><50><60><60>}"
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["custom_diagnostic_grounding_miou_computed"] == 0.0

def test_grounding_empty_prediction(tmp_path):
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [{"image_id": "img1", "ground_truth": "{<10><10><50><50>}", "question": "q"}]
    ref_file.write_text(json.dumps(ref_data))
    
    class MockModel:
        # Return empty string -> parse fails -> skipped_malformed_pred, iou=0.0
        def predict_grounding(self, image_id): return ""
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["custom_diagnostic_grounding_miou_computed"] == 0.0
    assert result.custom_diagnostic_metrics["grounding_skipped_malformed_pred"] == 1

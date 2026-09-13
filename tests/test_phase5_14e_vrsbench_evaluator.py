import json
import pytest
from pathlib import Path
from eval.vrsbench_evaluator import VRSBenchEvaluator

class MockVQAModel:
    def __init__(self, responses):
        self.responses = responses
    def predict_vqa(self, question):
        return self.responses.get(question, "")

def test_vqa_official_logic_disabled_fallback(tmp_path):
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    
    # Cases:
    # 1. Normal substring: gt "yellow car" in pred "a yellow car is parked" -> Match
    # 2. Capitalization: gt "Yellow Car" in pred "a yellow car" -> Match
    # 3. Exact 'yes': gt "yes", pred "yes, it is" -> No match (exact match required)
    # 4. Exact 'yes' correct: gt "yes", pred "yes" -> Match
    # 5. Exact numeric '0': gt "0", pred "0 cars" -> No match
    # 6. Exact numeric '99': gt "99", pred "99" -> Match
    # 7. Semantic mismatch (needs LLM, which is disabled): gt "football", pred "soccer" -> No match
    vqa_data = [
        {"image_id": "1", "question": "q1", "ground_truth": "yellow car", "type": "object color"},
        {"image_id": "2", "question": "q2", "ground_truth": "Yellow Car", "type": "object color"},
        {"image_id": "3", "question": "q3", "ground_truth": "yes", "type": "object existence"},
        {"image_id": "4", "question": "q4", "ground_truth": "yes", "type": "object existence"},
        {"image_id": "5", "question": "q5", "ground_truth": "0", "type": "object quantity"},
        {"image_id": "6", "question": "q6", "ground_truth": "99", "type": "object quantity"},
        {"image_id": "7", "question": "q7", "ground_truth": "football", "type": "object category"}
    ]
    vqa_file.write_text(json.dumps(vqa_data))
    
    model = MockVQAModel({
        "q1": "a yellow car is parked",
        "q2": "A yellow car",
        "q3": "yes, it is",
        "q4": "Yes",
        "q5": "0 cars",
        "q6": "99",
        "q7": "soccer"
    })
    
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path, enable_llm_fallback=False)
    result = evaluator.evaluate(model=model)
    
    # Accuracies should be diagnostic because LLM fallback is disabled
    assert result.status == "OFFICIAL_VQA_PROTOCOL_IMPLEMENTED_LLM_FALLBACK_DISABLED"
    assert "vqa_accuracy" not in result.official_metrics
    assert "custom_diagnostic_vqa_accuracy" in result.custom_diagnostic_metrics
    
    # Score calculation for DIAGNOSTIC (Phase 5.14C logic):
    # 1: gt "yellow car", pred "a yellow car is parked" -> 0
    # 2: gt "yellow car", pred "a yellow car" -> 0
    # 3: gt "yes", pred "yes it is" -> 0
    # 4: gt "yes", pred "yes" -> 1
    # 5: gt "0", pred "0 cars" -> 0
    # 6: gt "99", pred "99" -> 1
    # 7: gt "football", pred "soccer" -> 0
    # Total = 2 / 7
    assert abs(result.custom_diagnostic_metrics["custom_diagnostic_vqa_accuracy"] - (2/7)) < 0.001

class MockCaptionModel:
    def __init__(self, response):
        self.response = response
    def predict_caption(self, image_id):
        return self.response

def test_caption_official_logic(tmp_path):
    cap_file = tmp_path / "VRSBench_EVAL_Cap.json"
    cap_data = [
        {"image_id": "test_001.jpg", "ground_truth": "a parking lot with several cars"}
    ]
    cap_file.write_text(json.dumps(cap_data))
    
    model = MockCaptionModel("a parking lot with several cars")
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=model)
    
    # If pycocoevalcap is installed and computed BLEU-4
    if result.official_metrics.get("captioning_bleu4") is not None and result.official_metrics["captioning_bleu4"] != "OFFICIAL_PROTOCOL_UNVERIFIED":
        assert abs(result.official_metrics["captioning_bleu4"] - 1.0) < 0.001
    else:
        assert result.official_metrics.get("official_caption_status") == "METRIC_DEPENDENCY_UNAVAILABLE"

class MockGroundingModel:
    def __init__(self, boxes):
        self.boxes = boxes
    def predict_grounding(self, image_id):
        return self.boxes.get(image_id, [])

def test_grounding_official_logic(tmp_path):
    # Uses the REAL VRSBench annotation schema: ground_truth = "{<x1><y1><x2><y2>}"
    # +1 pixel correction applies via _compute_iou_official
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"
    ref_data = [
        # exact match -> iou = 1.0
        {"image_id": "exact",    "ground_truth": "{<10><10><50><50>}", "question": "q"},
        # no overlap -> iou = 0.0
        {"image_id": "no_overlap", "ground_truth": "{<10><10><50><50>}", "question": "q"},
        # malformed gt -> scores 0.0, counted as skipped
        {"image_id": "malformed", "ground_truth": "no numbers here",   "question": "q"},
    ]
    ref_file.write_text(json.dumps(ref_data))

    class GroundingModel:
        def predict_grounding(self, image_id):
            return {
                "exact":      "{<10><10><50><50>}",  # perfect
                "no_overlap": "{<60><60><100><100>}", # no overlap
                "malformed":  "{<10><10><50><50>}",  # gt is bad, scores 0
            }.get(image_id, "")

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=GroundingModel())

    # 3 items: exact (1.0) + no_overlap (0.0) + malformed (0.0 from bad gt)
    # mean = 1.0 / 3 = 0.3333
    assert abs(result.official_metrics["grounding_miou"] - (1.0 / 3)) < 0.001
    # Only exact passes acc@0.5 and acc@0.7
    assert abs(result.official_metrics["grounding_accuracy_0.5"] - (1.0 / 3)) < 0.001
    assert abs(result.official_metrics["grounding_accuracy_0.7"] - (1.0 / 3)) < 0.001
    assert result.custom_diagnostic_metrics["grounding_skipped_malformed_gt"] == 1

import pytest
from pathlib import Path
import json
from eval.vrsbench_evaluator import VRSBenchEvaluator

def test_vqa_normal_answers(tmp_path):
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    vqa_data = [{"image_id": "img1", "question": "What?", "ground_truth": "yellow car"}]
    vqa_file.write_text(json.dumps(vqa_data))
    
    # Mock model
    class MockModel:
        def predict_vqa(self, q): return "yellow car"
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["custom_diagnostic_vqa_accuracy"] == 1.0

def test_vqa_capitalization_and_whitespace(tmp_path):
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    vqa_data = [{"image_id": "img1", "question": "What?", "ground_truth": " Yellow  Car "}]
    vqa_file.write_text(json.dumps(vqa_data))
    
    class MockModel:
        def predict_vqa(self, q): return "yellow car"
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["custom_diagnostic_vqa_accuracy"] == 1.0

def test_vqa_punctuation(tmp_path):
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    vqa_data = [{"image_id": "img1", "question": "What?", "ground_truth": "yes."}]
    vqa_file.write_text(json.dumps(vqa_data))
    
    class MockModel:
        def predict_vqa(self, q): return "yes!"
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["custom_diagnostic_vqa_accuracy"] == 1.0

def test_vqa_numeric_answers(tmp_path):
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    vqa_data = [{"image_id": "img1", "question": "How many?", "ground_truth": "5"}]
    vqa_file.write_text(json.dumps(vqa_data))
    
    class MockModel:
        def predict_vqa(self, q): return " 5 "
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["custom_diagnostic_vqa_accuracy"] == 1.0

def test_vqa_empty_prediction(tmp_path):
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    vqa_data = [{"image_id": "img1", "question": "What?", "ground_truth": "car"}]
    vqa_file.write_text(json.dumps(vqa_data))
    
    class MockModel:
        def predict_vqa(self, q): return ""
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["custom_diagnostic_vqa_accuracy"] == 0.0
    assert result.failure_analysis[0]["prediction"] == ""

def test_vqa_malformed_answers(tmp_path):
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    vqa_data = [{"image_id": "img1", "question": "What?"}] # Missing ground_truth
    vqa_file.write_text(json.dumps(vqa_data))
    
    class MockModel:
        def predict_vqa(self, q): return "car"
        
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())
    assert result.custom_diagnostic_metrics["custom_diagnostic_vqa_accuracy"] == 0.0
    assert result.failure_analysis[0]["error"] == "malformed target"

def test_vqa_missing_fields(tmp_path):
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    vqa_data = [{}] # Entirely empty
    vqa_file.write_text(json.dumps(vqa_data))
    
    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate()
    assert result.custom_diagnostic_metrics["vqa_samples_evaluated"] == 0

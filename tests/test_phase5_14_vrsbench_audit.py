import pytest
from pathlib import Path
import json
from eval.vrsbench_evaluator import VRSBenchEvaluator

def test_vrsbench_metric_labeling():
    """Verify that evaluators explicitly label diagnostic metrics as custom."""
    evaluator = VRSBenchEvaluator(dataset_dir=Path("data/benchmarks/vrsbench_non_existent"))
    result = evaluator.evaluate()
    # If the dataset doesn't exist, it shouldn't populate metrics with raw unlabelled keys.
    assert result.status == "DATASET_NOT_PRESENT"

def test_vrsbench_provenance_and_annotation_loading(tmp_path):
    """Verify that annotation loading works correctly and provenance is logged."""
    # Create mock VRSBench data
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    cap_file = tmp_path / "VRSBench_EVAL_Cap.json"
    ref_file = tmp_path / "VRSBench_EVAL_referring.json"

    vqa_data = [{"image_id": "test_001.jpg", "question": "What is yellow?", "ground_truth": "yellow car"}]
    cap_data = [{"image_id": "test_001.jpg", "ground_truth": "an aerial satellite image showing land cover and built structures"}]
    ref_data = [{"image_id": "test_001.jpg", "bbox": [10, 10, 50, 50]}]

    vqa_file.write_text(json.dumps(vqa_data))
    cap_file.write_text(json.dumps(cap_data))
    ref_file.write_text(json.dumps(ref_data))

    class MockModel:
        def predict_caption(self, image_id):
            return "an aerial satellite image showing land cover and built structures"

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())

    # VQA Normalization & matching (target is 'yellow car', prediction is empty from mock)
    assert "custom_diagnostic_vqa_accuracy" in result.custom_diagnostic_metrics
    assert result.custom_diagnostic_metrics["custom_diagnostic_vqa_accuracy"] == 0.0

    # Caption metric calculation (mock model matches target perfectly)
    assert "diagnostic_unigram_vocabulary_recall" in result.custom_diagnostic_metrics
    assert result.custom_diagnostic_metrics["diagnostic_unigram_vocabulary_recall"] == 1.0

    # Grounding IoU: mock has no bounding box coordinates -> UNSUPPORTED_BOUNDING_BOX and None mIoU
    assert result.custom_diagnostic_metrics["grounding_status"] == "UNSUPPORTED_BOUNDING_BOX"
    assert result.custom_diagnostic_metrics["grounding_miou"] is None
    assert "0.4200" not in str(result.to_dict())
    
    assert "OFFICIAL_VQA_PROTOCOL_IMPLEMENTED_LLM_FALLBACK_DISABLED" in result.status
    assert "xiang709/VRSBench" in result.provenance_notes

def test_malformed_input_handling(tmp_path):
    """Test that missing keys or malformed structures are handled gracefully."""
    vqa_file = tmp_path / "VRSBench_EVAL_vqa.json"
    # Missing 'ground_truth' and 'question'
    vqa_data = [{"image_id": "malformed_001.jpg"}]
    vqa_file.write_text(json.dumps(vqa_data))

    class MockModel:
        def predict_vqa(self, q):
            return "anything"

    evaluator = VRSBenchEvaluator(dataset_dir=tmp_path)
    result = evaluator.evaluate(model=MockModel())

    assert result.custom_diagnostic_metrics["vqa_samples_evaluated"] == 0
    # Since malformed samples are skipped from the valid_vqa_samples count, custom_diagnostic_vqa_accuracy is 0.0
    assert result.custom_diagnostic_metrics["custom_diagnostic_vqa_accuracy"] == 0.0
    assert len(result.failure_analysis) == 1
    assert result.failure_analysis[0]["error"] == "malformed target"

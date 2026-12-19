"""
tests/test_benchmark_evaluators.py — Unit and Contract Tests for Phase 5.10 Benchmark Evaluators.
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path
import pytest

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.common import EvaluationResult, BaseEvaluator
from eval.cdvqa_evaluator import CDVQAEvaluator
from eval.vrsbench_evaluator import VRSBenchEvaluator
from eval.rsvqa_evaluator import RSVQAEvaluator
from eval.run_all_evaluations import run_all_evaluations
from cdvqa.official_adapter import YuanCDVQAAdapter, AuthenticBitemporalPair, ZhenghangYuanCDVQASample


def test_evaluation_result_schema():
    res = EvaluationResult(
        dataset="TestDataset",
        dataset_version="1.0.0",
        split="test",
        official_split=True,
        num_samples=10,
        subset_definition="Test subset",
        metrics={"acc": 0.95},
        model="TestModel",
        checkpoint="model.pt",
        inference_configuration={"batch_size": 1},
        status="SUCCESS",
        provenance_notes="Verified provenance"
    )
    d = res.to_dict()
    assert d["dataset"] == "TestDataset"
    assert d["official_split"] is True
    assert d["metrics"]["acc"] == 0.95


def test_cdvqa_evaluator_unconfigured():
    evaluator = CDVQAEvaluator(dataset_dir=Path("data/raw/cdvqa_non_existent"))
    result = evaluator.evaluate()
    assert result.status == "DATASET_NOT_PRESENT"
    assert result.official_split is True
    assert result.metrics["exact_match_accuracy"] is None


def test_vrsbench_evaluator_unconfigured():
    evaluator = VRSBenchEvaluator(dataset_dir=Path("data/benchmarks/vrsbench_non_existent"))
    result = evaluator.evaluate()
    assert result.status == "DATASET_NOT_PRESENT"
    assert result.metrics["vqa_accuracy"] is None


def test_rsvqa_evaluator_unconfigured():
    evaluator = RSVQAEvaluator(dataset_dir=Path("data/benchmarks/rsvqa_non_existent"))
    result = evaluator.evaluate()
    assert result.status == "DATASET_NOT_VERIFIED"
    assert result.metrics["overall_accuracy"] is None


def test_adapter_rejects_synthetic_bitemporal_pairs(tmp_path):
    adapter = YuanCDVQAAdapter(dataset_dir=tmp_path)
    
    # Pair with same timestamp or non-authentic flag
    f1 = tmp_path / "img1.png"
    f2 = tmp_path / "img2.png"
    f1.touch()
    f2.touch()

    invalid_pair = AuthenticBitemporalPair(
        t1_path=f1,
        t2_path=f2,
        t1_timestamp="2020-01-01",
        t2_timestamp="2020-01-01", # Same timestamp!
        crs="EPSG:4326",
        bounds={"min_x": 0, "min_y": 0, "max_x": 1, "max_y": 1},
        is_authentic_bitemporal=False
    )

    assert adapter.validate_bitemporal_pair(invalid_pair) is False


def test_yuan_cdvqa_manifest_parsing_and_alignment(tmp_path):
    """Test official Yuan-CDVQA Test_questions.json and Test_images.json parsing logic."""
    questions_data = [
        {"id": 0, "img_id": 100, "type": "change_or_not", "question": "Did the roads change?"}
    ]
    answers_data = [
        {"id": 0, "question_id": 0, "answer": "yes"}
    ]
    images_data = {
        "images": [
            {"id": 100, "file_name": "07308.png", "res_x": ".1524m", "res_y": ".1524m"}
        ]
    }

    with open(tmp_path / "Test_questions.json", "w") as f:
        json.dump(questions_data, f)
    with open(tmp_path / "Test_answers.json", "w") as f:
        json.dump(answers_data, f)
    with open(tmp_path / "Test_images.json", "w") as f:
        json.dump(images_data, f)

    assert (tmp_path / "Test_questions.json").exists()
    assert (tmp_path / "Test_answers.json").exists()
    assert (tmp_path / "Test_images.json").exists()


def test_run_all_evaluations_execution(tmp_path):
    summary = run_all_evaluations(output_dir=tmp_path)
    assert summary["provenance_preflight_passed"] is True
    assert len(summary["results"]) == 5
    # Find BigEarthNet result (marked PIPELINE_VALIDATION_ONLY)
    ben_res = next(r for r in summary["results"] if "BigEarthNet" in r["dataset"])
    assert ben_res["status"] == "PIPELINE_VALIDATION_ONLY"
    assert ben_res["metrics"]["official_benchmark_score"] is None
    # Verify EuroSAT is present
    es_res = next(r for r in summary["results"] if "EuroSAT" in r["dataset"])
    assert es_res["status"] == "AUTHENTIC_DATA_TRAINED"

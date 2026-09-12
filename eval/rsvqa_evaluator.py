"""
eval/rsvqa_evaluator.py — Official RSVQA-LR Benchmark Evaluator.

Evaluates SatQuery AI single-image VQA pipeline on RSVQA-LR (Low-Resolution Sentinel-2) benchmark dataset.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional

from eval.common import BaseEvaluator, EvaluationResult


class RSVQAEvaluator(BaseEvaluator):
    def __init__(self, dataset_dir: Path = Path("data/benchmarks/rsvqa")):
        super().__init__(dataset_dir=dataset_dir, dataset_name="RSVQA-LR", dataset_version="1.0.0")

    def evaluate(self, model: Any = None, split: str = "test") -> EvaluationResult:
        if not self.check_dataset_present():
            return EvaluationResult(
                dataset=self.dataset_name,
                dataset_version=self.dataset_version,
                split=split,
                official_split=True,
                num_samples=0,
                subset_definition="Official RSVQA-LR test split",
                metrics={
                    "overall_accuracy": None,
                    "presence_accuracy": None,
                    "count_accuracy": None,
                    "comparison_accuracy": None,
                    "urban_rural_accuracy": None
                },
                model="SingleImageVQASpecialist",
                checkpoint=None,
                inference_configuration={},
                status="DATASET_NOT_VERIFIED",
                provenance_notes="Official Lobry et al. Zenodo record 6344367 returned 403 Forbidden. Third-party mirrors unverified per non-fabrication directive.",
                failure_analysis=[]
            )

        return EvaluationResult(
            dataset=self.dataset_name,
            dataset_version=self.dataset_version,
            split=split,
            official_split=True,
            num_samples=0,
            subset_definition="Official RSVQA-LR test split",
            metrics={
                "overall_accuracy": None
            },
            model="SingleImageVQASpecialist",
            checkpoint=None,
            inference_configuration={},
            status="DATASET_NOT_VERIFIED",
            provenance_notes="Official dataset pending acquisition.",
            failure_analysis=[]
        )

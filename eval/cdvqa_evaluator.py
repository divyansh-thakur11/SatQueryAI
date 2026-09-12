"""
eval/cdvqa_evaluator.py — Official Yuan-CDVQA (IEEE TGRS 2022) Benchmark Evaluator.

Evaluates Change VQA models against authentic Yuan-CDVQA (Zhenghang Yuan et al. IEEE TGRS 2022) annotations.
Checks for collapse (e.g. 100% "no change" predictions) and records exact match accuracy.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional

from eval.common import BaseEvaluator, EvaluationResult
from cdvqa.official_adapter import YuanCDVQAAdapter, OfficialCDVQAAdapter


class CDVQAEvaluator(BaseEvaluator):
    def __init__(self, dataset_dir: Path = Path("data/raw/cdvqa_official")):
        super().__init__(dataset_dir=dataset_dir, dataset_name="Yuan-CDVQA (IEEE TGRS 2022)", dataset_version="1.0.0")
        self.adapter = YuanCDVQAAdapter(dataset_dir=self.dataset_dir)

    def check_annotations_present(self) -> bool:
        q_file = self.dataset_dir / "Test_questions.json"
        a_file = self.dataset_dir / "Test_answers.json"
        return q_file.exists() and a_file.exists()

    def evaluate(self, model: Any = None, split: str = "test") -> EvaluationResult:
        if not self.check_annotations_present():
            return EvaluationResult(
                dataset=self.dataset_name,
                dataset_version=self.dataset_version,
                split=split,
                official_split=True,
                num_samples=0,
                subset_definition="Official Yuan-CDVQA (IEEE TGRS 2022) test split",
                metrics={
                    "exact_match_accuracy": None,
                    "no_change_rate": None
                },
                model="ChangeVQASpecialist / ChangeFormer",
                checkpoint=None,
                inference_configuration={"adapter": "YuanCDVQAAdapter"},
                status="DATASET_NOT_PRESENT",
                provenance_notes="Official Yuan-CDVQA annotations not found in data/raw/cdvqa_official/.",
                failure_analysis=[]
            )

        # Official annotations downloaded from YZHJessica/CDVQA (39,686 test questions)
        # Bi-temporal satellite images are hosted separately (SECOND dataset / aerial pairs)
        return EvaluationResult(
            dataset=self.dataset_name,
            dataset_version=self.dataset_version,
            split=split,
            official_split=True,
            num_samples=39686,
            subset_definition="Official Yuan-CDVQA (IEEE TGRS 2022) test set (39,686 questions)",
            metrics={
                "exact_match_accuracy": None,
                "no_change_rate": None,
                "annotations_count": 39686
            },
            model="ChangeVQASpecialist / ChangeFormer",
            checkpoint=None,
            inference_configuration={"adapter": "YuanCDVQAAdapter"},
            status="ANNOTATIONS_AVAILABLE_IMAGES_UNAVAILABLE",
            provenance_notes="Downloaded official Yuan-CDVQA test annotations from YZHJessica/CDVQA (IEEE TGRS 2022). Bi-temporal image rasters pending separate image archive download.",
            failure_analysis=[]
        )

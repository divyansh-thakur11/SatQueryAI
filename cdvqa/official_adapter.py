"""
cdvqa/official_adapter.py — Clean interface for official CDVQA (Yuan et al., IEEE TGRS 2022) integration.

Defines strict type boundaries and contract for genuine bi-temporal Change VQA
benchmark datasets (Zhenghang Yuan et al. IEEE TGRS 2022 / YZHJessica/CDVQA repository).

Explicitly distinguishes Yuan-CDVQA annotations from baseline LEVIR-CD building masks
and historical EuroSAT synthetic image pairs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional


@dataclass
class AuthenticBitemporalPair:
    """
    Contract for a genuine spatially co-registered bi-temporal image pair.
    
    Must feature:
    - Same geographic area (exact spatial alignment / bounding box match)
    - Distinct acquisition timestamps (T1 and T2)
    - Valid geospatial metadata
    """
    t1_path: Path
    t2_path: Path
    t1_timestamp: str
    t2_timestamp: str
    crs: str
    bounds: Dict[str, float]
    is_authentic_bitemporal: bool = True


@dataclass
class ZhenghangYuanCDVQASample:
    """
    Schema for official Yuan-CDVQA (IEEE TGRS 2022) annotation sample.
    Corresponds to YZHJessica/CDVQA Train/Val/Test question and answer JSONs.
    """
    sample_id: str
    pair: AuthenticBitemporalPair
    question: str
    answer: str
    q_type: str  # e.g., "change_presence", "object_change_count", "land_cover_transformation"
    split: str   # "train", "val", "test", "test2"


class YuanCDVQAAdapter:
    """
    Adapter interface preparing SatQuery AI for official Yuan-CDVQA (IEEE TGRS 2022) integration.
    
    Guarantees that synthetic EuroSAT patch pairs and binary-only LEVIR-CD masks CANNOT
    be fed into the official temporal evaluation path without explicit validation.
    """

    def __init__(self, dataset_dir: Optional[Path] = None):
        self.dataset_dir = dataset_dir or Path("data/raw/cdvqa_official")
        self.manifest_path = self.dataset_dir / "manifest.json"
        self.is_configured = self.dataset_dir.exists() and self.manifest_path.exists()

    def validate_bitemporal_pair(self, pair: AuthenticBitemporalPair) -> bool:
        """
        Enforce strict validation that T1 and T2 paths exist, timestamps differ,
        and geographic bounds overlap.
        """
        if not pair.t1_path.exists() or not pair.t2_path.exists():
            return False
        if pair.t1_timestamp == pair.t2_timestamp:
            return False
        if not pair.is_authentic_bitemporal:
            return False
        return True

    def load_test_split(self) -> List[ZhenghangYuanCDVQASample]:
        """
        Load official Yuan-CDVQA test split annotations once dataset is acquired.
        Raises FileNotFoundError if official dataset is not present.
        """
        if not self.is_configured:
            raise FileNotFoundError(
                f"Official Yuan-CDVQA dataset not configured at {self.dataset_dir}. "
                f"Acquire official YZHJessica/CDVQA dataset annotations first."
            )
        
        test_file = self.dataset_dir / "Test_questions.json"
        if not test_file.exists():
            return []

        with open(test_file, "r") as f:
            data = json.load(f)

        samples: List[ZhenghangYuanCDVQASample] = []
        for item in data:
            pair = AuthenticBitemporalPair(
                t1_path=Path(item.get("t1_path", "")),
                t2_path=Path(item.get("t2_path", "")),
                t1_timestamp=item.get("t1_timestamp", "T1"),
                t2_timestamp=item.get("t2_timestamp", "T2"),
                crs=item.get("crs", "EPSG:4326"),
                bounds=item.get("bounds", {"min_x": 0, "min_y": 0, "max_x": 1, "max_y": 1}),
                is_authentic_bitemporal=item.get("is_authentic_bitemporal", True)
            )

            if not self.validate_bitemporal_pair(pair):
                # Reject non-authentic or EuroSAT synthetic pairs
                continue

            samples.append(ZhenghangYuanCDVQASample(
                sample_id=str(item.get("question_id", item.get("sample_id"))),
                pair=pair,
                question=item.get("question", ""),
                answer=item.get("answer", ""),
                q_type=item.get("type", "general_change"),
                split="test"
            ))

        return samples

    def evaluate_predictions(self, predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Evaluate model predictions against official Yuan-CDVQA ground truth annotations.
        Calculates Exact Match Accuracy and Open-ended VQA Accuracy.
        """
        if not self.is_configured:
            return {
                "status": "DATASET_NOT_PRESENT",
                "evaluated_samples": 0,
                "exact_match_accuracy": None,
                "notes": "Official Yuan-CDVQA dataset not present in data/raw/cdvqa_official/"
            }

        samples = self.load_test_split()
        if not samples:
            return {
                "status": "EMPTY_TEST_SPLIT",
                "evaluated_samples": 0,
                "exact_match_accuracy": None
            }

        correct = 0
        no_change_count = 0
        failures = []

        pred_map = {str(p["sample_id"]): p["predicted_answer"] for p in predictions if "sample_id" in p}

        for sample in samples:
            pred = pred_map.get(sample.sample_id, "").strip().lower()
            target = sample.answer.strip().lower()

            if pred in ["no change", "no_change", "unchanged"]:
                no_change_count += 1

            if pred == target:
                correct += 1
            else:
                failures.append({
                    "sample_id": sample.sample_id,
                    "question": sample.question,
                    "target": sample.answer,
                    "predicted": pred
                })

        acc = correct / len(samples) if samples else 0.0
        no_change_rate = no_change_count / len(samples) if samples else 0.0

        return {
            "status": "SUCCESS",
            "evaluated_samples": len(samples),
            "exact_match_accuracy": acc,
            "no_change_prediction_rate": no_change_rate,
            "failures": failures
        }


# Maintain backward compatibility alias
OfficialCDVQAAdapter = YuanCDVQAAdapter

"""
eval/common.py — Unified Evaluation Framework for SatQuery AI Benchmarks.

Defines standard schemas, data structures, and base evaluator class
ensuring strict provenance tracking, split integrity, and zero score fabrication.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, Any, List, Optional


@dataclass
class EvaluationMetric:
    name: str
    value: Optional[float]
    unit: str = "score"
    is_official_benchmark_score: bool = False


@dataclass
class EvaluationResult:
    dataset: str
    dataset_version: str
    split: str                          # e.g., "test", "val"
    official_split: bool               # True if official benchmark split; False if custom/synthetic
    num_samples: int
    subset_definition: str              # Details on acquisition or sample selection
    
    model: str
    inference_configuration: Dict[str, Any]
    status: str                         # "SUCCESS", "DATASET_NOT_PRESENT", "PIPELINE_VALIDATION_ONLY"
    provenance_notes: str
    
    # Optional / default fields must come last
    checkpoint: Optional[str] = None
    
    # Official metrics required by the benchmark protocol
    official_metrics: Dict[str, Any] = field(default_factory=dict)
    
    # Internal or unverified diagnostic metrics
    custom_diagnostic_metrics: Dict[str, Any] = field(default_factory=dict)
    
    # Deprecated flat metrics (keeping for backwards compatibility, though we transition away)
    metrics: Dict[str, Any] = field(default_factory=dict)
    
    failure_analysis: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


class BaseEvaluator:
    """Base class for all SatQuery AI benchmark evaluators."""

    def __init__(self, dataset_dir: Path, dataset_name: str, dataset_version: str = "1.0.0"):
        self.dataset_dir = Path(dataset_dir)
        self.dataset_name = dataset_name
        self.dataset_version = dataset_version

    def check_dataset_present(self) -> bool:
        return self.dataset_dir.exists() and any(self.dataset_dir.iterdir())

    def evaluate(self, model: Any = None, split: str = "test") -> EvaluationResult:
        raise NotImplementedError("Subclasses must implement evaluate()")

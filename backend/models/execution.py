"""
execution.py — Execution trace and structured specialist output models.

Defines schemas for specialist outputs and auditable execution tracing.
Contains no hidden chain-of-thought; exposes only concise observable execution steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from models.assets import InputType
from models.tasks import TaskType


@dataclass
class SpecialistOutput:
    """
    Standard output produced by any specialist model.
    
    Fields that are not computed or unavailable MUST remain None or empty.
    Never fabricate confidence, detections, masks, bounding boxes, or counts.
    """
    answer: Optional[str] = None
    confidence: Optional[float] = None
    detections: List[Any] = field(default_factory=list)
    masks: List[Any] = field(default_factory=list)
    bounding_boxes: List[Any] = field(default_factory=list)
    classifications: List[Any] = field(default_factory=list)
    spatial_evidence: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    model_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "confidence": self.confidence,
            "detections": self.detections,
            "masks": self.masks,
            "bounding_boxes": self.bounding_boxes,
            "classifications": self.classifications,
            "spatial_evidence": self.spatial_evidence,
            "metadata": self.metadata,
            "model_info": self.model_info,
        }


@dataclass
class ExecutionStep:
    """An individual tool or specialist step executed during processing."""
    tool: str
    task: str
    status: str  # "completed", "failed", "skipped"
    duration_ms: Optional[float] = None
    outputs_summary: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    provenance: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "tool": self.tool,
            "task": self.task,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 2) if self.duration_ms is not None else None,
            "outputs_summary": self.outputs_summary,
            "warnings": self.warnings,
            "errors": self.errors,
        }
        if self.provenance is not None:
            d["provenance"] = self.provenance
        return d


@dataclass
class ExecutionTrace:
    """
    Auditable execution trace for ISRO and production auditability.
    
    Contains strictly observable information. No internal chain-of-thought.
    """
    task: TaskType
    input_type: InputType
    selected_specialists: List[str]
    selection_reason: str
    steps: List[ExecutionStep] = field(default_factory=list)
    execution_status: str = "completed"  # "completed", "failed", "partial", "degraded"
    total_duration_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    candidates_considered: List[str] = field(default_factory=list)
    required_modalities: List[str] = field(default_factory=list)
    provided_modalities: List[str] = field(default_factory=list)
    permitted_parameters: Dict[str, Any] = field(default_factory=dict)
    confidence_available: bool = False
    evidence_references: List[str] = field(default_factory=list)
    fallback_decisions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task.value,
            "input_type": self.input_type.value,
            "selected_specialists": self.selected_specialists,
            "selection_reason": self.selection_reason,
            "steps": [s.to_dict() for s in self.steps],
            "execution_status": self.execution_status,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "warnings": self.warnings,
            "errors": self.errors,
            "candidates_considered": self.candidates_considered,
            "required_modalities": self.required_modalities,
            "provided_modalities": self.provided_modalities,
            "permitted_parameters": self.permitted_parameters,
            "confidence_available": self.confidence_available,
            "evidence_references": self.evidence_references,
            "fallback_decisions": self.fallback_decisions,
        }

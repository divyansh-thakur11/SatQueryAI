"""
result_fusion.py — Result fusion service for combining specialist outputs.

Provides a unified interface where multiple specialist outputs (e.g. Change Detection
masks + Change VQA text, or Grounding boxes + VQA reasoning) can be aggregated into a
coherent final result with structured evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from models.execution import SpecialistOutput


@dataclass
class FusedResult:
    """Final result after specialist execution and fusion."""
    answer: str
    confidence: Optional[float] = None
    detections: List[Any] = field(default_factory=list)
    masks: List[Any] = field(default_factory=list)
    bounding_boxes: List[Any] = field(default_factory=list)
    classifications: List[Any] = field(default_factory=list)
    spatial_evidence: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    specialist_models: List[str] = field(default_factory=list)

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
            "specialist_models": self.specialist_models,
        }


class ResultFusion:
    """Layer responsible for aggregating one or more specialist outputs."""

    def fuse(
        self,
        specialist_outputs: List[SpecialistOutput],
        default_answer: str = "No answer produced by specialists.",
    ) -> FusedResult:
        if not specialist_outputs:
            return FusedResult(answer=default_answer)

        # Single specialist case (Phase 1 / current generalist)
        if len(specialist_outputs) == 1:
            out = specialist_outputs[0]
            model_name = out.model_info.get("name", "unknown_model")
            meta = dict(out.metadata)
            meta["specialists"] = {
                model_name: {
                    "metadata": dict(out.metadata),
                    "model_info": dict(out.model_info),
                    "execution_status": out.metadata.get("execution_status") or out.model_info.get("execution_status", "completed"),
                    "provenance_status": out.model_info.get("provenance_status") or (out.spatial_evidence.get("provenance_status") if out.spatial_evidence else None),
                }
            }
            return FusedResult(
                answer=out.answer or default_answer,
                confidence=out.confidence,
                detections=out.detections,
                masks=out.masks,
                bounding_boxes=out.bounding_boxes,
                classifications=out.classifications,
                spatial_evidence=out.spatial_evidence,
                metadata=meta,
                specialist_models=[model_name],
            )

        # Multi-specialist aggregation (for future multi-tool workflows)
        answers: List[str] = []
        all_detections: List[Any] = []
        all_masks: List[Any] = []
        all_boxes: List[Any] = []
        all_classifications: List[Any] = []
        fused_metadata: Dict[str, Any] = {}
        model_names: List[str] = []
        fused_spatial: Dict[str, Any] = {}
        specialists_meta: Dict[str, Any] = {}

        for out in specialist_outputs:
            m_name = out.model_info.get("name") or out.metadata.get("tool") or "specialist"
            if m_name not in model_names:
                model_names.append(m_name)

            # Record namespaced specialist metadata
            specialists_meta[m_name] = {
                "metadata": dict(out.metadata),
                "model_info": dict(out.model_info),
                "execution_status": out.metadata.get("execution_status") or out.model_info.get("execution_status", "completed"),
                "provenance_status": out.model_info.get("provenance_status") or (out.spatial_evidence.get("provenance_status") if out.spatial_evidence else None),
            }

            if out.answer:
                answers.append(out.answer)
            all_detections.extend(out.detections)
            all_masks.extend(out.masks)
            all_boxes.extend(out.bounding_boxes)
            all_classifications.extend(out.classifications)

            # Safe backward-compatible top-level metadata merge:
            for k, v in out.metadata.items():
                if k not in fused_metadata or fused_metadata[k] is None:
                    fused_metadata[k] = v
                elif isinstance(fused_metadata[k], dict) and isinstance(v, dict):
                    merged = dict(fused_metadata[k])
                    for subk, subv in v.items():
                        if subk not in merged or merged[subk] is None:
                            merged[subk] = subv
                    fused_metadata[k] = merged
                elif v is not None and v != "" and v != [] and v != {}:
                    # Avoid overwriting existing rich evidence with generic values
                    if k in ("optical_evidence", "sar_evidence", "fused_evidence", "masks", "spatial_evidence"):
                        if not fused_metadata.get(k):
                            fused_metadata[k] = v
                    else:
                        fused_metadata[k] = v

            if out.spatial_evidence:
                fused_spatial.update(out.spatial_evidence)

        fused_metadata["specialists"] = specialists_meta
        combined_answer = "\n\n".join(answers) if answers else default_answer

        return FusedResult(
            answer=combined_answer,
            confidence=None,  # Do not average or fabricate confidence across disparate tools
            detections=all_detections,
            masks=all_masks,
            bounding_boxes=all_boxes,
            classifications=all_classifications,
            spatial_evidence=fused_spatial if fused_spatial else None,
            metadata=fused_metadata,
            specialist_models=model_names,
        )

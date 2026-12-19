"""
gemini_specialist.py — Specialist adapter for the Google Gemini VLM / VisionService.

Preserves the existing VisionService/GeminiProvider implementation as a generalist
VLM provider for single-image VQA, captioning, and general visual reasoning.
Does NOT falsely claim specialized land-cover classification or change detection capabilities.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Set, Tuple

from config import settings
from models.assets import InputBundle, Modality
from models.execution import SpecialistOutput
from models.tasks import TaskType
from services.specialist_base import Specialist
from services.vision import VisionService


class GeminiSpecialist(Specialist):
    """
    Generalist Vision-Language Model specialist adapting the existing VisionService.
    """

    def __init__(self, vision_service: Optional[VisionService] = None) -> None:
        self._vision_service = vision_service
        self._name = "gemini_vlm"
        self._version = settings.gemini_model if settings.vision_provider == "gemini" else "mock-1.0"

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    @property
    def supported_tasks(self) -> Set[TaskType]:
        # Generalist VLM: handles natural language questions, captioning/descriptions, and general analysis.
        # Dedicated tasks like Land Cover, Change Detection, and Optical-SAR remain pluggable for dedicated models,
        # but Gemini can participate alongside dedicated specialists as a multimodal visual verifier.
        return {
            TaskType.VQA,
            TaskType.CAPTIONING,
            TaskType.GENERAL_ANALYSIS,
            TaskType.LAND_COVER_CLASSIFICATION,
        }

    @property
    def supported_modalities(self) -> Set[Modality]:
        return {
            Modality.OPTICAL,
            Modality.MULTISPECTRAL,
            Modality.UNKNOWN,
        }

    @property
    def required_input_count(self) -> Tuple[int, int]:
        return (1, 1)

    @property
    def output_type(self) -> str:
        return "text"

    async def execute(
        self,
        bundle: InputBundle,
        query: str,
        task: TaskType,
        context: Optional[Dict[str, Any]] = None,
    ) -> SpecialistOutput:
        asset = bundle.primary_asset

        # Map formal TaskType to the legacy query_type string expected by VisionService
        legacy_query_type = task.value.lower()
        if task == TaskType.CAPTIONING:
            legacy_query_type = "description"
        elif task == TaskType.VQA:
            legacy_query_type = "object_question"
        elif task == TaskType.LAND_COVER_CLASSIFICATION:
            legacy_query_type = "classification"

        # Inject supporting model evidence from previous specialist (e.g. LandCoverSpecialist)
        # Strictly treated as supporting context, NEVER as ground truth.
        effective_query = query
        if context and context.get("supporting_model_evidence"):
            ev = context["supporting_model_evidence"]
            if ev.get("execution_status") == "completed":
                pred_cls = ev.get("predicted_class", "unknown")
                pred_prob = ev.get("prediction_probability")
                top_preds = ev.get("top_predictions", [])
                top_str = ", ".join(
                    f"{p.get('class', '')} ({p.get('prediction_probability', 0):.1%})"
                    for p in top_preds[:3]
                )
                prob_str = f"{pred_prob:.1%}" if pred_prob is not None else "N/A"
                evidence_prompt = (
                    f"\n\nContext: An adapted remote-sensing classifier produced the following model evidence.\n"
                    f"- Predicted Class: {pred_cls}\n"
                    f"- RS Model Probability: {prob_str}\n"
                    f"- Top Predictions: {top_str}\n"
                    f"Treat this as supporting evidence and independently assess the image."
                )
                effective_query = f"{query}{evidence_prompt}"

        try:
            result = await self._vision_service.answer_query(
                image_path=asset.file_path,
                query=effective_query,
                query_type=legacy_query_type,
            )
            answer_text = result.get("answer")
            metadata = result.get("metadata", {})
            metadata["task_type"] = task.value
            metadata["execution_status"] = "completed"
        except Exception as exc:
            err_str = str(exc)
            if (
                ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota" in err_str)
                and context
                and context.get("supporting_model_evidence")
                and context["supporting_model_evidence"].get("execution_status") == "completed"
            ):
                # When a specialist model (e.g. LandCoverSpecialist) already produced verified evidence
                # and Gemini hits API rate limits, degrade gracefully rather than failing the whole pipeline.
                ev = context["supporting_model_evidence"]
                answer_text = (
                    f"[Visual Verifier Degraded — VLM Quota Exceeded] "
                    f"Supporting RS specialist predicted '{ev.get('predicted_class')}' "
                    f"({ev.get('prediction_probability', 0):.2%})."
                )
                metadata = {
                    "task_type": task.value,
                    "execution_status": "degraded",
                    "warning": err_str,
                }
            else:
                raise

        return SpecialistOutput(
            answer=answer_text,
            confidence=None,  # Never fabricated
            detections=[],    # Never fabricated
            masks=[],
            bounding_boxes=[],
            classifications=[],
            spatial_evidence=None,
            metadata=metadata,
            model_info={
                "name": self.name,
                "version": self.version,
                "provider": settings.vision_provider,
                "execution_status": metadata.get("execution_status", "completed"),
            },
        )

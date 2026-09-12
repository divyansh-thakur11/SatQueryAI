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
        # Dedicated tasks like Land Cover, Change Detection, and Optical-SAR remain pluggable for dedicated models.
        return {
            TaskType.VQA,
            TaskType.CAPTIONING,
            TaskType.GENERAL_ANALYSIS,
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

        result = await self._vision_service.answer_query(
            image_path=asset.file_path,
            query=query,
            query_type=legacy_query_type,
        )

        metadata = result.get("metadata", {})
        metadata["task_type"] = task.value

        return SpecialistOutput(
            answer=result.get("answer"),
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
            },
        )

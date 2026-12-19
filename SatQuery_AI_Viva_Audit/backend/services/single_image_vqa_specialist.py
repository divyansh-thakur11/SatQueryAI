from typing import Dict, Any, List, Optional, Set, Tuple
import os

from models.assets import InputBundle, Modality
from models.execution import SpecialistOutput
from models.tasks import TaskType
from .specialist_base import Specialist
from .single_image_vqa_adapter import SingleImageVQAAdapter, ModelNotConfiguredError

class SingleImageVQASpecialist(Specialist):
    def __init__(self, use_mock: bool = False):
        super().__init__()
        self.use_mock = use_mock
        # Defer adapter initialization to avoid crashing on server start
        self.adapter = None

    @property
    def name(self) -> str:
        return "SingleImageVQA"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def supported_tasks(self) -> Set[TaskType]:
        return {TaskType.VQA, TaskType.GENERAL_ANALYSIS}

    @property
    def supported_modalities(self) -> Set[Modality]:
        # Accepts optical and multispectral for single-image VQA
        return {Modality.OPTICAL, Modality.MULTISPECTRAL}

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
        
        if len(bundle.assets) != 1:
            raise ValueError(f"SingleImageVQASpecialist requires exactly 1 image, got {len(bundle.assets)}.")
            
        if not query or not query.strip():
            raise ValueError("A natural language question must be provided.")
            
        image_path = str(bundle.assets[0].file_path)
        
        if self.adapter is None:
            self.adapter = SingleImageVQAAdapter(use_mock=self.use_mock)
            
        try:
            result = self.adapter.analyze(image_path, query)
            status = "SUCCESS"
            answer = result["answer"]
            confidence = result.get("confidence")
            metadata = result.get("metadata", {})
        except ModelNotConfiguredError as e:
            status = "MODEL_NOT_CONFIGURED"
            answer = "The single-image VQA model is not configured or unavailable."
            confidence = None
            metadata = {"error": str(e)}
        except Exception as e:
            status = "INFERENCE_ERROR"
            answer = f"An error occurred during inference: {str(e)}"
            confidence = None
            metadata = {"error": str(e)}
            
        # Append provenance
        prov = self.adapter.get_provenance() if self.adapter else {}
        metadata["provenance"] = prov
        exec_status = "completed" if status == "SUCCESS" else "failed"
        metadata["execution_status"] = exec_status

        return SpecialistOutput(
            answer=answer,
            confidence=confidence,
            metadata=metadata,
            model_info={
                "name": self.name,
                "version": self.version,
                "execution_status": exec_status,
                "provenance_status": prov.get("provenance_status", "UNCONFIGURED"),
            },
        )

from typing import Dict, Any, List, Optional, Set, Tuple
import os

from models.assets import InputBundle, Modality
from models.execution import SpecialistOutput
from models.tasks import TaskType
from .specialist_base import Specialist
from .change_vqa_adapter import ChangeVQAAdapter

class ChangeVQASpecialist(Specialist):
    def __init__(self):
        super().__init__()
        # Defer adapter initialization so we don't crash the server if checkpoint is missing
        self.adapter = None
        self.upload_dir = os.environ.get("UPLOAD_DIR", "data/uploads")

    @property
    def name(self) -> str:
        return "ChangeVQA"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def supported_tasks(self) -> Set[TaskType]:
        return {TaskType.CHANGE_VQA}

    @property
    def supported_modalities(self) -> Set[Modality]:
        return {Modality.OPTICAL}

    @property
    def required_input_count(self) -> Tuple[int, int]:
        return (2, 2)

    @property
    def output_type(self) -> str:
        return "text"

    def get_capabilities(self) -> Dict[str, Any]:
        caps = super().get_capabilities()
        caps.update({
            "model": "LightweightCDVQA_ResNet18",
            "model_version": "1.0.0",
            "training_status": "completed",
            "adaptation_status": "synthetic_validation",
            "real_dataset_trained": False,
            "dataset_name": "Yuan-CDVQA_missing"
        })
        return caps

    async def execute(
        self,
        bundle: InputBundle,
        query: str,
        task: TaskType,
        context: Optional[Dict[str, Any]] = None,
    ) -> SpecialistOutput:
        
        inputs = [asset.asset_id for asset in bundle.assets]
        if len(inputs) != 2:
            raise ValueError("ChangeVQASpecialist requires exactly 2 images (T1 and T2).")
            
        t1_path = str(bundle.assets[0].file_path)
        t2_path = str(bundle.assets[1].file_path)
        
        if self.adapter is None:
            self.adapter = ChangeVQAAdapter()
            
        try:
            result = self.adapter.analyze(t1_path, t2_path, query)
            meta = result.get("metadata", {})
            meta["execution_status"] = "completed"
            return SpecialistOutput(
                answer=result.get("answer"),
                confidence=None,  # Uncalibrated confidence policy
                detections=[],
                masks=[],
                bounding_boxes=[],
                classifications=[],
                spatial_evidence=None,
                metadata=meta,
                model_info={
                    "name": self.name,
                    "version": self.version,
                    "model": meta.get("model", "LightweightCDVQA_ResNet18"),
                    "provenance_status": "AUTHENTIC_DATA_TRAINED" if meta.get("real_dataset_trained") else "SYNTHETIC_CHECKPOINT",
                    "execution_status": "completed",
                },
            )
        except Exception as e:
            return SpecialistOutput(
                answer=f"Change VQA analysis unavailable: {str(e)}",
                confidence=None,
                metadata={"error": str(e), "execution_status": "failed"},
                model_info={
                    "name": self.name,
                    "version": self.version,
                    "execution_status": "failed",
                    "error": str(e),
                },
            )

    def analyze(self, inputs: List[str], query: str, **kwargs) -> Dict[str, Any]:
        """Legacy helper matching the original interface"""
        if len(inputs) != 2:
            raise ValueError("ChangeVQASpecialist requires exactly 2 images (T1 and T2).")
            
        t1_path = os.path.join(self.upload_dir, f"{inputs[0]}.jpg")
        t2_path = os.path.join(self.upload_dir, f"{inputs[1]}.jpg")
        
        if self.adapter is None:
            self.adapter = ChangeVQAAdapter()
            
        try:
            result = self.adapter.analyze(t1_path, t2_path, query)
        except Exception as e:
            raise RuntimeError(f"ChangeVQA evaluation failed: {str(e)}")
            
        return {
            "answer": result["answer"],
            "confidence": result["confidence"],
            "detections": [],
            "metadata": result["metadata"]
        }

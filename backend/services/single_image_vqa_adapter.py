import logging
import os
from typing import Dict, Any

logger = logging.getLogger(__name__)

class ModelNotConfiguredError(Exception):
    pass

class SingleImageVQAAdapter:
    """
    Adapter for a true Single-Image Remote-Sensing VQA model.
    Since no real checkpoint is available locally, this safely
    implements the boundary layer.
    """
    def __init__(self, use_mock: bool = False):
        self.use_mock = use_mock
        self.checkpoint_path = os.environ.get("SINGLE_IMAGE_VQA_CHECKPOINT", "")
        self.model_status = "MODEL_NOT_CONFIGURED"
        
        if self.use_mock:
            self.model_status = "MOCK_MODEL"
            logger.info("SingleImageVQAAdapter initialized in MOCK mode.")
        elif self.checkpoint_path and os.path.exists(self.checkpoint_path):
            self.model_status = "REAL_MODEL"
            logger.info(f"SingleImageVQAAdapter loading checkpoint from {self.checkpoint_path}")
            # Real loading logic would go here
        else:
            logger.warning("SingleImageVQAAdapter initialized without a valid checkpoint.")

    def get_provenance(self) -> Dict[str, Any]:
        return {
            "model_name": "RS-VQA-Baseline",
            "model_version": "1.0",
            "source": "Mock/Not Configured",
            "checkpoint_path": self.checkpoint_path if self.checkpoint_path else None,
            "status": self.model_status,
            "license": "Unknown",
            "hardware_requirements": "Local GPU (8GB+ VRAM)",
            "adapted_for_remote_sensing": False
        }

    def analyze(self, image_path: str, question: str) -> Dict[str, Any]:
        if self.model_status == "MODEL_NOT_CONFIGURED":
            raise ModelNotConfiguredError("A real Single-Image VQA model checkpoint is not configured.")
            
        if self.model_status == "MOCK_MODEL":
            # Deterministic mock inference for testing
            mock_answer = "This is a mock answer for the single image VQA query."
            if "water" in question.lower():
                mock_answer = "Yes, there is a water body visible."
            elif "building" in question.lower():
                mock_answer = "Yes, buildings are present."
            
            return {
                "answer": mock_answer,
                "confidence": 0.95,
                "metadata": {
                    "question_length": len(question),
                    "inference_type": "mock"
                }
            }
            
        # REAL_MODEL inference path would be here
        raise NotImplementedError("Real model inference logic not implemented yet.")

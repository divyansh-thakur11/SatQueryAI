from pathlib import Path
from typing import Dict, Any, Optional, Union

try:
    from config import PROJECT_ROOT
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_CDVQA_PATH = (PROJECT_ROOT / "models/checkpoints/cdvqa_resnet18_best.pt").resolve()


class ChangeVQAAdapter:
    def __init__(self, checkpoint_path: Optional[Union[str, Path]] = None):
        if checkpoint_path is None:
            self.checkpoint_path = str(DEFAULT_CDVQA_PATH)
        else:
            raw = Path(checkpoint_path)
            if not raw.is_absolute():
                candidate = (PROJECT_ROOT / raw).resolve()
                self.checkpoint_path = str(candidate if candidate.exists() else raw.resolve())
            else:
                self.checkpoint_path = str(raw.resolve())
        self._inference = None

    def _get_inference(self):
        if self._inference is None:
            try:
                from cdvqa.inference import CDVQAInference
                self._inference = CDVQAInference(self.checkpoint_path)
            except Exception as e:
                raise RuntimeError(f"ChangeVQA Model Not Configured / Dependency Missing: {str(e)}")
        return self._inference

    def analyze(self, t1_path: str, t2_path: str, question: str) -> Dict[str, Any]:
        inference_engine = self._get_inference()
            
        answer, idx, confidence = inference_engine.predict(t1_path, t2_path, question)
        
        return {
            "answer": answer,
            "confidence": float(confidence),
            "metadata": {
                "provider": "local",
                "mode": "real",
                "is_mock": False,
                "real_dataset_trained": getattr(inference_engine, "real_dataset_trained", False),
                "adaptation_status": getattr(inference_engine, "adaptation_status", "synthetic_validation"),
                "model": getattr(inference_engine, "model_name", "LightweightCDVQA_ResNet18"),
                "model_version": getattr(inference_engine, "model_version", "1.0.0"),
                "checkpoint_path": self.checkpoint_path,
                "dataset_name": getattr(inference_engine, "dataset_name", "Yuan-CDVQA_missing"),
                "predicted_index": idx
            }
        }

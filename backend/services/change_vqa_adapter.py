from typing import Dict, Any
from cdvqa.inference import CDVQAInference, ModelNotConfiguredError

class ChangeVQAAdapter:
    def __init__(self, checkpoint_path: str = "models/checkpoints/cdvqa_resnet18_best.pt"):
        self.checkpoint_path = checkpoint_path
        self._inference = None

    def _get_inference(self):
        if self._inference is None:
            self._inference = CDVQAInference(self.checkpoint_path)
        return self._inference

    def analyze(self, t1_path: str, t2_path: str, question: str) -> Dict[str, Any]:
        try:
            inference_engine = self._get_inference()
        except ModelNotConfiguredError as e:
            raise RuntimeError(f"ChangeVQA Model Not Configured: {str(e)}")
            
        answer, idx, confidence = inference_engine.predict(t1_path, t2_path, question)
        
        return {
            "answer": answer,
            "confidence": confidence,
            "metadata": {
                "provider": "local_cdvqa",
                "model": "LightweightCDVQA_ResNet18",
                "predicted_index": idx
            }
        }

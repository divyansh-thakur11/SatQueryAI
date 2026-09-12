from typing import Dict, Any

class ChangeVQAAdapter:
    def __init__(self, checkpoint_path: str = "models/checkpoints/cdvqa_resnet18_best.pt"):
        self.checkpoint_path = checkpoint_path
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
                "real_dataset_trained": getattr(inference_engine, "real_dataset_trained", True),
                "adaptation_status": getattr(inference_engine, "adaptation_status", "remote_sensing_finetuned"),
                "model": getattr(inference_engine, "model_name", "LightweightCDVQA_ResNet18"),
                "model_version": getattr(inference_engine, "model_version", "1.0.0"),
                "checkpoint_path": self.checkpoint_path,
                "dataset_name": getattr(inference_engine, "dataset_name", "EuroSAT_Sentinel2_CDVQA"),
                "predicted_index": idx
            }
        }

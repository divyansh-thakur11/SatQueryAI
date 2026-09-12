"""
test_rs_model_inference.py — Real Inference Verification for Adapted EuroSAT Remote-Sensing Model.

Validates:
1. Loads models/checkpoints/satquery_rs_resnet18_eurosat.pt.
2. Performs real PyTorch inference on an authentic held-out EuroSAT satellite image.
3. Returns top-k predictions, predicted class, probability, and embedded provenance.
4. Enforces synthetic-data guard: rejects synthetic random noise as valid remote-sensing evidence.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def is_synthetic_noise_image(image_path: Path) -> bool:
    """Detect if an image is synthetic uniform random noise (e.g. from np.random.rand)."""
    with Image.open(image_path) as img:
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        mean_val = float(arr.mean())
        std_val = float(arr.std())
        diff_adj = float(np.mean(np.abs(arr[:, :-1, :] - arr[:, 1:, :])))
        # Real satellite imagery has smooth spatial continuity (diff_adj typically 0.5 to 15.0).
        # Synthetic uniform random noise has high spatial derivative (diff_adj > 30.0) and mean centered ~127.5.
        if diff_adj > 30.0 or (124.0 < mean_val < 131.0 and diff_adj > 20.0):
            return True
    return False


def load_adapted_rs_model(checkpoint_path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load the adapted ResNet18 model and its provenance metadata from checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Checkpoint provenance integrity checks
    if ckpt.get("provenance_status") != "AUTHENTIC_DATA_TRAINED":
        raise ValueError(
            f"INTEGRITY ERROR: Checkpoint {checkpoint_path} provenance status is "
            f"'{ckpt.get('provenance_status')}', not 'AUTHENTIC_DATA_TRAINED'."
        )
    if ckpt.get("is_synthetic", True) is not False:
        raise ValueError("INTEGRITY ERROR: Checkpoint is marked as synthetic.")

    classes = ckpt["classes"]
    num_classes = len(classes)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    return model, ckpt


def run_rs_inference(
    image_path: Path,
    checkpoint_path: Path = Path("models/checkpoints/satquery_rs_resnet18_eurosat.pt"),
    top_k: int = 5,
    reject_synthetic: bool = True
) -> Dict[str, Any]:
    """Execute real inference on an authentic remote-sensing image."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found at {image_path}")

    # Guard against synthetic noise
    if reject_synthetic and is_synthetic_noise_image(image_path):
        raise ValueError(
            f"REJECTED: The provided image '{image_path.name}' exhibits uniform random noise "
            f"characteristics and is not authentic remote-sensing satellite imagery."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_adapted_rs_model(checkpoint_path, device)
    classes = ckpt["classes"]

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    top_k = min(top_k, len(classes))
    top_probs, top_indices = torch.topk(probs, k=top_k)

    predictions = []
    for prob, idx in zip(top_probs, top_indices):
        predictions.append({
            "class_name": classes[idx.item()],
            "probability": round(float(prob.item()), 4)
        })

    predicted_class = predictions[0]["class_name"]
    confidence = predictions[0]["probability"]

    return {
        "status": "SUCCESS",
        "real_inference_executed": True,
        "model_name": ckpt.get("model_name", "SatQuery_RS_ResNet18"),
        "provenance_status": ckpt.get("provenance_status"),
        "dataset_name": ckpt.get("dataset_name"),
        "is_synthetic": ckpt.get("is_synthetic"),
        "image_path": str(image_path.as_posix()),
        "predicted_class": predicted_class,
        "confidence": confidence,
        "top_predictions": predictions
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test inference with authentic adapted EuroSAT model.")
    parser.add_argument("--image_path", type=str, default=None, help="Path to test image.")
    parser.add_argument("--checkpoint", type=str, default="models/checkpoints/satquery_rs_resnet18_eurosat.pt")
    args = parser.parse_args()

    # Default to first forest image if none specified
    if args.image_path is None:
        default_img = Path("data/raw/eurosat/eurosat/2750/Forest/Forest_1.jpg")
        if default_img.exists():
            test_img = default_img
        else:
            test_img = next(Path("data/raw/eurosat/eurosat/2750").glob("*/*.jpg"))
    else:
        test_img = Path(args.image_path)

    print(f"Running inference on {test_img}...")
    res = run_rs_inference(test_img, Path(args.checkpoint))
    print(json.dumps(res, indent=2))

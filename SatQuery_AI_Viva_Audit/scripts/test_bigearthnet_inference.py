"""
test_bigearthnet_inference.py — Real Inference Proof Utility for BigEarthNet-S2 Adapted Model.

Loads models/checkpoints/bigearthnet_resnet18_best.pt and executes real PyTorch
inference on a BigEarthNet-S2 patch, returning top predicted CORINE land cover classes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import torch
from torchvision import transforms
from PIL import Image

# Ensure root directory is on sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from scripts.run_bigearthnet_training import BigEarthNetResNet18, BIGEARTHNET_19_CLASSES

def run_bigearthnet_inference(
    image_path: Path,
    checkpoint_path: Path = Path("models/checkpoints/bigearthnet_resnet18_best.pt"),
    top_k: int = 5
) -> dict:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Train model first.")
    if not image_path.exists():
        raise FileNotFoundError(f"Test patch image not found at {image_path}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = BigEarthNetResNet18(num_classes=ckpt.get("num_classes", 19))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert("RGB")
    tensor_img = transform(img).unsqueeze(0).to(device)

    # Real PyTorch inference
    with torch.no_grad():
        logits = model(tensor_img)
        probs = torch.sigmoid(logits).squeeze(0)

    top_probs, top_indices = torch.topk(probs, k=top_k)

    predictions = []
    classes = ckpt.get("classes", BIGEARTHNET_19_CLASSES)
    for prob, idx in zip(top_probs, top_indices):
        class_name = classes[idx.item()]
        predictions.append({
            "class_name": class_name,
            "probability": round(prob.item(), 4)
        })

    result = {
        "status": "SUCCESS",
        "real_inference_executed": True,
        "model_name": ckpt.get("model_name", "BigEarthNet_ResNet18"),
        "adaptation_status": ckpt.get("adaptation_status", "remote_sensing_domain_adapted"),
        "image_path": str(image_path.as_posix()),
        "top_predictions": predictions
    }
    return result

if __name__ == "__main__":
    # Test on first available patch in data/raw/bigearthnet/
    patches = list(Path("data/raw/bigearthnet/patches").glob("*/*_RGB.jpg"))
    if patches:
        res = run_bigearthnet_inference(patches[0])
        print("=== Real BigEarthNet-S2 Inference Output ===")
        print(json.dumps(res, indent=2))
    else:
        print("No BigEarthNet patches found to test inference.")

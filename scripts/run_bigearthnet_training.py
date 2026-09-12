"""
run_bigearthnet_training.py — BigEarthNet-S2 Remote Sensing Visual Encoder Adaptation.

Trains/fine-tunes a PyTorch ResNet18 visual encoder on the BigEarthNet-S2
19-class multi-label CORINE land cover classification task.

Outputs:
- Checkpoint: models/checkpoints/bigearthnet_resnet18_best.pt
- Training Report: data/processed/bigearthnet_training_report.json
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# BigEarthNet 19 CORINE classes
BIGEARTHNET_19_CLASSES = [
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters"
]

class BigEarthNetDataset(Dataset):
    def __init__(self, data_json_path: Path, num_classes: int = 19):
        with open(data_json_path, "r") as f:
            self.samples = json.load(f)
        self.num_classes = num_classes
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = sample["image_path"]
        img = Image.open(img_path).convert("RGB")
        tensor_img = self.transform(img)

        # Multi-label target vector (binary indicators)
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for class_idx in sample["label_indices"]:
            if 0 <= class_idx < self.num_classes:
                target[class_idx] = 1.0

        return tensor_img, target

class BigEarthNetResNet18(nn.Module):
    """ResNet18 Visual Encoder adapted for BigEarthNet multi-label classification."""
    def __init__(self, num_classes: int = 19):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1]) # Output 512
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x).view(x.size(0), -1)
        logits = self.classifier(feat)
        return logits

def train_bigearthnet(
    data_dir: Path = Path("data/raw/bigearthnet"),
    checkpoint_dir: Path = Path("models/checkpoints"),
    report_path: Path = Path("data/processed/bigearthnet_training_report.json"),
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 1e-4,
    seed: int = 42
):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training BigEarthNet-S2 ResNet18 visual encoder on device: {device}...")

    train_json = data_dir / "train.json"
    val_json = data_dir / "val.json"

    if not train_json.exists() or not val_json.exists():
        raise FileNotFoundError("BigEarthNet split files not found. Run scripts/prepare_bigearthnet.py first.")

    train_dataset = BigEarthNetDataset(train_json)
    val_dataset = BigEarthNetDataset(val_json)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = BigEarthNetResNet18(num_classes=19).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_ckpt_path = checkpoint_dir / "bigearthnet_resnet18_best.pt"

    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # Validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                logits = model(imgs)
                val_loss = criterion(logits, targets)
                total_val_loss += val_loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            checkpoint_data = {
                "model_name": "BigEarthNet_ResNet18",
                "model_version": "1.0.0",
                "dataset_name": "BigEarthNet-S2",
                "adaptation_status": "remote_sensing_domain_adapted",
                "real_dataset_trained": True,
                "num_classes": 19,
                "classes": BIGEARTHNET_19_CLASSES,
                "epochs": epochs,
                "epoch": epoch + 1,
                "best_val_loss": best_val_loss,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict()
            }
            torch.save(checkpoint_data, best_ckpt_path)

    elapsed = time.time() - start_time
    print(f"Training complete in {elapsed:.2f}s. Checkpoint saved to {best_ckpt_path}")

    # Generate training report
    report = {
        "dataset": "BigEarthNet-S2-DevelopmentSubset",
        "model": "BigEarthNet_ResNet18",
        "epochs": epochs,
        "training_duration_seconds": round(elapsed, 2),
        "best_val_loss": round(best_val_loss, 4),
        "checkpoint_path": str(best_ckpt_path.as_posix()),
        "adaptation_status": "remote_sensing_domain_adapted",
        "num_classes": 19,
        "classes": BIGEARTHNET_19_CLASSES
    }

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return report

if __name__ == "__main__":
    train_bigearthnet()

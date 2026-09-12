"""
run_bigearthnet_training.py — BigEarthNet.txt Remote Sensing Visual Encoder Adaptation.

[DEPRECATED]
The legacy 19-class multi-label CORINE land cover classification task (BigEarthNet-S2 v1.0) 
has been officially deprecated in favor of the BigEarthNet.txt multi-modal dataset.

Authentic raster acquisition for BigEarthNet.txt is currently BLOCKED.
Training cannot proceed until data is acquired.
"""
from __future__ import annotations

import sys
import torch
import torch.nn as nn
from torchvision import models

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

def train_bigearthnet(*args, **kwargs):
    raise NotImplementedError(
        "Phase 5.13C Blocked: The legacy BigEarthNet-S2 19-class classification task is deprecated. "
        "The authoritative dataset is BigEarthNet.txt. Authentic raster acquisition is currently blocked. "
        "Training cannot proceed."
    )

if __name__ == "__main__":
    train_bigearthnet()

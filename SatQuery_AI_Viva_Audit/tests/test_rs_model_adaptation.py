"""
test_rs_model_adaptation.py — Verification Suite for Authentic EuroSAT Remote-Sensing Model Adaptation.

Tests:
1. Dataset discovery: detects authentic EuroSAT directory and image files.
2. Class discovery: discovers exactly the 10 official EuroSAT land-cover classes.
3. Deterministic split: ensures stratified train/val splits are deterministic across runs.
4. Checkpoint schema: validates all required keys, provenance metadata, and tensor shapes.
5. Provenance schema: verifies machine-readable provenance JSON fields and status.
6. Checkpoint loading: confirms satquery_rs_resnet18_eurosat.pt loads into PyTorch correctly.
7. Inference output: verifies predicted class, probabilities sum to 1.0, and top-k output shape.
8. Synthetic-data guard: verifies synthetic noise fixtures are rejected.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch
import numpy as np
from PIL import Image

from scripts.train_rs_model_adaptation import (
    discover_and_split_dataset,
    verify_authentic_images,
    build_model,
    compute_detailed_metrics
)
from scripts.test_rs_model_inference import (
    load_adapted_rs_model,
    run_rs_inference,
    is_synthetic_noise_image
)

EUROSAT_DIR = Path("data/raw/eurosat/eurosat/2750")
SAMPLE_EUROSAT_IMG = Path("data/samples/optical_sar/sentinel2_optical_river.png")
CHECKPOINT_PATH = Path("models/checkpoints/satquery_rs_resnet18_eurosat.pt")
PROVENANCE_PATH = Path("data/processed/rs_adaptation_provenance.json")

requires_raw_eurosat = pytest.mark.skipif(
    not EUROSAT_DIR.exists(),
    reason="Raw EuroSAT 27,000-image directory not present locally; checkpoint and provenance manifest are verified directly.",
)

EXPECTED_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]


@requires_raw_eurosat
def test_dataset_and_class_discovery():
    """Verify authentic EuroSAT dataset and 10 class subdirectories exist on disk."""
    assert EUROSAT_DIR.exists(), f"EuroSAT dataset directory missing at {EUROSAT_DIR}"
    class_dirs = sorted([d.name for d in EUROSAT_DIR.iterdir() if d.is_dir()])
    assert class_dirs == EXPECTED_CLASSES
    assert len(class_dirs) == 10

    total_images = len(list(EUROSAT_DIR.glob("*/*.jpg")))
    assert total_images == 27000, f"Expected 27,000 EuroSAT images, found {total_images}"


@requires_raw_eurosat
def test_deterministic_stratified_split():
    """Verify train/val split is deterministic given the same seed."""
    c1, tr1, y_tr1, v1, y_v1 = discover_and_split_dataset(
        dataset_dir=EUROSAT_DIR,
        samples_per_class=50,
        val_split=0.20,
        seed=42
    )
    c2, tr2, y_tr2, v2, y_v2 = discover_and_split_dataset(
        dataset_dir=EUROSAT_DIR,
        samples_per_class=50,
        val_split=0.20,
        seed=42
    )

    assert c1 == c2 == EXPECTED_CLASSES
    assert [p.name for p in tr1] == [p.name for p in tr2]
    assert [p.name for p in v1] == [p.name for p in v2]
    assert y_tr1 == y_tr2
    assert y_v1 == y_v2

    # Verify no train/validation data leakage
    train_set = set(tr1)
    val_set = set(v1)
    assert len(train_set.intersection(val_set)) == 0


def test_checkpoint_schema_and_integrity():
    """Verify checkpoint contains all mandatory keys, shapes, and provenance metadata."""
    assert CHECKPOINT_PATH.exists(), f"Checkpoint missing at {CHECKPOINT_PATH}"
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)

    required_keys = [
        "provenance_status",
        "is_synthetic",
        "classes",
        "dataset_name",
        "val_accuracy",
        "macro_f1",
        "model_state_dict"
    ]
    for key in required_keys:
        assert key in ckpt, f"Checkpoint missing mandatory key: {key}"

    assert ckpt["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert ckpt["is_synthetic"] is False
    assert len(ckpt["classes"]) == 10
    assert ckpt["classes"] == EXPECTED_CLASSES

    # Check layer shapes
    state_dict = ckpt["model_state_dict"]
    assert state_dict["conv1.weight"].shape == torch.Size([64, 3, 7, 7])
    assert state_dict["fc.weight"].shape == torch.Size([10, 512])


def test_provenance_manifest_schema():
    """Verify machine-readable provenance JSON manifest contains exact real metrics and hashes."""
    assert PROVENANCE_PATH.exists(), f"Provenance manifest missing at {PROVENANCE_PATH}"
    with open(PROVENANCE_PATH, "r", encoding="utf-8") as f:
        prov = json.load(f)

    assert prov["model_name"] == "SatQuery_RS_ResNet18"
    assert prov["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert prov["is_synthetic"] is False

    dataset_info = prov["dataset"]
    assert dataset_info["total_samples_discovered"] == 27000
    assert dataset_info["classes"] == EXPECTED_CLASSES

    metrics = prov["metrics"]
    assert metrics["validation_accuracy"] >= 0.85
    assert metrics["macro_f1"] >= 0.85
    assert len(metrics["per_class"]) == 10

    artifact = prov["artifact"]
    assert artifact["checkpoint_path"].endswith("satquery_rs_resnet18_eurosat.pt")
    assert len(artifact["checkpoint_sha256"]) == 64


def test_model_loading_and_inference():
    """Test loading the checkpoint and running forward pass on an authentic validation image."""
    test_img = next((EUROSAT_DIR / "Forest").glob("*.jpg")) if (EUROSAT_DIR / "Forest").exists() else SAMPLE_EUROSAT_IMG
    res = run_rs_inference(test_img, CHECKPOINT_PATH, top_k=5)

    assert res["status"] == "SUCCESS"
    assert res["real_inference_executed"] is True
    assert res["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert res["is_synthetic"] is False
    assert res["predicted_class"] in EXPECTED_CLASSES
    assert 0.0 <= res["confidence"] <= 1.0

    predictions = res["top_predictions"]
    assert len(predictions) == 5
    probs = [p["probability"] for p in predictions]
    assert all(0.0 <= p <= 1.0 for p in probs)
    # Check descending order
    assert probs == sorted(probs, reverse=True)


def test_synthetic_data_guard_rejection(tmp_path):
    """Verify that synthetic random-noise imagery is rejected by the guard."""
    # Create synthetic uniform noise image
    noise_path = tmp_path / "synthetic_noise.jpg"
    arr = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    Image.fromarray(arr).save(noise_path, format="JPEG")

    assert is_synthetic_noise_image(noise_path) is True

    # Real satellite image must not be flagged
    real_img = next((EUROSAT_DIR / "SeaLake").glob("*.jpg")) if (EUROSAT_DIR / "SeaLake").exists() else SAMPLE_EUROSAT_IMG
    assert is_synthetic_noise_image(real_img) is False

    # Inference script must reject synthetic noise
    with pytest.raises(ValueError, match="REJECTED.*uniform random noise"):
        run_rs_inference(noise_path, CHECKPOINT_PATH, reject_synthetic=True)


def test_compute_metrics_correctness():
    """Verify confusion matrix, accuracy, and macro F1 formulas with known values."""
    classes = ["A", "B"]
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    m = compute_detailed_metrics(y_true, y_pred, classes)
    assert m["accuracy"] == 0.75
    # Class A: TP=1, FP=0, FN=1 -> Prec=1.0, Rec=0.5, F1=2/3
    # Class B: TP=2, FP=1, FN=0 -> Prec=2/3, Rec=1.0, F1=4/5
    assert m["per_class"]["A"]["f1_score"] == round(2/3, 4)
    assert m["per_class"]["B"]["f1_score"] == round(4/5, 4)
    expected_macro = round(((2/3) + (4/5)) / 2, 4)
    assert m["macro_f1"] == expected_macro

"""
tests/test_phase5_14g_vrsbench_provisioning.py

Phase 5.14G data integrity tests for authentic VRSBench evaluation data.
These tests verify that the acquired dataset is structurally correct and complete.
They do NOT run the benchmark.
"""
import json
import re
from pathlib import Path

import pytest

DATASET_DIR = Path("data/benchmarks/vrsbench")
IMAGES_DIR = DATASET_DIR / "Images_val"
PROVENANCE_FILE = DATASET_DIR / "provenance.json"
ANNOTATION_FILES = [
    "VRSBench_EVAL_vqa.json",
    "VRSBench_EVAL_Cap.json",
    "VRSBench_EVAL_referring.json",
]

# Skip entire module if data not acquired yet
pytestmark = pytest.mark.skipif(
    not DATASET_DIR.exists(),
    reason="VRSBench dataset not acquired — run scripts/acquire_vrsbench.py"
)


def test_provenance_exists():
    """provenance.json must exist and be valid JSON."""
    assert PROVENANCE_FILE.exists(), "provenance.json missing"
    data = json.loads(PROVENANCE_FILE.read_text(encoding="utf-8"))
    assert data["dataset"] == "VRSBench"
    assert data["source"] == "xiang709/VRSBench"
    assert "acquisition_timestamp" in data
    assert "revision" in data


def test_annotation_files_exist_and_load():
    """All three official annotation JSON files must exist and be non-empty."""
    for fname in ANNOTATION_FILES:
        fpath = DATASET_DIR / fname
        assert fpath.exists(), f"Missing annotation file: {fname}"
        data = json.loads(fpath.read_text(encoding="utf-8"))
        assert isinstance(data, list), f"{fname} must be a JSON array"
        assert len(data) > 0, f"{fname} is empty"


def test_vqa_annotation_count():
    """VQA annotation file must have the expected count of items."""
    data = json.loads((DATASET_DIR / "VRSBench_EVAL_vqa.json").read_text(encoding="utf-8"))
    assert len(data) == 37409, f"Expected 37409 VQA samples, got {len(data)}"


def test_caption_annotation_count():
    """Caption annotation file must have the expected count of items."""
    data = json.loads((DATASET_DIR / "VRSBench_EVAL_Cap.json").read_text(encoding="utf-8"))
    assert len(data) == 9350, f"Expected 9350 caption samples, got {len(data)}"


def test_grounding_annotation_count():
    """Grounding annotation file must have the expected count of items."""
    data = json.loads((DATASET_DIR / "VRSBench_EVAL_referring.json").read_text(encoding="utf-8"))
    assert len(data) == 16159, f"Expected 16159 grounding samples, got {len(data)}"


def test_images_directory_exists_and_has_correct_count():
    """Images_val directory must exist with exactly 9350 PNG files."""
    assert IMAGES_DIR.exists(), "Images_val directory missing"
    images = list(IMAGES_DIR.glob("*.png"))
    assert len(images) == 9350, f"Expected 9350 images, got {len(images)}"


def test_images_are_pngs_not_synthetic():
    """All files in Images_val must be .png and none should have synthetic/fixture names."""
    for img in IMAGES_DIR.iterdir():
        assert img.suffix.lower() == ".png", f"Non-PNG file found: {img.name}"
        name_lower = img.name.lower()
        assert "synthetic" not in name_lower, f"Synthetic fixture found: {img.name}"
        assert "fixture" not in name_lower, f"Fixture file found: {img.name}"
        assert name_lower.startswith("test_") is False or "_" in name_lower[5:], (
            f"Possible test fixture: {img.name}"
        )


def test_representative_images_openable():
    """A sample of 10 images must be openable by PIL."""
    from PIL import Image
    images = sorted(IMAGES_DIR.glob("*.png"))
    step = len(images) // 10
    for img_path in images[::step][:10]:
        try:
            with Image.open(img_path) as im:
                w, h = im.size
            assert w > 0 and h > 0, f"Zero dimension image: {img_path.name}"
        except Exception as e:
            pytest.fail(f"Failed to open {img_path.name}: {e}")


def test_all_annotation_image_refs_resolve():
    """Every image_id in every annotation file must resolve to an actual file."""
    image_names = {f.name for f in IMAGES_DIR.glob("*.png")}
    missing = []
    for fname in ANNOTATION_FILES:
        data = json.loads((DATASET_DIR / fname).read_text(encoding="utf-8"))
        for item in data:
            img_id = item.get("image_id") or item.get("image") or item.get("img_id", "")
            if img_id:
                basename = Path(img_id).name
                if basename not in image_names:
                    missing.append((fname, img_id))
    assert len(missing) == 0, f"{len(missing)} unresolved image references: {missing[:5]}"


def test_grounding_bbox_format_parseable():
    """All grounding ground_truth values must match the {<x1><y1><x2><y2>} format."""
    pat = re.compile(r"\{<(\d+)><(\d+)><(\d+)><(\d+)>\}")
    data = json.loads((DATASET_DIR / "VRSBench_EVAL_referring.json").read_text(encoding="utf-8"))
    unparseable = [
        item.get("ground_truth", "")
        for item in data
        if not pat.search(str(item.get("ground_truth", "")))
    ]
    assert len(unparseable) == 0, (
        f"{len(unparseable)} grounding items have unparseable bbox: {unparseable[:3]}"
    )


def test_provenance_verification_status_is_verified():
    """Provenance must report VERIFIED status."""
    data = json.loads(PROVENANCE_FILE.read_text(encoding="utf-8"))
    assert data["verification_status"] == "VERIFIED", (
        f"Expected VERIFIED, got: {data['verification_status']}"
    )
    assert data["missing_references"] == 0
    assert data["image_count"] == 9350

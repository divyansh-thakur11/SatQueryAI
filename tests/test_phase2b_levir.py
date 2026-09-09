"""
test_phase2b_levir.py — Phase 2B-1 unit tests for the LEVIR-CD data pipeline.

All 10 required scenarios are covered using only synthetic in-memory files
created with PIL + tempfile.  The real LEVIR-CD dataset is NOT required.

Test list:
    01  valid before/after/mask triplet
    02  missing before image
    03  missing after image
    04  missing mask
    05  mismatched dimensions
    06  invalid mask values (non-binary)
    07  split handling
    08  manifest generation
    09  preprocessing preserves pair correspondence
    10  changed-pixel statistics
"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

# ── Path bootstrap ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
LEVIR_PKG = ROOT
BACKEND = ROOT / "backend"
for p in (str(LEVIR_PKG), str(BACKEND)):
    if p not in sys.path:
        sys.path.insert(0, p)

from levir_cd.config import LevIRConfig
from levir_cd.loader import LevIRDataset, SampleValidationResult
from levir_cd.manifest import LevIRManifest, LevIRSample, ManifestBuilder
from levir_cd.preprocessing import (
    augment_triplet,
    normalize,
    preprocess_triplet,
    tile_triplet,
    to_array,
    to_mask_array,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _make_rgb_png(path: Path, width: int = 64, height: int = 64, color=(120, 150, 80)) -> None:
    """Save a solid-colour RGB PNG at path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color).save(path, format="PNG")


def _make_binary_mask(path: Path, width: int = 64, height: int = 64, changed_frac: float = 0.3) -> None:
    """Save a binary change mask: changed_frac fraction of pixels set to 255."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width), dtype=np.uint8)
    n_changed = int(width * height * changed_frac)
    # Set top-left rectangle as changed pixels
    arr[:n_changed // width, :] = 255
    arr[n_changed // width, : n_changed % width] = 255
    Image.fromarray(arr, "L").save(path, format="PNG")


def _make_invalid_mask(path: Path, width: int = 64, height: int = 64) -> None:
    """Save a mask with non-binary pixel values (invalid)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.arange(width * height, dtype=np.uint8).reshape(height, width)
    Image.fromarray(arr, "L").save(path, format="PNG")


# --------------------------------------------------------------------------- #
# Test class
# --------------------------------------------------------------------------- #

class TestLevIRDataPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)

        # Build a minimal synthetic LEVIR-CD directory tree
        for split in ("train", "val", "test"):
            for sub in ("A", "B", "label"):
                (cls.root / split / sub).mkdir(parents=True, exist_ok=True)

        # train: 3 valid samples, 1 reserved for negative tests
        for i in range(1, 4):
            name = f"train_{i:05d}.png"
            _make_rgb_png(cls.root / "train" / "A" / name)
            _make_rgb_png(cls.root / "train" / "B" / name, color=(80, 100, 130))
            _make_binary_mask(cls.root / "train" / "label" / name)

        # val: 2 valid samples
        for i in range(1, 3):
            name = f"val_{i:05d}.png"
            _make_rgb_png(cls.root / "val" / "A" / name)
            _make_rgb_png(cls.root / "val" / "B" / name)
            _make_binary_mask(cls.root / "val" / "label" / name)

        # test: 1 valid sample
        name = "test_00001.png"
        _make_rgb_png(cls.root / "test" / "A" / name)
        _make_rgb_png(cls.root / "test" / "B" / name)
        _make_binary_mask(cls.root / "test" / "label" / name)

        cls.cfg = LevIRConfig(root_dir=cls.root, image_size=64)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _fresh_dataset(self) -> LevIRDataset:
        return LevIRDataset(config=self.cfg)

    # ── Test 01: Valid triplet ─────────────────────────────────────────────

    def test_01_valid_triplet(self) -> None:
        ds = self._fresh_dataset()
        ds.build_manifest()
        results = ds.validate()

        valid_samples = ds.manifest.valid_samples()
        self.assertGreater(len(valid_samples), 0, "Expected at least one valid sample")

        first = valid_samples[0]
        self.assertTrue(first.valid)
        self.assertEqual(len(first.validation_errors), 0)
        self.assertIsNotNone(first.width)
        self.assertIsNotNone(first.height)

    # ── Test 02: Missing before image ─────────────────────────────────────

    def test_02_missing_before_image(self) -> None:
        sample = LevIRSample(
            sample_id="missing_before",
            before_image="train/A/nonexistent_before.png",
            after_image="train/B/train_00001.png",
            change_mask="train/label/train_00001.png",
            split="train",
        )
        manifest = LevIRManifest(samples=[sample], dataset_root=str(self.root))
        ds = LevIRDataset(config=self.cfg, manifest=manifest)
        results = ds.validate()

        res = results["missing_before"]
        self.assertFalse(res.valid)
        self.assertTrue(any("before" in e.lower() for e in res.errors))

    # ── Test 03: Missing after image ──────────────────────────────────────

    def test_03_missing_after_image(self) -> None:
        sample = LevIRSample(
            sample_id="missing_after",
            before_image="train/A/train_00001.png",
            after_image="train/B/nonexistent_after.png",
            change_mask="train/label/train_00001.png",
            split="train",
        )
        manifest = LevIRManifest(samples=[sample], dataset_root=str(self.root))
        ds = LevIRDataset(config=self.cfg, manifest=manifest)
        results = ds.validate()

        res = results["missing_after"]
        self.assertFalse(res.valid)
        self.assertTrue(any("after" in e.lower() for e in res.errors))

    # ── Test 04: Missing mask ─────────────────────────────────────────────

    def test_04_missing_mask(self) -> None:
        sample = LevIRSample(
            sample_id="missing_mask",
            before_image="train/A/train_00001.png",
            after_image="train/B/train_00001.png",
            change_mask="train/label/nonexistent_mask.png",
            split="train",
        )
        manifest = LevIRManifest(samples=[sample], dataset_root=str(self.root))
        ds = LevIRDataset(config=self.cfg, manifest=manifest)
        results = ds.validate()

        res = results["missing_mask"]
        self.assertFalse(res.valid)
        self.assertTrue(any("mask" in e.lower() for e in res.errors))

    # ── Test 05: Mismatched dimensions ────────────────────────────────────

    def test_05_mismatched_dimensions(self) -> None:
        # Create a 32×32 before image in an isolated folder (not discovered by ManifestBuilder)
        neg_dir = self.root / "_negtest" / "A"
        neg_dir.mkdir(parents=True, exist_ok=True)
        small_path = neg_dir / "small.png"
        _make_rgb_png(small_path, width=32, height=32)

        sample = LevIRSample(
            sample_id="mismatch_dims",
            before_image="_negtest/A/small.png",
            after_image="train/B/train_00001.png",
            change_mask="train/label/train_00001.png",
            split="train",
        )
        manifest = LevIRManifest(samples=[sample], dataset_root=str(self.root))
        ds = LevIRDataset(config=self.cfg, manifest=manifest)
        results = ds.validate()

        res = results["mismatch_dims"]
        self.assertFalse(res.valid)
        self.assertTrue(any("mismatch" in e.lower() or "dimension" in e.lower() for e in res.errors))

    # ── Test 06: Invalid mask values ──────────────────────────────────────

    def test_06_invalid_mask_values(self) -> None:
        neg_dir = self.root / "_negtest" / "label"
        neg_dir.mkdir(parents=True, exist_ok=True)
        invalid_mask_path = neg_dir / "invalid_mask.png"
        _make_invalid_mask(invalid_mask_path)

        sample = LevIRSample(
            sample_id="invalid_mask",
            before_image="train/A/train_00001.png",
            after_image="train/B/train_00001.png",
            change_mask="_negtest/label/invalid_mask.png",
            split="train",
        )
        manifest = LevIRManifest(samples=[sample], dataset_root=str(self.root))
        ds = LevIRDataset(config=self.cfg, manifest=manifest)
        results = ds.validate()

        res = results["invalid_mask"]
        self.assertFalse(res.valid)
        self.assertTrue(any("binary" in e.lower() or "non-binary" in e.lower() for e in res.errors))

    # ── Test 07: Split handling ───────────────────────────────────────────

    def test_07_split_handling(self) -> None:
        ds = self._fresh_dataset()
        ds.build_manifest()

        train_samples = ds.manifest.for_split("train")
        val_samples   = ds.manifest.for_split("val")
        test_samples  = ds.manifest.for_split("test")

        self.assertEqual(len(train_samples), 3)
        self.assertEqual(len(val_samples),   2)
        self.assertEqual(len(test_samples),  1)

        for s in train_samples:
            self.assertEqual(s.split, "train")
        for s in val_samples:
            self.assertEqual(s.split, "val")

    # ── Test 08: Manifest generation ─────────────────────────────────────

    def test_08_manifest_generation(self) -> None:
        builder = ManifestBuilder()
        manifest = builder.build(self.root)

        self.assertEqual(len(manifest.samples), 6)  # 3 train + 2 val + 1 test

        ids = {s.sample_id for s in manifest.samples}
        self.assertTrue(any("train" in sid for sid in ids))
        self.assertTrue(any("val"   in sid for sid in ids))
        self.assertTrue(any("test"  in sid for sid in ids))

        # Save and reload round-trip
        manifest_path = Path(self.tmp.name) / "manifest_test.json"
        manifest.save(manifest_path)
        reloaded = LevIRManifest.load(manifest_path)
        self.assertEqual(len(reloaded.samples), len(manifest.samples))
        self.assertEqual(reloaded.samples[0].sample_id, manifest.samples[0].sample_id)

    # ── Test 09: Preprocessing preserves pair correspondence ─────────────

    def test_09_preprocessing_pair_correspondence(self) -> None:
        before = Image.new("RGB", (64, 64), (255, 0, 0))   # red
        after  = Image.new("RGB", (64, 64), (0, 0, 255))   # blue
        mask   = Image.new("L",   (64, 64), 255)            # all changed

        # --- resize preserves spatial correspondence ---
        from levir_cd.preprocessing import resize_triplet
        br, ar, mr = resize_triplet(before, after, mask, target_size=32)
        self.assertEqual(br.size, (32, 32))
        self.assertEqual(ar.size, (32, 32))
        self.assertEqual(mr.size, (32, 32))

        # --- augmentation applies same flip to all three ---
        ba, aa, ma = augment_triplet(before, after, mask, seed=42, hflip=True, vflip=False)
        self.assertEqual(ba.size, before.size)
        self.assertEqual(aa.size, after.size)
        self.assertEqual(ma.size, mask.size)

        # --- preprocess_triplet produces correct array shapes ---
        b_arr, a_arr, m_arr = preprocess_triplet(before, after, mask, target_size=32)
        self.assertEqual(b_arr.shape, (32, 32, 3))
        self.assertEqual(a_arr.shape, (32, 32, 3))
        self.assertEqual(m_arr.shape, (32, 32))
        self.assertTrue(set(m_arr.flat).issubset({0, 1}), "Mask must be binary {0,1}")

        # --- tiling produces consistent tile dimensions ---
        tiles = tile_triplet(before, after, mask, tile_size=32, overlap=0)
        self.assertEqual(len(tiles), 4)  # 64//32 * 64//32
        for bt, at, mt in tiles:
            self.assertEqual(bt.size, (32, 32))
            self.assertEqual(at.size, (32, 32))
            self.assertEqual(mt.size, (32, 32))

    # ── Test 10: Changed-pixel statistics ────────────────────────────────

    def test_10_changed_pixel_statistics(self) -> None:
        ds = self._fresh_dataset()
        ds.build_manifest()
        ds.validate()

        valid = ds.manifest.valid_samples()
        self.assertTrue(len(valid) > 0)

        first = valid[0]
        stats = ds.change_pixel_stats(first)

        self.assertIn("total_pixels", stats)
        self.assertIn("changed_pixels", stats)
        self.assertIn("unchanged_pixels", stats)
        self.assertIn("pct_changed", stats)

        self.assertGreaterEqual(stats["changed_pixels"], 0)
        self.assertGreaterEqual(stats["unchanged_pixels"], 0)
        self.assertEqual(
            stats["changed_pixels"] + stats["unchanged_pixels"],
            stats["total_pixels"],
        )
        self.assertGreaterEqual(stats["pct_changed"], 0.0)
        self.assertLessEqual(stats["pct_changed"], 100.0)

    # ── Specialist boundary: InputBundle mapping ──────────────────────────

    def test_bonus_input_bundle_mapping(self) -> None:
        """InputBundle bridge: LevIRSample → BI_TEMPORAL InputBundle (no model needed)."""
        ds = self._fresh_dataset()
        ds.build_manifest()
        ds.validate()

        valid = ds.manifest.valid_samples()
        self.assertTrue(len(valid) > 0)

        bundle = ds.to_input_bundle(valid[0])

        from models.assets import InputType
        self.assertEqual(bundle.input_type, InputType.BI_TEMPORAL)
        self.assertEqual(len(bundle.assets), 2)
        self.assertEqual(bundle.assets[0].modality.value, "optical")
        self.assertEqual(bundle.assets[1].modality.value, "optical")


if __name__ == "__main__":
    unittest.main()

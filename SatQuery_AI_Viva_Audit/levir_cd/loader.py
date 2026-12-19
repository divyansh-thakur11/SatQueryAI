"""
loader.py — LEVIR-CD dataset loader.

Validates (before, after, mask) triplets, inspects physical image dimensions,
detects missing and corrupt files, and exposes per-split iterators and
dataset-level statistics.

Design principles:
- Never silently discard invalid samples; mark them and expose errors.
- Validate that before/after/mask dimensions match within each triplet.
- Validate that change masks are binary (0 / 255 pixels only).
- Compatible with Phase 2A InputBundle: each valid sample maps cleanly to
  InputBundle(assets=[before_asset, after_asset], input_type=BI_TEMPORAL).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from levir_cd.config import LevIRConfig, default_config
from levir_cd.manifest import LevIRManifest, LevIRSample, ManifestBuilder

logger = logging.getLogger(__name__)

# Mask pixel values allowed in a binary change mask
_VALID_MASK_VALUES = {0, 255}


class SampleValidationResult:
    """Holds detailed validation outcome for a single sample."""

    __slots__ = ("sample", "errors", "warnings")

    def __init__(self, sample: LevIRSample) -> None:
        self.sample = sample
        self.errors: List[str] = []
        self.warnings: List[str] = []

    @property
    def valid(self) -> bool:
        return len(self.errors) == 0


class LevIRDataset:
    """
    Dataset loader for LEVIR-CD.

    Usage::

        cfg = LevIRConfig(root_dir=Path("/data/levir_cd"))
        ds = LevIRDataset(cfg)
        ds.validate()
        stats = ds.statistics()
        for sample in ds.iter_split("train"):
            before_img, after_img, mask = ds.load_triplet(sample)
    """

    def __init__(
        self,
        config: Optional[LevIRConfig] = None,
        manifest: Optional[LevIRManifest] = None,
    ) -> None:
        self.config = config or default_config
        self._manifest: Optional[LevIRManifest] = manifest
        self._validation_results: Dict[str, SampleValidationResult] = {}

    # ── Manifest access ────────────────────────────────────────────────────

    def build_manifest(self, splits: List[str] = None) -> LevIRManifest:
        """Scan the root directory and build a manifest from discovered files."""
        builder = ManifestBuilder()
        self._manifest = builder.build(self.config.root_dir, splits=splits)
        return self._manifest

    @property
    def manifest(self) -> LevIRManifest:
        if self._manifest is None:
            self.build_manifest()
        return self._manifest  # type: ignore[return-value]

    # ── Validation ─────────────────────────────────────────────────────────

    def validate(self, max_samples: Optional[int] = None) -> Dict[str, SampleValidationResult]:
        """
        Validate all (or up to max_samples) samples in the manifest.

        Checks:
        - before / after / mask files exist and are readable
        - dimensions of before, after, and mask match exactly
        - mask contains only binary values {0, 255}

        Mutates each LevIRSample in-place (sets .valid, .validation_errors,
        .width, .height).

        Returns:
            dict mapping sample_id → SampleValidationResult
        """
        results: Dict[str, SampleValidationResult] = {}
        samples = self.manifest.samples
        if max_samples is not None:
            samples = samples[:max_samples]

        for sample in samples:
            result = self._validate_sample(sample)
            results[sample.sample_id] = result

            # Write validation outcome back onto the sample
            sample.valid = result.valid
            sample.validation_errors = result.errors

        self._validation_results = results
        invalid_count = sum(1 for r in results.values() if not r.valid)
        logger.info(
            "Validation complete: %d/%d samples valid, %d invalid",
            len(results) - invalid_count, len(results), invalid_count,
        )
        return results

    def _validate_sample(self, sample: LevIRSample) -> SampleValidationResult:
        result = SampleValidationResult(sample)
        root = self.config.root_dir

        before_path = root / sample.before_image
        after_path = root / sample.after_image
        mask_path = root / sample.change_mask

        before_img = self._load_image(before_path, "before", result)
        after_img = self._load_image(after_path, "after", result)
        mask_img = self._load_image(mask_path, "mask", result)

        if result.errors:
            return result  # Cannot check dimensions if any file is unreadable

        # Dimension checks
        bw, bh = before_img.size  # type: ignore[union-attr]
        aw, ah = after_img.size   # type: ignore[union-attr]
        mw, mh = mask_img.size    # type: ignore[union-attr]

        if (bw, bh) != (aw, ah):
            result.errors.append(
                f"Dimension mismatch: before ({bw}×{bh}) ≠ after ({aw}×{ah})."
            )
        if (bw, bh) != (mw, mh):
            result.errors.append(
                f"Dimension mismatch: before ({bw}×{bh}) ≠ mask ({mw}×{mh})."
            )

        if not result.errors:
            sample.width, sample.height = bw, bh

        # Binary mask check
        if mask_img is not None:
            gray = mask_img.convert("L")
            try:
                pixel_data = gray.get_flattened_data()  # Pillow 14+
            except AttributeError:
                pixel_data = gray.getdata()              # Pillow < 14
            unique_vals = set(pixel_data)
            invalid_vals = unique_vals - _VALID_MASK_VALUES
            if invalid_vals:
                result.errors.append(
                    f"Mask contains non-binary pixel values: {sorted(invalid_vals)}. "
                    f"Expected only {{0, 255}}."
                )

        return result

    @staticmethod
    def _load_image(
        path: Path, role: str, result: SampleValidationResult
    ) -> Optional[Image.Image]:
        if not path.exists():
            result.errors.append(f"Missing {role} file: {path}")
            return None
        try:
            img = Image.open(path)
            img.load()
            return img
        except (UnidentifiedImageError, OSError) as exc:
            result.errors.append(f"Corrupt {role} file ({path}): {exc}")
            return None

    # ── Iteration ──────────────────────────────────────────────────────────

    def iter_split(self, split: str, valid_only: bool = True) -> Iterator[LevIRSample]:
        """Iterate over samples in the given split."""
        for sample in self.manifest.for_split(split):
            if valid_only and not sample.valid:
                continue
            yield sample

    # ── Loading ────────────────────────────────────────────────────────────

    def load_triplet(
        self, sample: LevIRSample
    ) -> Tuple[Image.Image, Image.Image, Image.Image]:
        """
        Load and return (before_img, after_img, mask_img) as PIL Images.

        Raises FileNotFoundError / ImageProcessingError on corrupt/missing files.
        """
        root = self.config.root_dir
        before = Image.open(root / sample.before_image).convert("RGB")
        after = Image.open(root / sample.after_image).convert("RGB")
        mask = Image.open(root / sample.change_mask).convert("L")
        return before, after, mask

    # ── InputBundle bridge ─────────────────────────────────────────────────

    def to_input_bundle(self, sample: LevIRSample) -> "InputBundle":  # noqa: F821
        """
        Map a validated LevIRSample to a Phase 2A InputBundle(BI_TEMPORAL).

        Import is deferred to avoid circular dependency at package level.
        The returned bundle can be passed directly to the AgentController.
        """
        import sys, os
        backend_dir = Path(__file__).resolve().parent.parent / "backend"
        if str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))

        from models.assets import InputAsset, InputBundle, InputType, Modality

        root = self.config.root_dir
        before_asset = InputAsset(
            asset_id=f"{sample.sample_id}_before",
            file_path=root / sample.before_image,
            filename=Path(sample.before_image).name,
            mime_type="image/png",
            format="PNG",
            modality=Modality.OPTICAL,
        )
        after_asset = InputAsset(
            asset_id=f"{sample.sample_id}_after",
            file_path=root / sample.after_image,
            filename=Path(sample.after_image).name,
            mime_type="image/png",
            format="PNG",
            modality=Modality.OPTICAL,
        )
        return InputBundle.from_bitemporal_pair(before_asset, after_asset)

    # ── Statistics ─────────────────────────────────────────────────────────

    def statistics(self) -> Dict:
        """Return dataset-level statistics (no full pixel scan required)."""
        manifest_summary = self.manifest.summary()
        val_counts = {
            "validated": len(self._validation_results),
            "valid": sum(1 for r in self._validation_results.values() if r.valid),
            "invalid": sum(1 for r in self._validation_results.values() if not r.valid),
        }
        return {
            "manifest": manifest_summary,
            "validation": val_counts,
            "config": {
                "root_dir": str(self.config.root_dir),
                "image_size": self.config.image_size,
            },
        }

    def change_pixel_stats(self, sample: LevIRSample) -> Dict:
        """
        Compute changed-pixel statistics for a single sample.

        Returns pixel counts and percentage without loading the full before/after.
        Only the mask is needed.
        """
        root = self.config.root_dir
        mask_path = root / sample.change_mask
        if not mask_path.exists():
            return {"error": f"Mask not found: {mask_path}"}

        mask = Image.open(mask_path).convert("L")
        try:
            pixel_data = mask.get_flattened_data()  # Pillow 14+
        except AttributeError:
            pixel_data = mask.getdata()              # Pillow < 14
        pixels = list(pixel_data)
        total = len(pixels)
        changed = sum(1 for p in pixels if p > 0)
        unchanged = total - changed
        pct_changed = (changed / total * 100) if total > 0 else 0.0

        return {
            "total_pixels": total,
            "changed_pixels": changed,
            "unchanged_pixels": unchanged,
            "pct_changed": round(pct_changed, 4),
        }

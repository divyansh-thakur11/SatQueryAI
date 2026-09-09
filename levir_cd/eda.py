"""
eda.py — Lightweight EDA (Exploratory Data Analysis) for LEVIR-CD.

Reports:
    - Sample counts (total / train / val / test)
    - Dimension distribution
    - Missing and corrupt file counts
    - Before/after image pixel statistics (mean, std, min, max)
    - Change-mask statistics (% changed, % unchanged)
    - Distribution of changed vs unchanged pixels across samples

Visualization:
    - Generates a BEFORE | AFTER | CHANGE MASK composite for a small sample.

Does NOT scan the entire dataset for visualization.
"""
from __future__ import annotations

import io
import logging
import textwrap
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from levir_cd.config import LevIRConfig, default_config
from levir_cd.loader import LevIRDataset
from levir_cd.manifest import LevIRSample
from levir_cd.preprocessing import to_array, to_mask_array

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Text report
# --------------------------------------------------------------------------- #

def run_eda(
    dataset: LevIRDataset,
    n_validate: Optional[int] = None,
    n_pixel_stats: int = 5,
) -> Dict:
    """
    Run EDA and return a structured report dictionary.

    Parameters
    ----------
    dataset:        A LevIRDataset instance (may or may not be pre-validated).
    n_validate:     Max samples to validate (None = all). Keep small for speed.
    n_pixel_stats:  Number of samples to use for per-pixel statistics.
    """
    # Validation pass
    val_results = dataset.validate(max_samples=n_validate)

    valid_samples = dataset.manifest.valid_samples()
    invalid_samples = dataset.manifest.invalid_samples()

    # Split counts
    split_counts = {
        spl: len(dataset.manifest.for_split(spl))
        for spl in ("train", "val", "test")
    }

    # Dimension summary
    dims = [(s.width, s.height) for s in valid_samples if s.width and s.height]
    unique_dims = list(set(dims))

    # Corrupt / missing errors
    all_errors: List[str] = []
    for r in val_results.values():
        all_errors.extend(r.errors)

    # Per-pixel statistics on a small sample
    pixel_stats = _compute_pixel_stats(dataset, valid_samples[:n_pixel_stats])

    # Change-mask statistics across available samples
    change_stats = _compute_change_stats(dataset, valid_samples[:max(n_pixel_stats, 10)])

    report = {
        "total_samples": len(dataset.manifest.samples),
        "valid_samples": len(valid_samples),
        "invalid_samples": len(invalid_samples),
        "split_counts": split_counts,
        "unique_dimensions": unique_dims,
        "validation_errors": all_errors,
        "image_pixel_stats": pixel_stats,
        "change_mask_stats": change_stats,
    }

    _print_report(report)
    return report


def _compute_pixel_stats(dataset: LevIRDataset, samples: List[LevIRSample]) -> Dict:
    """Compute mean/std/min/max of before and after images over a small sample."""
    if not samples:
        return {"note": "No valid samples to compute pixel statistics."}

    before_means, after_means = [], []
    before_stds,  after_stds  = [], []

    for s in samples:
        try:
            before_img, after_img, _ = dataset.load_triplet(s)
            b = to_array(before_img)
            a = to_array(after_img)
            before_means.append(b.mean())
            before_stds.append(b.std())
            after_means.append(a.mean())
            after_stds.append(a.std())
        except Exception as exc:
            logger.warning("Pixel stats skip sample %s: %s", s.sample_id, exc)

    if not before_means:
        return {"note": "Failed to compute pixel statistics for any sample."}

    return {
        "n_samples_used": len(before_means),
        "before_mean": float(np.mean(before_means)),
        "before_std":  float(np.mean(before_stds)),
        "after_mean":  float(np.mean(after_means)),
        "after_std":   float(np.mean(after_stds)),
    }


def _compute_change_stats(dataset: LevIRDataset, samples: List[LevIRSample]) -> Dict:
    """Compute changed-pixel statistics across a list of samples."""
    if not samples:
        return {"note": "No valid samples for change statistics."}

    pct_changed_vals: List[float] = []
    for s in samples:
        stats = dataset.change_pixel_stats(s)
        if "error" not in stats:
            pct_changed_vals.append(stats["pct_changed"])

    if not pct_changed_vals:
        return {"note": "No mask data available for change statistics."}

    return {
        "n_samples_used": len(pct_changed_vals),
        "mean_pct_changed":   round(float(np.mean(pct_changed_vals)), 4),
        "median_pct_changed": round(float(np.median(pct_changed_vals)), 4),
        "min_pct_changed":    round(float(np.min(pct_changed_vals)), 4),
        "max_pct_changed":    round(float(np.max(pct_changed_vals)), 4),
    }


def _print_report(report: Dict) -> None:
    lines = [
        "=" * 60,
        "LEVIR-CD EDA Report",
        "=" * 60,
        f"Total samples:   {report['total_samples']}",
        f"Valid samples:   {report['valid_samples']}",
        f"Invalid samples: {report['invalid_samples']}",
        "",
        "Split counts:",
        *[f"  {k}: {v}" for k, v in report["split_counts"].items()],
        "",
        f"Unique dimensions: {report['unique_dimensions'] or 'none (no valid samples)'}",
        "",
        "Image pixel stats:",
        *[f"  {k}: {v}" for k, v in report["image_pixel_stats"].items()],
        "",
        "Change mask stats:",
        *[f"  {k}: {v}" for k, v in report["change_mask_stats"].items()],
    ]
    if report["validation_errors"]:
        lines += ["", "Validation errors (first 10):"]
        for err in report["validation_errors"][:10]:
            lines.append(f"  • {err}")
    lines.append("=" * 60)
    print("\n".join(lines))


# --------------------------------------------------------------------------- #
# Visualization
# --------------------------------------------------------------------------- #

def visualize_sample(
    dataset: LevIRDataset,
    sample: LevIRSample,
    save_path: Optional[Path] = None,
) -> Image.Image:
    """
    Create a side-by-side BEFORE | AFTER | CHANGE MASK composite for one sample.

    The mask is rendered in red on a black background.

    Parameters
    ----------
    save_path:  If provided, the composite is saved as a PNG at this path.

    Returns the composite as a PIL Image.
    """
    try:
        before_img, after_img, mask_img = dataset.load_triplet(sample)
    except Exception as exc:
        raise ValueError(f"Cannot load triplet for sample {sample.sample_id}: {exc}") from exc

    # Resize to a display size for the composite
    display_size = 256
    before_d = before_img.resize((display_size, display_size), Image.LANCZOS)
    after_d  = after_img.resize((display_size, display_size),  Image.LANCZOS)

    # Render change mask as red-on-black RGB
    mask_l = mask_img.resize((display_size, display_size), Image.NEAREST).convert("L")
    mask_arr = np.array(mask_l)
    mask_rgb = np.zeros((display_size, display_size, 3), dtype=np.uint8)
    mask_rgb[mask_arr > 0] = [255, 0, 0]   # red = changed
    mask_d = Image.fromarray(mask_rgb, "RGB")

    # Composite
    gap = 4
    total_w = display_size * 3 + gap * 2
    composite = Image.new("RGB", (total_w, display_size + 20), (30, 30, 30))
    composite.paste(before_d, (0, 0))
    composite.paste(after_d,  (display_size + gap, 0))
    composite.paste(mask_d,   (display_size * 2 + gap * 2, 0))

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        composite.save(save_path)
        logger.info("Visualization saved: %s", save_path)

    return composite

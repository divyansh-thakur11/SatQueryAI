"""
preprocessing.py — Spatially-synchronized preprocessing for LEVIR-CD triplets.

All transformations that involve spatial operations (resize, flip, crop)
are applied identically to BEFORE + AFTER + MASK so spatial correspondence
is never broken.

Design principles:
- Normalization is applied to images only (not the binary mask).
- Mask binarization preserves the 0/1 label convention.
- Augmentations (when enabled) are synchronized using a shared seed.
- Tiling interface is provided for large-image future use.
- Only PIL and numpy are required — no deep-learning framework dependency.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


# --------------------------------------------------------------------------- #
# Type aliases
# --------------------------------------------------------------------------- #
ImageArray = np.ndarray   # float32, shape (H, W, C) or (H, W)
MaskArray  = np.ndarray   # uint8,   shape (H, W), values in {0, 1}


# --------------------------------------------------------------------------- #
# Core preprocessing utilities
# --------------------------------------------------------------------------- #

def to_array(img: Image.Image, mode: str = "RGB") -> np.ndarray:
    """Convert a PIL Image to a float32 numpy array in [0, 1]."""
    return np.array(img.convert(mode), dtype=np.float32) / 255.0


def to_mask_array(mask: Image.Image) -> MaskArray:
    """
    Convert a PIL mask image to a binary uint8 array with values in {0, 1}.

    Pixels > 0 (change) become 1; background (0) stays 0.
    """
    arr = np.array(mask.convert("L"), dtype=np.uint8)
    binary = (arr > 0).astype(np.uint8)
    return binary


def normalize(
    arr: ImageArray,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std:  Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> ImageArray:
    """
    Apply per-channel mean/std normalization to a float32 RGB array.

    Input must already be in [0, 1] (from to_array).
    Mask arrays must NOT be passed here.
    """
    arr = arr.copy()
    for c in range(3):
        arr[:, :, c] = (arr[:, :, c] - mean[c]) / (std[c] + 1e-8)
    return arr


def denormalize(
    arr: ImageArray,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std:  Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> ImageArray:
    """Reverse normalization for visualization purposes."""
    arr = arr.copy()
    for c in range(3):
        arr[:, :, c] = arr[:, :, c] * std[c] + mean[c]
    return np.clip(arr, 0.0, 1.0)


def resize_triplet(
    before: Image.Image,
    after: Image.Image,
    mask: Image.Image,
    target_size: int,
) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """
    Resize before, after, and mask to (target_size × target_size).

    Images use LANCZOS resampling; masks use NEAREST to preserve binary labels.
    """
    size = (target_size, target_size)
    before_r = before.resize(size, Image.LANCZOS)
    after_r  = after.resize(size,  Image.LANCZOS)
    mask_r   = mask.resize(size,   Image.NEAREST)
    return before_r, after_r, mask_r


def preprocess_triplet(
    before: Image.Image,
    after: Image.Image,
    mask: Image.Image,
    target_size: Optional[int] = None,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std:  Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> Tuple[ImageArray, ImageArray, MaskArray]:
    """
    Full preprocessing pipeline for one (before, after, mask) triplet.

    Steps:
    1. Optional spatially-synchronized resize.
    2. Convert to float32 arrays in [0, 1].
    3. Normalize before and after images with per-channel mean/std.
    4. Binarize mask → uint8 {0, 1}.

    Returns:
        (before_arr, after_arr, mask_arr) ready for model input.
    """
    if target_size is not None:
        before, after, mask = resize_triplet(before, after, mask, target_size)

    before_arr = normalize(to_array(before, "RGB"), mean, std)
    after_arr  = normalize(to_array(after,  "RGB"), mean, std)
    mask_arr   = to_mask_array(mask)

    return before_arr, after_arr, mask_arr


# --------------------------------------------------------------------------- #
# Synchronized augmentation
# --------------------------------------------------------------------------- #

def augment_triplet(
    before: Image.Image,
    after: Image.Image,
    mask: Image.Image,
    seed: Optional[int] = None,
    hflip: bool = True,
    vflip: bool = True,
) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """
    Apply optional random spatial augmentations identically to all three images.

    Transformations are synchronized via a shared random state — before, after,
    and mask always receive exactly the same flips.

    Parameters
    ----------
    hflip, vflip:
        Enable random horizontal / vertical flipping (50 % probability each).
    seed:
        Fix randomness for reproducibility in tests.
    """
    rng = random.Random(seed)

    if hflip and rng.random() > 0.5:
        before = before.transpose(Image.FLIP_LEFT_RIGHT)
        after  = after.transpose(Image.FLIP_LEFT_RIGHT)
        mask   = mask.transpose(Image.FLIP_LEFT_RIGHT)

    if vflip and rng.random() > 0.5:
        before = before.transpose(Image.FLIP_TOP_BOTTOM)
        after  = after.transpose(Image.FLIP_TOP_BOTTOM)
        mask   = mask.transpose(Image.FLIP_TOP_BOTTOM)

    return before, after, mask


# --------------------------------------------------------------------------- #
# Tiling interface (for future large-image support)
# --------------------------------------------------------------------------- #

def tile_triplet(
    before: Image.Image,
    after: Image.Image,
    mask: Image.Image,
    tile_size: int,
    overlap: int = 0,
) -> List[Tuple[Image.Image, Image.Image, Image.Image]]:
    """
    Tile a (before, after, mask) triplet into overlapping or non-overlapping
    sub-tiles of (tile_size × tile_size) pixels.

    All three images are sliced with the same bounding boxes.
    Tiles that extend beyond the image boundary are padded with zeros.

    Parameters
    ----------
    tile_size:  Side length of each tile in pixels.
    overlap:    Number of pixels of overlap between adjacent tiles.

    Returns a list of (before_tile, after_tile, mask_tile) PIL Image tuples.
    """
    stride = tile_size - overlap
    W, H = before.size
    tiles: List[Tuple[Image.Image, Image.Image, Image.Image]] = []

    for y in range(0, max(1, H - overlap), stride):
        for x in range(0, max(1, W - overlap), stride):
            x1, y1 = x, y
            x2, y2 = min(x + tile_size, W), min(y + tile_size, H)

            b_tile = before.crop((x1, y1, x2, y2))
            a_tile = after.crop((x1, y1, x2, y2))
            m_tile = mask.crop((x1, y1, x2, y2))

            # Pad to tile_size if edge tile is smaller
            tw, th = b_tile.size
            if tw < tile_size or th < tile_size:
                b_tile = _pad_to(b_tile, tile_size, "RGB")
                a_tile = _pad_to(a_tile, tile_size, "RGB")
                m_tile = _pad_to(m_tile, tile_size, "L")

            tiles.append((b_tile, a_tile, m_tile))

    return tiles


def _pad_to(img: Image.Image, size: int, mode: str) -> Image.Image:
    """Pad image to (size × size) with zeros on the right and bottom."""
    canvas = Image.new(mode, (size, size), 0)
    canvas.paste(img, (0, 0))
    return canvas

"""
config.py — Dataset configuration for LEVIR-CD.

Follows the project's existing pydantic-settings pattern so paths and
preprocessing parameters can be changed via environment variables or a
.env file without touching source code.

Environment variables (all optional, sensible defaults provided):
    LEVIR_ROOT_DIR          absolute path to the dataset root
    LEVIR_IMAGE_SIZE        square crop/resize target (pixels)
    LEVIR_NORM_MEAN         comma-separated per-channel means for RGB
    LEVIR_NORM_STD          comma-separated per-channel stds for RGB
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

# Project root — parent of the levir_cd/ package itself
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LevIRConfig:
    """
    Configuration container for the LEVIR-CD dataset pipeline.

    All path attributes are absolute Paths, derived from the configurable
    root directory.  Sub-directories follow the LEVIR-CD standard layout::

        <root>/
        ├── train/
        │   ├── A/          (before images,  *.png)
        │   ├── B/          (after  images,  *.png)
        │   └── label/      (change masks,   *.png)
        ├── val/
        │   ├── A/
        │   ├── B/
        │   └── label/
        └── test/
            ├── A/
            ├── B/
            └── label/

    Parameters
    ----------
    root_dir:
        Absolute (or project-relative) path to the raw LEVIR-CD directory.
        Defaults to ``data/raw/levir_cd`` relative to the project root.
    image_size:
        Side length (pixels) for square resize / crop during preprocessing.
        LEVIR-CD native tiles are 1024 × 1024; 256 is a common sub-tile size.
    norm_mean:
        Per-channel mean for RGB normalisation (ImageNet defaults).
    norm_std:
        Per-channel std for RGB normalisation (ImageNet defaults).
    """

    def __init__(
        self,
        root_dir: Optional[Path] = None,
        image_size: int = 256,
        norm_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        norm_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        # Allow override via environment variable
        env_root = os.environ.get("LEVIR_ROOT_DIR")
        if root_dir is not None:
            self.root_dir = Path(root_dir).resolve()
        elif env_root:
            self.root_dir = Path(env_root).resolve()
        else:
            self.root_dir = (_PROJECT_ROOT / "data" / "raw" / "levir_cd").resolve()

        env_size = os.environ.get("LEVIR_IMAGE_SIZE")
        self.image_size: int = int(env_size) if env_size else image_size

        env_mean = os.environ.get("LEVIR_NORM_MEAN")
        self.norm_mean: Tuple[float, float, float] = (
            tuple(float(v) for v in env_mean.split(","))  # type: ignore[assignment]
            if env_mean
            else norm_mean
        )

        env_std = os.environ.get("LEVIR_NORM_STD")
        self.norm_std: Tuple[float, float, float] = (
            tuple(float(v) for v in env_std.split(","))  # type: ignore[assignment]
            if env_std
            else norm_std
        )

        # Derived sub-directories (standard LEVIR-CD layout)
        self.train_dir: Path = self.root_dir / "train"
        self.val_dir: Path = self.root_dir / "val"
        self.test_dir: Path = self.root_dir / "test"

        # Interim and processed output locations
        self.interim_dir: Path = (_PROJECT_ROOT / "data" / "interim" / "levir_cd").resolve()
        self.processed_dir: Path = (_PROJECT_ROOT / "data" / "processed" / "levir_cd").resolve()
        self.samples_dir: Path = (_PROJECT_ROOT / "data" / "samples" / "change_detection").resolve()

    def split_dir(self, split: str) -> Path:
        """Return the root directory for the given split (train/val/test)."""
        mapping = {"train": self.train_dir, "val": self.val_dir, "test": self.test_dir}
        if split not in mapping:
            raise ValueError(f"Unknown split '{split}'. Valid: train, val, test.")
        return mapping[split]

    def __repr__(self) -> str:
        return (
            f"LevIRConfig(root={self.root_dir}, image_size={self.image_size}, "
            f"norm_mean={self.norm_mean}, norm_std={self.norm_std})"
        )


# Module-level default — importable directly
default_config = LevIRConfig()

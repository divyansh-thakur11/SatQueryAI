"""
manifest.py — LEVIR-CD sample manifest representation and builder.

A LevIRSample is the atomic unit of the dataset: a (before, after, mask) triplet
with rich metadata.  A LevIRManifest is an ordered, validated collection of
samples belonging to a specific split.

All paths stored in a manifest are *relative to the dataset root* so the
manifest is portable across machines and environments.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class LevIRSample:
    """
    Canonical descriptor for a single LEVIR-CD (before, after, mask) triplet.

    All path fields are relative to the dataset root directory.
    Physical dimensions are populated during manifest validation; they are
    ``None`` when the file has not yet been inspected.
    """
    sample_id: str
    before_image: str       # relative path, e.g. "train/A/train_00001.png"
    after_image: str        # relative path, e.g. "train/B/train_00001.png"
    change_mask: str        # relative path, e.g. "train/label/train_00001.png"
    split: str              # "train", "val", or "test"
    width: Optional[int] = None
    height: Optional[int] = None
    valid: bool = True
    validation_errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> LevIRSample:
        return cls(**data)


@dataclass
class LevIRManifest:
    """Ordered collection of LevIRSample records for one or more splits."""
    samples: List[LevIRSample] = field(default_factory=list)
    dataset_root: str = ""          # absolute root at build time (informational)
    levir_version: str = "LEVIR-CD" # dataset identifier

    # ── Iteration helpers ──────────────────────────────────────────────────
    def for_split(self, split: str) -> List[LevIRSample]:
        """Return samples belonging to a specific split."""
        return [s for s in self.samples if s.split == split]

    def valid_samples(self) -> List[LevIRSample]:
        return [s for s in self.samples if s.valid]

    def invalid_samples(self) -> List[LevIRSample]:
        return [s for s in self.samples if not s.valid]

    # ── Persistence ────────────────────────────────────────────────────────
    def save(self, path: Path) -> None:
        """Serialise to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "levir_version": self.levir_version,
            "dataset_root": self.dataset_root,
            "sample_count": len(self.samples),
            "samples": [s.to_dict() for s in self.samples],
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Manifest saved: %s (%d samples)", path, len(self.samples))

    @classmethod
    def load(cls, path: Path) -> LevIRManifest:
        """Deserialise from JSON."""
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        samples = [LevIRSample.from_dict(s) for s in payload["samples"]]
        return cls(
            samples=samples,
            dataset_root=payload.get("dataset_root", ""),
            levir_version=payload.get("levir_version", "LEVIR-CD"),
        )

    # ── Statistics ─────────────────────────────────────────────────────────
    def summary(self) -> Dict:
        split_counts = {}
        for spl in ("train", "val", "test"):
            split_counts[spl] = len(self.for_split(spl))
        return {
            "total": len(self.samples),
            "valid": len(self.valid_samples()),
            "invalid": len(self.invalid_samples()),
            "splits": split_counts,
        }


class ManifestBuilder:
    """
    Scans a LEVIR-CD directory tree and produces a LevIRManifest.

    Expected layout::

        <root>/<split>/A/<name>.png   — before images
        <root>/<split>/B/<name>.png   — after  images
        <root>/<split>/label/<name>.png — change masks

    Files in A/ drive discovery; B/ and label/ are resolved by matching filename.
    """

    def build(self, root_dir: Path, splits: List[str] = None) -> LevIRManifest:
        if splits is None:
            splits = ["train", "val", "test"]

        samples: List[LevIRSample] = []

        for split in splits:
            split_path = root_dir / split
            before_dir = split_path / "A"
            after_dir = split_path / "B"
            mask_dir = split_path / "label"

            if not before_dir.exists():
                logger.warning("Split '%s': before-image directory not found: %s", split, before_dir)
                continue

            before_files = sorted(before_dir.glob("*.png"))
            if not before_files:
                logger.info("Split '%s': no .png files found in %s", split, before_dir)

            for before_path in before_files:
                name = before_path.name
                sample_id = f"{split}_{before_path.stem}"

                before_rel = str(Path(split) / "A" / name)
                after_rel = str(Path(split) / "B" / name)
                mask_rel = str(Path(split) / "label" / name)

                sample = LevIRSample(
                    sample_id=sample_id,
                    before_image=before_rel,
                    after_image=after_rel,
                    change_mask=mask_rel,
                    split=split,
                )
                samples.append(sample)

        logger.info("ManifestBuilder: discovered %d samples across splits %s", len(samples), splits)
        return LevIRManifest(
            samples=samples,
            dataset_root=str(root_dir),
        )

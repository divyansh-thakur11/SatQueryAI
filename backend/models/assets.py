"""
assets.py — Remote-sensing asset and input bundle abstractions.

Canonical internal representation for all data consumed by the agent.
API parameters (e.g. image_id) are normalized into these abstractions immediately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class Modality(str, Enum):
    OPTICAL = "optical"
    MULTISPECTRAL = "multispectral"
    SAR = "sar"
    UNKNOWN = "unknown"


class InputType(str, Enum):
    SINGLE = "SINGLE"
    BI_TEMPORAL = "BI_TEMPORAL"
    CROSS_MODAL = "CROSS_MODAL"


@dataclass
class GeospatialBounds:
    """Geospatial bounding coordinates and CRS if calibrated."""
    min_lat: float
    min_lon: float
    max_lat: float
    max_lon: float
    crs: str = "EPSG:4326"


@dataclass
class InputAsset:
    """
    Represents an individual uploaded remote-sensing asset on disk.
    
    All metadata fields default to None / UNKNOWN if not explicitly extracted
    or provided. We never fabricate coordinates, timestamps, or bands.
    """
    asset_id: str
    file_path: Path
    filename: str
    mime_type: str
    format: str
    modality: Modality = Modality.UNKNOWN
    acquisition_timestamp: Optional[datetime] = None
    crs: Optional[str] = None
    bounds: Optional[GeospatialBounds] = None
    width: Optional[int] = None
    height: Optional[int] = None
    bands: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "filename": self.filename,
            "file_path": str(self.file_path),
            "mime_type": self.mime_type,
            "format": self.format,
            "modality": self.modality.value,
            "acquisition_timestamp": self.acquisition_timestamp.isoformat() if self.acquisition_timestamp else None,
            "crs": self.crs,
            "bounds": {
                "min_lat": self.bounds.min_lat,
                "min_lon": self.bounds.min_lon,
                "max_lat": self.bounds.max_lat,
                "max_lon": self.bounds.max_lon,
                "crs": self.bounds.crs,
            } if self.bounds else None,
            "width": self.width,
            "height": self.height,
            "bands": self.bands,
            "metadata": self.metadata,
        }


@dataclass
class InputBundle:
    """
    Canonical representation of all inputs for a given user query.
    
    Can represent a single image, bi-temporal pair, cross-modal pair,
    or future multi-asset configurations.
    """
    assets: List[InputAsset]
    input_type: InputType
    validation_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def primary_asset(self) -> InputAsset:
        """Convenience accessor for the first/primary asset."""
        if not self.assets:
            raise ValueError("InputBundle contains no assets.")
        return self.assets[0]

    @classmethod
    def from_single_asset(cls, asset: InputAsset) -> InputBundle:
        return cls(assets=[asset], input_type=InputType.SINGLE)

    @classmethod
    def from_bitemporal_pair(cls, before: InputAsset, after: InputAsset) -> InputBundle:
        return cls(assets=[before, after], input_type=InputType.BI_TEMPORAL)

    @classmethod
    def from_cross_modal_pair(cls, asset1: InputAsset, asset2: InputAsset) -> InputBundle:
        return cls(assets=[asset1, asset2], input_type=InputType.CROSS_MODAL)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_type": self.input_type.value,
            "asset_count": len(self.assets),
            "assets": [a.to_dict() for a in self.assets],
            "validation_metadata": self.validation_metadata,
        }

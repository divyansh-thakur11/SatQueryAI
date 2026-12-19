"""
input_validator.py — Input validation service for remote-sensing assets and bundles.

Validates:
- Asset counts per configuration
- File existence and readability on disk
- MIME types and image formats
- Compatibility for bi-temporal and cross-modal pairs
- Distinguishes hard errors from informational warnings
- Explicitly avoids fabricating geospatial co-registration guarantees
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
from PIL import Image, UnidentifiedImageError

from models.assets import InputAsset, InputBundle, InputType, Modality
from services.image_processor import SUPPORTED_TYPES
from services.geospatial_raster import (
    SingleRasterValidator,
    TemporalCompatibilityValidator,
    OpticalSARCompatibilityValidator,
    RasterMetadata
)


@dataclass
class ValidationResult:
    """Structured result returned by InputValidator."""
    valid: bool
    input_type: InputType
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "input_type": self.input_type.value,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class InputValidator:
    """Service that validates an InputBundle before processing."""

    def validate(self, bundle: InputBundle) -> ValidationResult:
        errors: List[str] = []
        warnings: List[str] = []
        
        raster_metas: List[Optional[RasterMetadata]] = []

        # 1. Asset count validation
        asset_count = len(bundle.assets)
        if bundle.input_type == InputType.SINGLE:
            if asset_count != 1:
                errors.append(
                    f"InputType.SINGLE requires exactly 1 asset, but got {asset_count}."
                )
        elif bundle.input_type == InputType.BI_TEMPORAL:
            if asset_count != 2:
                errors.append(
                    f"InputType.BI_TEMPORAL requires exactly 2 assets (before/after), but got {asset_count}."
                )
        elif bundle.input_type == InputType.CROSS_MODAL:
            if asset_count != 2:
                errors.append(
                    f"InputType.CROSS_MODAL requires exactly 2 assets of complementary modalities, but got {asset_count}."
                )
        else:
            if asset_count == 0:
                errors.append("InputBundle cannot be empty.")

        # 2. Individual asset validation (file existence, readability, format)
        for idx, asset in enumerate(bundle.assets):
            prefix = f"Asset [{idx}] ({asset.asset_id}): "

            # Check file existence
            if not asset.file_path.exists() or not asset.file_path.is_file():
                errors.append(f"{prefix}File not found at path '{asset.file_path}'.")
                raster_metas.append(None)
                continue

            # Geospatial Raster Validation
            geo_result = SingleRasterValidator.validate(asset.file_path)
            
            if not geo_result.valid:
                errors.extend([f"{prefix}{e}" for e in geo_result.errors])
                raster_metas.append(None)
                continue
                
            warnings.extend([f"{prefix}{w}" for w in geo_result.warnings])
            raster_meta = geo_result.metadata
            raster_metas.append(raster_meta)
            
            # Store serializable metadata on the asset for future use
            if raster_meta:
                asset.metadata["raster_meta"] = raster_meta.to_dict()

            # Check metadata presence on asset level as well
            if asset.bounds is None and (not raster_meta or not raster_meta.bounds):
                warnings.append(
                    f"{prefix}Geospatial bounds not provided or uncalibrated."
                )
            if asset.acquisition_timestamp is None:
                warnings.append(
                    f"{prefix}Acquisition timestamp is unknown."
                )

        # 3. Pair-specific validation
        if bundle.input_type == InputType.BI_TEMPORAL and len(bundle.assets) == 2:
            a1, a2 = bundle.assets[0], bundle.assets[1]
            meta1, meta2 = raster_metas[0], raster_metas[1]
            
            # Timestamp check when available
            if a1.acquisition_timestamp and a2.acquisition_timestamp:
                if a1.acquisition_timestamp == a2.acquisition_timestamp:
                    errors.append(
                        "Bi-temporal pair assets have identical acquisition timestamps."
                    )
            elif not a1.acquisition_timestamp or not a2.acquisition_timestamp:
                warnings.append(
                    "One or both bi-temporal assets lack acquisition timestamps; temporal ordering assumed by input order."
                )

            # Geospatial Compatibility check
            if meta1 and meta2:
                compat_result = TemporalCompatibilityValidator.validate(meta1, meta2)
                if not compat_result.valid:
                    errors.extend(compat_result.errors)
                warnings.extend(compat_result.warnings)
            else:
                warnings.append("Could not verify temporal geospatial compatibility due to missing raster metadata.")

        elif bundle.input_type == InputType.CROSS_MODAL and len(bundle.assets) == 2:
            a1, a2 = bundle.assets[0], bundle.assets[1]
            m1, m2 = a1.modality, a2.modality
            meta1, meta2 = raster_metas[0], raster_metas[1]

            if m1 != Modality.UNKNOWN and m2 != Modality.UNKNOWN and m1 == m2:
                errors.append(
                    f"Cross-modal pair must feature distinct modalities, but both are '{m1.value}'."
                )
            elif m1 == Modality.UNKNOWN or m2 == Modality.UNKNOWN:
                warnings.append(
                    "One or both cross-modal assets have unknown modality; cross-modal compatibility unverified."
                )

            # Geospatial Compatibility check for Optical-SAR
            if meta1 and meta2:
                compat_result = OpticalSARCompatibilityValidator.validate(meta1, meta2)
                if not compat_result.valid:
                    errors.extend(compat_result.errors)
                warnings.extend(compat_result.warnings)
            else:
                warnings.append("Cross-modal spatial alignment cannot be verified from available metadata; alignment assumed or pending pre-registration.")

        valid = len(errors) == 0
        return ValidationResult(
            valid=valid,
            input_type=bundle.input_type,
            errors=errors,
            warnings=warnings,
        )

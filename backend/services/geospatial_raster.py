import logging
import json
import re
from datetime import datetime
try:
    import numpy as np
except ImportError:
    np = None
try:
    import rasterio
    from rasterio.errors import RasterioIOError
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    rasterio = None
    RasterioIOError = Exception
    Resampling = None
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.webp'}


def _extract_acquisition_timestamp(filename: str, tags: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """
    Extract acquisition date/timestamp from raster metadata tags or standard satellite filename conventions.
    Never fabricates a date if none is present.
    """
    tags = tags or {}
    tag_candidates = [
        "TIFFTAG_DATETIME",
        "DATETIME",
        "DateTime",
        "DateTimeOriginal",
        "ACQUISITION_DATE",
        "acquisition_date",
        "DATE_TIME",
        "SENSING_TIME",
        "START_TIME",
        "TIMESTAMP",
    ]
    for key in tag_candidates:
        val = tags.get(key)
        if not val:
            # Case-insensitive lookup
            for tk, tv in tags.items():
                if str(tk).lower() == key.lower() and tv:
                    val = tv
                    break
        if val:
            raw = str(val).strip()
            # Standard TIFF datetime: "YYYY:MM:DD HH:MM:SS"
            m_tiff = re.match(r"^(\d{4}):(\d{2}):(\d{2})\s+(\d{2}:\d{2}:\d{2})$", raw)
            if m_tiff:
                return f"{m_tiff.group(1)}-{m_tiff.group(2)}-{m_tiff.group(3)}T{m_tiff.group(4)}"
            try:
                dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                return dt.isoformat()
            except ValueError:
                pass
            m_iso = re.search(r"((?:19|20)\d{2}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}:\d{2})?)", raw)
            if m_iso:
                return m_iso.group(1).replace(" ", "T")

    # Check standard satellite filename patterns (e.g., S1A_..._20230514T061230, S2A_MSIL2A_20220819, 2023-07-15)
    m_dash = re.search(r"((?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))", filename)
    if m_dash:
        return m_dash.group(1)

    m_sat = re.search(
        r"(?:S1[AB]|S2[AB]|LC0[89]|LE07|LT05|RS2|RISAT|CARTOSAT|LANDSAT|SENTINEL)[A-Z0-9_-]*?((?:19|20)\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?:T(\d{2})(\d{2})(\d{2}))?",
        filename,
        re.IGNORECASE,
    )
    if m_sat:
        y, mo, d, hh, mm, ss = m_sat.groups()
        if hh and mm and ss:
            return f"{y}-{mo}-{d}T{hh}:{mm}:{ss}"
        return f"{y}-{mo}-{d}"

    return None


def _infer_raster_modality(
    filename: str,
    band_count: Optional[int],
    dtype: Optional[str],
    driver: Optional[str],
    tags: Optional[Dict[str, Any]] = None,
    color_interp: Optional[Tuple[str, ...]] = None,
) -> Tuple[str, str, bool]:
    """
    Infer image modality ('optical', 'multispectral', 'sar', 'unknown') from
    metadata tags, band count, data type, color interpretation, and sensor filename conventions.

    Returns:
        (inferred_modality, modality_confidence, requires_user_confirmation)
    """
    tags = tags or {}
    fname_lower = filename.lower()
    tags_blob = " ".join(f"{k}={v}" for k, v in tags.items()).lower()

    # 1. Explicit metadata tags take highest priority
    sar_tag_markers = ("sar", "synthetic aperture radar", "sentinel-1", "sentinel1", "risat", "radarsat", "backscatter", "polarization", "vv", "vh", "hh", "hv")
    ms_tag_markers = ("multispectral", "multi-spectral", "sentinel-2", "sentinel2", "landsat", "cartosat-2s_ms", "nir")
    opt_tag_markers = ("optical", "truecolor", "rgb")

    if any(m in tags_blob for m in sar_tag_markers):
        return ("sar", "high", False)
    if any(m in tags_blob for m in ms_tag_markers):
        return ("multispectral", "high", False)
    if any(m in tags_blob for m in opt_tag_markers):
        if band_count and band_count > 3:
            return ("multispectral", "high", False)
        return ("optical", "high", False)

    # 2. Explicit sensor / modality filename conventions
    sar_name_pattern = r"(?:^|[_\-\.\s])(sar|sentinel1|sentinel-1|s1a|s1b|risat|radarsat|palsar|terrasar|backscatter|radar|vv|vh|hh|hv)(?:$|[_\-\.\s\d])"
    ms_name_pattern = r"(?:^|[_\-\.\s])(multispectral|multi|ms|sentinel2|sentinel-2|s2a|s2b|landsat|b08|nir)(?:$|[_\-\.\s\d])"
    opt_name_pattern = r"(?:^|[_\-\.\s])(optical|rgb|truecolor|levir|eurosat|vrsbench|cartosat)(?:$|[_\-\.\s\d])"

    if re.search(sar_name_pattern, fname_lower):
        return ("sar", "high", False)

    # 3. Band-count and data-type structural rules
    if band_count is not None:
        if band_count > 4:
            return ("multispectral", "high", False)
        if band_count == 4:
            interp_lower = tuple(str(c).lower() for c in (color_interp or ()))
            if "alpha" in interp_lower or fname_lower.endswith((".png", ".webp")):
                if re.search(ms_name_pattern, fname_lower):
                    return ("multispectral", "high", False)
                return ("optical", "medium", False)
            return ("multispectral", "high", False)
        if band_count == 2:
            # 2-band rasters in remote sensing are typically dual-pol SAR (VV+VH or HH+HV)
            return ("sar", "medium", True)
        if band_count == 1:
            # Single-band raster without explicit optical/SAR tags is ambiguous (SAR or panchromatic)
            # Never silently mislabel a 1-band raster as optical
            if re.search(opt_name_pattern, fname_lower):
                return ("optical", "medium", True)
            dtype_lower = (dtype or "").lower()
            if any(t in dtype_lower for t in ("float", "complex", "int16", "uint16")):
                return ("sar", "medium", True)
            return ("unknown", "unreliable", True)
        if band_count == 3:
            if re.search(ms_name_pattern, fname_lower):
                return ("optical", "high", False)
            if re.search(opt_name_pattern, fname_lower):
                return ("optical", "high", False)
            return ("optical", "medium", False)

    return ("unknown", "unreliable", True)


@dataclass
class RasterMetadata:
    """Lightweight, serializable metadata for a geospatial raster or benchmark image."""
    filename: str
    driver: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    band_count: Optional[int] = None
    dtype: Optional[str] = None
    crs: Optional[str] = None
    transform: Optional[List[float]] = None  # [a, b, c, d, e, f] from affine
    resolution: Optional[Tuple[float, float]] = None
    bounds: Optional[Dict[str, float]] = None  # {left, bottom, right, top}
    nodata: Optional[float] = None
    tags: Dict[str, str] = field(default_factory=dict)
    inferred_modality: Optional[str] = None
    modality_confidence: Optional[str] = None
    requires_modality_confirmation: bool = False
    acquisition_timestamp: Optional[str] = None
    has_nodata_pixels: Optional[bool] = None
    nodata_pixel_count: Optional[int] = None
    nodata_pct: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class ValidationResult:
    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Optional[RasterMetadata] = None

class SingleRasterValidator:
    @staticmethod
    def validate(file_path: Path, original_filename: Optional[str] = None) -> ValidationResult:
        errors = []
        warnings = []
        metadata = None
        effective_name = original_filename or file_path.name

        if not file_path.exists():
            return ValidationResult(valid=False, errors=[f"File not found: {file_path}"])

        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            errors.append(f"Unsupported extension '{ext}'. Supported: {SUPPORTED_EXTENSIONS}")
            return ValidationResult(valid=False, errors=errors)

        if not HAS_RASTERIO:
            try:
                from PIL import Image
                with Image.open(file_path) as img:
                    width, height = img.size
                    bands_tuple = img.getbands() if hasattr(img, "getbands") else ("R", "G", "B")
                    band_count = len(bands_tuple)
                    inf_mod, mod_conf, req_confirm = _infer_raster_modality(
                        filename=effective_name,
                        band_count=band_count,
                        dtype=str(img.mode),
                        driver=img.format or ext.lstrip(".").upper(),
                        tags={},
                        color_interp=bands_tuple,
                    )
                    acq_ts = _extract_acquisition_timestamp(effective_name, {})
                    metadata = RasterMetadata(
                        filename=effective_name,
                        driver=img.format or ext.lstrip(".").upper(),
                        width=width,
                        height=height,
                        band_count=band_count,
                        dtype=str(img.mode),
                        inferred_modality=inf_mod,
                        modality_confidence=mod_conf,
                        requires_modality_confirmation=req_confirm,
                        acquisition_timestamp=acq_ts,
                    )
                    return ValidationResult(
                        valid=True,
                        errors=[],
                        warnings=["rasterio package not installed; falling back to PIL image reader."],
                        metadata=metadata,
                    )
            except Exception as e:
                return ValidationResult(valid=False, errors=[f"Cannot open image file with PIL: {e}"])

        try:
            with rasterio.open(file_path) as src:
                # Basic dimensions
                width = src.width
                height = src.height
                band_count = src.count
                dtype = src.dtypes[0] if src.dtypes else None
                driver = src.driver
                
                # Geospatial Info
                crs = src.crs.to_string() if src.crs else None
                if not crs and ext in {'.tif', '.tiff'}:
                    warnings.append("GeoTIFF missing CRS. Treated as uncalibrated.")
                elif not crs:
                    warnings.append(f"Image ({ext}) missing CRS (expected for generic formats).")

                if src.transform is not None:
                    t_vals = [
                        float(src.transform.a),
                        float(src.transform.b),
                        float(src.transform.c),
                        float(src.transform.d),
                        float(src.transform.e),
                        float(src.transform.f),
                    ]
                    is_identity_transform = t_vals == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                else:
                    t_vals = None
                    is_identity_transform = True

                transform = t_vals if (t_vals is not None and not is_identity_transform) else None
                res = (abs(t_vals[0]), abs(t_vals[4])) if (t_vals is not None and not is_identity_transform) else None
                is_uncalibrated = (crs is None) and (transform is None)
                bounds = {
                    "left": src.bounds.left,
                    "bottom": src.bounds.bottom,
                    "right": src.bounds.right,
                    "top": src.bounds.top
                } if not is_uncalibrated else None
                
                nodata = src.nodata
                tags = dict(src.tags() or {})
                color_interp = tuple(ci.name for ci in getattr(src, "colorinterp", ()) or ())

                # Inspect NoData pixel statistics when nodata or float NaNs may exist
                has_nodata_pixels = False
                nodata_pixel_count = 0
                nodata_pct = 0.0
                if np is not None and width and height and width > 0 and height > 0 and band_count and band_count > 0:
                    try:
                        if nodata is not None or (dtype and "float" in str(dtype).lower()):
                            b1 = src.read(1)
                            mask_nd = np.isnan(b1) if (nodata is not None and np.isnan(nodata)) else (b1 == nodata if nodata is not None else np.isnan(b1))
                            nodata_pixel_count = int(np.sum(mask_nd))
                            total_px = int(b1.size)
                            if nodata_pixel_count > 0 and total_px > 0:
                                has_nodata_pixels = True
                                nodata_pct = round((nodata_pixel_count / total_px) * 100.0, 2)
                                warnings.append(
                                    f"Raster contains {nodata_pixel_count:,} NoData pixels ({nodata_pct:.2f}% of band 1; nodata={nodata})."
                                )
                    except Exception:
                        pass

                inf_mod, mod_conf, req_confirm = _infer_raster_modality(
                    filename=effective_name,
                    band_count=band_count,
                    dtype=dtype,
                    driver=driver,
                    tags=tags,
                    color_interp=color_interp,
                )
                if req_confirm:
                    warnings.append(
                        f"Modality auto-detection is '{inf_mod}' (confidence: {mod_conf}); user confirmation recommended."
                    )

                acq_ts = _extract_acquisition_timestamp(effective_name, tags)

                if width is None or height is None or width <= 0 or height <= 0:
                    errors.append("Invalid raster dimensions.")
                if band_count is None or band_count <= 0:
                    errors.append("Invalid band count.")

                metadata = RasterMetadata(
                    filename=effective_name,
                    driver=driver,
                    width=width,
                    height=height,
                    band_count=band_count,
                    dtype=dtype,
                    crs=crs,
                    transform=transform,
                    resolution=res,
                    bounds=bounds,
                    nodata=nodata,
                    tags=tags,
                    inferred_modality=inf_mod,
                    modality_confidence=mod_conf,
                    requires_modality_confirmation=req_confirm,
                    acquisition_timestamp=acq_ts,
                    has_nodata_pixels=has_nodata_pixels,
                    nodata_pixel_count=nodata_pixel_count,
                    nodata_pct=nodata_pct,
                )
        except RasterioIOError as e:
            errors.append(f"Cannot open or read raster file: {e}")
        except Exception as e:
            errors.append(f"Unexpected error validating raster: {e}")

        valid = len(errors) == 0
        return ValidationResult(valid=valid, errors=errors, warnings=warnings, metadata=metadata)

class TemporalCompatibilityValidator:
    @staticmethod
    def validate(meta1: RasterMetadata, meta2: RasterMetadata) -> ValidationResult:
        errors = []
        warnings = []
        
        # CRS check
        if meta1.crs != meta2.crs:
            if meta1.crs is None or meta2.crs is None:
                warnings.append("One or both images lack CRS. Assuming spatially aligned based on pixel grid.")
            else:
                errors.append(f"CRS mismatch: {meta1.crs} vs {meta2.crs}. Reprojection required.")
                
        # Dimensions check
        if meta1.width != meta2.width or meta1.height != meta2.height:
            errors.append(f"Dimension mismatch: ({meta1.width}x{meta1.height}) vs ({meta2.width}x{meta2.height}).")
            
        # Resolution check
        if meta1.resolution and meta2.resolution:
            if abs(meta1.resolution[0] - meta2.resolution[0]) > 1e-6 or abs(meta1.resolution[1] - meta2.resolution[1]) > 1e-6:
                errors.append(f"Resolution mismatch: {meta1.resolution} vs {meta2.resolution}.")
                
        # Bounds / Overlap check
        if meta1.bounds and meta2.bounds:
            m1_min_x, m1_max_x = min(meta1.bounds['left'], meta1.bounds['right']), max(meta1.bounds['left'], meta1.bounds['right'])
            m1_min_y, m1_max_y = min(meta1.bounds['bottom'], meta1.bounds['top']), max(meta1.bounds['bottom'], meta1.bounds['top'])
            m2_min_x, m2_max_x = min(meta2.bounds['left'], meta2.bounds['right']), max(meta2.bounds['left'], meta2.bounds['right'])
            m2_min_y, m2_max_y = min(meta2.bounds['bottom'], meta2.bounds['top']), max(meta2.bounds['bottom'], meta2.bounds['top'])
            
            if (m1_max_x <= m2_min_x or 
                m1_min_x >= m2_max_x or
                m1_max_y <= m2_min_y or 
                m1_min_y >= m2_max_y):
                errors.append("Rasters do not overlap spatially.")
            elif meta1.bounds != meta2.bounds:
                warnings.append("Rasters overlap but bounds are not identical. Partial overlap or sub-pixel shift detected.")

        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)

class OpticalSARCompatibilityValidator:
    @staticmethod
    def validate(optical_meta: RasterMetadata, sar_meta: RasterMetadata) -> ValidationResult:
        errors = []
        warnings = []
        
        # CRS check
        if optical_meta.crs != sar_meta.crs:
            if optical_meta.crs is None or sar_meta.crs is None:
                warnings.append("One or both images lack CRS. Optical/SAR compatibility assumes aligned grids.")
            else:
                errors.append(f"CRS mismatch: {optical_meta.crs} vs {sar_meta.crs}.")
                
        # Bounds / Overlap check
        if optical_meta.bounds and sar_meta.bounds:
            m1_min_x, m1_max_x = min(optical_meta.bounds['left'], optical_meta.bounds['right']), max(optical_meta.bounds['left'], optical_meta.bounds['right'])
            m1_min_y, m1_max_y = min(optical_meta.bounds['bottom'], optical_meta.bounds['top']), max(optical_meta.bounds['bottom'], optical_meta.bounds['top'])
            m2_min_x, m2_max_x = min(sar_meta.bounds['left'], sar_meta.bounds['right']), max(sar_meta.bounds['left'], sar_meta.bounds['right'])
            m2_min_y, m2_max_y = min(sar_meta.bounds['bottom'], sar_meta.bounds['top']), max(sar_meta.bounds['bottom'], sar_meta.bounds['top'])

            if (m1_max_x <= m2_min_x or 
                m1_min_x >= m2_max_x or
                m1_max_y <= m2_min_y or 
                m1_min_y >= m2_max_y):
                errors.append("Optical and SAR rasters do not overlap spatially.")
                
        if optical_meta.resolution and sar_meta.resolution:
            if abs(optical_meta.resolution[0] - sar_meta.resolution[0]) > 1e-6:
                warnings.append("Optical and SAR rasters have different spatial resolutions.")
                
        if optical_meta.width != sar_meta.width or optical_meta.height != sar_meta.height:
            warnings.append("Optical and SAR rasters have different dimensions.")

        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)

class ReprojectionPolicy:
    @staticmethod
    def align_rasters(source_path: Path, reference_path: Path, output_path: Path, resampling=None):
        """
        Safely projects source_path raster to match the reference_path grid and CRS.
        Writes to output_path. Never overwrites source_path.
        """
        if not HAS_RASTERIO:
            raise RuntimeError("rasterio package is required for raster reprojection.")
        if resampling is None and Resampling is not None:
            resampling = Resampling.bilinear
        if source_path == output_path:
            raise ValueError("Output path must be different from source path to prevent overwriting.")
            
        with rasterio.open(reference_path) as ref:
            dst_crs = ref.crs
            dst_transform = ref.transform
            dst_width = ref.width
            dst_height = ref.height
            
        with rasterio.open(source_path) as src:
            kwargs = src.meta.copy()
            kwargs.update({
                'crs': dst_crs,
                'transform': dst_transform,
                'width': dst_width,
                'height': dst_height
            })

            with rasterio.open(output_path, 'w', **kwargs) as dst:
                for i in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, i),
                        destination=rasterio.band(dst, i),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=dst_transform,
                        dst_crs=dst_crs,
                        resampling=resampling
                    )

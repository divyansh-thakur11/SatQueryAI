import logging
import json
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

SUPPORTED_EXTENSIONS = {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}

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
    transform: Optional[List[float]] = None # [a, b, c, d, e, f] from affine
    resolution: Optional[Tuple[float, float]] = None
    bounds: Optional[Dict[str, float]] = None # {left, bottom, right, top}
    nodata: Optional[float] = None
    tags: Dict[str, str] = field(default_factory=dict)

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
    def validate(file_path: Path) -> ValidationResult:
        errors = []
        warnings = []
        metadata = None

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
                    band_count = len(img.getbands()) if hasattr(img, "getbands") else 3
                    metadata = RasterMetadata(
                        filename=file_path.name,
                        driver=img.format or ext.lstrip(".").upper(),
                        width=width,
                        height=height,
                        band_count=band_count,
                        dtype=str(img.mode),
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

                transform = list(src.transform)[:6] if src.transform and src.transform.is_identity is False else None
                res = src.res if src.transform and src.transform.is_identity is False else None
                is_uncalibrated = (crs is None) and (transform is None)
                bounds = {
                    "left": src.bounds.left,
                    "bottom": src.bounds.bottom,
                    "right": src.bounds.right,
                    "top": src.bounds.top
                } if not is_uncalibrated else None
                
                nodata = src.nodata
                tags = src.tags()

                if width is None or height is None or width <= 0 or height <= 0:
                    errors.append("Invalid raster dimensions.")
                if band_count is None or band_count <= 0:
                    errors.append("Invalid band count.")

                metadata = RasterMetadata(
                    filename=file_path.name,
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
                    tags=tags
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

# Phase 4: Geospatial Input Foundation

This document details the robust geospatial input validation layer established in Phase 4 of SatQuery AI using `rasterio`.

> [!IMPORTANT]
> The system does not fabricate geospatial metadata. If a raster (e.g. PNG/JPEG) lacks CRS or coordinates, the system explicitly marks them as `None`.

## A. Supported Formats
- `.tif` / `.tiff`: Treated as geospatial rasters.
- `.png`, `.jpg`, `.jpeg`: Preserved for compatibility with existing benchmark workflows. Missing CRS is expected for these.

## B. RasterMetadata Schema
The `RasterMetadata` dataclass is a JSON-serializable representation containing:
- `filename`: str
- `driver`: str (e.g. GTiff, JPEG)
- `width`, `height`, `band_count`: int
- `dtype`: str (e.g. uint8, float32)
- `crs`: str (EPSG or PROJ string representation, or `None`)
- `transform`: List[float] representing the affine matrix, or `None` if identity/uncalibrated.
- `resolution`: Tuple[float, float], or `None`.
- `bounds`: Dict containing left, bottom, right, top.
- `nodata`: float
- `tags`: Dictionary of metadata.

## C. Validation Behavior
Validation is performed at the boundary layer inside `InputValidator.validate`.
If a file cannot be read or has unsupported extensions, it emits an **error** and marks the bundle as invalid.
If the file is missing CRS but is a `.tif`, it emits a **warning** that it is treated as uncalibrated.

## D. Single-Image Validation
The `SingleRasterValidator` determines read access, dimensions, band counts, CRS, resolution, and bounds. It successfully validates single-band, RGB, and multispectral inputs without assuming any specific band count.

## E. Temporal Compatibility
For bi-temporal pairs (`T1` + `T2`), `TemporalCompatibilityValidator` checks:
- **CRS compatibility**: Mismatch generates an error.
- **Dimensions and Resolution**: Must match for direct pixel alignment.
- **Spatial Overlap**: Errors if bounds are disjoint. Warns if overlap is partial or there is a sub-pixel shift.

## F. Optical / SAR Compatibility Foundation
`OpticalSARCompatibilityValidator` lays the groundwork for Phase 7.
- Assumes bands/dimensions may differ.
- Strictly checks CRS compatibility and spatial overlap.

## G. CRS Handling
Missing CRS is treated as `None`. `rasterio`'s native string format is used otherwise.

## H. Resolution and Grid Handling
Resolutions are compared with floating-point tolerance (`1e-6`). Any deviation triggers an incompatibility error unless intentionally bypassed for Optical-SAR matching.

## I. Reprojection and Resampling Policy
The `ReprojectionPolicy.align_rasters` function establishes the standard:
- Never overwrite source files.
- Uses `rasterio.warp.reproject`.
- Default to `Resampling.bilinear` for continuous imagery (specialists can override to `nearest` for categorical masks).

## J. Missing Metadata Behavior
If spatial boundaries or acquisition timestamps are missing, the agent explicitly appends `warnings`. This notifies future specialists that temporal ordering is assumed or co-registration is pending/assumed.

## K. PNG / JPEG Limitations
These formats inherently lack geospatial transforms. The validator expects them to lack CRS, emits an informational warning instead of failing, and allows benchmark testing workflows to proceed normally.

## L. Test Coverage
Comprehensive coverage in `tests/test_geospatial_input.py` for:
- 1-band, 3-band, 8-band GeoTIFF creation.
- Missing files, corrupt files, unsupported extensions.
- Temporal spatial incompatibilities (CRS mismatch, dimension mismatch, resolution mismatch, non-overlapping bounds).
- Metadata JSON serialization.
- Reprojection operations.

## M. Known Limitations
- The system currently enforces strict temporal grid matching without automatically triggering reprojection mid-flight. (Reprojection must be requested via a specialized agentic step or preprocessing pipeline).

import pytest
import numpy as np
import rasterio
from rasterio.transform import from_origin
from pathlib import Path
import json

from backend.services.geospatial_raster import (
    SingleRasterValidator,
    TemporalCompatibilityValidator,
    OpticalSARCompatibilityValidator,
    ReprojectionPolicy,
    RasterMetadata
)

@pytest.fixture
def temp_dir(tmp_path):
    return tmp_path

def create_synthetic_geotiff(path: Path, bands: int, width: int, height: int, crs: str, transform, dtype=rasterio.uint8):
    data = np.random.randint(0, 255, (bands, height, width), dtype=dtype)
    kwargs = {
        'driver': 'GTiff',
        'height': height,
        'width': width,
        'count': bands,
        'dtype': dtype,
    }
    if crs:
        kwargs['crs'] = crs
    if transform:
        kwargs['transform'] = transform

    with rasterio.open(path, 'w', **kwargs) as dst:
        dst.write(data)
    return path

def test_single_band_geotiff(temp_dir):
    path = temp_dir / "single_band.tif"
    create_synthetic_geotiff(path, 1, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    res = SingleRasterValidator.validate(path)
    assert res.valid
    assert res.metadata.band_count == 1
    assert res.metadata.crs == 'EPSG:4326'

def test_rgb_geotiff(temp_dir):
    path = temp_dir / "rgb.tif"
    create_synthetic_geotiff(path, 3, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    res = SingleRasterValidator.validate(path)
    assert res.valid
    assert res.metadata.band_count == 3

def test_multispectral_geotiff(temp_dir):
    path = temp_dir / "multi.tif"
    create_synthetic_geotiff(path, 8, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    res = SingleRasterValidator.validate(path)
    assert res.valid
    assert res.metadata.band_count == 8

def test_missing_file(temp_dir):
    res = SingleRasterValidator.validate(temp_dir / "does_not_exist.tif")
    assert not res.valid
    assert "File not found" in res.errors[0]

def test_corrupted_file(temp_dir):
    path = temp_dir / "corrupted.tif"
    path.write_bytes(b"not a tiff file")
    res = SingleRasterValidator.validate(path)
    assert not res.valid
    assert any("Cannot open or read raster" in e for e in res.errors)

def test_unsupported_extension(temp_dir):
    path = temp_dir / "test.txt"
    path.write_text("hello")
    res = SingleRasterValidator.validate(path)
    assert not res.valid
    assert any("Unsupported extension" in e for e in res.errors)

def test_missing_crs(temp_dir):
    path = temp_dir / "no_crs.tif"
    create_synthetic_geotiff(path, 1, 10, 10, None, from_origin(0, 10, 1, 1))
    res = SingleRasterValidator.validate(path)
    assert res.valid
    assert res.metadata.crs is None
    assert any("GeoTIFF missing CRS" in w for w in res.warnings)

def test_temporal_different_crs(temp_dir):
    path1 = temp_dir / "t1.tif"
    path2 = temp_dir / "t2.tif"
    create_synthetic_geotiff(path1, 3, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    create_synthetic_geotiff(path2, 3, 10, 10, 'EPSG:3857', from_origin(0, 10, 1, 1))
    m1 = SingleRasterValidator.validate(path1).metadata
    m2 = SingleRasterValidator.validate(path2).metadata
    res = TemporalCompatibilityValidator.validate(m1, m2)
    assert not res.valid
    assert any("CRS mismatch" in e for e in res.errors)

def test_temporal_matching_crs_and_grid(temp_dir):
    path1 = temp_dir / "t1.tif"
    path2 = temp_dir / "t2.tif"
    create_synthetic_geotiff(path1, 3, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    create_synthetic_geotiff(path2, 3, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    m1 = SingleRasterValidator.validate(path1).metadata
    m2 = SingleRasterValidator.validate(path2).metadata
    res = TemporalCompatibilityValidator.validate(m1, m2)
    assert res.valid

def test_mismatched_resolution(temp_dir):
    path1 = temp_dir / "t1.tif"
    path2 = temp_dir / "t2.tif"
    create_synthetic_geotiff(path1, 3, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    create_synthetic_geotiff(path2, 3, 5, 5, 'EPSG:4326', from_origin(0, 10, 2, 2))
    m1 = SingleRasterValidator.validate(path1).metadata
    m2 = SingleRasterValidator.validate(path2).metadata
    res = TemporalCompatibilityValidator.validate(m1, m2)
    assert not res.valid
    assert any("Dimension mismatch" in e for e in res.errors)
    assert any("Resolution mismatch" in e for e in res.errors)

def test_non_overlapping_bounds(temp_dir):
    path1 = temp_dir / "t1.tif"
    path2 = temp_dir / "t2.tif"
    create_synthetic_geotiff(path1, 3, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    create_synthetic_geotiff(path2, 3, 10, 10, 'EPSG:4326', from_origin(20, 10, 1, 1))
    m1 = SingleRasterValidator.validate(path1).metadata
    m2 = SingleRasterValidator.validate(path2).metadata
    res = TemporalCompatibilityValidator.validate(m1, m2)
    assert not res.valid
    assert any("do not overlap spatially" in e for e in res.errors)

def test_partially_overlapping_bounds(temp_dir):
    path1 = temp_dir / "t1.tif"
    path2 = temp_dir / "t2.tif"
    create_synthetic_geotiff(path1, 3, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    create_synthetic_geotiff(path2, 3, 10, 10, 'EPSG:4326', from_origin(5, 10, 1, 1))
    m1 = SingleRasterValidator.validate(path1).metadata
    m2 = SingleRasterValidator.validate(path2).metadata
    res = TemporalCompatibilityValidator.validate(m1, m2)
    assert res.valid
    assert any("Rasters overlap but bounds are not identical" in w for w in res.warnings)

def test_metadata_json_serialization(temp_dir):
    path = temp_dir / "multi.tif"
    create_synthetic_geotiff(path, 4, 10, 10, 'EPSG:4326', from_origin(0, 10, 1, 1))
    m = SingleRasterValidator.validate(path).metadata
    d = m.to_dict()
    # verify json serializable
    js = json.dumps(d)
    assert '"band_count": 4' in js
    assert '"crs": "EPSG:4326"' in js

def test_reprojection_policy(temp_dir):
    src_path = temp_dir / "src.tif"
    ref_path = temp_dir / "ref.tif"
    out_path = temp_dir / "out.tif"
    create_synthetic_geotiff(src_path, 1, 10, 10, 'EPSG:3857', from_origin(0, 1000, 10, 10))
    create_synthetic_geotiff(ref_path, 1, 15, 15, 'EPSG:4326', from_origin(0, 10, 1, 1))
    
    ReprojectionPolicy.align_rasters(src_path, ref_path, out_path)
    
    assert out_path.exists()
    out_m = SingleRasterValidator.validate(out_path).metadata
    ref_m = SingleRasterValidator.validate(ref_path).metadata
    
    # Should match reference grid
    assert out_m.crs == ref_m.crs
    assert out_m.width == ref_m.width
    assert out_m.height == ref_m.height
    
    # Original should be untouched
    src_m = SingleRasterValidator.validate(src_path).metadata
    assert src_m.crs == 'EPSG:3857'


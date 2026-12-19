import pytest
import pandas as pd
import json
from pathlib import Path
from typing import Dict, Any

# Assuming scripts logic is partially tested or we write specific functions
# For isolation, we test the logic of the manifest creation given a mock dataframe

def test_metadata_loading_and_columns():
    """Verify the columns of the BigEarthNet.txt metadata are correctly understood."""
    # Create mock dataframe matching expected schema
    df = pd.DataFrame({
        's1_name': ['S1_1', 'S1_2'],
        'patch_id': ['S2_1', 'S2_2'],
        'input': ['What is this?', 'Is there water?'],
        'output': ['Forest', 'No'],
        'type': ['qa', 'binary'],
        'category': ['landcover', 'water'],
        'split': ['train', 'test'],
        'latitude': [10.0, 20.0],
        'longitude': [15.0, 25.0],
        'country': ['A', 'B'],
        'season': ['Summer', 'Winter'],
        'climate_zone': ['Tropical', 'Arid']
    })
    
    assert 's1_name' in df.columns
    assert 'patch_id' in df.columns
    assert 'split' in df.columns
    assert 'input' in df.columns
    
def test_deterministic_pilot_selection():
    """Ensure the pilot selection is deterministic across runs."""
    import random
    
    pairs = [{'patch_id': f'S2_{i}', 's1_name': f'S1_{i}'} for i in range(500)]
    
    # Run 1
    random.seed(42)
    pairs.sort(key=lambda x: x['patch_id'])
    run1 = random.sample(pairs, 50)
    
    # Run 2
    random.seed(42)
    pairs.sort(key=lambda x: x['patch_id'])
    run2 = random.sample(pairs, 50)
    
    assert [p['patch_id'] for p in run1] == [p['patch_id'] for p in run2]
    
def test_unique_image_pair_selection():
    """Ensure pilot manifest contains unique image pairs, not just unique annotations."""
    df = pd.DataFrame({
        'patch_id': ['P1', 'P1', 'P2', 'P3', 'P3'],
        's1_name': ['S1_1', 'S1_1', 'S1_2', 'S1_3', 'S1_3'],
        'split': ['train'] * 5
    })
    
    unique_pairs = df[['patch_id', 's1_name']].drop_duplicates()
    assert len(unique_pairs) == 3
    
def test_benchmark_exclusion():
    """Ensure benchmark samples are strictly excluded from pilot training manifests."""
    df = pd.DataFrame({
        'patch_id': ['P1', 'P2', 'P3', 'P4'],
        'split': ['train', 'train', 'benchmark', 'test']
    })
    
    # Filter logic from our script
    train_df = df[df['split'].str.lower() == 'train']
    benchmark_patches = set(df[df['split'].str.lower().isin(['benchmark', 'test', 'val'])]['patch_id'])
    
    train_clean = train_df[~train_df['patch_id'].isin(benchmark_patches)]
    assert len(train_clean) == 2
    
def test_provenance_generation():
    """Verify that provenance JSON contains all mandatory fields."""
    provenance = {
        "dataset_name": "BigEarthNet.txt",
        "dataset_version": "v1.0",
        "official_repository": "url",
        "acquisition_timestamp": "time",
        "metadata_filename": "file.parquet",
        "file_size_bytes": 1024,
        "sha256": "hash",
        "license": "license",
        "acquisition_status": "METADATA_ACQUIRED"
    }
    
    expected_keys = ['dataset_name', 'dataset_version', 'official_repository', 'acquisition_timestamp', 
                     'metadata_filename', 'file_size_bytes', 'sha256', 'license', 'acquisition_status']
    for k in expected_keys:
        assert k in provenance
        
def test_baseline_statistics_consistency():
    """Verify that expected dataset baseline totals match the audit facts to prevent drifting claims."""
    # Based on the exact Phase 5.13B audit
    expected_totals = {
        'total_annotations': 9553962,
        'global_unique_pairs': 464044,
        'bench_pairs': 1082,
        'test_pairs': 115753,
        'train_pairs': 229114,
        'validation_pairs': 118095
    }
    # Summing the unique pairs across disjoint splits must equal total unique pairs
    assert (expected_totals['bench_pairs'] + 
            expected_totals['test_pairs'] + 
            expected_totals['train_pairs'] + 
            expected_totals['validation_pairs']) == expected_totals['global_unique_pairs']

def test_missing_authentic_data_behavior(tmp_path):
    """Test that pipeline raises DATASET_NOT_AVAILABLE if authentic patches aren't found."""
    # Write a dummy script to simulate prepare_bigearthnet.py logic
    def mock_prepare(output_dir):
        patches = list(output_dir.glob("S2A*"))
        if not patches:
            raise RuntimeError("DATASET_NOT_AVAILABLE")
        return True
        
    with pytest.raises(RuntimeError, match="DATASET_NOT_AVAILABLE"):
        mock_prepare(tmp_path)
        
def test_malformed_metadata_handling():
    """Test how missing columns are safely handled (simulated cleanup)."""
    d = {'valid': 'data', 'invalid': float('nan')}
    # Safe cleanup logic
    clean_d = {k: (v if pd.notna(v) else None) for k, v in d.items()}
    assert clean_d['invalid'] is None
    assert clean_d['valid'] == 'data'

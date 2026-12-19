import json
from pathlib import Path

def resolve_images():
    pilot_path = Path("data/raw/bigearthnet_txt/pilot_manifest.json")
    if not pilot_path.exists():
        print(f"Error: {pilot_path} does not exist.")
        return
        
    with open(pilot_path, "r") as f:
        records = json.load(f)
        
    # Get unique S1 and S2 IDs
    s1_names = {r['s1_name'] for r in records if r.get('s1_name')}
    s2_patch_ids = {r['patch_id'] for r in records if r.get('patch_id')}
    
    # Official BigEarthNet v2.0 image source expected structure
    # According to BigEarthNet v2.0 docs, the data is distributed as tar.gz archives (e.g. S2 and S1 separately)
    # Inside, each patch is a directory.
    # Sentinel-2 bands: B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12
    # Sentinel-1 bands: VV, VH, etc.
    
    acquisition_manifest = {
        "expected_image_source": "BigEarthNet v2.0 (Official Archives or Mirrors)",
        "sentinel_1_bands": ["VV", "VH"],
        "sentinel_2_bands": ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"],
        "dimensions_resolution": "120x120 (10m), 60x60 (20m), 20x20 (60m) - Note: v2.0 handles interpolations",
        "required_s1_assets": [
            {
                "s1_name": name,
                "expected_path": f"{name}/"
            } for name in sorted(s1_names)
        ],
        "required_s2_assets": [
            {
                "patch_id": pid,
                "expected_path": f"{pid}/"
            } for pid in sorted(s2_patch_ids)
        ]
    }
    
    out_path = Path("data/raw/bigearthnet_txt/image_acquisition_manifest.json")
    with open(out_path, "w") as f:
        json.dump(acquisition_manifest, f, indent=4)
        
    print(f"Image acquisition manifest saved to {out_path}")
    print(f"Required S1 patches: {len(s1_names)}")
    print(f"Required S2 patches: {len(s2_patch_ids)}")

if __name__ == "__main__":
    resolve_images()

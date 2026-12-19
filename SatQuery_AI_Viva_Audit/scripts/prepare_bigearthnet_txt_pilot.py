import pandas as pd
from pathlib import Path
import json
import random

def create_pilot_manifest(target_pairs=150, seed=42):
    parquet_path = Path("data/raw/bigearthnet_txt/BigEarthNet.txt.parquet")
    if not parquet_path.exists():
        print(f"Error: {parquet_path} does not exist.")
        return
        
    print(f"Loading {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    
    # Analyze splits
    print("Available splits:", df['split'].unique())
    
    # 1. Filter out benchmark completely
    # Let's assume the split name is 'test' or 'val' or 'benchmark'. We only want 'train'.
    # Note: 'train' split must not overlap with 'test' or 'val' or 'benchmark' patches.
    train_df = df[df['split'].str.lower() == 'train']
    
    benchmark_df = df[df['split'].str.lower().isin(['benchmark', 'test', 'val', 'validation'])]
    benchmark_patches = set(benchmark_df['patch_id'].unique())
    
    print(f"Total training rows before benchmark exclusion: {len(train_df)}")
    train_df = train_df[~train_df['patch_id'].isin(benchmark_patches)]
    print(f"Total training rows after benchmark exclusion: {len(train_df)}")
    
    # 2. Get unique image pairs from the training split
    unique_pairs_df = train_df[['patch_id', 's1_name']].drop_duplicates()
    unique_pairs = unique_pairs_df.to_dict('records')
    
    print(f"Total unique training pairs available: {len(unique_pairs)}")
    
    # 3. Deterministic sampling
    random.seed(seed)
    # Sort pairs to ensure absolute determinism before shuffling with seed
    unique_pairs.sort(key=lambda x: x['patch_id']) 
    sampled_pairs = random.sample(unique_pairs, min(target_pairs, len(unique_pairs)))
    
    sampled_patch_ids = {p['patch_id'] for p in sampled_pairs}
    
    # 4. Extract all annotations for the sampled pairs
    pilot_df = train_df[train_df['patch_id'].isin(sampled_patch_ids)]
    
    # 5. Generate metrics for report
    categories = pilot_df['category'].value_counts().to_dict()
    types = pilot_df['type'].value_counts().to_dict()
    countries = pilot_df['country'].value_counts().to_dict()
    seasons = pilot_df['season'].value_counts().to_dict()
    
    # 6. Save manifest
    manifest_path = Path("data/raw/bigearthnet_txt/pilot_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to list of dicts safely (handling potential NaN/null values)
    records = pilot_df.to_dict('records')
    # ensure JSON serializable
    def clean_dict(d):
        return {k: (v if pd.notna(v) else None) for k, v in d.items()}
    
    clean_records = [clean_dict(r) for r in records]
    
    with open(manifest_path, "w") as f:
        json.dump(clean_records, f, indent=2)
        
    print(f"Saved {len(clean_records)} annotations for {len(sampled_patch_ids)} pairs to {manifest_path}")
    
    # 7. Generate report
    report_path = Path("docs/phase5_13b_pilot_selection_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, "w") as f:
        f.write("# Phase 5.13B: Pilot Selection Report\n\n")
        f.write("> **IMPORTANT**: This is an authentic metadata/annotation pilot selection. It is NOT yet a trained model and does NOT establish benchmark performance.\n\n")
        
        f.write(f"- **Target Pairs**: {target_pairs}\n")
        f.write(f"- **Actual Unique Pairs Selected**: {len(sampled_patch_ids)}\n")
        f.write(f"- **Total Annotations for Selected Pairs**: {len(pilot_df)}\n")
        f.write(f"- **Seed Used**: {seed}\n\n")
        
        f.write("## Distributions in Pilot\n\n")
        
        f.write("### Categories\n")
        for k, v in categories.items():
            f.write(f"- {k}: {v}\n")
            
        f.write("\n### Types\n")
        for k, v in types.items():
            f.write(f"- {k}: {v}\n")
            
        f.write("\n### Countries\n")
        for k, v in countries.items():
            f.write(f"- {k}: {v}\n")
            
        f.write("\n### Seasons\n")
        for k, v in seasons.items():
            f.write(f"- {k}: {v}\n")
            
    print(f"Report saved to {report_path}")

if __name__ == "__main__":
    create_pilot_manifest()

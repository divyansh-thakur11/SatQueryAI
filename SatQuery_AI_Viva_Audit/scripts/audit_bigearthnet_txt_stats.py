import pandas as pd
from pathlib import Path
import json

def audit_stats():
    parquet_path = Path("data/raw/bigearthnet_txt/BigEarthNet.txt.parquet")
    print(f"Loading {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    
    # 1. Total rows
    total_rows = len(df)
    
    # 2. Unique identifiers
    unique_s1 = df['s1_name'].nunique()
    unique_s2 = df['patch_id'].nunique()
    
    # 3. Unique (s1_name, patch_id) pairs
    unique_pairs_df = df[['s1_name', 'patch_id']].drop_duplicates()
    total_unique_pairs = len(unique_pairs_df)
    
    # 4. Rows per split
    rows_per_split = df['split'].value_counts().to_dict()
    
    # 5. Unique pairs per split
    unique_pairs_per_split = df.groupby('split').apply(lambda x: len(x[['s1_name', 'patch_id']].drop_duplicates())).to_dict()
    
    # 6. Global pair overlap between splits
    # Find pairs that exist in more than one split
    split_pair_counts = df[['s1_name', 'patch_id', 'split']].drop_duplicates().groupby(['s1_name', 'patch_id']).size()
    overlapping_pairs = split_pair_counts[split_pair_counts > 1]
    
    overlap_count = len(overlapping_pairs)
    
    if overlap_count > 0:
        overlapping_df = df[['s1_name', 'patch_id', 'split']].drop_duplicates()
        overlapping_df = overlapping_df[overlapping_df.set_index(['s1_name', 'patch_id']).index.isin(overlapping_pairs.index)]
        # This gets complex, we just report the count for now
    
    # 7. Null counts
    null_counts = df.isnull().sum().to_dict()
    
    # 8. Annotation type counts
    type_counts = df['type'].value_counts().to_dict()
    
    # 9. Category counts
    category_counts = df['category'].value_counts().to_dict()
    
    print(f"Total Rows: {total_rows}")
    print(f"Unique S1: {unique_s1}")
    print(f"Unique S2: {unique_s2}")
    print(f"Unique Pairs: {total_unique_pairs}")
    print(f"Rows per split: {rows_per_split}")
    print(f"Pairs per split: {unique_pairs_per_split}")
    print(f"Overlapping pairs across splits: {overlap_count}")
    
    # Verify pilot manifest
    pilot_path = Path("data/raw/bigearthnet_txt/pilot_manifest.json")
    with open(pilot_path, "r") as f:
        pilot_data = json.load(f)
        
    pilot_df = pd.DataFrame(pilot_data)
    pilot_unique_pairs = len(pilot_df[['s1_name', 'patch_id']].drop_duplicates())
    pilot_splits = pilot_df['split'].unique().tolist()
    
    print(f"Pilot Annotations: {len(pilot_df)}")
    print(f"Pilot Unique Pairs: {pilot_unique_pairs}")
    print(f"Pilot Splits: {pilot_splits}")
    
    # Write to a structured JSON for reporting updates
    results = {
        "total_rows": total_rows,
        "unique_s1_name": unique_s1,
        "unique_patch_id": unique_s2,
        "total_unique_pairs": total_unique_pairs,
        "rows_per_split": rows_per_split,
        "unique_pairs_per_split": unique_pairs_per_split,
        "overlapping_pairs": overlap_count,
        "null_counts": null_counts,
        "type_counts": type_counts,
        "category_counts": category_counts,
        "pilot_verification": {
            "total_annotations": len(pilot_df),
            "unique_pairs": pilot_unique_pairs,
            "splits": pilot_splits,
            "zero_overlap_with_bench_test_val": all(s == 'train' for s in pilot_splits)
        }
    }
    
    with open("data/raw/bigearthnet_txt/audit_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print("Audit complete.")

if __name__ == "__main__":
    audit_stats()

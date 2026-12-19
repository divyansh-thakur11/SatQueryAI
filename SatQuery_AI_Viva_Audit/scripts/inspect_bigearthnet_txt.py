import pandas as pd
from pathlib import Path
import json

def inspect_metadata():
    parquet_path = Path("data/raw/bigearthnet_txt/BigEarthNet.txt.parquet")
    if not parquet_path.exists():
        print(f"Error: {parquet_path} does not exist.")
        return
        
    print(f"Loading {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    
    # 1. Row count
    row_count = len(df)
    
    # 2. Column names
    columns = list(df.columns)
    
    # 3. Unique image-pair count (assuming patch_id + s1_name uniquely identifies a pair)
    # The dataset paper mentions S1 and S2 pairs.
    unique_s1 = df['s1_name'].nunique()
    unique_s2 = df['patch_id'].nunique()
    
    # 4. Split values
    splits = df['split'].value_counts().to_dict()
    
    # 5. Annotation type values
    types = df['type'].value_counts().to_dict()
    
    # 6. Category values
    categories = df['category'].value_counts().to_dict()
    
    # 7. Country distribution
    countries = df['country'].value_counts().to_dict()
    
    # 8. Season distribution
    seasons = df['season'].value_counts().to_dict()
    
    # 9. Climate zone distribution
    climate_zones = df['climate_zone'].value_counts().to_dict()
    
    # 10. Null counts
    nulls = df.isnull().sum().to_dict()
    
    # 11. Number of annotations per image pair
    # Using patch_id to group since it corresponds to the S2 patch which identifies the location
    anns_per_pair_stats = df.groupby('patch_id').size().describe().to_dict()
    
    # 12. How many unique image pairs occur in each split
    unique_pairs_per_split = df.groupby('split')['patch_id'].nunique().to_dict()
    
    # Output to markdown report
    report_path = Path("docs/phase5_13b_bigearthnet_txt_metadata_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, "w") as f:
        f.write("# Phase 5.13B: BigEarthNet.txt Metadata Report\n\n")
        
        f.write("## 1. Directly Observed Dataset Facts\n")
        f.write(f"- **Row count (annotations)**: {row_count:,}\n")
        f.write(f"- **Columns**: `{', '.join(columns)}`\n")
        f.write(f"- **Unique S1 names**: {unique_s1:,}\n")
        f.write(f"- **Unique S2 patch IDs**: {unique_s2:,}\n")
        f.write(f"- **Null counts**: {nulls}\n\n")
        
        f.write("### Distributions\n")
        f.write("#### Splits\n")
        for k, v in splits.items():
            f.write(f"- {k}: {v:,} rows\n")
            
        f.write("\n#### Annotation Types\n")
        for k, v in types.items():
            f.write(f"- {k}: {v:,} rows\n")
            
        f.write("\n#### Categories\n")
        for k, v in categories.items():
            f.write(f"- {k}: {v:,} rows\n")
            
        f.write("\n#### Countries (Top 10)\n")
        for k, v in list(countries.items())[:10]:
            f.write(f"- {k}: {v:,} rows\n")
            
        f.write("\n#### Seasons\n")
        for k, v in seasons.items():
            f.write(f"- {k}: {v:,} rows\n")
            
        f.write("\n#### Climate Zones\n")
        for k, v in climate_zones.items():
            f.write(f"- {k}: {v:,} rows\n")
            
        f.write("\n## 2. Calculated Statistics\n")
        f.write("### Unique Image Pairs per Split (based on patch_id)\n")
        for k, v in unique_pairs_per_split.items():
            f.write(f"- {k}: {v:,} unique S2 patches\n")
            
        f.write("\n### Annotations per Image Pair (based on patch_id)\n")
        f.write(f"- Mean: {anns_per_pair_stats['mean']:.2f}\n")
        f.write(f"- Median: {anns_per_pair_stats['50%']}\n")
        f.write(f"- Min: {anns_per_pair_stats['min']}\n")
        f.write(f"- Max: {anns_per_pair_stats['max']}\n")
        
        f.write("\n## 3. Assumptions\n")
        f.write("- We assume `patch_id` (the Sentinel-2 identifier) uniquely identifies an image pair location and time for the purpose of counting unique pairs.\n")
        f.write("- The split names (e.g., 'train', 'val', 'test', 'benchmark') were discovered empirically from the dataset.\n")
        
    print(f"Report generated at {report_path}")

if __name__ == "__main__":
    inspect_metadata()

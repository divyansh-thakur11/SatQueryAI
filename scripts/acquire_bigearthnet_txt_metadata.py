import os
from pathlib import Path
from huggingface_hub import hf_hub_download
import json
from datetime import datetime
import hashlib

def get_metadata():
    output_dir = Path("data/raw/bigearthnet_txt")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    repo_id = "BIFOLD-BigEarthNetv2-0/BigEarthNet.txt"
    print(f"Downloading BigEarthNet.txt from {repo_id}...")
    
    # Download the parquet file
    # HF datasets usually have the parquet under 'data/' or similar.
    # Let's list files in the repo first.
    from huggingface_hub import list_repo_files
    files = list_repo_files(repo_id, repo_type="dataset")
    
    parquet_files = [f for f in files if f.endswith(".parquet")]
    if not parquet_files:
        print("No parquet files found!")
        return
        
    print(f"Parquet files found: {parquet_files}")
    target_file = parquet_files[0]
    
    local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=target_file, local_dir=output_dir)
    print(f"Downloaded to {local_path}")
    
    # Calculate SHA256
    sha256_hash = hashlib.sha256()
    with open(local_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
            
    sha256 = sha256_hash.hexdigest()
    file_size = os.path.getsize(local_path)
    
    provenance = {
        "dataset_name": "BigEarthNet.txt",
        "dataset_version": "v1.0", 
        "official_repository": f"https://huggingface.co/datasets/{repo_id}",
        "paper": "arXiv:2603.29630 (BigEarthNet.txt: A Large-Scale Multi-Sensor Image-Text Dataset and Benchmark for Earth Observation)",
        "acquisition_timestamp": datetime.utcnow().isoformat(),
        "metadata_filename": target_file,
        "file_size_bytes": file_size,
        "sha256": sha256,
        "license": "See official repository (usually CDLA-Permissive-2.0 or CC-BY)",
        "acquisition_status": "METADATA_ACQUIRED"
    }
    
    prov_path = output_dir / "provenance.json"
    with open(prov_path, "w") as f:
        json.dump(provenance, f, indent=4)
        
    print(f"Provenance saved to {prov_path}")

if __name__ == "__main__":
    get_metadata()

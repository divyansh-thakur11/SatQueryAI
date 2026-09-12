import requests
import tarfile
import os
from pathlib import Path

def download_and_extract_subset(
    url: str = "https://zenodo.org/api/records/12687186/files/BigEarthNet-S2-v1.0.tar.gz/content",
    output_dir: Path = Path("data/raw/bigearthnet/patches"),
    target_count: int = 200
):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Streaming from {url}...")
    
    try:
        r = requests.get(url, stream=True, headers={'User-Agent': 'Mozilla/5.0'})
        r.raise_for_status()
        
        with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
            count = 0
            current_patch = None
            files_in_patch = []
            
            for member in tar:
                parts = member.name.split('/')
                if len(parts) >= 2 and parts[1].startswith('S2'):
                    patch_id = parts[1]
                    
                    if current_patch != patch_id:
                        if current_patch is not None:
                            count += 1
                            print(f"Extracted patch {count}/{target_count}: {current_patch}")
                            if count >= target_count:
                                break
                        current_patch = patch_id
                        files_in_patch = []
                    
                    if member.isfile():
                        member.name = "/".join(parts[1:])
                        tar.extract(member, path=output_dir)
                        files_in_patch.append(member.name)
                        
        print(f"Successfully downloaded {count} patches.")
        return True
    except Exception as e:
        print(f"Error downloading BigEarthNet subset: {e}")
        return False

if __name__ == "__main__":
    download_and_extract_subset()

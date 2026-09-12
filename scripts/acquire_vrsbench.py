"""
scripts/acquire_vrsbench.py — Download and verify authentic VRSBench evaluation data.

Source: xiang709/VRSBench (Hugging Face, public, no auth required)

Phase 5.14G
"""
import json
import hashlib
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

try:
    from huggingface_hub import hf_hub_download, HfApi
except ImportError:
    print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
    sys.exit(1)

REPO_ID = "xiang709/VRSBench"
REPO_TYPE = "dataset"
DATASET_DIR = Path("data/benchmarks/vrsbench")
IMAGES_DIR = DATASET_DIR / "images"
PROVENANCE_FILE = DATASET_DIR / "provenance.json"

ANNOTATION_FILES = [
    "VRSBench_EVAL_vqa.json",
    "VRSBench_EVAL_Cap.json",
    "VRSBench_EVAL_referring.json",
]
IMAGE_ZIP = "Images_val.zip"

DATASET_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    api = HfApi()

    print("=" * 60)
    print("VRSBENCH DATA ACQUISITION — Phase 5.14G")
    print(f"Source: {REPO_ID}")
    print("=" * 60)

    # Get revision
    try:
        info = api.dataset_info(REPO_ID)
        revision = info.sha or "unknown"
        print(f"Repository revision: {revision}")
    except Exception as e:
        print(f"WARNING: Could not fetch revision: {e}")
        revision = "unknown"

    acquired_files = []

    # 1. Download annotation JSONs
    for fname in ANNOTATION_FILES:
        dest = DATASET_DIR / fname
        if dest.exists():
            print(f"  [CACHED] {fname} ({dest.stat().st_size // 1024} KB)")
        else:
            print(f"  Downloading {fname}...")
            local = hf_hub_download(
                repo_id=REPO_ID,
                filename=fname,
                repo_type=REPO_TYPE,
                local_dir=str(DATASET_DIR),
            )
            print(f"  [OK] {fname} -> {local}")
        acquired_files.append({
            "filename": fname,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        })

    # 2. Download Images_val.zip
    zip_dest = DATASET_DIR / IMAGE_ZIP
    if zip_dest.exists():
        print(f"  [CACHED] {IMAGE_ZIP} ({zip_dest.stat().st_size // 1024 // 1024} MB)")
    else:
        print(f"  Downloading {IMAGE_ZIP} (~3.98 GB, this may take several minutes)...")
        local = hf_hub_download(
            repo_id=REPO_ID,
            filename=IMAGE_ZIP,
            repo_type=REPO_TYPE,
            local_dir=str(DATASET_DIR),
        )
        print(f"  [OK] {IMAGE_ZIP} -> {local}")

    zip_size = zip_dest.stat().st_size
    acquired_files.append({
        "filename": IMAGE_ZIP,
        "size_bytes": zip_size,
        "sha256": sha256_file(zip_dest),
    })
    print(f"  ZIP size: {zip_size // 1024 // 1024} MB")

    # 3. Extract images
    print(f"\nExtracting {IMAGE_ZIP}...")
    existing_images = list(IMAGES_DIR.iterdir())
    if len(existing_images) > 100:
        print(f"  [CACHED] {len(existing_images)} files already in images/")
    else:
        with zipfile.ZipFile(zip_dest, "r") as zf:
            members = zf.namelist()
            print(f"  Archive contains {len(members)} members")
            zf.extractall(DATASET_DIR)
        print(f"  Extraction complete.")

    # Find all extracted image files (might extract to a subdirectory)
    image_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    all_image_files = []
    for ext in image_exts:
        all_image_files.extend(DATASET_DIR.rglob(f"*{ext}"))
        all_image_files.extend(DATASET_DIR.rglob(f"*{ext.upper()}"))
    all_image_files = list(set(all_image_files))
    print(f"  Total image files found: {len(all_image_files)}")

    # Build a lookup by filename only (basename)
    image_lookup = {f.name: f for f in all_image_files}

    # 4. Validate images (sample 200 for speed, verify all exist)
    print("\nValidating images (sampling 200 for PIL check)...")
    valid_count = 0
    invalid_count = 0
    invalid_samples = []
    sample_step = max(1, len(all_image_files) // 200)
    for i, img_path in enumerate(all_image_files):
        if i % sample_step == 0:
            try:
                with Image.open(img_path) as im:
                    im.verify()
                valid_count += 1
            except Exception as e:
                invalid_count += 1
                invalid_samples.append({"file": str(img_path), "error": str(e)})

    print(f"  Sampled: valid={valid_count}, invalid={invalid_count}")

    # 5. Load annotations
    print("\nLoading annotations...")
    annotation_counts = {}
    referenced_images = {}

    for fname in ANNOTATION_FILES:
        fpath = DATASET_DIR / fname
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        annotation_counts[fname] = len(data)
        for item in data:
            img_id = item.get("image_id") or item.get("image") or item.get("img_id", "")
            if img_id:
                if img_id not in referenced_images:
                    referenced_images[img_id] = []
                referenced_images[img_id].append(fname)
        print(f"  {fname}: {len(data)} samples")

    # 6. Cross-reference: resolve image_ids against actual files
    print(f"\nCross-referencing {len(referenced_images)} unique image references...")
    resolved = 0
    missing = []
    for img_id in referenced_images:
        basename = Path(img_id).name
        if basename in image_lookup:
            resolved += 1
        else:
            missing.append(img_id)

    print(f"  Resolved: {resolved}")
    print(f"  Missing:  {len(missing)}")
    if missing[:10]:
        print(f"  Missing samples (first 10): {missing[:10]}")

    # 7. Write provenance
    provenance = {
        "dataset": "VRSBench",
        "source": REPO_ID,
        "source_url": f"https://huggingface.co/datasets/{REPO_ID}",
        "acquisition_timestamp": datetime.now(timezone.utc).isoformat(),
        "revision": revision,
        "files": acquired_files,
        "image_count": len(all_image_files),
        "vqa_count": annotation_counts.get("VRSBench_EVAL_vqa.json", 0),
        "caption_count": annotation_counts.get("VRSBench_EVAL_Cap.json", 0),
        "referring_count": annotation_counts.get("VRSBench_EVAL_referring.json", 0),
        "unique_referenced_images": len(referenced_images),
        "resolved_references": resolved,
        "missing_references": len(missing),
        "missing_reference_samples": missing[:20],
        "validation": {
            "images_sampled": valid_count + invalid_count,
            "images_valid": valid_count,
            "images_invalid": invalid_count,
            "invalid_samples": invalid_samples[:5],
        },
        "verification_status": "VERIFIED" if len(missing) == 0 else f"PARTIAL_MISSING_{len(missing)}",
        "git_commit": "478cd786fc5dfc0a3c2025e68f128ec6bc6fb712",
    }
    with open(PROVENANCE_FILE, "w") as f:
        json.dump(provenance, f, indent=2)
    print(f"\nProvenance written to: {PROVENANCE_FILE}")

    # Summary
    print("\n" + "=" * 60)
    print("ACQUISITION SUMMARY")
    print("=" * 60)
    print(f"  Source:             {REPO_ID}")
    print(f"  Revision:           {revision}")
    print(f"  Image files:        {len(all_image_files)}")
    print(f"  VQA samples:        {annotation_counts.get('VRSBench_EVAL_vqa.json', 0)}")
    print(f"  Caption samples:    {annotation_counts.get('VRSBench_EVAL_Cap.json', 0)}")
    print(f"  Grounding samples:  {annotation_counts.get('VRSBench_EVAL_referring.json', 0)}")
    print(f"  Unique refs:        {len(referenced_images)}")
    print(f"  Resolved:           {resolved}")
    print(f"  Missing:            {len(missing)}")
    if len(missing) == 0:
        print("\n  STATUS: ALL REFERENCES RESOLVED — PHASE 5.14F READY_TO_RUN")
    else:
        print(f"\n  STATUS: {len(missing)} MISSING REFERENCES — VERIFY BEFORE RUNNING 5.14F")


if __name__ == "__main__":
    main()

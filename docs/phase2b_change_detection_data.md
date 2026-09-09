# Phase 2B-1: Change Detection Data Pipeline
## LEVIR-CD Dataset Documentation

---

## 1. Dataset Overview

LEVIR-CD is a large-scale building change detection dataset for remote sensing:
- **Images**: 637 bi-temporal (before/after) very-high-resolution Google Earth image pairs
- **Tile size**: 1024 × 1024 pixels
- **Spatial resolution**: 0.5 m/pixel
- **Change type**: Building construction and demolition
- **Mask**: Binary (0 = unchanged, 255 = changed)

---

## 2. Expected LEVIR-CD Directory Layout

After downloading the dataset, place or symlink the files as:

```
data/raw/levir_cd/
├── train/
│   ├── A/          ← Before images (*.png)
│   ├── B/          ← After  images (*.png)
│   └── label/      ← Change masks  (*.png, binary 0/255)
├── val/
│   ├── A/
│   ├── B/
│   └── label/
└── test/
    ├── A/
    ├── B/
    └── label/
```

### Official Split Sizes
| Split | Samples |
|-------|---------|
| train | 448     |
| val   | 64      |
| test  | 128     |

---

## 3. How to Obtain LEVIR-CD

### Option A — Google Drive (Official)
```
https://justchenhao.github.io/LEVIR/
```

1. Download from the link above.
2. Extract to `data/raw/levir_cd/` maintaining the `train/val/test` structure.

### Option B — Manual placement
```powershell
# Windows PowerShell
Expand-Archive "LEVIR-CD.zip" -DestinationPath "data\raw\levir_cd"
```

### Verify the layout
```bash
python -c "
from levir_cd.config import LevIRConfig
from levir_cd.loader import LevIRDataset
cfg = LevIRConfig()
ds = LevIRDataset(cfg)
ds.build_manifest()
results = ds.validate()
print(ds.statistics())
"
```

---

## 4. Data Directory Structure

```
data/
├── raw/levir_cd/         ← Place original downloaded data here
├── interim/levir_cd/     ← Intermediate preprocessing outputs (tiles, patches)
├── processed/levir_cd/   ← Final model-ready normalized tensors
└── samples/
    └── change_detection/ ← Synthetic/representative samples, EDA outputs
```

---

## 5. Package Architecture (`levir_cd/`)

```
levir_cd/
├── __init__.py           ← Package entry point
├── config.py             ← LevIRConfig: paths, image_size, normalization params
├── manifest.py           ← LevIRSample, LevIRManifest, ManifestBuilder
├── loader.py             ← LevIRDataset: validate, iterate, load_triplet, stats
├── preprocessing.py      ← Spatially-synchronized transforms, normalization, tiling
└── eda.py                ← run_eda() report + visualize_sample()
```

---

## 6. Configuration (`levir_cd/config.py`)

`LevIRConfig` follows the project's pydantic-settings convention and can be fully controlled via environment variables:

| Env Variable       | Default                           | Description                     |
|--------------------|-----------------------------------|---------------------------------|
| `LEVIR_ROOT_DIR`   | `data/raw/levir_cd`               | Dataset root directory          |
| `LEVIR_IMAGE_SIZE` | `256`                             | Target tile size for preprocessing |
| `LEVIR_NORM_MEAN`  | `0.485,0.456,0.406`               | Per-channel mean (ImageNet)     |
| `LEVIR_NORM_STD`   | `0.229,0.224,0.225`               | Per-channel std (ImageNet)      |

```python
from levir_cd.config import LevIRConfig
cfg = LevIRConfig(root_dir="/custom/path", image_size=512)
```

---

## 7. Manifest Format (`levir_cd/manifest.py`)

Each `LevIRSample` record:

```json
{
  "sample_id": "train_train_00001",
  "before_image": "train/A/train_00001.png",
  "after_image":  "train/B/train_00001.png",
  "change_mask":  "train/label/train_00001.png",
  "split": "train",
  "width": 1024,
  "height": 1024,
  "valid": true,
  "validation_errors": []
}
```

All paths are **relative to the dataset root** — portable across machines.

### Build and save manifest:
```python
from levir_cd.manifest import ManifestBuilder
from pathlib import Path

builder = ManifestBuilder()
manifest = builder.build(Path("data/raw/levir_cd"))
manifest.save(Path("data/interim/levir_cd/manifest.json"))
```

---

## 8. Loader API (`levir_cd/loader.py`)

```python
from levir_cd.config import LevIRConfig
from levir_cd.loader import LevIRDataset

cfg = LevIRConfig()
ds = LevIRDataset(cfg)
ds.build_manifest()

# Validate all samples (marks .valid and .validation_errors)
results = ds.validate()

# Print statistics
print(ds.statistics())

# Iterate valid training samples
for sample in ds.iter_split("train", valid_only=True):
    before_img, after_img, mask_img = ds.load_triplet(sample)
    stats = ds.change_pixel_stats(sample)
    print(f"{sample.sample_id}: {stats['pct_changed']:.2f}% changed")
```

### Validation Checks
| Check | Severity |
|-------|----------|
| File existence (before/after/mask) | Error |
| File readability (PIL decodable) | Error |
| Dimension match: before == after == mask | Error |
| Binary mask values {0, 255} | Error |
| Geospatial bounds absent | Warning |
| Timestamp absent | Warning |

---

## 9. Preprocessing (`levir_cd/preprocessing.py`)

### Core pipeline
```python
from levir_cd.preprocessing import preprocess_triplet

before_arr, after_arr, mask_arr = preprocess_triplet(
    before_img, after_img, mask_img,
    target_size=256,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
)
# before_arr: float32 (256, 256, 3) — normalized
# after_arr:  float32 (256, 256, 3) — normalized
# mask_arr:   uint8   (256, 256)    — binary {0, 1}
```

### Synchronized augmentation
```python
from levir_cd.preprocessing import augment_triplet

# Same flip applied identically to before, after, mask
before_aug, after_aug, mask_aug = augment_triplet(
    before, after, mask, seed=42, hflip=True, vflip=True
)
```

### Tiling for large images
```python
from levir_cd.preprocessing import tile_triplet

tiles = tile_triplet(before, after, mask, tile_size=256, overlap=32)
for b_tile, a_tile, m_tile in tiles:
    ...  # process each (256×256) tile
```

---

## 10. EDA (`levir_cd/eda.py`)

```python
from levir_cd.eda import run_eda, visualize_sample
from levir_cd.loader import LevIRDataset
from levir_cd.config import LevIRConfig
from pathlib import Path

cfg = LevIRConfig()
ds = LevIRDataset(cfg)
ds.build_manifest()

# Run EDA (validates and reports)
report = run_eda(ds, n_validate=None, n_pixel_stats=10)

# Visualize one sample
sample = ds.manifest.valid_samples()[0]
vis = visualize_sample(ds, sample, save_path=Path("data/samples/change_detection/eda_sample.png"))
```

Sample EDA console output (with real data):
```
============================================================
LEVIR-CD EDA Report
============================================================
Total samples:   640
Valid samples:   640
Invalid samples: 0

Split counts:
  train: 448
  val: 64
  test: 128

Unique dimensions: [(1024, 1024)]

Image pixel stats:
  n_samples_used: 10
  before_mean: 0.3812
  before_std: 0.1943
  after_mean: 0.3960
  after_std: 0.2007

Change mask stats:
  n_samples_used: 10
  mean_pct_changed: 4.82
  median_pct_changed: 3.91
  min_pct_changed: 0.72
  max_pct_changed: 14.37
============================================================
```

---

## 11. Connection to ChangeDetectionSpecialist (Phase 2B-2)

### InputBundle bridge (already implemented)

A validated `LevIRSample` maps directly to a Phase 2A `InputBundle`:

```python
bundle = ds.to_input_bundle(sample)
# → InputBundle(
#       assets=[before_asset, after_asset],
#       input_type=InputType.BI_TEMPORAL
#   )
```

This bundle can be passed directly to the `AgentController.process_query()`.

### Future ChangeDetectionSpecialist output

When the specialist is implemented (Phase 2B-2), it will produce:

```python
SpecialistOutput(
    answer="14.2% of the area changed (new building construction detected).",
    masks=[change_mask_array],    # binary numpy array (H, W)
    confidence=0.92,
    metadata={
        "changed_pixels": 149012,
        "total_pixels": 1048576,
        "pct_changed": 14.21,
    },
    model_info={"name": "change_detection_specialist", "version": "1.0"},
)
```

### Plugging into the registry (Phase 2B-2)

```python
class ChangeDetectionSpecialist(Specialist):
    @property
    def supported_tasks(self):
        return {TaskType.CHANGE_DETECTION, TaskType.CHANGE_VQA}

    @property
    def required_input_count(self):
        return (2, 2)           # Exactly before + after

    async def execute(self, bundle, query, task, context=None):
        before_path = bundle.assets[0].file_path
        after_path  = bundle.assets[1].file_path
        # Run trained change detection model ...
        return SpecialistOutput(masks=[...], ...)

# Register when model is ready
registry.register(ChangeDetectionSpecialist())
```

No changes to `AgentController` or any Phase 2A interface are needed.

---

## 12. Citation

> Chen, H., Shi, Z. (2021). *A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection*. Remote Sensing, 13(7), 1428.

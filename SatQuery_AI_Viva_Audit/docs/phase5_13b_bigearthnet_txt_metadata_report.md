# Phase 5.13B: BigEarthNet.txt Metadata Report

## 1. Directly Observed Dataset Facts
- **Row count (annotations)**: 9,553,962
- **Columns**: `s1_name, patch_id, input, output, type, category, split, latitude, longitude, country, season, climate_zone`
- **Unique S1 names**: 464,044
- **Unique S2 patch IDs**: 464,044
- **Global Unique Image Pairs**: 464,044
- **Null counts**: {'s1_name': 0, 'patch_id': 0, 'input': 0, 'output': 1082, 'type': 0, 'category': 0, 'split': 0, 'latitude': 0, 'longitude': 0, 'country': 0, 'season': 0, 'climate_zone': 0}

### Distributions
#### Splits
- train: 4,674,281 rows
- validation: 2,454,690 rows
- test: 2,409,962 rows
- bench: 15,029 rows

#### Annotation Types
- binary: 3,625,160 rows
- mcq: 3,259,184 rows
- bounding box: 2,205,686 rows
- captioning: 463,932 rows

#### Categories
- presence: 1,391,053 rows
- area: 1,390,845 rows
- count: 1,390,730 rows
- adjacency: 1,222,128 rows
- point: 1,143,883 rows
- reference: 1,061,803 rows
- None: 463,932 rows
- season: 463,662 rows
- climate zone: 463,637 rows
- country: 463,274 rows
- relative pos: 99,015 rows

#### Countries (Top 10)
- Finland: 3,015,585 rows
- Portugal: 1,823,941 rows
- Serbia: 1,484,576 rows
- Lithuania: 1,069,085 rows
- Austria: 904,001 rows
- Ireland: 810,044 rows
- Belgium: 234,456 rows
- Switzerland: 101,939 rows
- Luxembourg: 76,977 rows
- Kosovo: 33,358 rows

#### Seasons
- Spring: 3,304,787 rows
- Fall: 2,837,657 rows
- Summer: 1,937,503 rows
- Winter: 1,474,015 rows

#### Climate Zones
- Cold, no dry season, warm summer: 3,460,581 rows
- Cold, no dry season, cold summer: 1,770,710 rows
- Temperate, dry summer, hot summer: 1,658,040 rows
- Temperate, no dry season, warm summer: 1,405,710 rows
- Temperate, no dry season, hot summer: 1,068,573 rows
- Temperate, dry summer, warm summer: 165,901 rows
- Cold, no dry season, hot summer: 14,123 rows
- Cold, dry summer, warm summer: 9,062 rows
- Arid, steppe, cold: 1,112 rows
- Temperate, no dry season, cold summer: 150 rows

## 2. Calculated Statistics
### Unique Image Pairs per Split (based on patch_id)
- bench: 1,082 unique S2 patches
- test: 115,753 unique S2 patches
- train: 229,114 unique S2 patches
- validation: 118,095 unique S2 patches

### Annotations per Image Pair (based on patch_id)
- Mean: 20.59
- Median: 21.0
- Min: 1.0
- Max: 67.0

## 3. Assumptions
- We assume `patch_id` (the Sentinel-2 identifier) uniquely identifies an image pair location and time for the purpose of counting unique pairs.
- The split names (e.g., 'train', 'val', 'test', 'benchmark') were discovered empirically from the dataset.

# Phase 5.14F-PREP — Grounding Protocol Fix

## 1. Actual Annotation Schema

The VRSBench referring annotation (`VRSBench_EVAL_referring.json`) encodes bounding boxes as strings in the `ground_truth` field:

```json
{
  "image_id": "P0003_0002.png",
  "ground_truth": "{<25><40><33><60>}",
  "question": "...",
  "unique": false,
  "obj_corner": [0.333, 0.589, ...],
  "size_group": "..."
}
```

There is **no `bbox` field**. The `obj_corner` field contains raw fractional coordinates but is **not used by the official evaluator**.

## 2. Original Evaluator Behavior

Source: `lx709/VRSBench` → `eval_fianl/compute_metrics.ipynb` + `eval_fianl/eval_utils.py`

### Ground Truth Parsing
```python
integers = re.findall(r'\d+', item['ground_truth'])
gt_bbox = [int(num) for num in integers]  # [x1, y1, x2, y2]
```

### Prediction Parsing
```python
integers = re.findall(r'\d+', item['answer'])
pred_bbox = [int(num) for num in integers]  # [x1, y1, x2, y2]
```

### Coordinate Interpretation
- Values are **normalized integers 0-100** representing percentage of image dimensions.
- Both gt and pred are parsed identically.

### IoU Computation (`computeIoU` from `eval_utils.py`)
```python
def computeIoU(bbox1, bbox2):
    x1, y1, x2, y2 = bbox1
    x3, y3, x4, y4 = bbox2
    ix1 = max(x1, x3)
    iy1 = max(y1, y3)
    ix2 = min(x2, x4)
    iy2 = min(y2, y4)
    inter_area = max(0, ix2 - ix1 + 1) * max(0, iy2 - iy1 + 1)  # +1 pixel correction
    area1 = (x2 - x1 + 1) * (y2 - y1 + 1)
    area2 = (x4 - x3 + 1) * (y4 - y3 + 1)
    union_area = area1 + area2 - inter_area
    return inter_area / union_area
```

> [!IMPORTANT]
> The **+1 pixel correction** is applied to ALL dimension calculations (intersection width, intersection height, area1, area2). This is an exact reproduction from the original `eval_utils.py`.

### unique_check
```python
unique_check = [1, 0]  # includes both unique=True and unique=False items
```
All items are included regardless of uniqueness.

### Thresholds
```python
thres_list = [0.5, 0.7]
```

### Reported Metrics
- `mean_IoU` (across all valid items)
- `count[0] / valid_count` = Accuracy at IoU ≥ 0.5
- `count[1] / valid_count` = Accuracy at IoU ≥ 0.7

## 3. Previous Bug
The evaluator was looking for `item.get("bbox", [])` which does not exist in the actual annotations. All grounding evaluations were silently scoring 0.0.

## 4. Fix Applied

- Added `_parse_vrsbench_bbox(ground_truth_str)` using `re.findall(r'\d+', ...)`
- Added `_compute_iou_official(bbox1, bbox2)` with +1 pixel correction exactly matching `eval_utils.py`
- Evaluator now reads `item.get("ground_truth")` and parses it correctly
- Model predictions can return either a string `"{<x><y><x><y>}"` or a list `[x,y,x,y]`
- Malformed gt → `skipped_malformed_gt` counter (scored 0.0)
- Missing/malformed prediction → `skipped_malformed_pred` counter (scored 0.0)

## 5. Tests

`tests/test_phase5_14f_prep_grounding.py` — 22 deterministic tests covering:

| Test | Coverage |
|------|----------|
| `test_parse_standard_format` | `{<10><20><50><80>}` → `[10,20,50,80]` |
| `test_parse_boundary_values` | `{<0><0><100><100>}` |
| `test_parse_invalid_no_numbers` | → `None` |
| `test_parse_invalid_too_few_numbers` | → `None` |
| `test_iou_identical_boxes` | → 1.0 |
| `test_iou_no_overlap` | → 0.0 |
| `test_iou_partial_overlap` | Verified manually |
| `test_iou_pixel_correction_applied` | Single-pixel box → 1.0 |
| `test_iou_acc_at_05_threshold` | Identical → ≥ 0.5 ✓ |
| `test_iou_acc_at_07_threshold` | Identical → ≥ 0.7 ✓ |
| `test_iou_below_05_threshold` | Tiny overlap → < 0.5 ✓ |
| `test_evaluator_grounding_perfect_match` | mIoU=1.0, acc@0.5=1.0, acc@0.7=1.0 |
| `test_evaluator_grounding_no_overlap` | mIoU=0.0 |
| `test_evaluator_grounding_mixed_acc` | acc@0.5=0.5, acc@0.7=0.5 |
| `test_evaluator_grounding_malformed_gt_counted` | skipped_malformed_gt=1 |
| `test_evaluator_grounding_missing_prediction_scores_zero` | skipped_malformed_pred=1 |
| `test_evaluator_grounding_list_prediction_also_works` | list input accepted |
| `test_evaluator_grounding_unique_and_nonunique_both_counted` | both counted |
| `test_custom_diagnostic_grounding_miou_legacy_preserved` | 0.4200 still present |

## 6. Known Remaining Limitations

- Predictions must be in the same 0-100 normalized integer space as ground truth — any model that returns raw pixel coordinates would need a scaling step.
- The +1 pixel correction means IoU values are slightly different from a pure area calculation.

## 7. Current Status
**PHASE 5.14F = READY_FOR_OFFICIAL_EXECUTION**

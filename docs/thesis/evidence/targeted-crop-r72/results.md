# Targeted crop confirmation

The frozen reviewed-label and supplied-label models were run on the same 20 development photographs. A crop is requested only around an overlap component containing a deletion proposed by the existing corner-agreement rule. The crop can approve that deletion. Surviving full-image records keep their coordinates and scores.

| Model | Variant | r67 misses | Extras | Duplicates | Both corners within 5 px | Both within 10 px |
|---|---|---:|---:|---:|---:|---:|
| reviewed_labels | baseline | 18 | 50 | 14 | 572/583 | 583/583 |
| reviewed_labels | corner_qualified_suppression | 18 | 44 | 12 | 572/583 | 583/583 |
| reviewed_labels | crop_confirmed_suppression | 18 | 49 | 13 | 572/583 | 583/583 |
| original_labels | baseline | 50 | 84 | 6 | 542/583 | 566/583 |
| original_labels | corner_qualified_suppression | 51 | 81 | 6 | 542/583 | 566/583 |
| original_labels | crop_confirmed_suppression | 50 | 84 | 6 | 542/583 | 566/583 |

## Crop requests

- reviewed_labels: 6 crops on 5 photographs, 6 proposed removals and 1 confirmed removals.
- original_labels: 3 crops on 1 photographs, 4 proposed removals and 0 confirmed removals.

The complete package retains all four reference evaluations, prediction-only crop groups, pre-clamp coordinates, four-edge boundary decisions, confirmation tests and paired target outcomes. The supplied-label control includes a direct trace of new_000009/R012, the earlier corner-suppression counterexample.

All three arms use each model's fresh CPU baseline. Reviewed-model records must exactly reproduce the earlier CPU baseline. The archive records supplied-model differences from its earlier L4 return. No training, label change, threshold search or deployment promotion is performed.

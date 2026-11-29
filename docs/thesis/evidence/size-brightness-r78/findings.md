# R78: size and encoded brightness in the fixed development photographs

This completed CPU diagnostic joins the SHA-verified original photographs to the unchanged R73 reference and all four saved seed × arm outputs. It performs no inference, training, label amendment or threshold search. The measurement protocol was frozen before these new feature/outcome associations; the overall R76/R77 results were already known. This is a retrospective analysis of the repeatedly used development set.

## Detection outcomes and denominators

| Run | Misses / 658 | Extras | Duplicate subset | Zero-known misses / 18 | One-known misses / 57 | Complete misses / 583 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r76_native_decay | 18 | 51 | 15 | 5 | 13 | 0 |
| r76_constant_many | 16 | 46 | 12 | 4 | 12 | 0 |
| r77_native_decay | 15 | 54 | 14 | 5 | 10 | 0 |
| r77_constant_many | 16 | 52 | 11 | 5 | 11 | 0 |

Original and two-view outputs have identical boxes, scores and detection/matching identities in every run. This analysis counts one box set per run. The two-view endpoint outcomes remain in the summary. Repeated seed predictions concern the same 20 photographs and are not independent samples.

## Height within known-corner strata

The historical R53 bands describe height in original pixels; no band was searched or selected against these outcomes. Each entry is missed / total reference fronts.

| Known corners | Height | R76 native | R76 constant | R77 native | R77 constant |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | <8 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 0 | 8-<16 | 1 / 3 | 1 / 3 | 1 / 3 | 1 / 3 |
| 0 | 16-<32 | 2 / 12 | 2 / 12 | 3 / 12 | 3 / 12 |
| 0 | >=32 | 2 / 3 | 1 / 3 | 1 / 3 | 1 / 3 |
| 1 | <8 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 1 | 8-<16 | 4 / 8 | 4 / 8 | 5 / 8 | 5 / 8 |
| 1 | 16-<32 | 6 / 33 | 5 / 33 | 3 / 33 | 4 / 33 |
| 1 | >=32 | 3 / 16 | 3 / 16 | 2 / 16 | 2 / 16 |
| 2 | <8 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2 | 8-<16 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 |
| 2 | 16-<32 | 0 / 372 | 0 / 372 | 0 / 372 | 0 / 372 |
| 2 | >=32 | 0 / 205 | 0 / 205 | 0 / 205 | 0 / 205 |

### Audit-triggered numerical boundary sensitivity

The literal bands above follow the frozen protocol and stored coordinates. Independent review identified normalized-label heights such as 15.99999984 pixels near a historical boundary. In a separate posthoc numerical sensitivity, heights within 0.00001 pixels of the existing 8/16/32-pixel boundaries are snapped to that boundary for band counting only. This changes 11 reference band assignments, including 5 partial fronts. It leaves exact features, labels and the primary results unchanged. The tolerance concerns numerical storage, not physical measurement precision. A 16-pixel cut should not be treated as a precise physical separation.

| Known corners | Height after boundary snap | R76 native | R76 constant | R77 native | R77 constant |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | <8 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 0 | 8-<16 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 |
| 0 | 16-<32 | 2 / 12 | 2 / 12 | 3 / 12 | 3 / 12 |
| 0 | >=32 | 2 / 4 | 1 / 4 | 1 / 4 | 1 / 4 |
| 1 | <8 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 1 | 8-<16 | 3 / 6 | 3 / 6 | 4 / 6 | 4 / 6 |
| 1 | 16-<32 | 7 / 34 | 6 / 34 | 4 / 34 | 5 / 34 |
| 1 | >=32 | 3 / 17 | 3 / 17 | 2 / 17 | 2 / 17 |
| 2 | <8 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2 | 8-<16 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 |
| 2 | 16-<32 | 0 / 366 | 0 / 366 | 0 / 366 | 0 / 366 |
| 2 | >=32 | 0 / 211 | 0 / 211 | 0 / 211 | 0 / 211 |

The thin one-known group remains frequently missed after the numerical sensitivity, while complete fronts in the thin band are detected. Zero-known fronts do not show a simple monotonic height pattern. Furthermore, within-photo comparisons below have positive median height differences for one-known fronts: the missed group is not consistently shorter than the detected group once photograph and corner availability are held fixed. This prevents a size-only explanation. Continuous-feature summaries and all changed band assignments are retained in the evidence.

## Appearance comparisons with matched controls

Brightness is the median of 0.2126 R′ + 0.7152 G′ + 0.0722 B′ on stored RGB channel values from 0 to 255. No camera calibration, colour-profile conversion or radiometric linearization is assumed. These values do not measure physical illumination or cassette reflectance. Both missed and detected targets use the same reference-box region rule.

The following cells give missed median / detected median. Brightness rank is the mid-percentile rank within photograph × known-corner-count blocks, with block sizes retained in the case table. A singleton rank is 0.5 and carries no comparative information.

| Run | Known corners | Missed / detected | Height (px) | Encoded brightness | Within-photo/group brightness rank | Absolute ring contrast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r76_native_decay | 0 | 5 / 13 | 24.000 / 21.000 | 149.707 / 181.000 | 0.583 / 0.500 | 3.799 / 19.047 |
| r76_native_decay | 1 | 13 / 44 | 23.000 / 24.260 | 163.294 / 172.666 | 0.500 / 0.500 | 12.610 / 14.439 |
| r76_constant_many | 0 | 4 / 14 | 23.500 / 22.500 | 154.642 / 177.715 | 0.542 / 0.500 | 5.613 / 14.384 |
| r76_constant_many | 1 | 12 / 45 | 22.005 / 23.520 | 163.294 / 172.707 | 0.429 / 0.500 | 10.194 / 15.441 |
| r77_native_decay | 0 | 5 / 13 | 23.000 / 24.000 | 178.438 / 174.429 | 0.500 / 0.500 | 3.799 / 9.722 |
| r77_native_decay | 1 | 10 / 47 | 19.505 / 23.520 | 163.294 / 172.707 | 0.304 / 0.500 | 8.809 / 15.441 |
| r77_constant_many | 0 | 5 / 13 | 23.000 / 24.000 | 178.438 / 174.429 | 0.500 / 0.500 | 3.799 / 9.722 |
| r77_constant_many | 1 | 11 / 46 | 21.000 / 24.260 | 163.294 / 172.666 | 0.357 / 0.542 | 12.610 / 14.439 |

**Figure caption (`partial-fronts.png`).** Each point is one of the 75 partial reference fronts, split by zero/one known corner. Colour gives the number of the same four model runs missing that front; it does not count independent samples. The vertical axis ranks the reference-region encoded brightness within photograph × known-corner group. Singleton groups have rank 0.5 and provide no within-group ordering information. The dotted size guides use historical pixel heights and are not physical size thresholds.

A separate comparison uses only photograph × known-corner blocks containing both outcomes. Each block contributes one missed-minus-detected group-median difference. These few block summaries avoid treating every cassette as an independent photographic condition; they remain observational and cannot isolate causation.

| Run | Known corners | Comparable blocks | Median height difference (px) | Median brightness difference | Blocks with lower missed brightness |
| --- | ---: | ---: | ---: | ---: | ---: |
| r76_native_decay | 0 | 2 | -2.500 | 10.459 | 0 / 2 |
| r76_native_decay | 1 | 5 | 0.840 | -6.924 | 3 / 5 |
| r76_constant_many | 0 | 2 | -6.750 | 1.856 | 1 / 2 |
| r76_constant_many | 1 | 5 | 0.840 | -6.924 | 4 / 5 |
| r77_native_decay | 0 | 3 | -4.500 | 11.143 | 1 / 3 |
| r77_native_decay | 1 | 4 | 2.420 | -7.782 | 4 / 4 |
| r77_constant_many | 0 | 3 | -4.500 | 11.143 | 1 / 3 |
| r77_constant_many | 1 | 5 | 0.840 | -7.062 | 4 / 5 |

One-known misses have lower median encoded brightness in the pooled and within-photo summaries, across only four or five comparable photographs per run. The zero-known results do not support a common darkness explanation: the seed-46 pooled lower brightness reverses in the same-photo block summary, while seed-47 misses are brighter even in the pooled comparison. The direction of the ring-contrast association also changes after the photographic control. These measurements identify cases for a controlled experiment; they do not show that uniformly brightening or increasing contrast would improve recognition.

The five-pixel surrounding ring excludes the target rectangle but can include neighbouring cassettes, grippers and shadows. The rectangle itself can also include occluder material. Median differences to this ring are region-contrast proxies, not pure object/background contrast. Full ranges, quartiles, within-box p90−p10 and signed ring differences are available in the summary and case tables.

## Unmatched prediction regions

Prediction boxes are measured separately. Their brightness cannot be substituted for the reference-region brightness: an overwide output may include different material. The greatest positive-IoU reference is a descriptive geometric association, not proof of ownership or the training assignment. Duplicates remain a subset of extras.

| Run | Other extras | Other extras nearest a one-known reference | Distinct references | Their median width ratio | Matched-output median width ratio, same reference-corner group |
| --- | ---: | ---: | ---: | ---: | ---: |
| r76_native_decay | 36 | 29 | 16 | 1.969 | 1.028 |
| r76_constant_many | 34 | 27 | 16 | 1.966 | 1.020 |
| r77_native_decay | 40 | 33 | 18 | 1.949 | 1.035 |
| r77_constant_many | 41 | 34 | 18 | 1.952 | 1.025 |

The width mismatch persists in all four runs: nonduplicate extras in the one-known group are about twice the width of their greatest-overlap references at the median, while the matched outputs are close to the reference width. This reproduces the earlier partial-front extent concern across both branch-weight schedules and both seeds. Multiple extras can concern the same reference, as the distinct-reference counts show.

## Repeated case stability and interpretation

Across the four predictions of the same reference set, 12 fronts are missed in every run and 20 are missed in at least one. This is a description of case stability, not an estimated miss probability or four independent validation sets.

The small partial-front strata and overlapping appearance/geometry factors limit causal interpretation. Known-corner count is not an occlusion fraction. No p-values, optimized brightness cutoffs or automatic model promotion are produced. Existing training already uses HSV augmentation; a stronger augmentation or image-normalization claim needs a new controlled experiment with misses, extras, the duplicate subset and known-corner outcomes retained together.

## Reproduction and evidence

Run from the repository root with NumPy, Pillow and Matplotlib available:

```bash
python scripts/analyze_size_brightness_r78.py \
  --r77 docs/thesis/evidence/branch-schedule-r77-return \
  --images /path/to/original-image-cache --download
```

The script accepts any R77 evidence-directory path containing the verified return members. It checks plan hashes, original image hashes, the R73 manifest and all label hashes; replays all 80 original-view image scores; verifies 2632 reference outcome joins; and checks original/two-view detection equality. The validation receipt binds every numerical output and the figure.

Files: `reference-cases.csv` (one row per reference, four outcome joins), `prediction-cases.csv` (one row per saved original-view prediction), `per-image.csv`, `within-image-contrasts.csv`, `summary.json`, `inputs.json`, `validation.json`, `protocol.json`, `rounding-sensitivity-protocol.json`, `rounding-sensitivity.json`, and `partial-fronts.png`. No image pixels or annotations are changed.

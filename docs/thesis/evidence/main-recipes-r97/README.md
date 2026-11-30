# Main detection recipes on consistent annotation references

This comparison supports featuring the historical **QFL one-to-one head with post-clipping suppression at IoU 0.50** as the report's main detection-focused candidate. It rescores saved outputs; it does not train, run a model, modify annotations, or change the application's selected model. The same twenty development photographs are used throughout.

## Current corrected reference

All three recipes below are evaluated against the same 658-front reference (`r73`). Complete corner pairs have a separate denominator of 583. Duplicate extras are included in total extras and excluded from other extras.

| Complete recipe | Matches | Misses | Duplicate extras | Other extras | Total extras | Both corners within 5 px | Both corners within 10 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unchanged supplied detector | 621/658 | 37 | 5 | 55 | 60 | 555/583 | 577/583 |
| Earlier adapted detector, original view | 637/658 | 21 | 5 | 45 | 50 | 566/583 | 582/583 |
| Historical QFL, one-to-one, postclip 0.50 | 637/658 | 21 | 1 | 27 | 28 | 565/583 | 582/583 |

Relative to the supplied detector, QFL has 16 fewer misses out of the original 37 (43.2%), four fewer duplicate extras out of five (80.0%), and 28 fewer other extras out of 55 (50.9%). Its total extra count falls by 32 out of 60 (53.3%). Relative to the earlier adapted detector, its miss count is unchanged, duplicate extras fall by four out of five (80.0%), and other extras fall by eighteen out of 45 (40.0%). These are relative changes in error counts, not percentage-point changes in an accuracy measure. Exact numerator, denominator and percentage fields are retained in `summary.json`.

Aggregate equality does not mean identical successful fronts. Against the earlier adapted detector, QFL recovers four fronts and loses four: gains are `new_000009/R051`, `new_000010/R014`, `new_000010/R033`, and `new_000089/R043`; losses are `new_000010/R031`, `new_000055/R023`, `new_000056/R015`, and `new_000090/R049`. Against the supplied detector it gains twenty and loses four. The earlier adapted detector gains eighteen and loses two. All identities and corner changes are saved separately for each annotation reference.

Reflected-corner averaging on the earlier adapted detector retains its boxes and changes its complete-pair successes from 566 to 569 at five pixels and from 582 to 583 at ten pixels. The QFL candidate uses original-view corners only. These results do not establish the effect of reflection on QFL. Corner outcomes are secondary to the stated detection priorities; the one-case five-pixel difference between adapted and QFL original-view predictions is not an automatic selection veto.

## Annotation sensitivity, including the adverse results

Each cell gives **misses / total extras**. These four references describe the same twenty photographs, not four independent test datasets.

| Reference | Supplied detector | Earlier adapted detector | Historical QFL one-to-one |
|---|---:|---:|---:|
| Supplied, 664 fronts | 39 / 56 | 46 / 69 | 45 / 46 |
| Earlier fixed, 666 fronts | 26 / 41 | 34 / 55 | 32 / 31 |
| Reviewed, 654 fronts (`r50`) | 34 / 61 | 18 / 51 | 18 / 29 |
| Corrected, 658 fronts (`r73`) | 37 / 60 | 21 / 50 | 21 / 28 |

QFL has fewer extras than the supplied detector on both older references, but also has **six more misses** on each. Its current-reference improvement therefore does not hold for every annotation reference. It has no more misses and fewer extras than the earlier adapted detector across all four references. The reference policy, physical-front definition, unknown-corner rule and limits of repeated development-set inspection remain part of the interpretation.

For QFL, five-/ten-pixel complete-pair results are 502/584 and 563/584 under supplied labels, 516/584 and 574/584 under the earlier fixed labels, and 565/583 and 582/583 under each reviewed reference. The companion data retain all methods' full results.

## What the recipes and saved runs contain

All recipes use the same original 1280 × 720 photographs, box confidence strictly above 0.25, box matching IoU at least 0.50 and corner confidence at least 0.50. Supplied and earlier adapted outputs use ordinary native NMS at 0.70, followed by post-clipping suppression at IoU strictly above 0.70. The QFL candidate uses the existing one-to-one head's top-300 selection, then post-clipping suppression at IoU strictly above 0.50; no ordinary one-to-many NMS is applied to that head. The saved above-cutoff pools have no score ties or cap effects.

The original/adapted prediction archive used Python 3.12.14, Torch 2.9.0+cpu and torchvision 0.24.0+cpu. The QFL raw capture used Python 3.13.18, Torch 2.14.1+cpu and torchvision 0.29.1+cpu, explicitly in unfused evaluation mode. Both record CPU FP32 and Ultralytics 8.4.182. This is a **cross-runtime comparison of complete saved recipes**. It is not a fresh common-runtime experiment, and changing the training recipe, head and output filter together cannot identify the causal effect of QFL loss alone. The original historical QFL checkpoint is retained; a later rerun is not substituted because its count is more convenient.

The unchanged supplied, earlier adapted and QFL checkpoint SHA-256 values are respectively:

- `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e`
- `222bf3c91a651183047a10eb1a50e16ae8fe999f15372afe005bfca2d0b157f9`
- `8760602df814f47685dde25a2e389a554f623a7280473c90d5e94a0f30fe519f`

## Artifacts and reproduction

- `summary.json`: source, model, photograph, annotation and dependency hashes; both original runtimes; all measurements; percentages with denominators; gained/lost identities; and replay receipts.
- `cases.json.gz`: every per-image score and per-front detection/complete-pair outcome for every method and reference, with gained/lost sets and QFL anchor identities.
- `qfl-selected-predictions.json.gz`: 665 selected QFL records with exact saved coordinates, scores, anchor IDs, photograph hashes and capture metadata. This small cache was extracted from the verified historical raw NPZ; it contains no new predictions.
- `scripts/compare_main_recipes_r97.py`: saved-output replay and reference comparison. It first reproduces the complete existing R50 and fixed-666 benchmark measurements, per-image scores and per-front cases; verifies all six historical adverse benchmark rows; and reproduces every QFL R50/R73 per-image score and head-matrix count before reporting new reference comparisons.

From the repository root:

```bash
python scripts/compare_main_recipes_r97.py --check
```

For an additional coordinate-source verification, obtain `raw/assignment-qfl.npz` from the exact [PR165 return](https://github.com/Siuuuers/dl/pull/165) at commit `49a46bbc1d41c6a7e7c4c8cb64124079e70878e1`, using the [R91 reconstruction instructions](../qfl-assignment-r91/README.md). Then run:

```bash
python scripts/compare_main_recipes_r97.py --check --verify-qfl-raw /path/to/raw/assignment-qfl.npz
```

The raw NPZ must have SHA-256 `48d60490140d2f89ec5800d58c54827c83d3c7f898dcc38cfeef371b67735cc4`. This optional path verifies the raw hash, reconstructs selection, checks the score-tie and cap conditions, and compares all selected coordinates exactly. The cache creation and the first executed comparison both performed that verification. The original QFL archive SHA-256 is `83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966`; the R59 archive SHA-256 is `aae05d14298afad0263197fe4ab7e0e753f63445d9d3503dc1b006030e16c516`.

This evidence supports a manuscript emphasis under the stated detection objective. It does not establish performance on independent captures, physical positioning accuracy, or automatic suitability for changing robot outputs.

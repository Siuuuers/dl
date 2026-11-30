# Controlled training-label comparison on the corrected reference

The same saved predictions from the controlled [PR158 label comparison](https://github.com/Siuuuers/dl/pull/158) have been freshly matched to the corrected R73 annotations. **No training or neural inference was repeated.** The [reproducible rescore](../../../../scripts/compare_training_labels_r97.py) first reproduces all twelve original measurement rows and every saved prediction, suppression decision, reflected-view association, per-image score and reference-case record exactly through the archived official evaluator. A separate matcher then checks all 320 image/arm/view/reference combinations, including the new R73 results.

## Corrected-reference results

All rows use the same twenty development photographs, 658 reference fronts and 583 complete corner pairs. Other extras exclude duplicates. The two-view rule averages associated corners while retaining original-view boxes and scores.

| Training-label arm | Output | Misses | Duplicate extras | Other extras | Complete pairs within 5 px | Within 10 px |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Supplied labels | Original view | 50 | 6 | 78 | 545/583 | 566/583 |
| Supplied labels | Two-view corner average | 50 | 6 | 78 | 541/583 | 566/583 |
| Reviewed labels | Original view | 18 | 13 | 37 | 570/583 | 582/583 |
| Reviewed labels | Two-view corner average | 18 | 13 | 37 | 572/583 | 583/583 |

Reviewed-label training recovers 33 fronts and newly misses one, `new_000008/R034`, for 32 fewer misses. The recoveries comprise fourteen complete, fifteen one-corner and four zero-corner fronts. Other extras fall by 41, but duplicate extras increase by seven. Total extras fall from 84 to 50.

The two-view corner comparison gains 37 and loses six five-pixel successes, and gains seventeen without losses at ten pixels. The original-view comparison gains 31 and loses six at five pixels, and gains seventeen while losing one at ten. All identities are in [measurement.json](measurement.json) and [paired-detection-cases.json](paired-detection-cases.json). These detection and complete-pair gain/loss identities are unchanged from the R50 comparison.

Detection of partial fronts rises from 39/75 to 57/75. The supplied-label arm misses fourteen complete fronts, 27 one-corner fronts and nine zero-corner fronts. The reviewed-label arm detects every complete front and misses thirteen one-corner and five zero-corner fronts. Therefore, 583/583 complete-pair successes at ten pixels still does not imply detection of every front.

## What changed from R50

R73 adds four partial fronts and changes the extent of one existing partial front relative to R50. Both arms detect the added `new_000010/R034`, converting one previous other extra into a match. Both miss the other additions, `new_000009/R055`, `new_000009/R056` and `new_000053/R022`, and still miss the revised `new_000090/R039`. Thus each arm gains three misses and loses one other extra, while duplicate and complete-pair outcomes remain unchanged. The exact before/after reference geometry is in [reference-changes.json](reference-changes.json).

## Reference sensitivity remains visible

These common two-view predictions retain their adverse results against the older references. The references describe the same photographs and are not independent datasets.

| Reference | Training-label arm | Misses | Duplicate extras | Other extras | Within 5 px | Within 10 px |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Supplied, 664 fronts | Supplied labels | 34 | 15 | 47 | 531/584 | 572/584 |
| Supplied, 664 fronts | Reviewed labels | 50 | 12 | 64 | 513/584 | 566/584 |
| Earlier fixed, 666 fronts | Supplied labels | 23 | 17 | 32 | 544/584 | 584/584 |
| Earlier fixed, 666 fronts | Reviewed labels | 38 | 14 | 48 | 523/584 | 575/584 |
| R50, 654 fronts | Supplied labels | 47 | 6 | 79 | 541/583 | 566/583 |
| R50, 654 fronts | Reviewed labels | 15 | 13 | 38 | 572/583 | 583/583 |
| R73, 658 fronts | Supplied labels | 50 | 6 | 78 | 541/583 | 566/583 |
| R73, 658 fronts | Reviewed labels | 18 | 13 | 37 | 572/583 | 583/583 |

## Provenance and scope

The original compact archive is preserved at result commit `6bde3b7a759604d605965d468e6102bf99bf7946`, path `results/l4/baomai-training-label-comparison-r61-l4-001/baomai-training-label-comparison-r61-results.zip`. Its SHA-256 is `33dbf73b0d8e145fb0aa74184b16a306d148f0b177787349b13465e7b77c3974`. All 414 archive members are verified. The 395 archived source/data files match their Git object identities at execution commit `acaf5d4b4043583fdd81f5ea848b3a6a68ada728`; the 89 execution-source and 306 frozen-input SHA-256 bindings also verify before the evaluator is imported. The frozen training-label plan rebuilds exactly.

The corrected manifest has SHA-256 `34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c`. Every R73 label file is checked against it, and photograph identities match the archived source manifest. Prediction, suppression and association objects remain exactly unchanged. The retained [predictions.json.gz](predictions.json.gz) is copied byte-for-byte from the original archive.

This pair uses the same 137 training photographs, with 3,772 supplied-label fronts or 3,784 reviewed-label fronts. It is distinct from the 142-photograph native/QFL pair. Recorded receipts agree on initializer state, seed, thirty epoch sample orders, 1,050 batches, 4,110 image presentations and 78 optimizer updates. Individual augmentation draws were not archived, so this rescore does not claim direct equality of augmented pixels. The earlier [PR158 audit](../training-label-return/README.md) retains full training and checkpoint verification; this rescore does not load or rehash checkpoint bytes.

The outcomes support a controlled training-label comparison under the chosen physical target definition. They do not establish that model agreement proves annotation truth or demonstrate generalization to an unseen capture session. No annotation, checkpoint, inference threshold or selected method is changed.

## Files and reproduction

- [summary.json](summary.json): verified identities, all sixteen rows, availability strata and all paired gain/loss identities.
- [metrics.csv](metrics.csv): original-view and two-view rows under all four references.
- [measurement.json](measurement.json): full official measurements and paired corner changes.
- [paired-detection-cases.json](paired-detection-cases.json): every recovered/newly missed identity with geometry and both arm states.
- [cases.json.gz](cases.json.gz) and [per-image.json.gz](per-image.json.gz): complete reference-case and per-image matching evidence.
- [reference-changes.json](reference-changes.json): four additions and one extent amendment relative to R50.

From the repository root, with the immutable commits available:

```bash
python scripts/compare_training_labels_r97.py \
  --output /path/to/fresh-label-reference-r97
```

An optional `--archive /path/to/baomai-training-label-comparison-r61-results.zip` reuses a local copy of the same hash-bound archive. Different existing output bytes are preserved by refusing to overwrite them.

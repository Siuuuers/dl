# R129 TRAIN geometry feasibility

24 December 2026, Asia/Hong_Kong.

**Nearby reference geometry predicts dimensions more closely than a whole-image reference median, but it remains a poor substitute for the visible dimensions of partial fronts.** This is an oracle annotation-geometry result. It measures neither recovered detections nor rejected extras.

## Fixed comparison

The [protocol](train-protocol.json) was written before measuring the TRAIN labels. Its SHA-256 is `22637f801a26d18bdc6fe0c5c05a045fbb282420db9b772a518319e3887a2121`.

For each reference front, both estimators exclude that front and use only same-image donors with two known lower corners. The whole-image estimator takes every eligible donor; the local estimator takes the nearest five by Euclidean visible-box-center distance, or all donors when only three or four are available. Both abstain below three donors. Two known corners are an annotation-state proxy, not proof of full visibility, shared depth, or identical physical dimensions.

All 142 historical corrected R113 TRAIN label files match the authenticated R127 staging manifest. They contain 3,998 fronts, 7,259 known corners, and 737 unknown corner slots. All 13 empty images remain in the per-image accounting. Every nonempty query has at least three eligible donors, so this cohort produces zero donor-scarcity abstentions; abstention behavior is also checked on a synthetic fixture.

## Results

The table reports median absolute relative error, `abs(estimate / visible reference dimension - 1)`. Each arrow compares the whole-image median with the nearest-five median on the same queries.

| Query known corners | Fronts | Width error | Height error |
| --- | ---: | ---: | ---: |
| 2 | 3,397 | 5.95% → 2.14% | 10.88% → 5.92% |
| 1 | 465 | 33.98% → 24.64% | 27.50% → 22.22% |
| 0 | 136 | 120.48% → 100.65% | 52.82% → 37.35% |
| All | 3,998 | 6.89% → 2.52% | 12.48% → 7.14% |

The zero-known group's median signed width error is also +100.65% for local estimation: the median estimated/reference width ratio is about 2.01. Locality improves the estimate while still substantially overestimating the visible width. The pooled result is dominated by the 3,397 two-known fronts and must not stand in for partial-front behavior.

Local absolute log error is lower for 3,177/3,998 width queries and 2,639/3,998 height queries. It is higher for 642 width and 1,174 height queries; the remaining cases are exact numerical ties. Complete per-cohort signed/absolute log ratios, relative errors, nearest-rank p95 values, paired differences, and donor dispersion remain in the [result](train-results.json).

## Consequence for the next method

This supports examining local geometry as context. It argues against automatically expanding a visible fragment to a neighboring cassette's width or height, or rejecting it merely because it is smaller than two-known neighbors. Even the donor geometry used here is known reference geometry. Model-donor errors, weak-proposal ranking, physical ownership, and false-positive burden remain untested by this TRAIN audit.

The experiment uses related photographs rather than independent recording sessions. Known-corner count is not a measured occlusion percentage. Original pixels were not reread; coordinates use the authenticated historical 1280×720 staging contract. No labels, boxes, corners, thresholds, model weights, or deployed behavior were changed, and no model forward or optimizer update was performed.

## Reproduction and retained evidence

Run the [script](../../../../scripts/analyze_local_size_r129.py) with `--evidence` pointing to the authenticated extracted R127 return. The return supplies the exact staged TRAIN labels. Use a fresh `--output` directory for a new replay; existing measurements are preserved. `--self-check` runs the small exclusion, no-fallback, nearest-donor, tie-break, empty-image and error-definition fixtures without the return.

- [Input identities](train-inputs.json): all 142 labels and their archive-relative provenance.
- [Per-instance measurements](train-instances.json.gz): every query, donor identities, estimated dimensions, errors and dispersion.
- [Validation receipt](train-validation.json): input hashes, accounting, fixture outcomes and output hashes.

No donor threshold or neighborhood size was selected using the DEV misses. A deployment rule would require a separately fixed prediction-based evaluation.

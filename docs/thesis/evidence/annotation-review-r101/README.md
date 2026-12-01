# Marked annotation amendments and missed/unmatched review

This R101 study applies the user's orange visible-boundary and purple lower-corner marks to four annotation rows in three development images. It preserves R73, replays eight frozen output sets against both references, and builds a complete visual review of the main QFL and two fresh PR175 one-to-one models. No model is loaded, trained or promoted.

## Read the results

- [Research note](../../research-annotation-targets-r101.md): findings, limitations, primary research and next review priorities.
- [Versioned reference](../../../../data/reviews/fronts-2026-12-01-r101/README.md) and [manifest](../../../../data/reviews/fronts-2026-12-01-r101/manifest.json): all 20 labels, exact old/new fields and source hashes.
- [User-marked sheet](user-marked-review.jpg), [coordinate mapping](mark-mapping-proposal.md) and [mapping data](mark-mapping-proposal.json): registration from the resized, vertically cropped screenshot to original 1280 by 720 image coordinates.
- [Independent annotation audit](annotation-validation.md) and [machine-readable checks](annotation-validation.json): unchanged parent bytes, 654 unchanged rows, field preservation, source prediction identity and R032 overlap checks.
- [Replay summary](summary.json) and [per-image/per-front cases](cases.json.gz): both reference versions and all eight output sets.
- [Coordinate sensitivity](sensitivity.json): all -2/0/+2 combinations of amended scalar coordinates within each affected image.
- [Residual profile](residual-profile.json): corrected-reference size/availability strata and overlap-based extra-output associations.
- [PDF input](review-input.json.gz): explicit labels, final predictions, miss candidates, original image hashes and amendment outcomes.
- [PDF coverage](pdf-manifest.json) and [visual validation](pdf-validation.json): exact delivered file identity, case/page mapping and review record.

The PDF is delivered separately as `cassette-missed-unmatched-review.pdf`. Its full-resolution photograph pixels are embedded without enhancement; vector annotations remain distinct from the source image. The large rendered document is not duplicated in the Git repository. The source, input, original-image hashes and exact output hash are retained here.

## What changed

All coordinates below are in original-image pixels. Every unmarked component is preserved.

| Reference | Amendment |
| --- | --- |
| `new_000010/R032` | Left box edge 599 to 693; unavailable corners stay unavailable. |
| `new_000010/R013` | Top edge 430 to 428; right edge 760 to 755; add visible left lower corner (601, 459). |
| `new_000053/R002` | Move the visible right lower corner from approximately (638.66, 41.44) to (634, 39). |
| `new_000008/R034` | Top edge 449 to 453; bottom edge 490 to 487. |

`new_000010/R014` and `new_000008/R033` have no new marks and are unchanged. The reference still has 658 fronts and 583 complete pairs. Known points increase from 1223 to 1224. No training annotation changes.

The former interpretation of R032 as disconnected visible cassette pieces spanning the old box is withdrawn. Its new extent instead identifies the narrow exposed right-hand fragment. The general visible-material definition is unchanged; the ownership of the old box's left extent was incorrect in this reviewed case.

## Frozen-output results

Counts are misses / duplicate extras / other extras. Duplicates are already part of all unmatched outputs.

| Saved output set | R73 | R101 |
| --- | ---: | ---: |
| Supplied detector | 37 / 5 / 55 | 37 / 5 / 55 |
| Earlier adapted detector | 21 / 5 / 45 | 21 / 5 / 45 |
| Earlier adapted with reflected corners | 21 / 5 / 45 | 21 / 5 / 45 |
| Historical main QFL one-to-one | 21 / 1 / 27 | 20 / 1 / 26 |
| Fresh reference one-to-one | 24 / 1 / 27 | 23 / 1 / 26 |
| Fresh candidate one-to-one | 29 / 0 / 23 | 29 / 0 / 23 |
| Fresh reference one-to-many | 20 / 0 / 42 | 21 / 0 / 43 |
| Fresh candidate one-to-many | 21 / 0 / 42 | 22 / 0 / 43 |

R032 accounts for every detection category change. Main QFL P036 changes from an extra with IoU 0.1848 to a match with IoU 0.5552. Fresh reference P036 changes from 0.1820 to 0.5616. These are the same pre-existing outputs, not new detections learned by a network. Both one-to-many branches lose their old broad-box match. The fresh candidate's corrected eligible fragment still scores only 0.17835, below the strict 0.25 operating cutoff.

The nominal corner correction changes several five-pixel pair outcomes adversely; all ten-pixel totals remain fixed. Over the declared discrete coordinate envelope, all detection identities and counts remain stable, while one pair's five-pixel status can change. The 261 image/reference positions and 2088 image/model replays are sensitivity checks, not independent experimental samples or confidence intervals.

## Reproduce without a model

Run from a checkout containing this revision. Use Python with NumPy, SciPy, Pillow and ReportLab. The imported project scoring/recovery helpers load no model. A full source checkout is preferred; the historical archive reader can fall back to `git show` for tracked artifacts omitted by a sparse checkout.

Recover the pinned PR175 evidence if necessary; checkpoint reconstruction is not required:

```bash
python3 scripts/recover_optimizer_return_r100.py --output /absolute/new/recovery-directory
```

The recovery helper checks all part hashes and the extracted inventory. Its `return/` directory is the input below. Obtain the 20 original PNG photographs through Git LFS or the existing verified image cache. LFS pointer text is not an image; SHA-256 checks must pass.

```bash
python3 scripts/review_annotations_r101.py \
  --return-root /absolute/new/recovery-directory/return \
  --image-root /absolute/path/to/original-pngs

python3 scripts/build_failure_review_pdf_r101.py \
  --input docs/thesis/evidence/annotation-review-r101/review-input.json.gz \
  --image-root /absolute/path/to/original-pngs \
  --feedback-image docs/thesis/evidence/annotation-review-r101/user-marked-review.jpg \
  --output /absolute/output/cassette-missed-unmatched-review.pdf \
  --manifest docs/thesis/evidence/annotation-review-r101/pdf-manifest.json
```

The replay verifies all eight old-reference results before using R101, independently checks every match and error count, preserves prediction ordering and values, and counts the historical clipped zero-height output as an extra in both versions. The renderer verifies every original image hash and complete coverage of all model-specific misses and unmatched outputs in its three-model scope. The other five output sets are rescored numerically and remain in the companion result table.

## Reading the PDF

Orange outlines and purple points are the current reference. Dashed blue outlines are predictions or explicitly identified raw candidates. Red outlines are unmatched final outputs. Known predicted corners use their own confidence marker. R identifiers are rows within one image; P identifiers are final output rows within one image and one model. A raw candidate that was not returned never receives a P identifier.

Each case shows a full-image locator and the same enlarged crop for all three models. An anchor comparison is a numerical grid-location comparison across checkpoints, not a physical-object identity. Greatest positive overlap with a reference supplies context; it does not adjudicate ownership. A miss page may contain a returned but geometrically inadequate final prediction, which remains an extra rather than a match.

## Limits and next action

These are repeatedly inspected development photographs. Four targeted corrections cannot estimate dataset-wide annotation error. A 16-pixel short-side split is descriptive; all small fronts remain in the official totals. The main model's remaining 20 misses include 13 of the 64 partial fronts above that split, including 11 interior cases. A blanket explanation of insufficient pixels or insufficient training examples is not supported.

Review the residual visible-material extent and physical point availability in the original image, including matched controls. Freeze any further amendments before testing a new training hypothesis. Maintain separate reference-version results; a corrected label can change a miss and extra together without changing model behavior.

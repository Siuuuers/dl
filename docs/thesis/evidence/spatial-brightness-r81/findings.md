# Exploratory spatial brightness audit

## Decision input

The lower **cassette reference regions** are usually darker in these development photographs. The lower **whole image** is not consistently darker. A local brightness intervention is a reasonable hypothesis to test, but neither a fixed lower-image gate nor a claimed detector improvement follows from this audit.

The distinction matters because the lower frame includes the gripper, hands, table and other surroundings. A whole-frame row statistic measures their mixture with the cassette regions. The camera's motion with the arm also means that scene illumination cannot be assumed to stay attached to a fixed image row. This last point is a design implication of the user's camera description, not measured camera motion in this audit.

## Scope and identities

- Repository snapshot: `4517af88fb183076ab9ba259b6c2c6ae168c6953`.
- Original input images: `/workspace/scratch/feca962dcc27/r78-original-images/`.
- Exactly 20 photographs, all 1280 × 720 pixels. Three have no reference fronts.
- Exactly 658 reference fronts: 18 with zero known corners, 57 with one known corner, and 583 with two known corners.
- All 20 original-image SHA-256 hashes and byte lengths match the existing input inventory and independent intensity-probe receipt. All 20 label hashes match the existing input inventory.
- The reference and prediction CSV hashes match the saved brightness-audit validation receipt. Reference boxes exactly reproduce the current labels. Recomputed reference-region brightness differs from the saved values by at most 5.684341886080802e-14.
- Cached misses and prediction categories reproduce the existing per-image counts for all four seed-by-arm runs. Four repeated outputs on one photograph do not make four independent photographs.
- Zero new model forwards, training updates, changed annotations, filters applied, or threshold searches.

The original 20 photographs were visually inspected together in `contact-original-20.png`. The sheet is for scene context and cannot reveal every thin-front detail at thumbnail resolution.

## Measurement

Encoded brightness is `Y' = 0.2126 R' + 0.7152 G' + 0.0722 B'` on stored 0–255 RGB values. This is a pixel-value proxy, not calibrated physical luminance, illumination, lux, or material reflectance. Images are decoded with Pillow without resizing for measurement, profile conversion, or linearization.

Top, middle and bottom thirds are the fixed pixel row intervals `[0,240)`, `[240,480)` and `[480,720)`. The regions are summarized separately for all pixels, the union of reference rectangles, and the complement of that union. These rectangle masks are not material segmentation masks. A rectangle can contain text, adjacent material or an occluder, and its complement is not a verified background mask.

Whole fronts are assigned by the vertical centre of their reference box. Actual per-band pixel overlap fractions are retained separately. The secondary upper/lower-half summary uses a fixed centre boundary of 360 pixels. These are exploratory descriptions, not selected gate thresholds.

## Lower-versus-upper comparison

Each number below describes **paired measurements within a photograph**, followed by an equal-weight summary across eligible photographs. It does not pool pixels from different photographs into one large pseudo-sample.

| Measurement | Eligible photographs | Bottom darker | Median of bottom-minus-top differences |
|---|---:|---:|---:|
| All pixels in each third | 20 | 7 | +4.26 |
| Pixels within the reference-rectangle union | 13 | 13 | −30.67 |
| Pixels outside that union | 20 | 6 | +14.95 |
| Median reference-region brightness, grouped by front centre | 12 | 12 | −29.72 |

The second and fourth rows have different denominators because a rectangle can intersect the bottom third while its centre remains in the middle third. Photographs without reference pixels or front centres in both outer thirds are excluded from that paired comparison, not treated as zero brightness.

Holding the annotated known-corner count constant further limits the claim. Among complete fronts, the lower group is darker in 8 of 9 eligible photographs, with median paired difference −25.76. Among one-known-corner fronts, it is darker in 2 of only 3 eligible photographs, with median paired difference −6.94. No photograph has zero-known-corner fronts in both outer thirds. Thus the apparently uniform pooled target pattern partly mixes visibility strata and scene layout.

## Existing misses by location

“Ever missed” means missed by at least one of the four already-saved checkpoints. “Always missed” means missed by all four. These are unique reference-front counts, not independent replication or new performance measurements.

| Reference-centre band | Reference fronts | Ever missed | Always missed | Median reference-region brightness |
|---|---:|---:|---:|---:|
| Top third | 294 | 3 | 1 | 179.16 |
| Middle third | 314 | 10 | 7 | 179.82 |
| Bottom third | 50 | 7 | 4 | 151.53 |
| Total | 658 | 20 | 12 | — |

The bottom third contains only 7 of the 20 ever-missed fronts. The broader lower half contains 17 of 20, but its population also includes all 18 zero-known-corner fronts and 51 of 57 one-known-corner fronts. Location and partial visibility are strongly entangled here.

All 24 complete fronts centred in the bottom third were detected by every cached checkpoint. Their median reference-region brightness is 154.24, compared with 179.45 for complete fronts centred in the top third. Darkness alone is therefore insufficient to identify a failure in these data.

The three ever-missed fronts in the top third have reference boxes touching the upper image boundary to annotation precision. Their IDs are `new_000008/R001`, `new_000008/R007` and `new_000053/R022`, all with one known corner. Their brightness medians are 167.86, 188.68 and 161.24. A lower-region-only intervention cannot directly target these cases, and intensity correction cannot reconstruct unobserved image content.

All 20 missed-case rows, including box geometry, corner stratum, pixel location, brightness, and separate saved outcomes, are in `ever-missed-locations.csv`. `prediction-region-bands.csv` similarly retains the existing duplicate and other-extra categories separately for each checkpoint. Neither category is a segmentation of a true physical object.

## Concrete next comparison

Keep full-image inference and the existing model, scorer, confidence threshold, matching policy and native suppression fixed. Compare the unchanged image with **one fixed, modest, content-dependent local intensity correction**. A smooth brightness-dependent weight is preferable as a hypothesis to a hard horizontal boundary because the camera moves and a sharp boundary introduces a new image edge. The filter must use only image information available at inference. Reference boxes used in this audit must not become an oracle gate.

Before any model run, inspect the exact transformed originals for clipping, noise amplification, artificial contours and unintended colour shifts. This is a filter-validity check, not evidence of detector benefit. Then use the same four checkpoints and same fixed images to count recovered misses, new misses, duplicates, other extras and known-corner errors. Preserve the unchanged result as the control and inspect complete-front regressions explicitly. Record global or broad correction as the appropriate comparator if the experiment is intended to isolate locality itself.

The existing global intensity experiment already shows that changing brightness can trade fewer extras for more missed fronts and poorer corner success. That is a reason to evaluate a local intervention carefully, not proof that the proposed local intervention will succeed. No model inference is performed or claimed in this exploration.

Because this small development set has repeatedly informed design, even a favourable result would be a development-set result requiring later independent deployment evidence. Unknown camera exposure policy, camera pose, shadows, target scale, occluder geometry and motion blur remain alternative explanations.

## Reproduce

Run from the repository root with original image PNGs, rather than Git LFS pointer files, materialized under `data/images/val`.

```bash
python scripts/audit_spatial_brightness_r81.py \
  --repo . \
  --images data/images/val \
  --out docs/thesis/evidence/spatial-brightness-r81
```

`protocol.json` records definitions and limits. `summary.json` records the source commit, script hash, dependency versions, input and image hashes, validation checks and full strata. CSV files retain the descriptive measurements. `output-hashes.json` binds machine-generated outputs. This exploration is preserved in the repository as design input. It is not a manuscript result or evidence of filter performance.

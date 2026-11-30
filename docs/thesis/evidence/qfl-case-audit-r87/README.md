# Cached QFL case audit

The completed QFL candidate recovers six reviewed fronts, while increasing both
formal duplicates and other unmatched outputs. This audit uses the returned
predictions and the original operating settings. It does not execute either
model or select a new threshold.

## Population and exact reconstruction

The primary audit uses the original **r50 reference: 20 photographs, 654 fronts,
583 complete corner pairs, 54 one-known-corner fronts and 17 zero-known-corner
fronts**. It compares the paired native control with the QFL candidate, both
trained on the older 142-photograph, 3999-front training population. It does not
substitute the later 137-photograph checkpoints.

The source return is commit `f971e880e8aff2859ce4d8ae2923efea826eddb4`, using source
`acaf5d4b4043583fdd81f5ea848b3a6a68ada728`. Its 7,528,011-byte archive has SHA256
`cf7b7b71349b9412bd5272001f5071afcf8d3b356423deb6c233cb1e6c326c4a`.

The script verifies all 509 inventoried archive members, all 95 archived Python
files against their Git identities, and all 20 r50 label files against Git. It
reconstructs both models' fixed outputs, associations, postclip suppression,
per-image scores and per-reference cases exactly. All four r50 model/view metric
groups match the archived result. The older full replay was also rerun separately
and reproduced all 18 reference/model/view groups and all nine AP50 rankings.

Operating settings remain object confidence **strictly above 0.25**, reference
matching IoU **at least 0.50**, endpoint confidence **at least 0.50**, and native
and postclip NMS IoU **0.70**. Corner averaging preserves each original output's
box, object score, endpoint scores and identity.

| r50 result | Native control | QFL candidate |
| --- | ---: | ---: |
| Missed references | 18 | 12 |
| All unmatched outputs | 49 | 83 |
| Formal duplicates, included above | 4 | 17 |
| Other unmatched outputs | 45 | 66 |
| Original-view complete pairs within 5 px | 567/583 | 567/583 |
| Two-view complete pairs within 5 px | 568/583 | 570/583 |
| Two-view complete pairs within 10 px | 583/583 | 582/583 |

The increase of 34 extras consists of 13 more duplicates and 21 more other
extras. These are differences between output populations. They do not establish
that an individually identified prediction persisted or was newly created across
the two independently trained models. Extras increase in 15 photographs and fall
in none. The four photographs containing the six recoveries account for 16 of
the 34 additional extras. All three empty photographs remain empty.

## The six recovered fronts

Each recovery already has a native-control saved box satisfying reference IoU
0.50, but its score is below the operating cutoff. The following scores compare
each model's highest-scored eligible saved output. These are not tracked anchor
trajectories, and they do not reconstruct the training mechanism.

| Reference | Known corners | Native eligible score | QFL score | QFL reference IoU | QFL known-corner error after averaging |
| --- | ---: | ---: | ---: | ---: | ---: |
| new_000008/R001 | 1 | 0.092053 | 0.488102 | 0.669725 | 4.717 px |
| new_000010/R014 | 0 | 0.153972 | 0.266976 | 0.819746 | Unavailable |
| new_000010/R030 | 1 | 0.056669 | 0.263815 | 0.601194 | 2.293 px |
| new_000010/R032 | 0 | 0.171633 | 0.276723 | 0.815381 | Unavailable |
| new_000011/R059 | 1 | 0.096152 | 0.262949 | 0.743501 | 2.220 px |
| new_000089/R043 | 1 | 0.211555 | 0.270594 | 0.613635 | 0.050 px |

No native-control match becomes missed. Four recovered fronts have one known
corner, and all four returned known corners are within five pixels. Two recoveries
have no known corners. The candidate emits two accepted coordinates for all six,
but unavailable reference corners cannot validate those coordinates.

The remaining native misses have five zero-corner and 13 one-corner references.
QFL leaves three zero-corner and nine one-corner references missed. Of the 18
native misses, 15 have eligible saved low-floor boxes only below the operating
cutoff. Nine of the 12 QFL misses have that property. The same three references
have no eligible saved low-floor box in either model: `new_000009/R051`,
`new_000011/R057` and `new_000011/R060`.

**Saved low-floor outputs are not raw proposals.** They have already passed
native NMS at confidence 0.001 and a 300-output cap. This audit cannot locate
losses before native NMS, establish proposal recall at every stage, or identify
historical assignments, targets or gradients.

## Duplicates and other extras are different output sets

Each of the 17 QFL duplicates has exactly one already matched reference at IoU
at least 0.50. Their owners comprise seven complete references, nine one-corner
references and one zero-corner reference. The native duplicate owners comprise
one complete, two one-corner and one zero-corner reference. All four native owner
IDs also occur in the QFL owner set.

For QFL, duplicate-to-owner-output box IoUs range from 0.55454 to 0.69862. None
exceeds the fixed postclip NMS threshold of 0.70. Being a duplicate under
prediction-to-reference matching therefore does not imply that its two output
boxes meet the suppression rule. QFL duplicate median confidence is 0.29203,
compared with 0.45209 for the four native duplicates. These are selected pools,
not a paired calibration analysis.

Among QFL's 66 other extras, 54 have positive reference overlap below the matching
requirement, 11 have no positive reference overlap, and one has a nonpositive
clipped box. The native counts are 38, seven and zero. No positive-overlap
reference is assigned to the zero-overlap group, avoiding a misleading nearest
reference label.

For 46 QFL other extras, the greatest-overlap reference has one known corner.
Their median predicted/reference width ratio is 1.846, versus 1.039 among the
45 QFL matches to one-corner references. Of those 46 extras, 38 are wider than
their associated reference, 41 have greater horizontal edge discrepancy on the
side opposite the known corner, and 36 return that known corner within five
pixels after averaging. Native other extras associated with one-corner
references number 35, with width-ratio median 2.013 and 31 known-corner successes.
These are descriptive associations with reviewed rectangles, not proof of
physical identity or a causal account of box learning.

Two useful cases coexist with successful QFL recoveries:

- `new_000011`, retained index 60 / primary P62, has IoU 0.3823 with R059,
  width ratio 1.942 and known right-corner error 1.999 px. The recovered R059
  output is a separate record, index 65 / P67.
- `new_000089`, retained index 55 / P56, has IoU 0.4579 with R043,
  width ratio 1.850 and known left-corner error 0.863 px. The recovered R043
  output is index 63 / P64.

The QFL record `new_000057`, retained index 21 / primary P22, has confidence
0.257153 and clipped box approximately `[783.870, 0, 880.281, 0]`. It remains in
the prediction and other-extra totals. It cannot match a reference and is not
silently discarded.

Retained indices in these ledgers are zero-based. Primary IDs are the archived
one-based IDs before postclip suppression, so they need not equal retained index
plus one. Both identifiers are retained explicitly.

## Corners depend on the view and on the matched output

QFL's original-view five-pixel gain on `new_000010/R020` is offset by a loss on
`new_000008/R005`. The two-view comparison instead gains `new_000008/R006` and
`new_000053/R014`, with no five-pixel losses. Original-view mean maximum error
improves from 2.33616 to 2.31962 px, while two-view mean maximum error worsens from
2.18584 to 2.19975 px. Each mean uses the same 583 complete reference fronts.

The ten-pixel regression, `new_000008/R011`, already fails in QFL's original
view: native error 7.16468 px versus QFL 14.95828 px. Averaging changes these to
7.53349 and 18.10258 px. Thus averaging worsens the candidate's particular error,
but does not solely introduce the failure. The complete coordinates and
reflected-partner associations for all 13 references with changed tolerance
outcomes are recorded in `corner-changes.json`.

The separate [output-rule review](../qfl-output-review-r87/README.md) checks the
previous suppression rules and records prediction-rematching effects. Aggregate
miss counts alone do not establish preservation of an incomplete front's known
corner or of its previously matched prediction.

## Separate current-reference replay

`r73-reference-only-replay.json` scores these same saved outputs against the
current 658-front, 583-complete-pair reference. All 654 existing row IDs remain
unchanged. Four rows are appended, and only the pre-existing
`new_000090/R039` label line changes its box edge. Labels are read directly from
Git commit `efc690a470b234c0e6acffaa2c7f986b53408dcb` and are not modified.

| r73 result | Native control | QFL candidate |
| --- | ---: | ---: |
| Misses | 21 | 15 |
| Extras | 48 | 82 |
| Duplicate subset | 4 | 17 |
| Other extras | 44 | 65 |
| Two-view pairs within 5 px | 568/583 | 570/583 |
| Two-view pairs within 10 px | 583/583 | 582/583 |

The same six QFL recoveries and no losses remain. No existing reference changes
detected status or matched prediction. In each model, `new_000010`, index 28/P29,
changes from an other-extra to a match for appended R034. Added
`new_000009/R055`, `new_000009/R056` and `new_000053/R022` remain missed by both.
The R039 edge correction changes no detected or matched-output identity in these
two checkpoints. This is reference sensitivity of the old QFL experiment, not
QFL retraining on the later training set.

## Files and reproduction

- `summary.json`: fixed metrics, all missed IDs, score and geometry summaries,
  duplicate owner counts, per-photograph deltas and interpretation limits.
- `misses-and-recoveries.json`: all 18 references missed by either arm, including
  the six recoveries, with saved-pool support and original/reflected/two-view
  coordinates where a fixed match exists.
- `duplicates.json`: every four native and 17 QFL formal duplicates, all eligible
  owners and the owner's actual matched output.
- `other-extras.json`: all 45 native and 66 QFL other extras, with explicit
  positive-overlap associations and box/corner descriptions.
- `corner-changes.json`: cross-model and within-model tolerance transitions,
  with reference and output coordinates for every changed complete front.
- `complete-corner-errors.csv`: all 583 complete references across both models
  and both views.
- `per-photo.csv`: 40 model/photograph rows, including the empty photographs.
- `r73-reference-only-replay.json`: separate current-reference metrics, label
  hashes, additions, boundary edit and output-attribution transitions.
- `verification.json`: immutable source identities, exact checks and derived
  output hashes.

Obtain the archive without model weights:

```bash
git show f971e880e8aff2859ce4d8ae2923efea826eddb4:results/a100/baomai-quality-focal-r61-a100-001/baomai-quality-focal-r61-results.zip > /tmp/baomai-quality-focal-r61-results.zip
```

Verify its stated SHA256, extract it to a scratch directory, then run:

```bash
python -B scripts/analyze_qfl_cases_r87.py \
  --repo . \
  --pack /path/to/extracted-evidence \
  --archive /tmp/baomai-quality-focal-r61-results.zip \
  --output /path/to/reproduced-case-audit
```

Only the Python standard library is needed. The exact archived scoring helpers
are imported after their bytes and Git identities are verified. No tensor
library is imported and no model function is called. All evidence remains
development evidence, and no new method is promoted by this audit.

## Six-page visual casebook

The accompanying `qfl-case-review.pdf` presents the fixed r50 and separate r73
results, all six recoveries, the twelve remaining QFL misses, representative
duplicate and wider-output cases, the preserved zero-height false positive,
the R014 rematching cost, and the R011 original-versus-averaged corner error.
Its fifteen image panels use exact original photographs with recorded vector
overlays. Only reference-known corner slots are drawn. The first recovery and
the zero-height output touch the original image's top boundary, so no context
exists above that boundary.

The PDF links to the full ledgers rather than implying that its selected
examples enumerate every extra. The PDF's hash, every rendered page's hash,
all source image hashes, the crop bounds and overlay records are stored in
`casebook-build.json`, `casebook-panels.json` and `casebook-validation.json`.
The validation receipt records individual visual inspection of all six pages
after the final layout corrections.

To rebuild, first materialize the twenty original validation PNGs and the
verified archive. The builder verifies their exact hashes against the archived
staging manifest before drawing any image. It requires Pillow, ReportLab,
pypdf, DejaVu Sans fonts and Poppler's `pdftoppm` on the executable path:

```bash
python -B scripts/build_qfl_casebook_r87.py \
  --repo . \
  --raw /path/to/extracted-evidence \
  --images /path/to/original-validation-pngs \
  --output /path/to/output/qfl-case-review.pdf
```

The builder also emits the original-pixel crops and six 150-dpi rendered pages
beside the PDF. A new build does not automatically assert a fresh visual pass.
The separate validation receipt applies only to the exact PDF and page hashes
recorded in it.

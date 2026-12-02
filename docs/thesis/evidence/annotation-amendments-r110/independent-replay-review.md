# Independent R110 replay review

**Status: passed.** The reference amendments and the reported recognition/corner outcomes agree with an independent implementation.

## What was independently checked

- All 16 uploaded JPEGs match their archive members and recorded hashes; all 16 atlas mappings and 20 original RGB image hashes agree.
- Exactly 6 existing rows have box changes and 5 rows are appended. All 652 other existing rows are byte-identical; every existing corner token is unchanged.
- The reference has 663 fronts, 1,226 known corners and 583 complete pairs. The two restored left corners add no complete pairs.
- All 2,737 saved prediction records and all final anchor IDs equal the original R104 return exactly.
- Exactly 80 R110 image assignments were independently reconstructed, including 2,652 reference cases, duplicate owners, all extra categories, and complete/partial corner outcomes.
- No R102 or sensitivity matching was rerun. The 360 saved sensitivity model records were audited for identity and arithmetic consistency; 120 zero-offset records agree with the nominal results.

## Main result and decomposition

| Model/start | Head | Old misses | Existing gains | Existing losses | New matches / misses | Final misses | Duplicates | Other extras |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| reference | one2one | 8 | 2 | 0 | 5 / 0 | 6 | 2 | 19 |
| reference | one2many | 4 | 1 | 0 | 4 / 1 | 4 | 4 | 29 |
| candidate | one2one | 13 | 0 | 1 | 1 / 4 | 18 | 0 | 30 |
| candidate | one2many | 11 | 0 | 1 | 2 / 3 | 15 | 2 | 42 |

Here reference means supplied cassette initialization; candidate means generic pose initialization. Each model keeps exactly the same outputs. The changed counts measure a revised annotation reference, not additional learned ability.

## Adverse and categorical transitions

- Generic-start loses existing new_000088/R043 in both heads after the box is narrowed. This adverse result is retained.
- Supplied one-to-one keeps R043 detected but changes its owner from broad A16998 to narrow A9195. The broad output becomes an other extra; it was not removed.
- Supplied one-to-many changes new_000088/A16999 from duplicate to other. Therefore its duplicate count decrease is not a reduction in the number of returned outputs.
- Generic-start changes the matched anchor for existing new_000089/R048 in both heads. In one-to-many, its known-corner error moves from 3.58 px to 6.34 px, crossing the 5 px endpoint threshold while remaining within 10 px.
- The 583 complete reference pairs are unchanged. Complete-pair counts within 5/10 px remain 573/582 for supplied one-to-one; 569/582 for supplied one-to-many; 560/583 for generic one-to-one; 569/582 for generic one-to-many.

## Saved sensitivity audit

This audit examines saved outputs only and does not repeat the matching sweep. All 90 scalar/offset records are present once, with 360 model records. Their identities, nominal values, clipping, case-to-prediction assignments, transition lists and whole-cohort count arithmetic are internally consistent. The 120 zero-offset model records reproduce nominal cases and scores.

| Model/start | Head | Miss range | Duplicate range | Other-extra range |
|---|---|---|---|---|
| reference | one2one | [6, 7] | [2, 2] | [19, 20] |
| reference | one2many | [3, 4] | [4, 4] | [28, 29] |
| candidate | one2one | [18, 18] | [0, 1] | [29, 30] |
| candidate | one2many | [15, 15] | [2, 2] | [42, 42] |

### All eight saved sensitivity state changes

| Source/reference | Model/start and head | Scalar offset | Observed saved transition |
|---|---|---|---|
| new_000086/R057 | reference / one2one | xmin -2 px | A12384: matched to other |
| new_000086/R057 | reference / one2one | ymin -2 px | A12384: matched to other |
| new_000086/R057 | reference / one2one | xmax -2 px | A12384: matched to other |
| new_000086/R057 | reference / one2one | ymax -2 px | A12384: matched to other |
| new_000088/R057 | reference / one2many | ymin -2 px | A12224: other to matched |
| new_000088/R057 | reference / one2one | xmax -2 px | A12384: matched to other |
| new_000088/R057 | reference / one2many | xmax +2 px | A12224: other to matched |
| new_000089/R055 | candidate / one2one | ymin -2 px | A9849: other to matched; A10008: matched to duplicate |

Each row changes one coordinate independently. These are not simultaneous perturbations, so their count effects must not be added as though they occurred in one run.

8 saved scalar/model records change at least one case or prediction state. The JSON includes every such record and its identities, including adverse changes. Offsets are discrete transfer diagnostics, not probabilities or measured annotator variance.

## Numerical and reproducibility limits

The independent overlap calculation uses the direct union-area formula. Floating values agree within an absolute 1e-9 comparison tolerance (maximum observed difference 4e-10, including label decode checks with a 1e-8 pixel tolerance). Assignment decisions, categories, identities and integer counts agree exactly.

The review script imports no production matcher and performs no model operation. Its fingerprinted scratch cache prevents repeated image-score calculations if receipt validation is resumed. Original R102 score records are verified for exact value equality against the original saved return rather than independently rematched. The saved sensitivity audit checks recorded identities/arithmetic, not a second threshold sweep.

# R106: full-cohort geometry and score comparison

Completed 2 December 2026, Asia/Hong_Kong. This analysis extends the [R105 case audit](../initialization-return-r105/cases-note.md) to every R102 reference, including all successful partial fronts and all complete-corner controls. It uses the same immutable PR181 return at `e6a08a907bf674f25ede7ee793621e5311230297`, executed from source `007cecb6e3918b1a1299c31a647648915aa2f0e0`. No model is loaded or executed, and no annotation or output rule changes.

The [script](../../../../scripts/audit_partial_geometry_r106.py), [protocol](geometry-protocol.json), [summary](geometry-summary.json), [complete compressed JSON ledger](geometry-ledger.json.gz) and [validation](geometry-validation.json) cover **658 references × 4 arm/head outputs = 2632 observations**. Each output's saved dense field contains 19320 boxes per image. Eligibility means mapped/clipped box IoU at least 0.50 against the current reference; score filtering remains strictly above 0.25.

## 1. The score difference is concentrated in partial-reference fronts

The supplied model has eligible dense geometry for all 75 partial references and all 583 complete-corner references. However, their eligible-box scores differ substantially.

| Supplied primary cohort | References | Detected | Median highest eligible score | Median maximum dense box IoU |
| --- | ---: | ---: | ---: | ---: |
| No known corners | 17 | 16 | 0.400058 | 0.798013 |
| One known corner | 58 | 51 | 0.506915 | 0.849388 |
| Both known corners | 583 | 583 | 0.941654 | 0.904706 |
| All partial references | 75 | 67 | 0.476410 | 0.842508 |

The highest eligible score and maximum dense IoU may belong to different boxes. These are reference-conditioned diagnostics, not deployable scores or an assertion that a low-score box is a confident recognition. Partial means fewer than two annotated corners; it does not measure the physical fraction of a front that is visible.

Among the eight supplied-primary misses, three highest eligible scores are in `(0.20,0.25]`, two in `(0.05,0.20]`, one in `(0.01,0.05]` and one is at most 0.01. The remaining miss has an above-cutoff eligible box removed by additional suppression. The full cohort keeps successful partial fronts as controls, rather than inferring a cause from failure cases alone.

## 2. Head-score changes differ between partial and complete references

![Paired eligible-box scores for the supplied model's two heads](geometry-head-score-comparison.png)

**Figure R106.G1.** Each point is one unchanged reference compared across heads. Eligibility is determined from the reference box. Heads may supply different winning anchors and different box geometries. Points above the dashed line have a higher one-to-many eligible score. The dotted lines show the unchanged operating cutoff. No score correction or head-selection rule is applied.

For the supplied model, moving from one-to-one to one-to-many raises the highest eligible score for **69/75 partial references**, with a **median paired change of +0.130359**. For complete-corner references, only **169/583** increase and **414/583** decrease; their median paired change is **−0.023207**.

The partial cohort's two marginal score medians are 0.476410 and 0.704970. Their difference is not the same statistic as the median of per-reference changes. Likewise, the median paired change in maximum dense IoU is +0.0000284, while the two marginal IoU medians are 0.842508 and 0.859008. These facts do **not** establish unchanged geometry or isolate a score-only treatment: the heads generate different predictions and use different native output paths.

The known recognition trade-off remains: supplied one-to-many recovers four fronts with no losses, but adds three duplicates and seven other extras and loses four five-pixel complete-pair successes. A group-dependent score shift therefore motivates investigation of native targets, assignment and head supervision; it does not justify an automatic head switch.

The generic model has a different pattern: one-to-many raises eligible scores for **58/75 partial references**, with median paired change +0.108080, and for **366/583 complete references**, with median paired change +0.017932. The initialization and head factors should be considered separately.

Comparing the primary initializers also illustrates why one summary statistic cannot rank recognition: the generic partial cohort has a higher marginal median eligible score (0.515405 versus 0.476410), but the median paired change is −0.011136 and detection falls from 67/75 to 62/75. The [summary](geometry-summary.json) preserves paired aggregates and gained/lost identities; the compressed ledger preserves all individual scores across the four outputs.

## 3. Seven local ranking inversions occur only in partial references

A local inadequate box is defined here as a dense box with reference IoU in `[0.25,0.50)`, whose maximum-overlap reference in that image is the reference under discussion. This association is geometric, not certified physical ownership. A ranking inversion means that such a box scores above every eligible box for that reference.

The supplied primary output has **7/75** partial-reference inversions and **0/583** complete-reference inversions under this fixed definition. Six of the seven references are missed; the seventh is a detected control. All seven higher-scoring inadequate boxes have more than twice the reference-box area.

| Reference | Detected? | Highest eligible score | Higher inadequate score | Inadequate reference IoU | Inadequate/reference area |
| --- | --- | ---: | ---: | ---: | ---: |
| `new_000008/R001` | No | 0.216269 | 0.468799 | 0.466721 | 2.03 |
| `new_000010/R032` | Yes | 0.315651 | 0.383565 | 0.260090 | 3.76 |
| `new_000011/R055` | No | 0.204949 | 0.341552 | 0.351600 | 2.84 |
| `new_000011/R060` | No | 0.072441 | 0.509869 | 0.439548 | 2.28 |
| `new_000053/R022` | No | 0.000354 | 0.185080 | 0.397901 | 2.49 |
| `new_000087/R048` | No | 0.238186 | 0.500637 | 0.423187 | 2.34 |
| `new_000089/R048` | No | 0.377154 | 0.496279 | 0.419749 | 2.38 |

Image 53 R022 differs from the others: even its inadequate box remains below the score cutoff. Image 10 R032 remains detected despite the inversion because the two selected boxes overlap each other less strongly. Consequently, inversion alone neither implies suppression nor uniquely determines a miss.

Eleven partial references have a retained associated inadequate extra, of which five are missed and six detected. One complete-corner reference also has such an extra, despite having no inversion under this definition. The presence of an extra and the ordering of competing candidates are separate observations.

These results narrow the next question to score ordering relative to the requested extent. They do not show that training targets request the wrong order. Native assignment/quality measurements are needed before proposing a new ranking objective.

## 4. Boundary and size properties remain descriptive

For supplied-primary partial fronts:

| Reference-box property | References | Detected | Missed |
| --- | ---: | ---: | ---: |
| Touches an image boundary | 11 | 7 | 4 |
| Away from image boundaries | 64 | 60 | 4 |
| Short side below 16 px | 8 | 5 | 3 |
| Short side from 16 to below 32 px | 46 | 43 | 3 |
| Short side at least 32 px | 21 | 19 | 2 |

Boundary contact allows 0.001 pixels for normalized-label rounding. Short sides are rounded to 0.001 pixels for bin membership only; raw coordinates and dimensions remain in the ledger. This keeps nominal 16-pixel and 32-pixel annotations from crossing bin boundaries because of values such as 15.99999984. It does not model human annotation uncertainty or alter evaluation.

Boundary-touching partials have more misses proportionally in this cohort, but boundary status, size, scene and corner availability are confounded. Boxes are not independent samples drawn from new photographs. A reference rectangle's area also differs from the actual visible-material area, especially for irregular fragments. Neither this table nor the ranking table establishes that lack of training data, size or clipping caused the misses.

## 5. Partial-reference fronts are present in training

The 142 verified training label files contain **3999 fronts: 3397 with two known corners, 465 with one and 137 with none**. Thus **602 training fronts have fewer than two known corners, across 93 training photographs**. At least one two-corner front occurs in 129 training photographs, a one-corner front in 91 and a zero-corner front in 61. These image groups overlap; their counts should not be summed. The complete visibility count is in `training_visibility` in the [summary](geometry-summary.json).

Both arms' 142 label copies were checked against the pinned staging hashes, and the four retained provenance files were verified. The figures above describe one shared cohort, not the combined count of duplicated arm files. Only the stored corner-availability flags were used; no image-size or visible-material assumptions enter this count.

This rules out the simple explanation that all partial-reference fronts were absent from the training labels. It does **not** prove that the cohort contains enough independent photographs or enough examples resembling these particular boundary fragments, gripper occlusions and ambiguous extents. Raw annotation counts do not measure coverage of each visual failure pattern.

## Reproduction and validation

Run from the repository with the verified PR181 evidence extracted outside it:

```bash
python3 -B scripts/audit_partial_geometry_r106.py \
  --return-root /path/to/verified-r104-return \
  --output /path/to/r106-geometry-output
```

The script verifies the pinned staging file, four provenance files, 284 training-label copies, summary, native NPZ, details, traces and R102 manifest, all 20 reference-label hashes, the inherited R105 geometry helper, and all 80 individually recorded decoded-array hashes. It reproduces baseline detection/pair results and per-image scoring for all four outputs, checks scalar overlaps against the inherited scorer for all 2632 observations, and cross-checks all 68 previously recorded R105 case rows. The final figure was visually inspected for readable axes, exact point counts and unclipped labels.

An initial execution stopped before cohort computation because it compared the minimal scorer dictionary against a returned summary that additionally contains monitor fields. The guard was corrected to compare the scorer's detection and pair fields explicitly; per-image scoring is still checked in full. Subsequent complete executions passed. The minor size-bin rounding correction affects only descriptive group membership, not any model output or recognition measurement.

The numerical profile introduces no threshold sweep, reference-guided prediction selection, label change, trained model, model inference or optimizer update. All findings concern the same 20 familiar development photographs and one training seed.

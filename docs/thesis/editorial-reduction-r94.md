# Thesis editorial reduction

## Decision and scope

The latest user request asks for a reader-facing report containing the important findings, with most historical results and development-plan detail removed. That request supersedes the older requirement to preserve every accumulated table, equation and reference in the active manuscript. The report is shortened by selecting and synthesising material, while its established page size, margins, type size, line spacing and editable equation treatment remain unchanged.

The scientific throughline is the target definition, the supplied-model benchmark, controlled training changes, the current detection trade-offs and the remaining partial-front problem. Misses, duplicate extras and other extras are primary. Five-pixel corner precision is retained as a secondary measurement. The main benchmark remains under the 654-front reference, and the later head, suppression and fusion results remain under the corrected 658-front reference. No current-reference rescore of the supplied benchmark is invented.

The exact preceding source is commit `98d1dd582890ef741261c9302f1fe2317e18ea44`. Its manuscript, bibliography, validation, requirements, source map and entry guides are retained under [history](history/). In particular, [the complete R93 manuscript](history/report-r93.md), [bibliography](history/bibliography-r93.json), [delivery validation](history/report-validation-r93.json) and [source map](history/report-source-map-r93.md) preserve the removed presentation and its evidence links. This editorial change does not delete data, result archives, model evidence or earlier research notes.

| Presentation measure | Previous report | Condensed report |
| --- | ---: | ---: |
| Rendered pages | 53 | Final delivery validation determines the new count |
| Numbered headings in contents | 50 | 29 |
| Data tables | 29 | 6 |
| Display equations | 6 | 4 |
| Figures | 1 | 1 |
| Bibliography entries | 41 | 15 |
| Main-body emphasis | Accumulated chronological experiments | Methods, decisive comparisons, failure mechanisms and limits |

The previous source has 19,969 whitespace-delimited words. The condensed source has 6,911 including contents, equations, tables and references, with 5,498 in Sections 3–9. This is approximately a two-thirds text reduction. The abstract has 232 words. These source counts use whitespace splitting after excluding the abstract and main-body section headers where applicable. Final rendered pagination belongs to the new delivery validation.

## Section and table evidence map

All paths below are relative to `docs/thesis/` unless they start with `../../`. The report cites external literature. This map supplies internal measurement and reproduction provenance separately.

| New report material | Retained evidence and exact selection |
| --- | --- |
| Sections 3.1 and 5.1, target definition and Figure 1 | [Target figure](figures-r57/figure-1-target.png), [annotation review](annotation-review-r65.md), [inclusion decisions](evidence/partial-inclusion-r67/review-decisions.json), [physical review](evidence/partial-inclusion-r67/independent-physical-review.json) and [boundary correction](../../data/reviews/fronts-2026-11-29-r73/manifest.json). The user-confirmed application boundary is preserved in the archived source map. |
| Section 5.1, Table 1, data counts | [Training-label plan](evidence/training-label-comparison/plan.json), `counts.original_labels.train`, gives 137 photographs, 3772 fronts and 6839 known corners. [Augmentation plan](evidence/augmentation-audit/plan.json), `counts`, gives `[142,3999,7259]`. [Reviewed reference manifest](../../data/reviews/fronts-2026-11-27-r50/manifest.json) gives 654 fronts and 1220 corners. [Corrected manifest](../../data/reviews/fronts-2026-11-29-r73/manifest.json) gives 658 fronts and 1223 corners. |
| Sections 4 and 5.2, matching, confidence and reflected-corner method | [Common-runtime summary](evidence/original-baseline/fresh/summary.json), `contract.protocol` and `measurement.protocol`, plus [reflection audit](evidence/reflection/audit.json). Original boxes and scores are retained. [Scorer](../../scripts/pose_scoring.py) and [averaging implementation](../../scripts/run_corner_average_r58.py) define the operations. |
| Section 5.3 and Appendix 11.1, controlled training conditions | [QFL verification](evidence/quality-focal-return/verification.json), [training diagnostics](evidence/quality-focal-return/training-diagnostics.json), [label audit](evidence/training-label-return/audit.json), [first branch-weight return](evidence/branch-schedule-r76-return/summary.json), [second branch-weight return](evidence/branch-schedule-r77-return/summary.json) and [classification-strength cross-seed comparison](evidence/classification-gain-r89/cross-seed-comparison.json). The two 142-photo arms are separate from the 137-photo paired studies. |
| Section 6, ideal heatmap simulation | [Ideal-heatmap diagnostic](evidence/refinement/ideal-heatmap-diagnostic.json), `references.r50`. It supplies the reference positions to the decoder and is not a recognition result. |
| Section 7.1, Table 2, supplied and adapted benchmark | [Fresh common-runtime summary](evidence/original-baseline/fresh/summary.json), `measurement.references.r50.{original,trained,proposed}`. `original` is the supplied model, `trained` the adapted single-view detector and `proposed` the adapted detector with averaging. [Detection audit](evidence/detection-errors/README.md) supports complete/partial coverage and empty photographs. |
| Section 7.1, local-refiner synthesis | [Paired heatmap analysis](evidence/refinement/paired-analysis.json) and [coordinate-correction audit](evidence/residual-return/audit.json). The original R93 Table 3 retains the complete local-model comparison. |
| Section 7.2, Table 3, classification pair | [QFL metrics](evidence/quality-focal-return/metrics.csv), rows `reference=r50`, `view=two_view`, `role=reference` and `role=candidate`. [Paired cases](evidence/quality-focal-return/paired-cases.json), [case summary](evidence/qfl-case-audit-r87/summary.json), [ranking](evidence/quality-focal-return/ranking.json) and [score separation](evidence/qfl-output-review-r87/score-separation.json) support recoveries, AP50 and the confidence-cutoff limit. |
| Section 7.2, Table 3, label pair | [Replayed measurement](evidence/training-label-return/measurement-replayed.json), `references.r50.{original_labels,reviewed_labels}.two_view`. [Label audit](evidence/training-label-return/audit.json) and [duplicate cases](evidence/training-label-return/reviewed-duplicate-cases.json) retain target gains/losses, partial-front duplicates and matched training conditions. |
| Section 7.3, Table 4, heads and suppression | [Head matrix](evidence/qfl-assignment-r91/head-matrix.csv), `reference=r73`, with the six selectors listed below. [Detection-priority case ledger](evidence/detection-priorities-r90/corrected-reference-case-changes.json) and [head cases](evidence/qfl-assignment-r91/head-cases.json.gz) support changed identities. The native model with the identical 0.50 filter remains in the table. |
| Section 7.4, remaining misses, assignments and derivative risks | [One-to-one summary](evidence/one2one-r92/summary.json), `references.r73`, and [complete cases](evidence/one2one-r92/cases.json.gz). `miss_mechanisms`, `miss_known_corners`, `low_score_miss_detail`, `other_extras`, `matched_background` and `duplicates` supply the compact diagnosis. Correct predictions can receive background assignments even though every reference target receives one positive elsewhere. |
| Section 7.4, completed frozen training-batch finding | [Training-batch audit](evidence/training-batch-r93/audit.json) and [artifact manifest](evidence/training-batch-r93/artifact-manifest.json). Four native training graphs and zero optimizer updates support a local gradient statement only. The detailed gradient norms, clipping calculations and producer/independent-evidence distinction remain in [the result note](training-batch-and-fusion-results-r93.md). |
| Section 7.5, Table 5, three head-fusion rules | [Fusion matrix](evidence/head-fusion-r93/matrix.csv), `reference=r73`, and [summary](evidence/head-fusion-r93/summary.json), especially `changes`, `complementarity`, `association_diagnostics` and `protections`. [Preregistration](evidence/head-fusion-r93/preregistration.json) and [full cases](evidence/head-fusion-r93/cases.json.gz) distinguish fixed inference rules from the reference-guided diagnostic bound. |
| Section 7.5, one-sentence accepted-corner follow-up | [New research note](research-next-hypotheses-r94.md), [fixed protocol](evidence/next-hypotheses-r94/preregistration.json), [summary](evidence/next-hypotheses-r94/summary.json), `totals.r73.corner_corroborated_box_average050`, and `changes`. The candidate has 22 misses, one duplicate and 28 other extras, with no gain and one lost baseline front. |
| Section 7.6, crop and enhancement synthesis | [Crop matrix](evidence/crop-context-r71/matrix.csv), [targeted-crop summary](evidence/targeted-crop-r72/summary.json), [smaller-context matrix](evidence/boundary-context-r73/crop-margin/matrix.csv), [global-intensity return](evidence/intensity-probe-r78-return/summary.json) and [selective-intensity return](evidence/spatial-value-probe-r81-return/summary.json). The complete outcomes and case changes remain in their evidence folders. |
| Section 7.6, corner-agreement synthesis | [Initial corner-rule matrix](evidence/corner-suppression-r69/matrix.csv) supplies the six-extra reduction. [The independently verified second classification-strength review](evidence/classification-review-r89/README.md) and [its matrix](evidence/classification-review-r89/matrix.csv) supply seven extras removed from each seed-47 arm, preserving every matched identity and known-corner error. The inherited-only four-to-seven result from R93 Table 18 is omitted from the concise report because its final raw return was absent. |
| Section 7.6, paired training reversals | [First branch-weight outcome](evidence/branch-schedule-r76-return/independent-outcome-summary.json), [second branch-weight outcome](evidence/branch-schedule-r77-return/independent-outcome-summary.json) and [classification-strength cross-seed comparison](evidence/classification-gain-r89/cross-seed-comparison.json). The compact synthesis retains reversed treatment directions and unchanged duplicate counts where applicable. |
| Sections 8–9, interpretation and evidence limits | The sources above, [paired-variance reference](bibliography-fyp-i.json), and the distinction between development photographs, fixed diagnostic gradients and completed training. No new held-out accuracy, sequence performance or robotic positioning accuracy is claimed. |
| Appendix 11.2, Table 6, adverse reference sensitivity | [Annotation-reference summary](evidence/annotation-reference/summary.json), `matrix`, supplies benchmark rows. [Replayed label measurement](evidence/training-label-return/measurement-replayed.json), `references.{supplied664,frozen666,r50}.{original_labels,reviewed_labels}.two_view`, supplies label-study rows. Every row uses the same twenty photographs. |

## Metric ledger for delivery checks

These are numerical preservation checks for the selected comparisons, not requirements to preserve the old presentation. Every `other extras` value excludes duplicates. Total extras equal duplicates plus other extras.

### Table 2

Source path: `evidence/original-baseline/fresh/summary.json`, `measurement.references.r50`. Each tuple is `(misses, duplicate extras, other extras, within5, within10)`, with 583 complete-pair targets.

- `original`: `(34, 5, 56, 555, 577)`
- `trained`: `(18, 5, 46, 566, 582)`
- `proposed`: `(18, 5, 46, 569, 583)`

### Table 3

The classification rows come from the QFL CSV selectors given above. Label rows come from the replayed label JSON. Each tuple uses the Table 2 order and 583 complete-pair targets.

- Classification native: `(18, 4, 45, 568, 583)`
- Classification QFL: `(12, 17, 66, 570, 582)`
- Supplied-label training: `(47, 6, 79, 541, 566)`
- Reviewed-label training: `(15, 13, 38, 572, 583)`

The historical adapted benchmark `(18,5,46)` and the new paired native control `(18,4,45)` are different trained checkpoints. They must not be silently identified with each other.

### Table 4

Source path: `evidence/qfl-assignment-r91/head-matrix.csv`, `reference=r73`. Tuples are `(misses, duplicate extras, other extras)`.

- `native / one2many_existing_070`: `(21,4,44)`
- `native / one2many_existing_050`: `(26,0,25)`
- `qfl / one2many_existing_070`: `(15,17,65)`
- `qfl / one2many_existing_050`: `(19,0,41)`
- `qfl / one2one_top300`: `(20,50,33)`
- `qfl / one2one_postclip_050`: `(21,1,27)`

### Table 5 and its follow-up sentence

Source path: `evidence/head-fusion-r93/matrix.csv`, `reference=r73`. Tuples are `(misses, duplicate extras, other extras)`.

- `one2one_postclip_050`: `(21,1,27)`
- `score_union_nms050`: `(16,1,44)`
- `one2one_priority_union050`: `(16,2,44)`
- `paired_box_average050`: `(23,1,29)`

The separate R94 summary gives `corner_corroborated_box_average050: (22,1,28)`. None of these four fusion candidates dominates the reference on all three primary counts. The original pools share 633 matched fronts, with six one-to-many-only and four one-to-one-only fronts. Their reference-informed bound is 643 matches, while each union reaches 642. Both original averaging losses combine a valid one-to-one box with a one-to-many other extra, not two independently valid source boxes.

### Table 6

Each tuple is `(first-arm misses, second-arm misses, first-arm total extras, second-arm total extras, first-arm within5, second-arm within5, complete-pair denominator)`.

- Benchmark, supplied reference: `(39,46,56,69,521,514,584)`
- Benchmark, earlier fixed reference: `(26,34,41,55,534,525,584)`
- Benchmark, reviewed reference: `(34,18,61,51,555,569,583)`
- Label study, supplied reference: `(34,50,62,76,531,513,584)`
- Label study, earlier fixed reference: `(23,38,49,62,544,523,584)`
- Label study, reviewed reference: `(47,15,85,51,541,572,583)`

### Current diagnosis

Source path: `evidence/one2one-r92/summary.json`, `references.r73`.

- `counts`: 658 targets, 637 matches, 21 misses, 28 total extras, one duplicate and 27 other extras.
- `miss_mechanisms`: 18 confidence, two geometry and one suppression.
- `miss_known_corners`: sixteen one-known and five zero-known fronts.
- `assigned_positive_count_per_owner_distribution`: one positive for each of all 658 targets.
- `other_extras`: three foreground and 24 background, with 23 of the latter receiving stronger downward score pressure under the hypothetical mixture.
- `matched_background`: eighteen, with twelve receiving stronger downward pressure.
- `low_score_miss_detail`: all eighteen confidence misses have assigned-positive q above 0.25 and p below q, while four assigned-positive boxes are ineligible by reference IoU.

## What was compressed or removed from the active manuscript

| Previous material | New treatment and preserved location |
| --- | --- |
| R93 Tables 1–3 | Data and main benchmark are reorganised into Tables 1–2. The adapted single-view control becomes a primary benchmark row. The three local-refiner outcomes and ideal heatmap check remain concise text. Full comparisons remain in the archived manuscript and refinement evidence. |
| R93 Tables 4–5 | Both controlled training pairs become Table 3. Training cohorts and controls remain separate. The adverse increase in QFL extras and label-study duplicates is preserved. |
| R93 Tables 6–21 | Repeated suppression, annotation-inclusion, reflection, crop, brightness, branch-schedule, assignment and coefficient studies become the target definition, one diagnostic subsection and the compact negative-method synthesis. Their protocols, numerical matrices, images and case records remain in the evidence folders and technical notes. |
| R93 Tables 22–25 | Essential corrected-reference recipe rows become Table 4. Assignment and partial-front diagnoses become Section 7.4. Matched-filter controls and useful background predictions remain explicit. |
| R93 Table 26 | Full gradient norms and clipping sensitivity are removed from the reader-facing report. The completed local gradient observation and its no-update limit remain in Section 7.4. Full results remain in the training-batch evidence and combined result note. |
| R93 Table 27 | The three original fusion outcomes remain as Table 5, including both negative averaging outcomes and the union extra trade-off. One compact R94 sentence records the new unsuccessful corner-agreement follow-up. |
| R93 Tables 28–29 | Both adverse reference studies become Table 6. Ten-pixel sensitivity columns are omitted from the compact appendix, while original values remain in history and the source JSON. |
| Detailed crop windows, refiner architectures and full runtime inventories | Only settings needed to understand the selected method and paired contrasts remain in Appendix 11.1. Full implementation and archive records remain with their experiments. |
| Research catalogue and prospective notebook instructions | Removed from the manuscript. Section 8.2 retains one short scientific question about background learning and a limited sequence possibility. New protocols and notebooks remain separate technical deliverables. |

## Equation and citation changes

Equation 1 retains the prior IoU definition. Equation 2 retains the prior Equation 3 corner-distance and complete-pair condition. Equation 3 combines the prior reflection mapping and averaging Equations 4–5. New Equation 4 displays the implemented QFL-style classification expression with exponent two. The old precision/recall Equation 2 is defined in prose, and the local coordinate-correction Equation 6 is removed with its detailed model exposition. The result is four relevant, editable displayed equations rather than six preserved by historical accumulation.

The retained bibliography entries preserve their verified metadata and IEEE entry text. Only numbering and selection change. First citation order is consecutive from 1 to 15.

| New reference | Old reference | Bibliography key |
| ---: | ---: | --- |
| 1 | 1 | `yolo2016` |
| 2 | 2 | `yolo26docs` |
| 3 | 3 | `objectlab2023` |
| 4 | 4 | `noise2025` |
| 5 | 5 | `tide2020` |
| 6 | 15 | `gfl2020` |
| 7 | 19 | `yolov10_2024` |
| 8 | 8 | `calibration2017` |
| 9 | 9 | `adamw2019` |
| 10 | 6 | `simple_baselines2018` |
| 11 | 11 | `tta_aggregation2021` |
| 12 | 35 | `feng2021tood` |
| 13 | 40 | `solovyev2021wbf` |
| 14 | 41 | `gidaris2015boxvoting` |
| 15 | 23 | `bouthillier2021variance` |

The twenty-six omitted entries remain in the exact historical bibliography and in their relevant research notes. Their removal reflects the shorter argument, not a claim that the sources or prior experiments were invalid.

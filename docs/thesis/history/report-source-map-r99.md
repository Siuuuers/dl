# Detection-focused report evidence map

Updated 30 November 2026, Asia/Hong_Kong.

The current [report](report.md) contains two data tables, four numbered equations, one target figure and ten references. The main detection candidate is the historical QFL one-to-one head with post-clipping suppression above IoU 0.50. Primary detection and controlled-comparison counts use the corrected 658-front R73 reference. Reflected-corner averaging is a separate study on the earlier adapted detector. The [R97 editorial record](editorial-detection-r97.md) explains the detection-method choice. The [R99 editorial record](editorial-format-review-r99.md) documents formatting, subgroup recall and development-data clarifications.

The unchanged supplied checkpoint, earlier adapted checkpoint, paired native-loss control and fresh background-loss controls are distinct models. Their roles must not be merged merely because some counts agree. All four evaluation references annotate the same twenty development photographs.

## Tables and main claims

Counts below use (misses, duplicate extras, other extras) unless stated otherwise. Other extras exclude duplicates; total extras include them.

| Report material | Evidence and exact selection |
| --- | --- |
| Abstract, Table 5.1, Sections 5.1 and 7: three main recipes | [Main-recipe summary](evidence/main-recipes-r97/summary.json), measurements.r73.{supplied,adapted,qfl_one2one}.detection. Tuples are (37,5,55), (21,5,45) and (21,1,27). The [case file](evidence/main-recipes-r97/cases.json.gz) preserves matched/missed identities. |
| Relative reductions and coverage | Main-recipe summary, relative_error_count_reduction_vs_supplied, percentages and changes. QFL reduces the supplied model's error counts by 16/37 = 43.2%, 4/5 = 80.0% and 28/55 = 50.9%; detection is 637/658 = 96.8%. Relative to adapted, duplicate and other-extra reductions are 4/5 = 80.0% and 18/45 = 40.0%, with four gained and four lost fronts. |
| Table 9.1, Appendix 9.2: adverse reference sensitivity | Main-recipe summary, measurements.{supplied664,frozen666,r50,r73}.{supplied,adapted,qfl_one2one}.detection, fields fn and fp. Each reference is freshly matched to unchanged saved predictions; the full ledger appears below. |
| Section 5.2: controlled label pair | [Label-reference summary](evidence/label-reference-r97/summary.json), matrix rows reference=r73, arms original_labels and reviewed_labels: (50,6,78)→(18,13,37). [Paired cases](evidence/label-reference-r97/paired-detection-cases.json), r73, records 33 gains and one loss. Total extras fall 84→50. This is the 137-photo pair. |
| Section 5.2: controlled one-to-many classification pair | [Head matrix](evidence/qfl-assignment-r91/head-matrix.csv), reference=r73, variant=one2many_existing_070, checkpoints native and qfl: (21,4,44)→(15,17,65), total extras 48→82. [QFL cases](research-qfl-cases-r87.md) retain the six recoveries and ten-pixel complete-pair loss. |
| Section 5.2: direct one-to-one loss comparison | Head matrix, reference=r73, variant=one2one_postclip_050: native (34,0,19), QFL (21,1,27). QFL one2many_existing_050 is (19,0,41). Matching head and filter preserves the loss trade-off; it does not make Table 5.1 an isolated-loss experiment. |
| Section 5.3: half-BCE/QFL pair | [PR168 interpretation](research-r94-return-misses.md) and [summary](evidence/r94-return-misses/summary.json), corrected-reference published one-to-one measurements: fresh control (24,1,27), candidate (33,0,20). These are not Table 5.1's checkpoints. |
| Section 5.3: completed exponent-one pair | [R95 return summary](evidence/r95-return-r97/summary.json), published_results.r73.{reference,candidate}.one2one.detection: (21,1,28)→(28,0,20). paired_changes, new_loss_categories and [loss witnesses](evidence/r95-return-r97/new-losses.json) preserve seven losses, no gains and eligible top-300 boxes below cutoff. One-to-many gives (21,0,45)→(20,0,44). |
| Section 5.3: retrospective cutoff events | R95 summary, confidence_sensitivity, [event curve](evidence/r95-return-r97/confidence-curves.csv) and [score transitions](evidence/r95-return-r97/new-loss-score-transitions.json). Recovering all seven gives (21,1,29); no candidate event meets the fresh control's three limits together. This is development sensitivity, not a selected new cutoff. |
| Section 5.3: fusion alternatives | [Fusion matrix](evidence/head-fusion-r93/matrix.csv), reference=r73: score_union_nms050=(16,1,44), paired_box_average050=(23,1,29), baseline=(21,1,27). [Guarded-average follow-up](evidence/next-hypotheses-r94/summary.json), totals.r73.corner_corroborated_box_average050=(22,1,28), prevents one averaging loss without recovery. |
| Section 5.4: corners and separate reflection | Main-recipe summary, measurements.r73.{qfl_one2one,adapted,adapted_average}.pairs: five-/ten-pixel successes 565/582, 566/582 and 569/583, all with denominator 583. changes.r73.adapted_to_adapted_average preserves transitions. QFL uses original-view corners; reflection on QFL is not tested here. |
| Section 5.4: remaining partial fronts | [One-to-one diagnosis](evidence/one2one-r92/summary.json), references.r73: 18 confidence-gated, two geometry and one suppression miss. All 21 have incomplete corner annotations. All 583 complete fronts are detected. |
| Section 5.4: concise unselected alternatives | [Heatmap analysis](evidence/refinement/paired-analysis.json), [residual audit](evidence/residual-return/audit.json), [crop matrix](evidence/crop-context-r71/matrix.csv), [intensity results](intensity-probe-r78.md), [selective enhancement](research-local-enhancement-r81.md), [branch-weight replication](branch-schedule-results-r77.md), [classification-strength replication](classification-gain-results-r89.md). Historical alternatives retain their stated reference/cohort; no new R73 model execution is implied. |

### Table 9.1 numerical ledger

Each cell is misses / total extras, corresponding to detection.fn and detection.fp.

| Reference | Supplied | Earlier adapted | QFL one-to-one |
| --- | --- | --- | --- |
| Supplied664 | 39 / 56 | 46 / 69 | 45 / 46 |
| Frozen666 | 26 / 41 | 34 / 55 | 32 / 31 |
| R50 | 34 / 61 | 18 / 51 | 18 / 29 |
| R73 | 37 / 60 | 21 / 50 | 21 / 28 |

QFL has no more misses and fewer extras than the earlier adapted detector under every reference. Compared with the supplied model, each older reference instead gives six more misses and ten fewer extras.

The label study's adverse results come from [label measurements](evidence/label-reference-r97/measurement.json), references.{supplied664,frozen666}.{original_labels,reviewed_labels}.two_view. Supplied evaluation labels give misses 34→50 and extras 62→76; frozen666 gives 23→38 and 49→62. R73 gives 50→18 and 84→50. This sensitivity does not establish which annotation is physically true.

## Methods, equations and attribution

| Report item | Implementation or evidence | Attribution |
| --- | --- | --- |
| Physical target and Figure 1.1 | [Target figure](figures-r57/figure-1-target.png), [annotation definition](../annotation-definition.md), [inclusion review](evidence/partial-inclusion-r67/review-decisions.json), [R73 manifest](../../data/reviews/fronts-2026-11-29-r73/manifest.json) | Project target definition and source-image provenance. |
| Data inventories | [Expanded-data plan](evidence/augmentation-audit/plan.json), [label rescore](evidence/label-reference-r97/summary.json), [R50 manifest](../../data/reviews/fronts-2026-11-27-r50/manifest.json), R73 manifest | Own inventories, not literature-derived counts. |
| Equation (2.1): IoU; matching and errors | [Official scorer](../../scripts/pose_scoring.py) and [clipped-output handling](../../scripts/run_corner_average_r58.py), score_image_counting_clipped | Standard overlap definition and stated project matching policy. |
| Equation (2.2): corner error and pair criterion | run_corner_average_r58.py, state and report; main-recipe per-front cases | Standard Euclidean distance with project tolerances/denominator. |
| Equation (2.3): beta-two QFL | [QFL implementation](../../scripts/quality_focal_r61.py), [native/QFL results](quality-focal-results.md), retained native target construction | GFL [6]. This adapts the classification term and does not reproduce the complete GFL detector. |
| Equation (3.1): reflection and coordinate average | run_corner_average_r58.py, average_predictions; [inverse reflection](../../scripts/run_flip_inference_r56.py), inverse_horizontal_predictions | Simple Baselines [9] motivates heatmap averaging; the project averages associated coordinates while preserving boxes/scores. |
| First-use greedy box NMS | [One-to-one suppression](../../scripts/run_one2one_background_r94.py), fixed_suppression; pinned native one-to-many NMS | R-CNN [8], Section 2.2, describes the greedy box rule. Thresholds and clipping order remain project settings. |
| Section 4: ideal heatmap simulation | [Ideal-heatmap diagnostic](evidence/refinement/ideal-heatmap-diagnostic.json), references.r50; complete corner coordinates remain unchanged under R73 | Quarter-cell convention attributed to [9]. The numerical result uses supplied positions and is not recognition accuracy. |

The [bibliography](bibliography-fyp-i.json) has ten first-use references: [1] YOLO; [2] YOLO26 family; [3] ObjectLab review motivation; [4] annotation-noise sensitivity; [5] TIDE error-decomposition motivation; [6] QFL; [7] dual-assignment heads; [8] greedy box NMS; [9] reflected heatmaps and quarter-cell decoding; [10] coordinate-voting inspiration. Borrowed methods remain attributed. Own schema, settings and results use internal evidence rather than unrelated external citations. Paraphrasing a source-derived explanation does not remove its attribution requirement.

## Runtime, pairing and execution boundaries

Table 5.1 compares complete saved recipes. Supplied/adapted inference used CPU FP32 with Torch 2.9.0; QFL capture used CPU FP32 with Torch 2.14.1. Both record Ultralytics 8.4.182 and identical source photographs. [Main-recipe provenance](evidence/main-recipes-r97/README.md) binds the original checkpoints and predictions. This is not a newly executed common-runtime comparison and cannot attribute its entire difference to QFL.

The [label rescore](evidence/label-reference-r97/README.md) reproduces twelve old rows before fresh R73 matching, independently checks 320 image/arm/view/reference combinations and preserves gain/loss identities. The older label pair verifies seed, settings and epoch sample order; individual augmentation draws were not archived. Later background-loss protocols additionally verify consumed augmented tensors. The R95 audit records its L4 runtime and fresh control separately. No rescore trains or invokes a model, and no application model or cutoff is automatically promoted.

Current-assignment details remain in the [R96 companion note](research-returned-assignments-r96.md). They describe frozen, label-conditioned PR168 checkpoints, not historical augmented-training masks or the later PR172 checkpoints. Full gradient, assignment and threshold-event records remain outside the manuscript.

The completed [R97 foreground/background diagnostic](research-foreground-background-r97.md) uses the PR172 final checkpoints and 2 saved training batches, with 4 native TRAIN-mode graphs and no optimizer or EMA updates. Six preselected batch targets at 2 checkpoints give 12 observations. Exponent one lowers all 12 positive-logit descent directions and reverses 4 observations across 3 target identities, while aggregate foreground/complete-gradient alignment remains positive in all 8 comparisons. The [independent saved-vector review](evidence/foreground-background-r97/independent-root-review.json) recomputes the classifier Gram matrices and Jacobian products without another graph. This establishes a current local directional effect, not the cause of historical missed detections or a validated replacement method.

## Historical preservation and delivery

The earlier six-table, nine-reference edition is retained as [R96 report](history/report-r96.md), [bibliography](history/bibliography-r96.json), [requirements](history/requirements-r96.md), [source map](history/report-source-map-r96.md) and [validation](history/report-validation-r96.json). Its [seventeen-page delivery evidence](evidence/report-r96/README.md) validates that historical edition only. Earlier research notes and result archives remain unchanged.

The immediately preceding R97 report, requirements, bibliography, source map and validation are retained in the history directory. Current Word, equation and rendered-page identities belong to [the current delivery validation](report-validation-fyp-i.json) when bound to the current Markdown and bibliography. Historical page counts, six-table preservation checks and R96 citation counts do not validate this two-table edition.

## R99 clarification evidence

The manuscript uses embedding cassette terminology and the user-supplied acknowledgements. Front matter, chapter/caption numbering, A4 geometry, double spacing and monochrome tables follow the latest [requirements](requirements.md). Equation expressions and the two numerical tables remain unchanged apart from their identifiers and caption wording.

Partial-front recall is derived from the main-recipe per-front records: all 583 complete-corner fronts match, while 21 of the 75 fronts with fewer than 2 annotated corners are missed. Thus partial-front detection is (75 - 21) / 75 = 72.0%. This is an annotation-availability group, not a measured occlusion severity. The [R99 split audit](evidence/report-r99/split-audit.json) verifies no identical IDs, encoded image hashes or decoded RGB images across the current 142 training and 20 development photos. It does not test near duplicates or session independence. The [supplied model card](../../metadata/model_card.json) records selection of epoch 173 by minimum summed validation loss over epochs 1 through 300 on the same frozen 20-photo validation set. These images are development data before and throughout this project.

The [R98 observer research note](research-optimizer-observer-r98.md) and [recovery validation](evidence/optimizer-observer-r98/recovery-validation-r99.json) preserve the completed CPU checks and finalized source-pinned notebook. Their full GPU study remains pending. The optimizer finding is kept outside the thesis result tables because it is a bounded training diagnostic, not a new recognition score.

The [targeted suppression probe](research-suppression-probe-r99.md) reuses the historical QFL raw predictions to compare post-clipping NMS IoU 0.50 with 0.44 on the same 20 photographs. The candidate cutoff was chosen retrospectively from the remaining duplicate's mutual box overlap. The R73 counts change from 21 misses / 1 duplicate / 27 other extras to 23 / 0 / 27. The 2 newly lost partial fronts are suppressed by higher-scoring inaccurate boxes, and the 565/583 five-pixel complete-pair count remains unchanged. This result supports retaining the published 0.50 operating point, not a broader threshold-optimality claim. Its [summary](evidence/suppression-probe-r99/summary.json) and paired identities provide the evidence for Section 5.4.

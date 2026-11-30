# Detection-focused revision and consistent-reference evidence

Updated 30 November 2026, Asia/Hong_Kong.

## Editorial decision

The report now follows the project's detection objective: reduce missed fronts, duplicate detections and other extra outputs, while retaining corner precision as a secondary measurement. It identifies the historical QFL one-to-one head with post-clipping IoU 0.50 suppression as the main development candidate. The unchanged supplied detector is the benchmark, and the earlier adapted detector is an intermediate comparison.

Reflected-corner averaging remains a separate measured study on the earlier adapted detector. It is not an implicit stage of the QFL candidate, and its corner benefit has not been demonstrated on that candidate. This distinction appears in the introduction, method, results and conclusion.

The current [report](report.md) is authoritative for active wording and structure. The [source map](report-source-map.md) gives exact selectors and implementation links. The immediate predecessor remains in [R96 report](history/report-r96.md), [bibliography](history/bibliography-r96.json), [requirements](history/requirements-r96.md), [source map](history/report-source-map-r96.md) and [validation](history/report-validation-r96.json).

| Presentation element | R96 edition | Current edition |
| --- | ---: | ---: |
| Data tables | 6 | 2 |
| Numbered equations | 4 | 4 |
| External references | 9 | 10 |
| Target figures | 1 | 1 |
| Main detection reference | Historical R50 benchmark and later R73 comparisons | R73 for main recipes and controlled detection comparisons |
| Main method emphasis | Earlier adapted detector with optional reflection | QFL one-to-one candidate; reflection explained separately |

No page count is inferred from Markdown. Current Word/rendering checks belong to the current delivery validation; archived R96 page reviews remain evidence for that edition.

## Evidence added without new model execution

**Main recipes.** [Main-recipes R97](evidence/main-recipes-r97/README.md) freshly matches unchanged supplied, adapted and historical QFL outputs to the same 658-front R73 reference. Tuples (misses, duplicates, other extras) are (37,5,55), (21,5,45) and (21,1,27). QFL matches 637 fronts, gains four and loses four relative to adapted, and detects every complete front. Source/capture identities, adverse-reference results and corner outcomes remain in the companion evidence.

**Controlled labels.** [Label-reference R97](evidence/label-reference-r97/README.md) exactly reproduces twelve original rows and all detailed outputs through the archived evaluator before fresh R73 scoring. A separate matcher checks 320 image/arm/view/reference combinations. Supplied-label versus reviewed-label results become (50,6,78)→(18,13,37). Detection gains/losses remain 33/1, and corner gain/loss identities remain unchanged. The R50 comparison (47,6,79)→(15,13,38) remains reference sensitivity, not a mixture of denominators in the main result.

**Completed exponent-one experiment.** [R95-return R97](evidence/r95-return-r97/README.md) verifies the completed PR172 return, replacing the predecessor's pending-run description. Its fresh one-to-one control/candidate changes (21,1,28)→(28,0,20), losing seven partial fronts without a gain. Every new loss retains eligible top-300 geometry below the score cutoff. The first retrospective event recovering all seven gives (21,1,29); no candidate event meets all three fresh-control limits together. This remains development sensitivity, not a newly selected cutoff.

These audits execute no neural inference or optimization. They preserve original prediction and experiment identities rather than substituting a later checkpoint with a more convenient count.

## What the two tables establish

Table 1 compares complete recipes on R73. Relative to supplied, QFL reduces misses by 16/37 = 43.2%, duplicates by 4/5 = 80.0% and other extras by 28/55 = 50.9%. Its detection fraction is 637/658 = 96.8%. These are changes in defined error counts and a separate detection fraction, not one overall accuracy improvement.

This is a **cross-runtime complete-recipe comparison**. Supplied/adapted inference used CPU FP32 with Torch 2.9.0; QFL capture used Torch 2.14.1. Native package and image identities agree. Training, head and suppression also differ across these recipes, so their full difference cannot be assigned to QFL loss alone.

Section 7.2 retains the controlled evidence. With the same one-to-one head and 0.50 suppression, paired native loss gives (34,0,19) and QFL gives (21,1,27): fewer misses, more extras. Filtered QFL one-to-many gives (19,0,41), exposing the selected head's recall cost. The expanded classification pair and 137-photo label pair remain distinct controls/cohorts.

Table 2 retains four annotation references on the same photographs. Its cells are misses / total extras:

| Reference | Supplied | Earlier adapted | QFL one-to-one |
| --- | --- | --- | --- |
| Supplied664 | 39 / 56 | 46 / 69 | 45 / 46 |
| Frozen666 | 26 / 41 | 34 / 55 | 32 / 31 |
| R50 | 34 / 61 | 18 / 51 | 18 / 29 |
| R73 | 37 / 60 | 21 / 50 | 21 / 28 |

QFL has no more misses and fewer extras than adapted under each reference. Against supplied, both older references give six more misses and ten fewer extras. The appendix also preserves adverse controlled-label directions: supplied-reference misses/extras 34/62→50/76 and frozen-reference 23/49→38/62, contrasting with R73 50/84→18/50. None is an independent test set or a reference selected by which model it favours.

## Equation order and necessary attribution

Equation expressions remain; the order now introduces the selected detector before the separate reflection study.

| Topic | R96 number | Current number | Scope |
| --- | ---: | ---: | --- |
| Box IoU | 1 | 1 | Standard overlap used by project matching/suppression. |
| Corner distance and complete-pair criterion | 2 | 2 | Standard distance with project tolerance/denominator. |
| Beta-two QFL | 4 | 3 | Attributed to GFL [6]; native assignment/quality construction retained. |
| Reflection and coordinate average | 3 | 4 | Separate adaptation of reflected-heatmap averaging [9]. |

References [1]–[7] retain their numbers. **R-CNN is added as [8]** for greedy bounding-box NMS, Section 2.2. The report does not claim R-CNN invented NMS or that this project uses an R-CNN detector. **Simple Baselines moves from [8] to [9]**, supporting reflected-heatmap motivation and the quarter-cell decoder convention. **Coordinate voting moves from [9] to [10]**, motivating a narrower equal paired-box comparison rather than standard Weighted Boxes Fusion.

Own output-schema definitions, thresholds, annotation policy and measured results use the project's methods and evidence; they do not require unrelated external citations on every sentence. Borrowed algorithms and distinctive source explanations still require attribution when paraphrased. The added NMS source supports an actual method description without expanding the background into an unused literature survey.

The brief q explanation connects Equation (3) to native box overlap and known-corner agreement. It does not replace the pinned implementation with another paper's target rule, claim probability calibration, or imply that every zero target identifies background.

## Scope corrections and retained limits

The older label pair records the same initializer, seed, epoch sample order, augmentation configuration, optimizer settings and budget. **Individual augmentation draws were not archived.** Section 5.4 no longer claims directly verified equality of those consumed pixels. Later background-loss comparisons, including R95, additionally verify the actual consumed augmented tensors. Recorded equality is described at the level supported by the evidence.

Fresh controls remain experiment-specific. PR168 control (24,1,27) and PR172 control (21,1,28) are not substitutes for the historical main candidate (21,1,27). Their two background treatments are not causally ranked by comparing raw totals across runs.

The reflection study preserves boxes/scores and changes corner successes from 566/583 to 569/583 at five pixels and 582/583 to 583/583 at ten. The original-view QFL candidate gives 565/583 and 582/583. The report preserves this secondary precision cost and does not credit QFL with the earlier model's reflected result.

The ideal heatmap check remains a supplied-position simulation. Historical crop, enhancement and local-refiner findings remain concise, explicitly unselected alternatives; their original evidence is not relabelled as new R73 model execution. Current assignment/gradient diagnostics remain companion evidence rather than historical training replay or proof of full-parameter update effects. R96 assignment observations on PR168 do not automatically describe PR172 checkpoints.

The shorter report preserves the label-study duplicate increase, QFL extra-output trade-off, failed fusion comparisons, adverse reference rankings, repeated development-set use and absence of independent-capture/physical-positioning validation. No annotation or checkpoint is modified, and no application model or threshold is automatically promoted.

## Preservation and delivery boundary

The separate [foreground/background investigation](research-foreground-background-r97.md) is now complete. It adds 4 frozen TRAIN-mode graphs, with no optimizer or EMA updates, outside the shortened manuscript. Its 12 preselected target/checkpoint observations all have lower positive-logit descent directions under exponent one, with 4 sign reversals across 3 target identities. Aggregate foreground descent remains favourable in all 8 objective/graph comparisons. This nuanced result supports observing actual accumulated optimizer behaviour before another loss comparison, not adopting aggregate gradient surgery or claiming that the historical training mechanism has been proved.

The R96 manuscript, bibliography, requirements, source map and validation snapshots remain unchanged. [R96 delivery evidence](evidence/report-r96/README.md) preserves the former seventeen-page layout and equation checks. Earlier notes, exact returns and original R50 measurements remain available.

The active [source map](report-source-map.md) points to the current two tables and R97 audits. [Current delivery validation](report-validation-fyp-i.json) must bind the current report, bibliography, Word artifact and rendered pages. Six-table or nine-reference checks from R96 do not validate this revision. This editorial record documents selection and provenance, not an independent novice-reader comprehension study.

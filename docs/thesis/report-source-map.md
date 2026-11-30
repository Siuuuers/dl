# Essential-method report evidence map

Updated 30 November 2026, Asia/Hong_Kong.

The current [report](report.md) explains the chosen method separately from later comparisons. All six tables preserve the preceding report's numerical cells. The [earlier reduction record](editorial-reduction-r94.md#section-and-table-evidence-map) retains their exact underlying paths, JSON selectors and tuples. The [new editorial record](editorial-essential-r96.md) maps the shortened sections and nine retained citations. Immediate predecessors are saved as [report](history/report-r94.md), [bibliography](history/bibliography-r94.json), [source map](history/report-source-map-r94.md) and [validation](history/report-validation-r94.json).

## Selected comparisons

| Report item | Evidence |
| --- | --- |
| Table 1 and target definition | [Training inventory](evidence/augmentation-audit/plan.json), [controlled-label inventory](evidence/training-label-comparison/plan.json), [654-front manifest](../../data/reviews/fronts-2026-11-27-r50/manifest.json), [658-front manifest](../../data/reviews/fronts-2026-11-29-r73/manifest.json) |
| Table 2, supplied-model benchmark | [Fresh common-runtime summary](evidence/original-baseline/fresh/summary.json), `measurement.references.r50.{original,trained,proposed}` |
| Table 3, controlled loss and label pairs | [QFL metrics](evidence/quality-focal-return/metrics.csv), [label replay](evidence/training-label-return/measurement-replayed.json) |
| Table 4, existing heads and suppression | [Head matrix](evidence/qfl-assignment-r91/head-matrix.csv), corrected `r73` rows |
| Section 7.4, residual diagnoses | [One-to-one case evidence](evidence/one2one-r92/README.md), [PR166 saved-gradient audit](evidence/training-batch-r93/README.md) |
| Section 7.4, completed fresh background-mixture pair | [PR168 return audit](research-r94-return-misses.md), [verified summary](evidence/r94-return-misses/summary.json), `published_measurement` and `miss_categories` |
| Table 5, original three fusion recipes | [Fusion matrix](evidence/head-fusion-r93/matrix.csv), [full summary](evidence/head-fusion-r93/summary.json) |
| Section 7.5, guarded averaging follow-up | [Frozen protocol and evidence](evidence/next-hypotheses-r94/README.md), corrected-reference result `22/1/28` with zero gained fronts |
| Table 6, adverse reference sensitivity | [Annotation-reference summary](evidence/annotation-reference/summary.json), [label replay](evidence/training-label-return/measurement-replayed.json) |
| Simulation and local-model synthesis | [Ideal heatmap check](evidence/refinement/ideal-heatmap-diagnostic.json), [heatmap comparison](evidence/refinement/paired-analysis.json), [residual correction](evidence/residual-return/audit.json) |

The unchanged supplied checkpoint is not the freshly trained native-loss control. The 654-front and corrected 658-front comparisons are separate references on the same twenty photographs. Tables explicitly exclude duplicates from other extras, while earlier evidence may also report total extras including duplicates. The active manuscript uses independently checked later corner-rule transfers instead of an inherited four-checkpoint result whose raw return was unavailable.

## Scope of new work

The half-BCE/QFL background experiment has returned in PR168. Section 7.4 now reports its fresh paired R73 result, 24/1/27 versus 33/0/20, and nine newly lost fronts with eligible top300 boxes below the cutoff. This pair is explicitly distinct from Table 4's earlier checkpoints. The [R95 exponent-one experiment](evidence/one2one-background-r95/README.md) is prepared with a pending training return. Its source, notebook and protocol are unchanged by this report revision.

The [returned-assignment note](research-returned-assignments-r96.md) and [evidence](evidence/returned-assignments-r96/README.md) record new current CPU reference-conditioned assignments. They remain outside the manuscript. All nine newly lost fronts have positive assignments in both checkpoints and candidate scores below their targets. Seventeen forwards include an initial stopped check, with no backward pass or optimizer update. Whole-array probability differences exceed the original tolerance on some records, while all diagnostic anchors satisfy it and all final selected-anchor and matched-reference sets agree. This is not exact GPU or historical training replay.

The report preserves the interpretation of the returned frozen gradient diagnostic. Its saved numbers were independently checked, while the original native execution and state restoration remain producer evidence. Detailed norms, derivative budgets, source commits and packaging identities stay in the companion notes rather than the manuscript.

## Delivery

The [new delivery evidence](evidence/report-r96/README.md) checks all six tables, four equations and the target figure against the immediate predecessor, verifies first-citation order and retained bibliography metadata, and binds the current source to the Word file and all seventeen rendered pages. Native editable-equation checks and individual full-resolution visual reviews are recorded separately. The [delivery record](report-validation-fyp-i.json) gives actual counts, stable contents pages, source preservation scope and artifact identities. The historical R94 validator remains unchanged and applies to its historical manuscript, not the nine-reference edition.

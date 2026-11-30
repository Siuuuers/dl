# Condensed report evidence map

Updated 30 November 2026, Asia/Hong_Kong.

The current [report](report.md) selects the decisive findings from the previous complete manuscript. The [editorial reduction record](editorial-reduction-r94.md#section-and-table-evidence-map) is the exact section-by-section evidence map, with file paths, JSON selectors and numeric tuples for all six tables. The full preceding technical map remains in [history](https://github.com/Siuuuers/dl/blob/98d1dd582890ef741261c9302f1fe2317e18ea44/docs/thesis/report-source-map.md).

## Selected comparisons

| Report item | Evidence |
| --- | --- |
| Table 1 and target definition | [Training inventory](evidence/augmentation-audit/plan.json), [controlled-label inventory](evidence/training-label-comparison/plan.json), [654-front manifest](../../data/reviews/fronts-2026-11-27-r50/manifest.json), [658-front manifest](../../data/reviews/fronts-2026-11-29-r73/manifest.json) |
| Table 2, supplied-model benchmark | [Fresh common-runtime summary](evidence/original-baseline/fresh/summary.json), `measurement.references.r50.{original,trained,proposed}` |
| Table 3, controlled loss and label pairs | [QFL metrics](evidence/quality-focal-return/metrics.csv), [label replay](evidence/training-label-return/measurement-replayed.json) |
| Table 4, existing heads and suppression | [Head matrix](evidence/qfl-assignment-r91/head-matrix.csv), corrected `r73` rows |
| Section 7.4, residual diagnoses | [One-to-one case evidence](evidence/one2one-r92/README.md), [PR166 saved-gradient audit](evidence/training-batch-r93/README.md) |
| Table 5, original three fusion recipes | [Fusion matrix](evidence/head-fusion-r93/matrix.csv), [full summary](evidence/head-fusion-r93/summary.json) |
| Section 7.5, guarded averaging follow-up | [Frozen protocol and evidence](evidence/next-hypotheses-r94/README.md), corrected-reference result `22/1/28` with zero gained fronts |
| Table 6, adverse reference sensitivity | [Annotation-reference summary](evidence/annotation-reference/summary.json), [label replay](evidence/training-label-return/measurement-replayed.json) |
| Simulation and local-model synthesis | [Ideal heatmap check](evidence/refinement/ideal-heatmap-diagnostic.json), [heatmap comparison](evidence/refinement/paired-analysis.json), [residual correction](evidence/residual-return/audit.json) |

The unchanged supplied checkpoint is not the freshly trained native-loss control. The 654-front and corrected 658-front comparisons are separate references on the same twenty photographs. Tables explicitly exclude duplicates from other extras, while earlier evidence may also report total extras including duplicates. The active manuscript uses independently checked later corner-rule transfers instead of an inherited four-checkpoint result whose raw return was unavailable.

## Scope of new work

The [background-loss experiment](evidence/one2one-background-r94/README.md) is prepared for training. Native CPU checks and loader checks establish implementation properties only. No trained accuracy result is available for the new mixture. The [new hypothesis note](research-next-hypotheses-r94.md) separates a scalar weighting alternative from the completed cached fusion diagnostic. The latter uses saved model outputs and makes no new model calls.

The report preserves the interpretation of the returned frozen gradient diagnostic. Its saved numbers were independently checked, while the original native execution and state restoration remain producer evidence. Detailed norms, derivative budgets, source commits and packaging identities stay in the companion notes rather than the manuscript.

## Delivery

The [R94 validator](../../scripts/verify_thesis_delivery_r94.py) checks every compact table's numeric cells against the exact previous manuscript, verifies preserved scientific artifact hashes and retained bibliography metadata, and binds the final source to the Word document and rendered page checks. It does not rerun historical models. The [delivery record](report-validation-fyp-i.json) gives the measured page and word counts, stable contents pages and artifact identities.

# Essential method and first-reader revision

Updated 30 November 2026, Asia/Hong_Kong.

## Purpose and outcome

The user asked whether Sections 4 and 5 could concentrate on the work actually chosen, use only necessary citations and explain the project to a reader without its development history. The revised manuscript separates the unchanged supplied benchmark, reviewed-label fine-tuning with optional reflected-corner averaging, and later experimental alternatives. The latter remain controlled comparisons rather than implied stages of the selected pipeline.

| Measure | Preceding edition | Essential-method edition |
| --- | ---: | ---: |
| Rendered pages | 21 | 17 |
| Section 4 words | 488 | 292 |
| Section 5 words | 1372 | 864 |
| Main body words | 5498 | 3997 |
| Abstract words | 232 | 216 |
| References | 15 | 9 |
| Data tables | 6 | 6 |
| Numbered equations | 4 | 4 |
| Explanatory figures | 1 | 1 |

Word counts use whitespace tokens in Markdown. Section counts exclude their top-level heading but include subsection headings, equations and tables. Main body means Introduction through Conclusions, excluding the Introduction heading. Sections 4 and 5 together decrease from 1860 to 1156 words, about 38%. The page reduction preserves the 12-point Times New Roman body, 1.15 spacing, Letter page and 25 mm margins.

## What changed

| Part | Essential account retained | Material reduced or moved |
| --- | --- | --- |
| Introduction | Physical cassette, actual lower corners, annotation meaning, application aim and three model roles | Repeated development context |
| Section 4 | Outputs, coordinates, IoU, fixed-threshold matching, misses/extras/duplicates, NMS distinction, corner error and full denominator | Unused precision/recall definitions and calibration aside |
| Section 5.1 | Supplied data acknowledgement, Table 1, visible-front box definition and unavailable-corner policy | Detailed reference inventories to Appendix 11.2 |
| Section 5.2 | Fine-tuning principle, fixed full-image inference, optional reflection equation and association/fallback rules | Optimizer theory and repeated settings to Appendix 11.1 |
| Sections 5.3–5.4 | Controlled comparisons, attributed QFL equation, assignment versus evaluation, output-head principles | Detailed fusion recipes to Appendix 11.3 and mechanisms to companion research notes |
| Section 6 | Required ideal-coordinate numerical check and its recognition limitation | Explicitly identifies the heatmap model as an unselected alternative |
| Section 7 | All six tables and decisive favourable/adverse outcomes | AP50 aside, repeated metric prose and long failed-alternative narratives |
| Section 7.4 | Completed fresh background-mixture result | Replaces stale pending-training description |
| Discussion and conclusion | Annotation dependence, repeated development use, experiment pairing, partial-front failure and physical-positioning limits | Repetition and general literature asides |
| Appendices | Reproduction settings, reference inventories/adverse Table 6 and exact comparison rules | Detailed provenance stays outside the manuscript |

The revision does not imply that a model score is a calibrated probability, that unknown corners can be guessed, that all fronts have two measurable corners, or that correct image coordinates establish physical robotic accuracy.

## Citation decisions

Retained citations have unchanged bibliographic metadata and appear in first-use order. Borrowed algorithms and distinctive research ideas remain attributed. Project-specific thresholds, definitions, annotation counts and measured outcomes are explained through the methods and their own tables.

| Previous number | New number | Retained purpose |
| --- | --- | --- |
| 1 | 1 | YOLO full-image detection principle |
| 2 | 2 | Supplied YOLO26 model family and pose capability |
| 3 | 3 | Disagreement-directed annotation review, with manual adaptation stated |
| 4 | 4 | Sensitivity to uncertain evaluation boxes |
| 5 | 5 | Detection-error decomposition, distinguished from the project's own counts |
| 6 | 6 | QFL objective and Equation 4 |
| 7 | 7 | Dual-assignment head design principle |
| 10 | 8 | Original/reflected heatmap averaging, explicitly adapted to associated coordinates |
| 14 | 9 | Coordinate voting, adapted to a simpler equal pair average |

The calibration, AdamW-theory, general TTA-aggregation, TOOD, WBF and benchmark-variance discussions were removed with their associated literature claims. The revision does not remove attribution while keeping those claims. AdamW remains a named reproduction setting. Native assignment details are properties of the pinned implementation, not conclusions attributed to TOOD. The exact software-specific quality formula remains in the research evidence. WBF was not the implemented pair-average rule.

## Scientific and execution scope

All numerical table cells, all four equations and the target figure agree with the immediate preceding manuscript. The supplied model remains distinct from a freshly trained control. The 654-front and corrected 658-front references are alternative annotations of the same twenty photographs. Table 6 retains the adverse supplied/fixed-reference rankings. The wording retains the original QFL ten-pixel loss, label-study duplicate increase, fusion failures and seed-dependent reversals.

The only new completed-training result added to the manuscript is the already returned and verified PR168 pair. Under the corrected reference and fixed cutoff, its fresh QFL control gives 24 misses, one duplicate and 27 other extras, while the half-BCE/QFL candidate gives 33, zero and twenty. All nine new losses retain eligible top300 geometry below the cutoff. This pair is distinct from the earlier checkpoints in Table 4. The retrospective lower-cutoff curve remains in the [full return audit](research-r94-return-misses.md).

The [new current-assignment diagnostic](research-returned-assignments-r96.md) stays outside the manuscript. It observes existing returned checkpoints rather than training another model. It records its stopped preliminary check, numerical differences from saved T4 outputs and bounded final-selection agreement. The R95 exponent-one training result is pending. Its notebook, executable source and protocol remain unchanged, and no model or application rule is promoted.

## Delivery and reader checks

The [delivery validation](report-validation-fyp-i.json) binds the current Markdown, bibliography, Word document, stable contents page map and individual full-resolution reviews of all seventeen pages. The four equations remain editable Office Math objects and pass the existing equation-layout checker. Intermediate rendering exposed two nearly empty spillover pages. Small prose reductions removed those spillovers without shrinking the type or changing measurements.

Readability and citation reviews checked whether a new reader can identify the physical target, required outputs, selected method, reason for reflection, evaluation rules, experimental alternatives and main limits. These are editorial checks, not a measured comprehension study with independent novice readers.

The exact preceding source, bibliography, requirements, evidence map and validation are preserved in `history/*-r94.*`. Repository scientific files and all R95 run entry points are preserved. The earlier R94 report validator remains available for its historical edition.

# R100 completed-return and failure-property editorial audit

Updated 1 December 2026, Asia/Hong_Kong.

## Outcome

The revised [report](report.md) is substantively consistent with the completed PR175 return and the new case-profile evidence. The historical QFL one-to-one method, its operating rules and the main comparison remain unchanged. The return supplies another measured trade-off, not an improved replacement model. Detailed optimizer and visual records remain in companion notes, keeping the manuscript focused.

The [substantive-review receipt](evidence/report-r100/substantive-review.json) binds this review to the exact report, guide files and evidence hashes. It is a source-and-evidence check. Word pagination, equation rendering and page inspection belong to the separate [delivery validation](report-validation-fyp-i.json) for the artifact and source identified there.

## Claims checked

| Report location | Evidence and interpretation |
| --- | --- |
| Section 5.3, fresh training repetition | The [independent return audit](evidence/optimizer-return-r100/audit-summary.json) reproduces 24 misses / 1 duplicate / 27 other extras for the fresh reference and 29 / 0 / 23 for the candidate. There are 5 lost fronts and no gains. Every loss retains an eligible top-300 box below 0.25. The reference's duplicate owner, `new_000010/R033`, itself becomes missed. Both arms also miss `new_000053/R002`, a complete-corner front detected by the historical main candidate. |
| Section 5.3, comparison boundaries | The historical main 21 / 1 / 27, R95 control 21 / 1 / 28 and fresh R98 control 24 / 1 / 27 are distinct checkpoints. The earlier R95 cutoff sweep remains explicitly attached to that earlier pair. It is not claimed as a PR175 threshold experiment. |
| Section 5.4, descriptive size check | The [geometry cases](evidence/failure-profile-r100/cases.json.gz) independently give 64 partial fronts above a 16-pixel short side, with 14 misses. All 14 are score-gated. The unchanged main benchmark still contains all 658 fronts, 21 misses and all 583 complete-corner detections. The size slice neither excludes small fronts nor measures their information sufficiency. |
| Section 6.2, actual update finding | The [raw-capture direction summary](evidence/optimizer-return-r100/observed-update-directions.json) has 18 selected training observations. Sixteen individual foreground terms request an increase, and 9 of those have a negative actual fixed-feature classifier logit change. The manuscript states the discrepancy and its fixed-feature limit without assigning later development misses to particular updates. |
| Section 6.2, physical image interpretation | The [original-image review](evidence/visual-profile-r100/visual-review.md) and [selected-case sheet](evidence/visual-profile-r100/figures/selected-01.png) support separating enclosing rectangle area from visible target material. The R032/R013/R014 comparison includes gripper pixels and exposed cassette fragments. It is qualitative evidence, not an occlusion-fraction measurement or a blinded causal study. |
| Appendix 9.1, runtime | The completed instrumented repetition used a T4. The earlier exponent-one pair used an L4. This addition records reproduction context without turning cross-run totals into a controlled hardware comparison. |

The actual-update observation differs from the earlier reduced-resolution CPU-prefix example. All 6 ordinary-gradient/actual-step sign reversals in the selected full-run captures are downward-to-upward, with zero reverse cases. The guide and research note preserve this distinction. Nine selected training targets observed in two arms are not the five lost development fronts, and two evolved trajectories do not establish the same-state causal effect of changing the loss.

## Preservation and guide status

Compared with the archived [R99 manuscript](history/report-r99.md), both numerical tables, all 4 equation expressions, the main method, the abstract, the conclusions, the bibliography text and the supplied acknowledgements are unchanged. Substantive manuscript edits are confined to Sections 5.3, 5.4 and 6.2 plus the short runtime clarification in Appendix 9.1. A semicolon introduced in that clarification was identified during review and replaced with a full stop. No factual correction to the three requested sections was needed.

The five current thesis guides now mark the full-resolution resource trial, both 30-epoch arms and evaluation as completed in PR175. The unchanged source-pinned notebook is optional reproduction, with no rerun required. Original R98 preparation documents receive only a dated completion pointer above their preserved text. Publication-authorization wording remains unchanged, and no new publication, merge or application-default change is asserted by this audit.

The new [failure-property note](research-failure-properties-r100.md) links the geometry, image review and separate retrospective probes. Their findings use the existing 20 development photographs. They do not establish independent-capture performance, annotation repeatability, a universal data-scarcity explanation or physical positioning accuracy.

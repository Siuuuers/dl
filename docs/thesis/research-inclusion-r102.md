# R102: small-front inclusion and reference-only comparisons

Completed directed review and frozen-output analysis, 1 December 2026. The exported R102 reference contains three boundary corrections and **no deletions**. It retains **658 fronts, 583 complete-corner fronts and 1224 known corners on the same 20 development photographs**. Model predictions, training labels and the Word manuscript are unchanged.

**R103 clarification, later on 1 December:** the user withdrew `new_000010/R036` as a mistyped identifier. No substitute row is selected and no follow-up is required for that identifier. The original R102 ledgers and PDF remain historical records of the then-unresolved request. This clarification changes no annotation or experiment result. See the [record](evidence/initialization-context-r103/user-clarification.json) and [subsequent initialization/context investigation](research-initialization-context-r103.md).

## Inclusion decisions

The [original-image review](evidence/annotation-inclusion-r102/inclusion-review.md) applies the existing [visible-front definition](../annotation-definition.md). Small size, clipping, unavailable corners and a detector miss do not establish that an identifiable front is a false label. Conversely, a confirmed non-front or redundant annotation should not be retained merely because it is historical. No confirmed non-front or duplicate reference was established in this directed pass.

| Requested row | Image-supported judgment | Decision |
| --- | --- | --- |
| `new_000008/R001` | The top strip has its own lower contour and rounded right termination. | Keep the identifiable clipped front. |
| `new_000053/R022` | The top wedge has a slanted lower contour and a left termination, distinct from the band below. | Keep the identifiable clipped front. |
| `new_000055/R023` | The top strip has a sloping lower edge against the rack and a visible left termination. | Keep the identifiable clipped front. |
| `new_000010/R034` | A lower band is plausible, but weak contrast, the frame edge and thumb leave its separate-front ownership uncertain. | Retain the existing row pending adjudication. Do not certify it as background or a duplicate. |

The review is agent-assisted and directed at known cases, not an independent blinded human study or a prevalence estimate. Original pixels were inspected before the current prediction geometry was opened, but the project context and prior case selection were already known. The [review ledger](evidence/annotation-inclusion-r102/inclusion-review.json) preserves raw observations, crop geometry, hashes and uncertainty.

At the time of R102, `new_000010/R036` was an identifier question because R101 has 34 image-10 reference rows. P036/A10648, associated with R032 in the gripper gap, was recorded only as a possible interpretation. The subsequent user clarification closes the request as a typo without accepting that substitution. R032 remains unchanged.

A14606 is fresh-reference prediction P035, with zero height at y = 720. Its x-span lies inside the span of R034, so “R034” and “the A14606 region” are the same reviewed neighbourhood, not two reference rows to delete. Prediction validity and physical front ownership remain separate questions.

## Why the inclusion history matters

The [R38 record](../front-review-r38.md) described five user-directed exclusions as case-specific scope changes, not a minimum-size rule or proof of background. The [R65 review](annotation-review-r65.md) preserved those historical exceptions while explaining that an unmatched prediction need not depict background. The [R67 review](partial-inclusion-r67.md) later restored four identifiable partial fronts, increasing 654 references to 658 without changing training.

Two restored identities are questioned again: current R034 in image 10 is old R37 row 30, and current R022 in image 53 is old R37 row 1. R67 judged the lower band and top wedge to be distinct fronts. The present R034 judgment is more cautious, but does not prove that earlier inclusion was wrong. Preserve both assessments for adjudication rather than choosing between them by model score.

## Evaluation deletion is not training cleanup

These photographs belong to the development split. Removing their evaluation rows cannot change completed model weights. It changes membership, matching and denominators. A missed target can disappear from the miss count without becoming detected, while deleting a matched target can create an unmatched output. Whole-image rematching is required because neighbouring assignments may interact.

Training omission is different. SparseDet explains how unannotated foreground can receive negative classification supervision [1]. That supports a risk mechanism for omitted **training** objects, not a finding that these development rows contaminated learning. A spurious training positive can create the opposite error. Identify the suspected error precisely—omitted positive, spurious positive, wrong extent or uncertain landmark—before claiming a training benefit from deletion.

The project supports unavailable keypoints as `0 0 0`, but has no per-instance ignore state. Removing a box does not mean “do not learn or score this region.” CityPersons illustrates an explicitly implemented alternative that avoids sampling ignored regions during training [2]. Its machinery and pedestrian thresholds are not inherited by this cassette parser. For new training data, unresolved photographs need adjudication or a recorded quarantine. This review neither introduces ignore handling nor changes the training split.

## Three boundary corrections and their measured effect

The [R102 manifest](../../data/reviews/fronts-2026-12-01-r102/manifest.json) records only these original-pixel changes. All unmarked coordinates and corner flags remain fixed.

| Reference | Boundary | R101 | R102 |
| --- | --- | ---: | ---: |
| `new_000010/R030` | Right edge | 511 | 493 |
| `new_000011/R059` | Left edge | 778 | 786 |
| `new_000056/R015` | Right edge | 480 | 473 |

All eight saved output sets first reproduced their R101 measurements and per-image results exactly. The [R102 replay](evidence/annotation-inclusion-r102/summary.json) performs zero model forwards and zero training updates. Its only nominal outcome change is the supplied detector: **37 misses / 5 duplicates / 55 other extras under R101 becomes 38 / 5 / 56 under R102**. Its existing image-56 P021 no longer matches R015. The adverse consequence is retained.

The other seven output sets retain their R101 counts and assignments. In particular, the historical main QFL remains **20 / 1 / 26**, and the fresh one-to-one reference and candidate remain **23 / 1 / 26** and **29 / 0 / 23**, all under R102. Every five- and ten-pixel complete-pair count is unchanged by these three box edits. None of these results demonstrates improved learning.

The [boundary sensitivity check](evidence/annotation-inclusion-r102/sensitivity.json) tests each changed side at its nominal coordinate and at ±2 pixels: 9 image/reference positions and 72 image/model replays. All count vectors and match identities agree with the nominal R102 result across that grid. This checks discrete coordinate-transfer sensitivity, not human repeatability, a confidence interval or every continuous position between the samples.

## Completed deletion counterfactuals

The [exclusion sweep](evidence/annotation-inclusion-r102/exclusion-scenarios.json) evaluates all 16 subsets of the four resolved requested rows against unchanged predictions, starting from R102. R036 is excluded from the sweep as unresolved, and the A14606 neighbourhood is not counted twice. No deletion scenario is exported as labels.

For the historical main QFL, the extremes are:

| Scored reference population | Fronts | Matches | Misses | Duplicates | Other extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| R102, no deletions | 658 | 638 | 20 | 1 | 26 |
| R102 counterfactual, all four removed | 654 | 637 | 17 | 1 | 27 |

The three top fragments were missed, so deleting them removes three targets from the miss count. R034 was matched, so deleting it removes a match and turns its existing output into an other extra. Predictions have neither improved nor disappeared. The all-four scenario has 1221 known corners and the same 583 complete pairs.

For **every output set**, outcomes on the common 654 retained references are identical across all 16 scenarios, with no retained-target assignment change. This directly identifies a population effect. The lower miss count is not recovery on retained fronts and does not justify deletion. The complete ledger retains all eight output sets and every removed-row/category transition.

## Separate prediction-validity probe

The [positive-area probe](evidence/annotation-inclusion-r102/positive-area-probe.json) rejects only final boxes with nonpositive area, leaving R102 labels fixed. It removes A14606 from the fresh one-to-one reference, changing **23 / 1 / 26 to 23 / 1 / 25**. It also removes one zero-height image-57 output from each fresh one-to-many branch, changing **21 / 0 / 43 to 21 / 0 / 42** and **22 / 0 / 43 to 22 / 0 / 42**. The other five output sets are unchanged. All matched identities and corner outcomes survive.

This is a small output-validity cleanup, not a recovered cassette or evidence about R034 ownership. It is recorded separately and has not changed the application's default.

## Dense-output diagnosis and next step

The [cached dense-output diagnostic](evidence/annotation-inclusion-r102/dense-stage-diagnostic.json) finds eligible top-300 boxes for all three changed fronts in both fresh one-to-one checkpoints, but each fails the strict score-above-0.25 gate. Under R102, the reference's best eligible scores for R030, R059 and R015 are approximately 0.040, 0.136 and 0.248, compared with the candidate's 0.032, 0.094 and 0.149. R030's reference score was 0.190 under R101 because a different prediction satisfied the older extent. Individual predictions and their scores did not change. The corrected boundary changed which boxes were eligible.

This trace describes the current exclusion stage, not its training cause. Historical main-QFL dense outputs are unavailable, so its stages are not reconstructed. The next narrow step is consistent visible-extent supervision, after review of analogous training scenes and matched controls, rather than deleting supported difficult positives. No new score threshold is adopted. Preserve the R034 adjudication question and hold the evaluation reference fixed in any later training comparison. The R036 question was subsequently closed as described above. Neither the replay nor this trace establishes training-data shortage, historical training harm or independent-capture accuracy.

The tiny `new_000053/R022` case also illustrates the limits of a first-rejection label. Both fresh models have two geometrically eligible raw boxes outside the top-300 pool, but their best eligible scores are only about 0.0000041 and 0.0000031. Neither reaches the fixed 0.25 gate. Expanding the pool alone therefore cannot recover this case under the unchanged score rule. This is a saved-output observation, not proof that training lacks examples of the object.

## References

[1] S. Suri, S. Rambhatla, R. Chellappa and A. Shrivastava, “SparseDet: Improving sparsely annotated object detection with pseudo-positive mining,” *ICCV*, 2023, doi: 10.1109/ICCV51070.2023.00623. [Primary paper, Figure 1 and introduction](https://openaccess.thecvf.com/content/ICCV2023/papers/Suri_SparseDet_Improving_Sparsely_Annotated_Object_Detection_with_Pseudo-positive_Mining_ICCV_2023_paper.pdf#page=1). Its omitted-foreground mechanism is relevant, but its method and benchmark gains are not cassette results. It is already cited in the [R67 research basis](research-partial-inclusion-r67.md).

[2] S. Zhang, R. Benenson and B. Schiele, “CityPersons: A diverse dataset for pedestrian detection,” *CVPR*, 2017, pp. 3213–3221. [Primary paper, ignore-region handling in Section 2](https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhang_CityPersons_A_Diverse_CVPR_2017_paper.pdf#page=3). Its explicit treatment illustrates why deletion and ignore are different operations, without transferring its target or reported gains to this project.

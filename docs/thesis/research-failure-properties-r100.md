# Physical and visual properties of missed embedding cassette fronts

1 December 2026, Asia/Hong_Kong.

## R101 addendum: 1 December 2026

Subsequent user-marked boundary review identifies a narrower visible front for `new_000010/R032`. The interpretation below that its old wide rectangle encloses disconnected visible material of the same cassette is withdrawn. The original R73-reference measurements remain frozen historical results; they do not establish that physical ownership. In particular, the old width, geometry-neighbour count and description of anchor 10648 as a fragment-only extent error must be read as dependent on that old reference. The [R101 annotation review](research-annotation-targets-r101.md) records the correction, its provenance and a separate replay of unchanged predictions. The general rule that a box may span an occluder between genuinely visible pieces remains valid, but R032 should no longer be used as evidence of that case.

## Decision and scope

The useful next distinction is between **visible cassette evidence, predicted box extent, and output score**. Small boxes contribute to the errors, but they do not explain all misses. A large box can enclose a gripper and disconnected visible fragments, while a complete-corner front can have an accurate low-scoring prediction. Those are different problems and should not receive the same proposed remedy.

The [PR175 audit](research-r98-return-r100.md) verifies a fresh paired experiment. Its exponent-one background candidate loses five fronts and gains none: 24 misses / 1 duplicate / 27 other extras becomes 29 / 0 / 23. Its only duplicate disappears together with the owner cassette. This result does not justify replacing the historical main QFL candidate, whose separately recorded result remains 21 / 1 / 27. The fresh repetition and the historical main model must not be conflated.

This note extends the [R78 size and encoded-brightness analysis](evidence/size-brightness-r78/findings.md), which already profiled all 658 fronts and examined within-photograph comparisons. The current additions join the main candidate and returned R98 checkpoints to their exact exclusion stages, check training geometry coverage, review the physical image context, and perform two bounded output probes. No new training or inference was performed in this analysis. It uses the same development photographs, not an independent test.

## What remains after separating the thin fronts

The [historical geometry profile](evidence/failure-profile-r100/README.md) gives:

| Partial-front group | Historical main QFL | Fresh R98 reference | Fresh R98 candidate |
| --- | ---: | ---: | ---: |
| All 75 partial fronts detected | 54/75 (72.0%) | 52/75 (69.3%) | 47/75 (62.7%) |
| Shorter box side at most 16 px | 4/11 (36.4%) | 4/11 (36.4%) | 4/11 (36.4%) |
| Shorter box side above 16 px | 50/64 (78.1%) | 48/64 (75.0%) | 43/64 (67.2%) |

All 14 historical misses in the last row are score-gate failures. All five newly lost fronts in PR175 also belong to that row. The 16-pixel cut is a descriptive sensitivity check; it neither declares the thinner cases impossible nor removes them from the primary denominator. Continuous dimensions remain in the records because small annotation rounding differences can move a case across such a cut.

The historical miss area has median 874 square pixels, compared with 1792 for detected partial fronts. Yet there are detected partial fronts with area about 336 and missed fronts with area 4608. Size is associated with difficulty in this cohort but is not a sufficient decision rule. Zero-known-corner and one-known-corner recall are also similar in the main candidate, at 13/18 and 41/57. Corner count does not measure the arrangement or amount of remaining visible material.

The [fresh profile](evidence/visual-profile-r100/README.md) traces the reference's 24 misses to 19 score failures, 2 eligible boxes outside top 300, 2 geometry failures and 1 suppression failure. The candidate adds five score failures. The two outside-cap cases have best compatible raw scores below 0.00023 in both arms. Even an unlimited candidate cap would leave them below 0.25. These are valid first-exclusion labels, not evidence that increasing the cap would solve them.

## Physical observations that change the interpretation

The [visual review](evidence/visual-profile-r100/visual-review.md) records case-level observations from original pixels. Its labels remain provisional. The [selected crops](evidence/visual-profile-r100/figures/selected-01.png) and [further cases](evidence/visual-profile-r100/figures/selected-02.png) preserve the original pixel axes and show the annotation and cached predictions.

**A large reference rectangle can contain little connected cassette material.** In `new_000010/R032`, the 128 by 36 pixel reference spans a broad pale gripper region and separated visible cassette fragments. A rectangle enclosing the visible parts necessarily includes some occluder pixels. This does not by itself invalidate the annotation. It means area, mean brightness and texture inside that rectangle are imperfect measures of the target evidence. The same photograph contains wider, similarly shallow zero-corner fronts R013 and R014 with different visible-boundary arrangements. R013 remains detected in both fresh arms; R014 is one of the candidate's new losses.

**Frame truncation is different from foreground occlusion.** `new_000008/R033` and R034 meet the right image boundary. Their annotated visible parts are about 50 by 45.6 and 66 by 41 pixels. The unavailable right side lies outside the photograph. `new_000008/R001` is instead an approximately 217.5 by 10 pixel strip at the top image edge. Width alone makes this strip seem large despite the few vertical pixels and limited boundary context. A gripper, a hand and a frame boundary are not interchangeable visibility conditions.

**A front with two known corners can still fail by score.** Fresh reference and candidate both miss `new_000053/R002`, about 110.7 by 46 pixels. Their best eligible top-300 predictions have IoU 0.912 and 0.936 but scores 0.200 and 0.086. This directly contradicts an explanation based only on absent corners or tiny boxes. Image inspection does not establish its camera distance, optical blur mechanism, exposure or physical contrast; these quantities have not been measured.

**A small patch can be a suppression problem instead of a low-score problem.** Both fresh arms have an above-cutoff eligible box for `new_000009/R056`, about 15 by 14 pixels, but a higher-scoring less accurate box suppresses it. This mechanism deserves a ranking investigation even though most other misses would be unaffected by NMS.

The visible cases suggest a useful future review vocabulary: frame-truncated front, thin visible strip, gripper-occluded front, hand-occluded front, disconnected visible fragments, and ambiguous front extent. These attributes can overlap. They should be marked from images before examining success labels when practical, with uncertainty and disagreements retained. No percentage of occlusion, hidden corner or segmentation mask is invented here.

## What the unmatched outputs represent

An unmatched output is a scoring outcome. It is not automatically pure background. Against the fixed reference, a misplaced box can fail to match and leave the actual front missed at the same time.

For the historical main candidate, 24 of 27 other extras have positive overlap with a reference; 22 associate most strongly with partial fronts. Fourteen of those 22 are more than 1.5 times their associated reference width. In the fresh reference, 23 of 27 other extras overlap a reference, including 21 partial-front associations; 14 of those 21 exceed the same width ratio. The candidate gives 21 of 23 overlapping extras, including 19 partial associations, with 13 of those 19 exceeding the width ratio. This repeats the earlier R78 observation of horizontal overextension on newer outputs; it is not a new universal explanation.

Extent errors also go in the other direction. Fresh reference anchor 10648 in `new_000010` concentrates on a small exposed fragment near R032. Its width is about 0.29 of R032's reference width and its greatest reference IoU is 0.182. A rule that simply shrinks wide boxes would not address this example. The visual review also identifies outputs spanning gripper, hand or adjacent rack/cassette regions, but the greatest-IoU association alone does not establish which physical object generated a prediction.

One fresh reference output has zero height after clipping: `new_000010`, anchor 14606, y1 = y2 = 720. It is correctly counted as an invalid extra in the original protocol. A separate symmetric probe that rejects only nonpositive-area final boxes gives 24/1/26 for the reference and leaves the candidate at 29/0/23. All matched reference/anchor identities and their corner predictions remain unchanged. This is a small output-validity cleanup worth retaining as an explicit engineering option. It does not recover a cassette or solve the positive-area extent errors. The original benchmark and application defaults remain unchanged.

## What the training inventory can and cannot establish

The verified training inventory has 3999 fronts in a 142-photograph set, including 13 empty photographs. It contains 602 partial fronts across 93 photographs: 465 with one known corner and 137 with neither. Partial fronts are 15.1% of training annotations and 11.4% of development annotations. The data therefore contain substantial partial-front supervision by count; it would be incorrect to say that partial fronts are simply absent from training.

Coarse geometry coverage is uneven. A descriptive neighbour shares corner count and border-touch status, with width and height each within a factor of two. Historical missed fronts have between 2 and 267 such training annotations. R032 has 43 across 30 training photographs; `new_000053/R022` has only 2 across 2 photographs. These are coverage clues, not effective sample sizes. Matching box dimensions does not match gripper shape, exposed boundary arrangement, viewpoint, focus, material appearance or capture session. Native training augmentation can also change which material and corners remain visible.

The useful question is therefore: **Do training photographs cover the same visible-boundary patterns as the failures?** It is narrower and more testable than claiming either that all small fronts lack data or that 602 partial annotations guarantee adequate coverage. A targeted training review can use the failure categories without selecting new evaluation photographs according to a model's errors.

## What the literature supports

Hoiem, Chodpathumwan and Dai's *Diagnosing Error in Object Detectors* studies factors including size, aspect ratio, occlusion, truncation and visible parts [1]. It supports comparing failures with detected controls instead of inspecting only mistakes. Its benchmark-specific effect sizes do not transfer to cassette photographs.

TIDE separates detection error mechanisms and evaluates what correcting one type could change [2]. Here the fixed-threshold stage traces and per-front identities serve a related diagnostic purpose, but they are not the full TIDE AP decomposition. The duplicate-owner loss illustrates why aggregate counts need identity checks.

SNIP shows that detector behaviour depends on the scale at which an object is presented to the network [3]. An enlarged rendering adds no new camera observation, yet can change the network representation. That distinction is useful; it does not justify repeating a general scale sweep after the project's previous adverse crop and scale results.

IoU-Net studies the mismatch between classification score and localization quality, including bad ordering in NMS [4]. The current annotation-informed ordering probe directly checks that mechanism: reference 24/1/27 becomes 23/2/27 and candidate 29/0/23 becomes 28/0/23. Only R056 is recovered, and the reference incurs an additional duplicate. Human references supply the ordering, so this is not a deployable quality estimator or a guarantee that learned ranking will reproduce the gain.

The NWD preprint explains how tiny boxes can be sensitive to small localization shifts [5]. For equal boxes of height h with only a vertical displacement d less than h, direct geometry gives IoU = (h - d) / (h + d). A hypothetical one-pixel displacement yields 0.818 at h = 10, 0.600 at h = 4 and 0.333 at h = 2. This explains short-side sensitivity without declaring a physical detectability threshold. The paper's assignment explanation must not be assumed here: existing project audits have already found native positive assignments for the examined low-score failures. Changing the evaluation metric would also change the success definition rather than demonstrate recovery under the current one.

## Next work in order of value

First, preserve the current detector and fixed primary evaluation while reviewing **visible support and boundary identity** on the failure cases and detected controls. Distinguish a wide box containing disconnected fragments from a wide continuous visible front. Record whether the bounding rectangle is supported by actual cassette extrema and whether an apparent boundary belongs to the cassette, gripper, hand or rack. Ambiguous annotations should be adjudicated and any changed reference version reported separately, never silently corrected according to one model's output.

Second, use those reviewed attributes to check training coverage and, if possible, obtain additional independently captured examples of the deficient appearance conditions. Count independent photographs or sessions as well as object rows. A controlled resampling or data-enrichment experiment becomes justified only after a concrete coverage gap is established; simple duplication does not create new visual information. Preserve complete-front performance, the existing detected partial fronts, misses, duplicates, other extras and corner outcomes in its paired evaluation.

Third, keep quality ordering and visible-front extent as a narrow model hypothesis. In the selected suppression case a quality-aware ordering could help; the cached probe shows its limited reach. A learned score should be judged against visible-front box overlap independently of corner agreement. Any new box-quality objective should be compared as one controlled change with fixed inference on the current development set. Generalization should then be assessed on independent captures when available. The current evidence does not justify replacing the architecture or adding several losses simultaneously.

The completed R98 optimizer observations make a further scope correction. In 9 of 16 selected observations where the positive's own foreground derivative requests an increase, the actual fixed-feature classifier update decreases the logit. But all six ordinary-gradient/actual-update sign reversals go from downward to upward; none repeats the earlier CPU upward-to-downward pattern. Candidate changes are lower in five paired selections and higher in four. The [return note](research-r98-return-r100.md) therefore motivates measuring real updates without claiming a uniform harmful optimizer effect or a causal reconstruction of the five development losses.

Generic crop enlargement, global brightness changes, selective intensity enhancement and stricter NMS have already produced adverse trade-offs in [R53](r53-results.md), [R71](research-crop-context-r71.md), [R78](intensity-probe-r78.md), [R81](research-local-enhancement-r81.md) and [R99](research-suppression-probe-r99.md). Repeating them without a newly specified case mechanism would add experiments without resolving the main uncertainty. The present work narrows that uncertainty to the visual evidence available for a front, the extent the label requires, and how the learned score treats the resulting features.

## References

[1] D. Hoiem, Y. Chodpathumwan and Q. Dai, “Diagnosing Error in Object Detectors,” ECCV 2012, pp. 340–353, doi: 10.1007/978-3-642-33712-3_25. [Author PDF](https://dhoiem.web.engr.illinois.edu/publications/eccv2012_detanalysis_derek.pdf).

[2] D. Bolya, S. Foley, J. Hays and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” ECCV 2020, pp. 558–573, doi: 10.1007/978-3-030-58580-8_33. [Proceedings PDF](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf).

[3] B. Singh and L. S. Davis, “An Analysis of Scale Invariance in Object Detection – SNIP,” CVPR 2018, pp. 3578–3587, doi: 10.1109/CVPR.2018.00377. [Author preprint](https://arxiv.org/pdf/1711.08189).

[4] B. Jiang, R. Luo, J. Mao, T. Xiao and Y. Jiang, “Acquisition of Localization Confidence for Accurate Object Detection,” ECCV 2018, pp. 784–799, doi: 10.1007/978-3-030-01264-9_48. [Proceedings PDF](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Borui_Jiang_Acquisition_of_Localization_ECCV_2018_paper.pdf).

[5] J. Wang, C. Xu, W. Yang and L. Yu, “A Normalized Gaussian Wasserstein Distance for Tiny Object Detection,” arXiv:2110.13389v2, 14 June 2022. [Preprint](https://arxiv.org/pdf/2110.13389).

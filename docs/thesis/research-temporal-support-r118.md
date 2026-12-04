# Remaining misses, proposal ordering and neighboring-image evidence

4 December 2026, Asia/Hong_Kong. Retrospective saved-output reconstruction and a separately frozen exploratory image-registration audit. No model load, detector forward, backward pass or training update.

## 1. Decision and recovery status

Retain the corrected-label candidate as the diagnostic baseline, with the current QFL method and score cutoff above 0.25. Its current development result remains **10 misses / 0 duplicate extras / 15 other extras** on 666 annotated fronts. The new comparison does not identify a better operating setting. It establishes which misses a lower cutoff can recover, which proposals suppress useful alternatives, and why this fixed global affine audit does not establish local temporal support at the remaining fragments.

The last reachable published continuation was [PR #195](https://github.com/Siuuuers/dl/pull/195), whose head was `6cd1984df0aff3c1e5c217c109bd37e8a92f2601`. The later thin-TRAIN arrays and temporal-policy package mentioned in the interrupted conversation were not found in the accessible repository, surviving workspace or available file search. Their reported outcomes are not promoted into completed evidence here. In particular, this continuation does not reconstruct or validate the earlier claim that tested history rules recovered no fronts.

The published [R113 return in PR #191](https://github.com/Siuuuers/dl/pull/191) was recovered from its six Git wrappers. The reconstructed archive matches SHA256 `4058794c17ac7fc75cdc23bf2b5d3051fb0c9fa849c22de8da896de21d2c14d1`, and all 506 inventoried files pass their hashes. All twenty original development PNGs also match the R117 membership inventory. These inputs support the new work without another detector run. The [evidence index](evidence/temporal-support-r118/README.md) identifies every input, output and review.

The 0.10 comparison is explicitly retrospective. The earlier conversational count was known before this reconstruction. It was neither an unseen hypothesis nor an acceptance gate. The neighboring-image protocol and source were frozen before its first registration outcome. Both studies use already inspected development material with confirmed source-recording overlap, as documented in [R117](research-recording-validation-r117.md).

## 2. Fixed cutoff comparison and the six invalid outputs

The saved candidate one2one predictions are evaluated against the unchanged R116 reference: 20 photographs, 666 fronts, 1226 known corners and 583 complete-corner fronts. The two conditions preserve the native top-300 pool and order, float32 inverse letterboxing, image clipping, post-clipping suppression, matching policy and corner evaluation. Only the strict score cutoff changes from greater than 0.25 to greater than 0.10. Suppression still requires mutual prediction IoU greater than 0.50, while reference eligibility uses IoU at least 0.50. These are different comparisons.

| Saved-output condition | Outputs | Matched fronts | Misses | Duplicate extras | Other extras | Invalid outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing pipeline, score > 0.25 | 671 | 656 | 10 | 0 | 15 | 0 |
| Same pipeline, score > 0.10 | 800 | 662 | 4 | 7 | 131 | 6 |
| Separate accounting after excluding the six zero-area outputs at 0.10 | 794 | 662 | 4 | 7 | 125 | 0 |

The last row is an explicitly labeled validity variant, not the unchanged pipeline. Invalid boxes survive the existing replay after clipping and count as other extras. Their removal explains a numerical difference of six from the earlier conversational value of 125 other extras. The unavailable earlier source prevents a claim about exactly how that earlier implementation handled them.

The lower cutoff recovers six fronts and loses none. It adds **123 extra outputs**, including the six invalid boxes. Even after their exclusion, there are **117 additional valid extra outputs for six recovered fronts**. Two outputs occur on empty images, compared with none at the existing cutoff. This is a substantial recall/extra-output tradeoff, not evidence for adopting 0.10.

All 583 complete fronts remain matched, and their complete case records are identical between these two conditions. Complete-pair success remains 570/583 within 5 pixels and 583/583 within 10 pixels. Returned known endpoints increase from 1213 to 1218, out of 1226. Corner availability and conditional error must remain separate: additional available endpoints do not imply improved localization for endpoints already returned.

The [full summary](evidence/temporal-support-r118/cutoff/summary.json) and compressed details retain every image, reference, prediction, suppression owner and extra identity. An independent scalar reconstruction compares both conditions across all 40 condition/image sets and 1332 reference case records. All discrete decisions and native/final prediction records agree exactly. Across 68,902 numeric comparisons, the largest absolute difference is 4.44 × 10⁻¹⁶, below the established 10⁻¹² tolerance. See the [independent receipt](evidence/temporal-support-r118/review/crossimplementation-receipt.json).

## 3. The ten misses require different explanations

The baseline has eight score-gated misses, one suppression-linked miss and one case without a geometrically eligible dense box. All ten have fewer than two annotated corners. That label grouping alone does not establish a particular occlusion fraction, insufficient training coverage or an imaging cause.

The table uses the highest-scoring dense proposal whose clipped box meets reference IoU 0.50. It does not call that proposal the native training positive. Every score, anchor and geometry is retained in the [case ledger](evidence/temporal-support-r118/cutoff/miss-cases.json).

| Image / reference | Known corners | Highest eligible score | Its reference IoU | Baseline first failure | Result at 0.10 |
| --- | ---: | ---: | ---: | --- | --- |
| 8 / R001 | 1 | 0.355513 | 0.545346 | Suppression | Still suppressed |
| 8 / R007 | 1 | 0.160821 | 0.712864 | Score | Recovered |
| 8 / R033 | 1 | 0.130620 | 0.666435 | Score | Recovered |
| 11 / R055 | 1 | 0.228198 | 0.518224 | Score | Recovered |
| 53 / R022 | 1 | 0.001968 | 0.645256 | Score | Still below cutoff |
| 58 / R019 | 0 | 0.102059 | 0.741241 | Score | Recovered |
| 58 / R020 | 0 | 0.168612 | 0.512783 | Score | Passes score, then suppressed |
| 86 / R057 | 1 | 0.232288 | 0.626032 | Score | Recovered |
| 87 / R048 | 1 | 0.214088 | 0.909642 | Score | Recovered |
| 88 / R057 | 1 | None | None | No eligible geometry | Still no eligible geometry |

For **image 58 R020**, useful proposal A9687 has score 0.168612 and reference IoU 0.512783. At 0.10 it is suppressed by A9527, whose score is 0.238139 and reference IoU is 0.455617. Their mutual IoU is 0.776574. Thus the first observed failure changes with the cutoff: score gating initially conceals a second problem in candidate ordering and suppression. The suppressor fails this reference-matching rule. Its physical-object identity is not established merely by that failure. R020 has zero known corners, so requiring two visible corners would exclude the target rather than solve it.

For **image 8 R001**, A239 already passes 0.25 but loses to A14759. Their scores are 0.355513 and 0.413813, reference IoUs are 0.545346 and 0.468026, and mutual IoU is 0.791419. Lowering the cutoff also admits A238, with better reference IoU 0.764116 but score 0.168233. It is suppressed by the same retained proposal. An acceptable box existing somewhere in the dense output does not ensure its final selection.

For **image 53 R022**, the best eligible score is approximately 0.002, far below both tested cutoffs. For **image 88 R057**, the highest dense clipped-box IoU is only 0.464279. Reordering those same boxes or lowering their score threshold cannot itself create a reference-eligible box. These observations motivate separate supervision and geometry questions. They do not identify a new training treatment on their own.

## 4. What the neighboring-image audit measures

The audit retains every baseline miss and both previous/future numeric directions. Seventeen directions have an adjacent image in the selected development collection, while three do not. It neither crosses numeric gaps nor imports TRAIN images. The four available numeric runs are 7–11, 53–59, 86–90 and 146–148. These are availability groups, not verified recording boundaries or capture-time intervals. The user's earlier statement that the `new` images are ordered supports looking at neighbors, but does not establish exact temporal spacing or same-recording membership for every pair.

One fixed full-image registration method is used: ORB features, mutual bidirectional two-neighbor Hamming matching, a 0.75 ratio condition, and full affine RANSAC with a 3-pixel residual threshold. Full parameters, one-thread execution and random seed are retained in the [frozen protocol](evidence/temporal-support-r118/neighbor/protocol.json). There is no foreground mask, so this is image registration, not proven background or camera-motion estimation. All 32 directed adjacent-image fits return a matrix.

Each current visible-front rectangle is projected as a polygon into its available neighbor. The audit records image clipping, local feature support, forward/backward roundtrip error, and the three highest-overlap neighboring references and fixed 0.25 predictions. It reports geometric candidates, not physical identities. The [ten panels](evidence/temporal-support-r118/neighbor/README.md) show annotated and clean original-pixel crops, all intersecting reference IDs, unavailable neighbors and areas outside the image.

| Local evidence descriptor | Result |
| --- | ---: |
| Baseline misses retained | 10 |
| Previous/future case directions retained | 20 |
| Available adjacent DEV directions | 17 |
| Directions with inlier features inside the current target | 0/17 |
| Directions with inliers inside the target expanded by 40 pixels | 1/17 |
| Directions with projected-reference IoU at least 0.50 | 1/17 |
| Directions with projected saved-prediction IoU at least 0.50 | 0/17 |
| Physical identities confirmed by the algorithm | 0 |

Only image 87 R048 toward image 88 has any inlier within the expanded local region: two, with none inside the target itself. At image 58 R020 toward image 59, the global fit has **741 inliers but zero local inliers**, even in the expanded region. A large global consensus does not validate local alignment near the gripper.

The sole reference overlap above 0.50 is image 87 R048 toward previous available image 86 R048. Projected-reference IoU is 0.561127, but the best saved-prediction overlap is 0.487725, there are zero expanded-local inliers, and the median corner roundtrip error is **20.879 pixels**. Other directions have median roundtrip errors of roughly 35–95 pixels. The apparently favorable overlap therefore remains a review candidate, not verified support.

Image 8 R007 projected toward image 7 has only **32.2476%** of its polygon inside the image. The remaining area is unobserved, not evidence of absence. The three unavailable directions are image 11 toward 12, image 53 toward 52 and image 86 toward 85. Those neighbors are unavailable in this selected DEV collection, not proven absent from the source videos.

An independent review recomputes 56 stored polygon overlaps across all seventeen available directions. Maximum IoU discrepancy is 2.39 × 10⁻⁷, consistent with the original float32 contour arithmetic versus the independent float64 calculation. This checks the recorded geometry, not its physical validity. The [scientific review](evidence/temporal-support-r118/review/neighbor-scientific-review.md) states the interpretation limits explicitly.

## 5. Visible extent makes temporal overlap a different problem

The annotation target is the **currently visible front**, including identifiable partial fronts. A front that becomes more occluded can have a smaller visible box even when its physical cassette and the camera transform are known perfectly. A current visible rectangle is therefore not generally a rigid object template that should overlap the neighbor's entire visible rectangle by at least 0.50.

A simple geometric example explains the distinction. If an aligned visible strip is 20 pixels wide and the same-height neighboring visible region is 80 pixels wide, full containment gives IoU 20/80 = 0.25. Correct physical correspondence can coexist with a low box IoU. This example is reasoning about visible regions, not an assertion that any particular pair in the audit has that identity.

Around image 87 R048, the current reference is approximately 44.33 pixels wide, while the ranked previous and future reference candidates are approximately 63 and 80.69 pixels wide. The clean panels show changing occlusion, but physical identity remains unresolved. Reference IDs are local row labels, not tracking IDs. Neither equal row IDs nor a high overlap proves identity across photographs.

Consequently, zero saved-prediction overlaps above 0.50 does **not** prove that useful temporal evidence is absent. Zero local ORB inliers also does not prove that a region has no visual information. The completed experiment shows that this particular global affine procedure fails to establish reliable local same-object support. It is not a temporal detector evaluation and supplies no measured temporal recognition gain.

## 6. What the primary literature contributes

**ByteTrack** associates low-scoring detections with existing tracklets, using continuity to recover detections that a high score threshold discards [1]. That is a plausible mechanism for the six weak current candidates. It still requires useful association evidence and access to those candidates. A tracker receiving only the current final 0.25 outputs cannot recover an alternative already removed before that interface. The paper also discusses large camera motion and low frame rate as difficulties for its association. Its pedestrian benchmark gains do not predict cassette performance.

**BoT-SORT** combines motion and appearance and includes camera-motion compensation through image registration [2]. This motivates checking camera movement rather than assuming a stationary image plane. It does not establish that one affine transform is locally accurate near every occluder or that appearance embeddings can distinguish these similar cassette fragments. Our unmasked fit is a diagnostic, not an implementation or validation of BoT-SORT.

**Generalized Focal Loss** motivates quality-aware classification scores [3]. The project already implements QFL. Its current normalized assignment target, ordinary box IoU, native foreground ownership and final evaluation match are different quantities. A model score of 0.17 is not established to be a calibrated 17% probability that a physical cassette exists. Recommending QFL again would not supply a new treatment. A future ranking intervention would need to demonstrate how the existing TRAIN supervision rewards the desired proposal relative to its competitor.

**TIDE** supports examining detection errors separately rather than reducing diagnosis to one aggregate metric [4]. Here the exact project matching policy and saved proposal identities give the concrete decomposition. These counts are not relabeled as TIDE's own oracle contribution estimates. **Grouped validation** provides the design principle for holding entire verified source groups out of fitting [5]. Exact recording membership and initialization exposure remain unresolved or limiting as described in R117. None of these papers supplies missing physical labels or establishes a cassette-specific gain.

## 7. Smallest useful continuation

The next work should establish whether past observations can help a current visible proposal, before selecting a tracker or training another long run.

1. **Resolve the output contract.** The recommended interpretation is to report current visible detections, allowing earlier frames to support weak current proposals. If an explicitly marked estimate is required while a cassette is fully hidden, that is a different output state and evaluation task. It must not be counted as a current visible detection. The user has been asked which behavior is intended and whether cassettes can move relative to the rack.
2. **Review local correspondence.** Use the complete ten-case panels and retained original images to record same/different/unresolved identity, current visibility and locally supported landmarks. Do not force a physical identity from row numbers, global affine overlap or a missing neighboring label. Keep prior and future evidence separate. Future images can help diagnosis but cannot demonstrate causal recovery at the earlier time.
3. **Audit a potential rule on the whole collection.** A temporal treatment that repairs selected misses can retain false detections or stale objects elsewhere. Include all twenty photographs, their empty cases, duplicate ownership and every already matched front. Sequence boundaries, resets and actual time gaps must be known or explicitly unresolved before choosing persistence limits. The existing missed-case audit is not that full policy test.
4. **Expose weak proposals at the correct stage only if correspondence is usable.** Image 58 shows why a post-suppression tracker may never see the useful alternative. A bounded next policy could use verified past association to choose among existing current proposals before the relevant suppression stage, while retaining current visible geometry. It would need an explicit conflict rule and would remain a hypothesis until its full-cohort replay succeeds. Do not create hidden-front boxes by copying a neighboring visible rectangle.
5. **Keep training hypotheses separate.** Recover the interrupted thin-TRAIN evidence if it becomes available, or execute a newly identified, source-frozen study under the published R117 protocol. Until then, its conversational results remain unverified. Image 53's very low score and image 88's missing eligible geometry may require distinct supervision/geometry investigation. Neither the present cutoff replay nor image registration justifies an unchanged 200-epoch rerun.

The prior-method record already contains unsuccessful Gaussian Soft-NMS, DIoU-NMS, several linear Soft-NMS and no-suppression variants, input-resolution changes, crop/fusion rules and weighting treatments. The latest Gaussian result is 12/0/10 and DIoU result is 10/2/16 against 10/0/15. See [R115](research-model-diagnostics-r115.md) and its [prior-work inventory](evidence/model-diagnostics-r115/prior-work.md). Another method is useful only when it addresses a newly evidenced mechanism with a bounded comparison. The current decision is to keep the simple existing inference behavior.

No GPU notebook is needed for the completed work. A new notebook becomes useful if a defined next study needs detector arrays not already retained, a controlled native TRAIN comparison, or a training treatment justified by that comparison.

## 8. Thesis integration

The main thesis argument remains reviewed annotations, the implemented QFL method and measured detection/corner tradeoffs. The fresh labels-only pair improved the current error vector from 11/3/18 to 10/0/15, with two gained fronts and one lost front. Complete-pair success within 5 pixels changed from 567/583 to 570/583. The [R114 analysis](research-training-label-return-r114.md) also retains the adverse endpoint findings, including the common-endpoint median changing from 1.596637 to 1.805324 pixels. Do not describe every quality measure as improved.

This continuation contributes a sharper failure explanation and a more defensible next experiment. It does not add a trained gain or an unseen-recording claim. A concise future manuscript passage can state:

> Lowering the score cutoff from 0.25 to 0.10 reduced missed fronts from 10 to 4, but increased duplicate outputs from 0 to 7 and other extra outputs from 15 to 131. Six of the latter outputs had zero area after image clipping. Two remaining misses involved suppression of geometrically eligible proposals, while one retained a very low eligible score and one lacked an eligible box. A neighboring-image audit did not establish reliable local correspondence at the missed fronts. These findings support reviewing proposal ordering and same-object evidence before adopting another inference or training treatment. The comparisons remain development results because some training and evaluation photographs originate from shared recordings.

This companion updates the active thesis guides and requirements. The separately validated R100 Word manuscript, its historical reference and source map remain intact pending a coherent manuscript revision with its own rendering and checks.

## Primary references

1. Y. Zhang et al., “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” ECCV, 2022. [Author full text, version 3](https://arxiv.org/html/2110.06864v3). Accessed 4 December 2026.
2. N. Aharon, R. Orfaig and B.-Z. Bobrovsky, “BoT-SORT: Robust Associations Multi-Pedestrian Tracking,” 2022. [Author full text, version 2](https://arxiv.org/html/2206.14651v2). Accessed 4 December 2026.
3. X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” NeurIPS, 2020. [Official proceedings](https://papers.nips.cc/paper_files/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html). Accessed 4 December 2026.
4. D. Bolya, S. Foley, J. Hays and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” ECCV, 2020. [Author paper, version 2](https://arxiv.org/abs/2008.08115v2). Accessed 4 December 2026.
5. scikit-learn developers, “GroupKFold,” official documentation. [Source](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html). Accessed 4 December 2026. Group design is conditional on verified provenance, not inferred from filename similarity.

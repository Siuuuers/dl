# R141: the completed real-data comparison and the next focused question

**R142 completion update, 30 December 2026:** The selector proposed below has now been [executed separately](research-head-selector-r142.md). Its fixed result is 12 misses / 14 extras to 9 / 18, with three recoveries and four added extras. It is not adopted. R141 itself remains the zero-forward audit described here.

30 December 2026, Asia/Hong_Kong.

## Decision

[PR219](https://github.com/Siuuuers/dl/pull/219) completes R139. Its primary paired result is **10 misses / 19 total extras → 12 misses / 14 extras**. This is a useful, measured tradeoff, but it does not meet the declared requirement that neither primary error count increase. Keep the current application settings and the existing R127/R133 candidates. No additional full training run is required to finish R139.

R141 authenticates the private native return, independently checks the complete training traces, and replays the saved prediction stages. It performs **zero new model forwards, optimizer updates or checkpoint deserializations**. The [evidence and reproduction instructions](evidence/real-return-r141/README.md) distinguish the public numerical derivative from the private raw arrays and original photographs.

The most focused next hypothesis is a small **TRAIN-calibrated alternate-head proposal selector**. The candidate's second head already detects all four newly lost fronts, but also produces more extras. That makes selection worth testing. It does not establish a successful fusion algorithm. The [next-study specification](evidence/real-return-r141/next-study.md) is proposed work, not a fitted helper or new recognition result.

## 1. Compare against the correct baseline

The fixed R116 evaluation has 20 photographs, 666 fronts, 1,226 known endpoints and 583 complete-corner pairs. Duplicates are included in total extras. Each trained checkpoint is evaluated with the same native original-view FP32 procedure, score strictly above 0.25, IoU matching at least 0.50 and unchanged suppression. Both heads come from the same 40 recorded model forwards. R111 is a second annotation reference on these same predictions, not an independent replication.

| Output | Correct matches | Misses | Total extras | Duplicates | Pairs ≤5 px / 583 | Pairs ≤10 px / 583 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical R127 primary | 659 | 7 | 19 | 1 | 570 | 581 |
| R139 paired reference, primary | 656 | 10 | 19 | 1 | 564 | 583 |
| R139 candidate, primary | 654 | 12 | 14 | 0 | 569 | 582 |
| R139 paired reference, alternate head | 661 | 5 | 26 | 0 | 563 | 582 |
| R139 candidate, alternate head | 661 | 5 | 27 | 1 | 570 | 582 |

The historical R127 row is context, sourced from the [completed R128 analysis](research-rotation-return-r128.md). The optional R133 helper reduces that historical extra count to 18 without changing its matched fronts or corners. Those checkpoints are not R139's fresh control. R139 deliberately uses a new paired slot ordering and a separately recorded execution. The increase from historical seven misses to candidate twelve cannot all be attributed to the added photograph or to recovery.

Within R139, extras decrease by five out of nineteen, approximately 26.3%. Misses increase by two out of ten. Recall changes from 656/666 to 654/666, approximately 98.50% to 98.20%. A scalar score can hide this tradeoff. For example, F1 rises slightly even though more fronts are missed. The frozen primary vector remains the appropriate report.

An illustrative cost function makes the preference explicit:

\[
J=\lambda\,FN+FP,\qquad
\Delta J=2\lambda-5.
\]

Here \(\lambda\) would be the cost of a missed front relative to an extra. The candidate is preferred by this restricted cost only when \(\lambda<2.5\). This is algebra, not an estimated operational cost. It excludes corner quality and uncertainty. Do not select a cost ratio from these development outcomes to justify a preferred model. With no agreed error exchange rate, retain the joint criterion: at least one primary count decreases and neither increases.

## 2. Two recoveries and four losses

The primary change contains two gained identities, `new_000010/R034` and `new_000087/R048`, and four lost identities. The table records the highest score among dense boxes reaching the fixed IoU requirement, rather than the score of an arbitrarily nearby output.

| Newly lost front | Reference eligible score | Candidate eligible score | Candidate eligible IoU | Source extent, px | Known corners |
| --- | ---: | ---: | ---: | --- | ---: |
| `new_000008/R007` | 0.409103 | 0.217305 | 0.803196 | 75 × 23 | 1 |
| `new_000008/R033` | 0.558097 | 0.151754 | 0.778279 | 53 × 53 | 1 |
| `new_000008/R034` | 0.272919 | 0.091117 | 0.790342 | 66 × 34 | 1 |
| `new_000056/R016` | 0.334777 | 0.237437 | 0.719251 | 48 × 16 | 0 |

All four still have adequate box geometry. Their candidate scores fail the unchanged 0.25 cutoff. R007 touches the top and right image edges, R033 and R034 the right edge, and R016 the bottom edge. Boundary contact uses a 0.0001-pixel tolerance for annotation-text rounding. It is a post-outcome descriptor, not an explanation of learning harm. Three losses come from one photograph, so these are not four independent scenes.

None of the four has a shorter side at most twelve pixels. A tiny-only remedy would therefore miss a material part of this cohort. Conversely, the recovered `new_000010/R034` is a long, thin bottom-edge front, approximately 142.2 × 8.5 pixels. Its best eligible score rises from 0.209775 to 0.259876. The other recovery rises from 0.248386 to 0.301942. Border contact does not imply inevitable failure.

All 583 fronts with two known corners remain detected in both primary arms. One-known matches change 56/60 to 54/60 and zero-known matches remain 17/23. Annotation availability is not a measured occlusion fraction or proof that every member has the same visual difficulty.

## 3. Locate failure before selecting a remedy

For a reference front \(G_j\), two useful descriptive quantities are

\[
u_j=\max_k\operatorname{IoU}(B_k,G_j),\qquad
q_j=\max_{k:\operatorname{IoU}(B_k,G_j)\geq0.50}s_k.
\]

If \(u_j<0.50\), there is no adequate box in that decoded head. Otherwise, if \(q_j\leq0.25\), the earliest failure is confidence admission. The later checks ask whether adequate admitted boxes survive native selection, post-clipping suppression and final one-to-one matching. These reference-aware diagnostics cannot be used as runtime features because deployment does not supply \(G_j\).

| Primary miss stage | R139 reference | R139 candidate |
| --- | ---: | ---: |
| No dense box reaches IoU 0.50 | 1 | 1 |
| Adequate geometry, score at most 0.25 | 8 | 11 |
| Adequate admitted box lost in postclip suppression | 1 | 0 |
| Total misses | 10 | 12 |

At the fixed score cutoff, changing candidate-primary NMS cannot recover these twelve misses. The candidate has no suppression-limited miss. This is a statement about these saved outputs, not all future photographs or the other head.

The geometry-limited primary case is `new_000088/R057`, a 7 × 17-pixel one-known front. Maximum dense IoU changes 0.455364 to 0.466845, below 0.50. The alternate head detects it, so the limitation is head-specific. This also differs from the old R127 result, where all seven misses had adequate dense geometry. Do not transfer an earlier checkpoint's failure stages to a newly trained one.

The reference-primary suppression case is `new_000009/R057`. Adequate A10329 has score 0.261850 and reference IoU 0.568477. It loses to A10168, whose score is 0.272691, overlap with A10329 is 0.616369, and reference IoU is only 0.478351. A10168 is an extra. In the candidate primary head, this front fails earlier at confidence. The [complete diagnostic](evidence/real-return-r141/failure-diagnostic-public.json) also retains the alternate head's suppression failure and every adverse case.

This separation follows the diagnostic purpose of TIDE [1], but does not reproduce TIDE's AP decomposition or oracle correction algorithm. It uses this project's frozen count-based evaluation.

## 4. What the second head offers

The candidate alternate head detects all 654 primary matched identities and seven more:

- `new_000008/R007`, `new_000008/R033`, `new_000008/R034`
- `new_000010/R032`
- `new_000056/R016`
- `new_000058/R020`
- `new_000088/R057`

All four newly lost primary detections appear in this set. There are no primary-only matched identities in either R139 arm. Both the matched-identity union and an independent maximum bipartite matching of the two final output sets reach 661/666. This checks that assigning one output to multiple references does not create a fictitious ceiling.

That ceiling still leaves five misses. It is not a measured 5-miss/14-extra policy. A real program must select proposals without reference labels, and the alternate head currently has 27 extras. Naive merging can add duplicates and other incorrect outputs. The scores of two trained heads also must not be treated as interchangeable probabilities merely because both lie between zero and one.

The YOLOv10 dual-assignment paper explains why one-to-many and one-to-one supervision can produce different prediction behavior [2]. Its stated inference procedure uses the one-to-one head. It motivates examining the signals, but does not prescribe or validate fusion for this Pose26 cassette model. No architecture or assignment metric is changed here.

## 5. Extras and corners require their own accounting

| Primary extra relation to references | Reference | Candidate |
| --- | ---: | ---: |
| Formal duplicate | 1 | 0 |
| Positive overlap below matching IoU | 17 | 13 |
| No reference overlap | 1 | 1 |
| Total | 19 | 14 |

Thirteen of the fourteen remaining extras overlap a reference but fail the fixed matching requirement. An unmatched crop may contain cassette material. Treating every extra as physically empty background would therefore be an unjustified training-label change. A later selector should learn whether a proposal adequately represents one visible front, with competing ownership and duplicates handled explicitly.

Same-anchor transitions are recorded for reproducibility, but an anchor index identifies a lattice location, not a physical cassette. A different checkpoint can move its box or change its matched owner. Five fewer extras does not mean five fixed physical background objects were simply deleted.

The corner result is also mixed. Five-pixel complete-pair successes increase from 564 to 569, through eight gains and three losses. Ten-pixel successes fall from 583 to 582, losing `new_000008/R017`. Usable known endpoints increase from 1,215 to 1,217, but on the same 1,211 usable endpoints the mean error rises 1.835822→1.912263 pixels and the median rises 1.629839→1.759653 pixels. There are 536 improved and 675 worsened endpoint errors. Keep availability, threshold successes and continuous errors separate.

## 6. What the full training trace actually contains

Each arm completed the declared 200 passes and 463 optimizer updates. The source-aware audit independently reconstructs all 200 slot orders and checks 28,200 shared image presentations, 200 intended substitutions and 7,000 unchanged batch tensor descriptors. All thirteen empty photographs remain protected. Recorded tensors and augmentation controls match on shared slots. These checks authenticate recorded traces, not a fresh reconstruction of every augmented image or model state.

| Full-run target presentations | Reference | Candidate |
| --- | ---: | ---: |
| Source rows | 799,600 | 801,966 |
| Retained rows | 791,247 | 793,674 |
| Dropped rows | 8,353 | 8,292 |
| Source rows with no known corner | 27,200 | 26,991 |
| Retained rows originally with no known corner | 25,958 | 25,759 |
| Final transformed rows with no known corner | 27,800 | 27,680 |

The new photograph supplies 43 × 200 = 8,600 source-target presentations. Of those, 8,572 survive. Human-readable rows 41 and 42 survive 196 times each, row 43 survives 180 times, and the other forty rows survive all 200 presentations. The new bank's final retained targets contain 6,600 two-known, 1,879 one-known and 93 zero-known presentations.

There are 25 retained new-bank presentations with shorter side at most twelve native input pixels, all zero-known after clipping. Their sizes use the actual 1,280 × 736 tensor dimensions. The smallest is approximately 4.0278 pixels. The source bank lacks zero-known and tiny original examples, but augmentation already creates some examples in that target regime. Repeated clipped targets are not independent appearances or proof of adequate diversity. Nor does the reduction in zero-known exposure demonstrate that it caused the newly lost development detections.

## 7. What to investigate next

The immediate useful calculation is now complete: existing alternate-head outputs contain seven additional detectable fronts, including every new primary loss. A single small selector feasibility study is justified before another long detector-training run. It should use TRAIN photographs for fitting and separate whole TRAIN photographs for threshold selection, preserve primary output records, make all selection decisions without reference labels, and stop if calibration cannot show a useful recovery/extra tradeoff. The [proposed specification](evidence/real-return-r141/next-study.md) gives the scope and stopping rules. No such model has been fitted in R141.

If this additional head information cannot separate useful proposals from confusers, retain the negative result. The next data treatment should then target reviewed border-truncated visible fronts as well as small and unknown-corner cases. It should qualify actual source pixels and ownership before training. The existing five whole-photo holds remain. Copy-Paste is a precedent for consistently updating targets after occlusion [4], not evidence that arbitrary rectangular erasing produces valid cassette supervision.

Do not repeat generic partial-image oversampling or partial-loss weighting as new ideas. Their historical results are recorded in [R74](research-partial-front-r74.md) and [the earlier method review](research-next-models.md). Do not repeat the adverse [R140 BN refresh](https://github.com/Siuuuers/dl/pull/218), or use an average physical cassette size to complete hidden visible-box extent. A global monotone remapping of confidence preserves score ordering and is equivalent to selecting a different threshold, not learning a new distinction.

The thesis now has a completed, controlled data result in addition to annotation, rotation, helper and normalization evidence. A coherent conclusion can retain improvements, tradeoffs and unsuccessful hypotheses. More algorithm names are not required to make the investigation substantive. R139 adds one paired seed on reused development photographs sharing a source recording with TRAIN. The initializer was also selected using these development images. Neither the audit nor the two annotation references removes that dependence. Cawley and Talbot explain why repeated finite-sample model selection can bias apparent progress [3]. Unseen-recording generalization remains unmeasured.

## 8. Verification and publication boundaries

The training-return audit passes 613,484 assertions. The independent saved-output diagnostic passes 1,489 checks across both roles, both heads and both annotation references. It replays native above-0.25 admission and selection, inverse coordinates, postclip suppression and one-to-one matching. It does not independently rerun every below-0.25 member of the alternate head's original 0.001 NMS pool. No checkpoint is loaded and no model is executed in R141.

The recorded continuation proof covers same-role independent-process boundaries 1→2 and 3→4 on its exact Tesla T4 runtime. R141 verifies source and receipt bindings, not every later restore by re-execution. CSV time resets occur fifteen times in the reference and sixteen in the candidate, so the final CSV time is not total training duration. Preserve the completed artifacts and do not infer another required GPU run from historical preparation text.

The public derivative contains source, counts, identities, selected scalar diagnostics and audits. Original images, full annotation copies, prediction arrays, private storage identifiers and checkpoint payloads remain private. The standalone HTML review uses authenticated original image bytes with coordinate overlays and all primary misses, gains and extras. Its rendering-verification record states which controls were checked and whether native browser rendering was available. No merged PR, changed application default or revised source-bound R100 manuscript follows automatically.

## References

1. D. Bolya, S. Foley, J. Hays and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” ECCV, 2020. [Primary source](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/849_ECCV_2020_paper.php).
2. A. Wang et al., “YOLOv10: Real-Time End-to-End Object Detection,” 2024. [Primary manuscript, dual-assignment section](https://arxiv.org/html/2405.14458v1).
3. G. C. Cawley and N. L. C. Talbot, “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,” JMLR, vol. 11, pp. 2079–2107, 2010. [Primary source](https://www.jmlr.org/papers/v11/cawley10a.html).
4. G. Ghiasi et al., “Simple Copy-Paste Is a Strong Data Augmentation Method for Instance Segmentation,” CVPR, 2021. [Primary manuscript](https://arxiv.org/abs/2012.07177). Its experimental gains are not cassette-specific results.

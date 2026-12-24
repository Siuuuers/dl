# R129: local-size feasibility, weak proposals and an occlusion preview

24 December 2026, Asia/Hong_Kong.

## Decision

The completed investigation is sufficient to stop broad troubleshooting and choose one bounded next hypothesis. **Keep the existing score policy and do not add a hard average-size filter or replace visible boxes with neighbouring dimensions.** The new measurements support this decision directly, without a new training run.

The next training hypothesis remains reviewed TRAIN-only gripper occlusion with correct visible-front labels. A small preparation preview is now concrete, but its mask, physical plausibility and affected labels have not been adjudicated. No new training notebook needs to run yet. The preview is not an accepted augmentation policy or a new label release.

The work continues from [PR207 / R128](research-rotation-return-r128.md) at `66e55f36897fbbff04ae4ee278c183e42d58fbc1`. The complete R127 return was recovered again and authenticated against R128. The existing saved predictions and historical TRAIN labels supply both new studies. There are **zero model loads, zero model forwards and zero optimizer updates**. No model, live inference setting, annotation or validated R100 manuscript is changed.

## 1. What the previous result already established

Within the matched seed-47 rotation pair, removing added rotation improved primary misses/total extras from **9/26 to 7/19**. This involved four recovered fronts and two newly missed fronts. The five-pixel complete-pair total stayed at 570/583, while the ten-pixel total declined from 582 to 581 and one complete pair lost both available endpoints. The diagnostic head added extras.

The older seed-46 result is **10 misses / 15 extras**. Comparing it with 7/19 is a cross-seed tradeoff, not a controlled benefit or a model-promotion decision. The primary 0-degree candidate is the object of the new diagnostic, not a silently promoted application model.

All seven remaining primary misses have an IoU-eligible decoded proposal, but none has eligible score strictly greater than 0.25. That is an observed pipeline stage, not proof that the network already recognizes all seven objects. One maximum eligible score is only 0.003988. Raw overlapping geometry can exist without useful object discrimination.

## 2. Completed TRAIN geometry feasibility

The [TRAIN protocol](evidence/local-size-r129/train-protocol.json) was written before measuring the labels. It compares two estimators of a query front's visible dimensions: the median of all eligible same-image donors, and the median of the five nearest eligible box centres. Donors have two known lower corners. The query is excluded, at least three donors are required and there is no fallback. Two known corners are a proxy, not a certificate of complete physical visibility or common cassette format.

All 142 historical R113 TRAIN label files match the authenticated staging hashes. The census is **3,998 fronts, 7,259 known corners and 13 empty images**. All nonempty queries have enough donors. Empty images remain in the accounting. Label-derived donors make this an **oracle geometry diagnostic**, not prediction-only inference.

| Known lower corners in query | Fronts | Whole-image width error | Local width error | Whole-image height error | Local height error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 3,397 | 5.95% | 2.14% | 10.88% | 5.92% |
| 1 | 465 | 33.98% | 24.64% | 27.50% | 22.22% |
| 0 | 136 | 120.48% | 100.65% | 52.82% | 37.35% |

These are median absolute relative errors, `abs(estimated_dimension / visible_reference_dimension - 1)`. For the zero-known group, median signed width error is also **+100.65%**, giving a median estimated/reference width ratio of approximately **2.01**. Locality helps relative to a whole-image estimate, but even oracle neighbours substantially overestimate visible partial width.

The all-front local width error of 2.52% would conceal that limitation because 3,397/3,998 fronts have two known corners. Keep the groups separate. Corner availability is not a measured percentage of occlusion.

**Interpretation:** local geometry has structure, especially among two-known-corner fronts. It does not justify expanding partial visible boxes into hidden material. An equal physical cassette size would not remove this visible-extent mismatch. Full statistics, signed errors, donor dispersion and per-instance accounting are retained in the [TRAIN note](evidence/local-size-r129/train-note.md) and its linked evidence.

## 3. Completed fixed-score DEV replay

The [DEV protocol](evidence/local-size-r129/dev-protocol.json) fixes the zero-added-rotation primary head, native top-300 pool, float32 original-coordinate mapping and existing postclip suppression. Only the strict score floor changes from 0.25 to 0.10, the same bounded diagnostic floor previously used in R118. There is no threshold sweep.

The reconstructed baseline agrees exactly with the retained native records, anchors, final predictions, suppression records, aggregate R116 summary, every image, every reference case and every extra. All four evaluation-payload hashes and all twenty candidate decoded-array hashes match their retained bindings.

| Score rule | Misses | Duplicates | Other extras | Total extras | Outputs on empty images | Invalid outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strictly above 0.25 | 7 | 1 | 18 | 19 | 0 | 0 |
| Strictly above 0.10 | 2 | 4 | 97 | 101 | 2 | 1 |

The 87 newly surviving weak outputs contain **five recovered fronts and 82 additional extras**. Every previously detected front remains detected. The zero-area output is included in the totals, not silently removed. Images 146 and 147 each gain an extra. Complete-pair availability remains 582/583, success within five pixels remains 570/583 and success within ten pixels remains 581/583. Returned known endpoints rise from 1,218 to 1,220 of 1,226.

Recovered identities are `new_000008/R033`, `new_000008/R036`, `new_000010/R034`, `new_000058/R020` and `new_000088/R057`. The two remaining misses have maximum eligible scores of 0.00398846 and 0.09405824. No lower floor was tried.

This is a demonstrated threshold tradeoff on the current checkpoint. It is not a reason to adopt the lower floor or a proof that the training data are sufficient. More or better targeted appearances could still affect the learned score ordering.

## 4. Do predicted neighbouring sizes help identify those weak proposals?

The script computes features for **all 87 new weak survivors before reading the R116 labels or retained scoring details**. Donors are baseline final predictions with score at least 0.75, both predicted endpoint scores at least 0.50 and positive finite dimensions. The query and any donor with positive-area box intersection are excluded. The five nearest eligible centres are used, requiring at least three. All settings were fixed before the new computation.

Features are available for 84/87 rows. Two abstain for scarce donors and one for zero area. The features include donor medians, normalized median absolute deviation and query-to-donor dimension ratios. They are sealed before joining reference outcomes. No size gate, score rescaling, learned classifier, box correction or hidden-corner estimate is implemented.

| New weak output category | Rows with features | Median width ratio | Median height ratio | Median absolute log width discrepancy |
| --- | ---: | ---: | ---: | ---: |
| Recovered front | 5 | 0.2655 | 0.4681 | 1.3261 |
| Duplicate extra | 3 | 0.5994 | 0.7124 | 0.5119 |
| Other extra | 76 | 0.7014 | 0.7008 | 0.3771 |

A ratio of one means the proposal dimension equals the donor median. The recovered widths span only **0.1180 to 0.7283** of the selected neighbour medians. Other extras overlap that range and include many more typical-sized boxes. Their height ranges overlap too. The log quantity is discrepancy from the donor size, not localization error against ground truth.

**Interpretation:** simple full-size compatibility can favour extras over genuine visible fragments. The measured groups are small and dependent, so they do not establish an optimal separator or universal ordering. Stable neighbours alone do not prove that the query contains a cassette. This closes the simple size-similarity hypothesis for now, without claiming that all appearance/geometry context is useless. See the [DEV note](evidence/local-size-r129/dev-note.md).

## 5. Concrete gripper-material preparation

The [preview protocol](evidence/occlusion-preview-r129/protocol.json) and [script](../../scripts/prepare_occlusion_preview_r129.py) use authenticated TRAIN image `new_000040` and its historical consumed labels. A proposed manually traced gripper polygon copies source pixels upward by 16, 32 and 48 pixels. There is no scaling, relighting, generated texture or inpainting.

The original gripper is retained. These are **additional-material composites**, not a physical simulation of gripper movement. The mask is proposed and not human-adjudicated. Mechanical plausibility, silhouette contamination and seams remain review items. Three variants of one photograph do not create three independent scenes.

All three pasted masks intersect original rows 14, 15, 16, 34 and 35. Each of those five fronts already has one known lower corner. No known corner centre is newly covered in this narrow preview. Thus it illustrates visible-extent review but does not yet exercise newly hidden-corner handling. The latter needs an additional, reviewed TRAIN case before fixing a complete treatment policy.

No replacement labels are exported. A mask-box intersection is a cue to inspect the target, not a foreground-material mask. A reviewer must determine remaining visible bounds, object identity, whether a nearly hidden front remains identifiable and the visibility of actual lower corners. Existing unknown corners stay unknown. Newly hidden corners must become `(0,0,0)` under this project's contract, and must not move to the occluder edge. One object remains one identity when its visible material becomes disconnected. Do not delete a still-identifiable fragment merely because it is small.

The [preview evidence](evidence/occlusion-preview-r129/README.md) records all affected rows and image hashes. The separate four-page PDF presents the two measured studies and all three previews. It is a companion review, not a silent revision of the R100 manuscript.

## 6. Why the next experiment concerns appearances and labels

The existing evidence is enough to choose a precise experiment, but not enough to declare insufficient data the sole cause. Repeated frames can provide many annotations while adding little independent appearance diversity. The current TRAIN cohort already contains 601 fronts with fewer than two known corners. Their presence does not prove adequate coverage of specific gripper, thin-rim, contrast or rack-confusion conditions.

The stronger causal question is whether adding one reviewed class of TRAIN-only appearance variation improves recognition on unchanged real images under a matched training comparison. Both arms should share the same source-label release, supplied initializer, architecture, QFL, zero-added-rotation setting, non-treatment draws, optimization budget and final-checkpoint policy. The treatment alone applies the fixed reviewed occlusion policy, with the corresponding legitimate target changes. A separate recorded augmentation generator should preserve other randomness. Comparing extra training only against an old checkpoint would confound treatment and optimization.

Keep misses and total extras primary. Report duplicates, empty scenes, individual gains and losses, corner availability and coordinate errors. Corner outcomes are secondary, not an automatic veto inherited from an obsolete screen. A synthetic stress-set gain alone is insufficient, and a miss/extra tradeoff must be reported without an invented numerical exchange rate.

The previous generic masking experiment improved its synthetic covered-corner score but failed clean preservation. It also retained source-known coordinates under occlusion, a different task from current visible-only supervision. The new treatment must not silently reuse that target policy. Existing HSV already changes global brightness. A new lighting treatment, reviewed hard negatives, new label release, architecture or size rescoring would each be a separate experimental factor.

## 7. Research supporting these choices

- **Bolya et al., TIDE, ECCV 2020** [1] motivates decomposing localization, duplicates, background and misses rather than treating one aggregate as an explanation. Its oracle analyses diagnose headroom and are not inference algorithms. The project's existing scorer remains the measurement implementation.
- **Ghiasi et al., Simple Copy-Paste, CVPR 2021** [2] provides evidence for object compositing in its tested segmentation setting and explicitly maintains targets after occlusion. It does not establish a benefit for the present two-corner cassette task.
- **Sarandi et al., ECCV PoseTrack Workshop 2018** [3] motivates real-object synthetic occluders through human-pose results. Predicting human joints and preserving currently visible cassette corners are different target contracts.
- **Shrivastava et al., OHEM, CVPR 2016** [4] motivates attention to difficult foreground/background examples. A later small reviewed TRAIN hard-negative set would be an adaptation, not an implementation of the original region-based OHEM algorithm. It should not be bundled into the first occlusion pair.
- **Li et al., Generalized Focal Loss, NeurIPS 2020** [5] explains joint localization-quality/classification representation. The existing QFL model score should not be casually described as a calibrated probability that a cassette exists. This paper motivates interpretation, not another untested loss replacement.
- **Ultralytics' current augmentation guide** [6] warns that ordinary Copy-Paste requires the relevant polygon-labelled path and that `erasing` is a classification augmentation. A configuration switch alone is not evidence that the intended pose treatment executed. The actual pinned stack and transformed inputs remain authoritative.

## 8. Blind spots and stopping boundary

All twenty DEV images and 106 TRAIN images share a source video, with the remaining 36 TRAIN origins unresolved. DEV also influenced initializer selection. Feature sealing prevents computational reference use in this particular diagnostic, but does not make DEV independent. Synthetic variations do not add independent recordings.

The remaining domain questions are whether racks can mix physical cassette formats and whether new recordings have become available. Neither changes the visible-only label contract or blocks bounded work with the existing collection. Recent screenshot amendments remain separate from the frozen R113 labels until exported and reviewed as their own version.

Do not repeat the unchanged 200-epoch run, scan many cutoffs, retest the already rejected suppression/temporal rules or introduce a larger architecture without a new discriminating hypothesis. The completed size checks answer the immediate simple-size question. The next useful input is a reviewed occlusion example set, not another broad mechanism audit. A GPU training notebook becomes useful once that set and its one treatment policy are concrete.

## References

1. D. Bolya, S. Foley, J. Hays and J. Hoffman, "TIDE: A General Toolbox for Identifying Object Detection Errors," ECCV, 2020. [Paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf).
2. G. Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation," CVPR, 2021. [Paper](https://arxiv.org/abs/2012.07177).
3. I. Sarandi, T. Linder, K. O. Arras and B. Leibe, "Synthetic Occlusion Augmentation with Volumetric Heatmaps for the 2018 ECCV PoseTrack Challenge on 3D Human Pose Estimation," ECCV PoseTrack Workshop, 2018. [Paper](https://arxiv.org/abs/1809.04987).
4. A. Shrivastava, A. Gupta and R. Girshick, "Training Region-Based Object Detectors with Online Hard Example Mining," CVPR, 2016, pp. 761-769. [Paper](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html).
5. X. Li et al., "Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection," NeurIPS, 2020. [Paper](https://arxiv.org/abs/2006.04388).
6. Ultralytics, "Data Augmentation using Ultralytics YOLO," accessed 24 December 2026. [Documentation](https://docs.ultralytics.com/guides/yolo-data-augmentation/).

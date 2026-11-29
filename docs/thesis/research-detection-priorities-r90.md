# Detection priorities: use the existing evidence before adding another method

30 November 2026, Asia/Hong_Kong.

## 1. The user's clarified objective

Missed fronts, duplicate outputs and other unmatched outputs are the primary outcomes. Five-pixel corner accuracy is a secondary measurement and must not automatically veto a detection improvement. Continue to report known-corner availability, invalid outputs and substantial coordinate changes, but do not invent a new corner-tolerance gate or an unprovided downstream tolerance.

Write the primary error vector as

\[
E=(N_{\mathrm{miss}},N_{\mathrm{duplicate}},N_{\mathrm{other\ extra}}).
\]

Total extras are the sum of the last two components. Counting total extras and duplicates as separate additive penalties would count a duplicate twice unless an explicit extra duplicate cost were intended. No such cost has been supplied. A candidate dominates another when all three components are no larger and at least one is smaller. Otherwise report the trade-off rather than choosing an arbitrary miss-versus-extra weight.

Keep comparisons within the same photographs, reference and experimental population. A full recipe can be compared with another full recipe, but attributing its difference to the training loss requires the same output rule in both arms. The accompanying [cached detection-priority analysis](evidence/detection-priorities-r90/summary.json) applies this interpretation to already measured rows. It does not tune a new threshold or create a trained result.

The old five-pixel accuracy measurement and the existing filter's five-pixel prediction-agreement parameter are different quantities. The first compares a prediction with a known reference corner. The second compares two predictions when deciding whether to suppress one. De-emphasizing the first does not silently change the second.

## 2. The clarification changes which existing recipes deserve attention

The original paired QFL experiment used 142 training photographs. Under its original reviewed 654-front reference, the following recipes are already measured. These rows come from the [R87 rule matrix](evidence/qfl-output-review-r87/matrix.csv), not from a new model run.

| Existing recipe | Misses | Total extras | Duplicates | Other extras |
| --- | ---: | ---: | ---: | ---: |
| Native classification, unchanged output | 18 | 49 | 4 | 45 |
| Native classification, existing corner rule | 18 | 45 | 4 | 41 |
| Native classification, additional hard suppression at 0.50 | 23 | 26 | 0 | 26 |
| QFL, unchanged output | 12 | 83 | 17 | 66 |
| QFL, existing corner rule | 12 | 77 | 16 | 61 |
| QFL, additional hard suppression at 0.60 | 14 | 58 | 4 | 54 |
| QFL, additional hard suppression at 0.50 | 16 | 42 | 0 | 42 |
| QFL, reflected-view union with existing suppression | 8 | 116 | 33 | 83 |

QFL with additional hard suppression at 0.50 improves all three primary counts over the unchanged native recipe: two fewer misses, four fewer duplicates and three fewer other extras. It is therefore a concrete detection-oriented recipe candidate under this reference. A five-pixel corner regression alone no longer excludes it.

The new cached replay also scores all twelve native/QFL recipes against the accepted corrected r73 reference, using its 658 fronts on the same twenty photographs. It keeps predictions and existing selections fixed. The current-reference result repeats that count-level improvement:

| Existing recipe, newly replayed against corrected r73 | Misses | Total extras | Duplicates | Other extras |
| --- | ---: | ---: | ---: | ---: |
| Native classification, unchanged output | 21 | 48 | 4 | 44 |
| Native classification, existing corner rule | 21 | 44 | 4 | 40 |
| Native classification, additional hard suppression at 0.50 | 26 | 25 | 0 | 25 |
| QFL, existing corner rule | 15 | 76 | 16 | 60 |
| QFL, additional hard suppression at 0.50 | 19 | 41 | 0 | 41 |

The [new case ledger](evidence/detection-priorities-r90/corrected-reference-case-changes.json) makes the net improvement explicit. Against unchanged native, filtered QFL gains `new_000008/R001`, `new_000010/R014`, `new_000010/R032` and `new_000011/R059`, but loses `new_000010/R031` and `new_000089/R042`. Four gains and two losses yield two fewer misses. Better aggregate counts do not mean that every previously detected front is preserved.

This does not make that recipe universally best. Compared with the native recipe using the same 0.50 rule, QFL has seven fewer misses and sixteen more other extras. Compared with native classification plus the corner rule, it has two fewer misses, four fewer duplicates and one more other extra. QFL with the corner rule instead preserves more detections while leaving more extras. The user has not specified a numerical exchange rate between those errors.

Reference sensitivity also changes the conclusion. Under supplied664, additional-0.50 QFL gives 48 misses, one duplicate and 63 other extras, against unchanged native's 46, seven and 60. Under frozen666 it gives 36, zero and 50, against 34, eight and 45. Both lose two detections while reducing duplicates. The R87 matrix's other reviewed reference is named r67. The twelve new r73 rows are explicit recomputations from the corrected labels, not renamed r67 outcomes. The revised analysis reproduces all 44 old QFL rows and retains 48 classification-strength rows, for 104 rows in separately identified experimental and reference groups.

The known-corner rematch from about 2.43 to 15.26 pixels remains documented as a secondary consequence of adding hard suppression within QFL. Against native unchanged, that front's error changes from about 2.75 to 15.26 pixels. A different complete front, `new_000008/R011`, changes from maximum error 7.53 to 18.10 pixels between native and QFL. That regression was already present before additional suppression. Relaxing emphasis on five pixels does not erase these measurements or establish a downstream accuracy requirement. The [existing review](evidence/qfl-output-review-r87/README.md) and new r73 case ledger keep the two comparison baselines distinct.

These are additional post-filters on the saved existing pipeline. Changing the detector's native NMS setting directly to 0.50 is not automatically equivalent to applying 0.50 after its earlier suppression. An earlier stage can discard a box that a different single-stage ordering would retain. Preserve the exact archived input stage and rule when implementing or describing a candidate.

The later classification-strength returns also need this revised interpretation. Before filtering, seed 46 improves the detection vector from 18/13/37 to 17/13/35, even though five-pixel corner success declines. Seed 47 changes 15/14/40 to 16/14/40, which is worse in misses and unchanged elsewhere. Stronger classification still lacks a repeated detection benefit independently of corner precision. Those 137-photo training pairs are not direct loss comparisons with the older 142-photo QFL pair. [Verified two-return results](classification-gain-results-r89.md).

## 3. First new measurement: connect QFL errors to actual native supervision

The immediate new notebook should answer whether the QFL extras are weakly discouraged native background, positively supervised alternatives, or outputs assigned to a different reference. It should retain the exact native/QFL checkpoints, both native branches and all twenty original development photographs. Forty image forwards suffice for the two checkpoints, with no optimizer update. The [R89 protocol](research-next-methods-r89.md#5-the-next-model-measurement-stays-bounded) defines the source, correspondence, target and normalization requirements.

The minimal new cache contains all logits, native foreground masks, native owners, soft targets and the decoded geometry needed to replay the measurement. The fixed comparisons are native BCE, QFL, the previously proposed global 50:50 mixture and its background-only counterpart. The background-only mixture uses the actual assignment mask, including foreground anchors whose target happens to be zero. All objectives use identical detached targets, native scaling and target-sum normalization.

For each existing miss, duplicate, other extra and useful QFL recovery, report these distinct questions:

1. Does the selected raw candidate have a box that reaches the matching IoU requirement?
2. Is it foreground, and which reference owns it under the native assignment?
3. Is its target above the operating score cutoff, even if its present score exceeds its target?
4. Does the proposed change strengthen downward pressure on unwanted outputs while also strengthening or weakening pressure on useful recoveries?
5. Is the original saved output linked unambiguously to that raw candidate?

The fixed-target score optimum remains the target. A positive-target duplicate above the operating cutoff cannot be made unique merely by rescaling a pointwise loss. QFL's continuous target formulation motivates this diagnostic [1]. Its classification adaptation here retains native pose-aware targets, rather than using raw box IoU as the target.

The new priority changes the report ordering. Lead with missed, duplicate and other-extra groups, then show corner availability and coordinate outcomes. A useful recovery that changes from 4.9 to 5.1 pixels remains a useful recovery in the primary analysis. Reconstructed targets on development photographs describe the current frozen loss response, not the historical training signals that produced the model.

## 4. Next hypotheses, conditional on the recorded mechanism

### 4.1 Background-only BCE/QFL mixture

If unwanted outputs are often unassigned and QFL gives them weak downward pressure, a fixed 50:50 BCE/QFL mixture on native background is a small prospective training change. It adds no inference component. The [completed scalar proof](evidence/background-floor-r89/README.md) establishes its formula and limits, not recognition improvement.

All six prior QFL recoveries and every retained native match must remain in the diagnostic. Evaluation matches are not guaranteed to be native foreground. Even when a foreground term is unchanged at fixed values, shared parameters and future assignments can change during training. A later training comparison must compare detection vectors at the same output rules rather than select a model using its five-pixel count.

### 4.2 Does pose quality conceal poor visible-box extent?

TOOD provides the task-alignment motivation for combining classification and localization signals [2]. The actual pinned pose implementation combines clamped CIoU and known-corner OKS, then normalizes alignment to obtain the classification target. A good known corner can coexist with a box that is too wide. It is therefore useful to record both components for the actual owner of every unwanted output.

This is not an argument to remove the corner term immediately. The earlier frozen training comparison already recalculated assignments using box agreement alone. Mean targets for one-known-corner fronts fell from 0.626 to 0.466 in the native model and from 0.644 to 0.477 in QFL. That supports retaining information that helps partial-front assignment. [Earlier method and result](report.md), Section 7.3, and [source-checked interpretation](research-next-methods-r88.md#2-separate-score-pressure-from-the-target-itself).

The new question is narrower: do actual development extras receive above-cutoff targets alongside poor box extent and strong known-corner agreement, and do the useful recoveries share the same pattern? Start with the native components. If a counterfactual is warranted, distinguish changing quality on fixed owners from fully recalculating ownership with box-only assignment. Those are different interventions. The existing observer in [audit_score_assignment_r65.py](../../scripts/audit_score_assignment_r65.py) already implements the latter and should be reused rather than recreating an approximate assigner.

### 4.3 Direct width and height correction, if geometry is the limiting signal

Some saved extras are too wide relative to their greatest-overlap reference, and the seed-47 lost-front example has high score but insufficient visible-extent overlap. An overlap association is not proof of native ownership. Restrict any loss-gradient comparison to actual assigned owners, with descriptive nearest-reference measurements retained separately.

EIoU explicitly adds separate width and height discrepancy terms to overlap and centre-distance terms [3]. This gives a more targeted future question than adding another image filter: does that geometry produce useful corrective side derivatives on our assigned overwide cases where the current loss is weak? Preserve the actual owner, native weights and coordinate parameterization when comparing it with native CIoU. A few synthetic boxes are insufficient to select the loss.

The same paper's Focal-EIoU additionally weights by a power of IoU. Its own error analysis reports weaker small-object examples, including low-quality or low-confidence outputs [3, Section 5.6]. Therefore the complete focal variant is not adopted as a package for these small partial fronts. Plain geometry and example weighting are separate hypotheses. This investigation is proposed, not implemented in the new QFL classification diagnostic.

### 4.4 Better duplicate identity, if positive alternatives remain

An overlap graph can reveal whether the same local pattern contains duplicates of one front and valid detections of neighboring fronts. An optional cached audit can label edges under the already used thresholds 0.50, 0.60 and 0.70, distinguishing same evaluation owner, distinct matched owners and unavailable ownership. It uses reference identities only to diagnose ambiguity, never as a deployed feature.

Do not reduce an entire connected component to one output just because its members are linked by overlap. Similarity is not transitive. One broad box can connect two valid neighboring detections even when the two valid boxes are not duplicates. A useful suppression proposal needs evidence that its available features distinguish those relations.

Learning NMS jointly rescores neighboring detections and uses matching-based supervision for uniqueness [4]. It illustrates the missing relationship when several positively assigned anchors each learn an acceptable score. A learned relation model would require training proposals and another component, so it remains a later option after the native-owner diagnostic and the existing simple filters have been evaluated under the new priority.

### 4.5 Optimization budget before architecture expansion

The classification-strength runs contain 78 optimizer updates per arm, despite being described as thirty epochs. This is a reason to inspect the actual learning curves and update budget, not evidence that the models are undertrained. If useful assigned candidates remain below their targets and the archived training traces still improve, one controlled extension of optimization is a smaller architectural change than adding a detector head.

Longer schedules have materially changed detector conclusions in other settings [5]. Those experiments do not prescribe an epoch count for these 137 photographs. Any future comparison must declare its schedule, learning-rate trajectory, final-epoch selection and matched control in advance. It must not select the best of many checkpoints on the same twenty photographs. This proposal remains behind the exact QFL case diagnostic and is not a newly launched training run.

## 5. What another filter can and cannot accomplish

**Global score calibration.** Temperature scaling can improve confidence calibration in the classification settings studied by Guo and colleagues [6]. For this single-class detector, a global strictly increasing transformation preserves score order. With unchanged boxes, ranking-based hard suppression, the same tie handling and an adjustable score cutoff, it cannot create a new detection frontier. The transformed cutoff selects an equivalent old-score cutoff. This is a mathematical consequence of monotonicity, not an empirical conclusion attributed to that paper. A fixed 0.25 operating result can change, but that is not a new source of separation between useful and unwanted boxes.

**Geometry-aware rescoring.** IoU-Net learns localization confidence to influence which box survives and to guide box refinement [7]. Such a score can reorder candidates using additional information, unlike a single global monotonic transform. However, it adds learned quality supervision. It also cannot make an isolated pair suppress each other if their mutual box overlap stays below a fixed suppression threshold and both scores remain above the cutoff. The current diagnostic should first establish whether poor ranking or missing/incorrect geometry limits the observed cases.

**Soft suppression, crops and brightness changes.** The repository already contains measured soft-suppression, crop and intensity interventions. The completed review places confidence learning and visible extent ahead of another undirected sweep. Re-evaluate existing recipes under the clarified detection objective before repeating them. [Earlier synthesis](research-next-step-r86.md#what-to-keep-simple).

**Hard width, aspect-ratio or brightness rejection.** The recurring extra-output pattern can motivate a diagnostic feature. It does not supply a deployable universal cutoff. Partial fronts, gripper occlusion and camera motion can alter these quantities for valid targets too. A rule selected from the same error cases needs a matched-case audit and separate generalization evidence.

**Temporal confirmation.** Ordered frames permit a later sequence experiment, but the current twenty photographs are not a verified sequence. Camera motion requires registration or tracked identity before coordinate aggregation. A persistent false positive can also be temporally consistent. No temporal gain follows from repeated still-image evaluation.

## 6. Evidence and next decision

TIDE motivates separating localization, duplicate, background and missed-object mechanisms instead of interpreting one aggregate score [8]. This project uses its own fixed-threshold count vector and case ledger. It does not claim that the Pareto reinterpretation implements TIDE's full AP-oracle analysis.

The work has two separate deliverables. The cached comparison reinterprets completed full recipes using the user's detection priorities. The new frozen assignment notebook measures which learning mechanism is worth changing next. The [experiment guide](experiments.md) records the executable notebook and its validation status.

The next training hypothesis should follow the observed mechanism. Weak unassigned pressure supports testing the background mixture. Positive-target duplicates direct attention to assignment and competing predictions. Box-extent failures direct attention to geometry. No hypothesis is selected because it has an attractive name, and no small five-pixel regression alone rules out a detection improvement.

## References

[1] X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” *NeurIPS*, 2020. [Primary paper](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf). Continuous quality-target formulation. The project mixtures are separate adaptations.

[2] C. Feng, Y. Zhong, Y. Gao, M. R. Scott, and W. Huang, “TOOD: Task-Aligned One-Stage Object Detection,” *ICCV*, 2021, pp. 3510–3519. [Primary paper](https://openaccess.thecvf.com/content/ICCV2021/html/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.html). Native implementation claims additionally use the pinned source identified in the R88 note.

[3] Y.-F. Zhang, W. Ren, Z. Zhang, Z. Jia, L. Wang, and T. Tan, “Focal and Efficient IOU Loss for Accurate Bounding Box Regression,” *Neurocomputing*, 2022, author manuscript arXiv:2101.08158v2. [Primary manuscript](https://arxiv.org/html/2101.08158v2), Sections 3.2, 4.2 and 5.6. Used for separate side-length penalties and the stated limitations on small-object examples, without importing its benchmark gains.

[4] J. Hosang, R. Benenson, and B. Schiele, “Learning Non-Maximum Suppression,” *CVPR*, 2017, pp. 4507–4515. [Primary paper](https://openaccess.thecvf.com/content_cvpr_2017/papers/Hosang_Learning_Non-Maximum_Suppression_CVPR_2017_paper.pdf). Joint rescoring and matching-based uniqueness supervision.

[5] K. He, R. Girshick, and P. Dollár, “Rethinking ImageNet Pre-Training,” *ICCV*, 2019. [Primary paper](https://openaccess.thecvf.com/content_ICCV_2019/papers/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.pdf). Controlled detector optimization schedules, not a recommendation to train this small dataset from scratch.

[6] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” *ICML*, PMLR 70, 2017, pp. 1321–1330. [Primary paper and metadata](https://proceedings.mlr.press/v70/guo17a.html). Temperature calibration. The fixed-box ranking argument above is a project derivation.

[7] B. Jiang, R. Luo, J. Mao, T. Xiao, and Y. Jiang, “Acquisition of Localization Confidence for Accurate Object Detection,” *ECCV*, 2018. [Primary paper](https://openaccess.thecvf.com/content_ECCV_2018/papers/Borui_Jiang_Acquisition_of_Localization_ECCV_2018_paper.pdf). Learned localization confidence for suppression and refinement.

[8] D. Bolya, S. Foley, J. Hays, and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” *ECCV*, 2020, pp. 558–573. [Primary paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf), Sections 2.2–2.3. Distinct error mechanisms and independent counterfactual interpretation.

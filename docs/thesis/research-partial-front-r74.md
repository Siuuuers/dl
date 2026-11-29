# Partial-front confidence and visible extent

## 1. The question this investigation should answer

The next intervention should improve the visible extent of a real partial front while preserving its useful corner and rejecting confusing background. The [corrected R73 stage replay](evidence/boundary-context-r73/independent-reference-stage.json) places the current 18 misses in two groups: 13 have an eligible decoded box below the confidence cutoff and five have no decoded box reaching reference IoU 0.50. Native suppression removes no additional reference coverage from the fixed above-cutoff pool. Its rank-only recovery bound is therefore zero. These are pipeline locations, rather than explanations of how training produced the errors.

This investigation uses the PR158 reviewed-label checkpoint and the accepted visible-front definition. An enclosing box follows the extrema of the front's own visible material, including its frontal rim. Its rectangular interior can contain an occluder. A hidden lower corner remains unavailable. A box extending beyond that visible envelope is an extent error even when the surviving corner is accurate. [Reference definition](research-boundary-context-r73.md)

The earlier [3999-front assignment replay](score-assignment-audit.md) used the native/QFL comparison checkpoints. The current [PR158 training comparison](training-label-results.md) used 137 photographs and 3784 reviewed fronts. Assignment findings from the former do not establish the assignments or score targets of the latter. The evaluated inference branch is `one2many`. Its diagnostic is primary, with the other native branch retained as a secondary comparison.

No new crop, suppression or architecture experiment is proposed here. The three hypotheses below use the existing photographs and distinguish a missing learning signal from a model that has not learned an available signal.

## 2. What the previous comparisons already rule out as a fresh idea

| Idea | Existing result and implication |
| --- | --- |
| Increase the emphasis on partial fronts | Partial-image sampling was completed in PR107. The partial-box-loss factor-two trial changed frozen666 misses from 36 to 35, extras from 108 to 111 and five-pixel pair successes from 572 to 570, with an adverse second-seed screen. These historical results do not select another global partial-only multiplier. [Trial review](research-next-models.md#5-earlier-experiments-that-must-not-be-repeated-under-a-new-name) |
| Raise partial-front scores through a different loss | The partial-classification comparison recovered four fronts and added 28 extras. The later QFL comparison recovered six and added 34 extras. Their protocols and checkpoints differ from the present checkpoint. They show why a score increase must be judged together with extent and false outputs. [Classification weighting](../partial-classification-r51-results.md), [QFL](quality-focal-results.md) |
| Remove the corner term from assignment | In the older frozen replay, all 3999 training fronts received assignment. Box-only replay lowered mean one-corner targets from 0.6262 to 0.4658 in the native model. This is a counterfactual replay, not a retraining result. It weakens an unconditional box-only switch. [Assignment analysis](research-score-assignment.md) |
| Use larger inputs, additional crops or softer suppression | Larger whole-image inputs, Soft-NMS, fixed crops and prediction-triggered crops already have recorded comparisons. The latest tighter crop returns the complete baseline arrays. Crop investigation has ended for the present task. [Prior scale and suppression trials](research-partial-detection-r68.md), [R71](research-crop-context-r71.md), [R72](research-targeted-crop-r72.md), [R73](research-boundary-context-r73.md) |

## 3. Three testable explanations

### 3.1 The score may be learning a different quality target from the one we need

TOOD combines predicted classification and localization quality when selecting positives, then normalizes the target separately for each reference instance. Its largest normalized target equals the largest surviving localization quality for that instance. This prevents uniformly small raw alignment values from automatically becoming uniformly small supervision targets. [TOOD, Section 3.2](https://arxiv.org/pdf/2108.07755)

The project's [pinned native pose implementation](research-score-assignment.md#2-what-is-already-native-in-the-pinned-model) adapts that mechanism. Its overlap combines clamped nonnegative CIoU with OKS over known corners when at least one corner is known. Unknown corners do not contribute to OKS. With no known corners, the overlap uses the box component. A well-placed known corner can consequently raise the mixed quality of an overextended box. This is a property to measure for the actual assigned candidate, rather than infer from a high score alone.

Let `p` be a candidate's predicted class score and `q` its detached normalized target in the frozen diagnostic. Three cases suggest different next actions.

| Diagnostic finding | Interpretation and smallest justified response |
| --- | --- |
| Adequate visible box, useful `q`, and `p` substantially below `q` | Score learning remains a candidate explanation. Inspect positive and background loss contributions before changing their balance. |
| Poor visible extent, good known-corner agreement, and elevated native `q` | The combined target rewards a different mixture of qualities from box-IoU evaluation. Inspect the box supervision and regression contribution before raising scores. |
| No surviving assignment for the relevant target | Inspect candidate eligibility and assignment conflicts. A regression-loss replacement cannot act on an unassigned target. |

GFL's Quality Focal Loss has its fixed-target minimum at `p=q`. Its modulation prioritizes disagreement with the target, rather than defining a higher target for difficult objects. The paper uses box IoU quality, while the cassette trial preserved its native pose targets. This difference explains why another generic QFL trial does not resolve the target-definition question. [GFL, Section 3 and Eq. (2)](https://proceedings.neurips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf)

Weighting must also be specified precisely. Multiplying the complete binary-cross-entropy term by a positive constant keeps the independent fixed-`q` minimum at `p=q`. Applying `pos_weight=w` only to its positive logarithmic term changes that minimum to `wq/(1-q+wq)`. This follows by differentiating the two objectives in the [official PyTorch definition](https://docs.pytorch.org/docs/2.10/generated/torch.nn.BCEWithLogitsLoss.html). Shared parameters, moving targets and finite optimization affect the trained model, so neither identity predicts an eventual accuracy change. They do show why the two weighting operations should not be described interchangeably.

### 3.2 The missing-side extent may be the weakly learned quantity

Visible extent and complete hidden extent are different supervision targets. [CrowdHuman's official annotation format](https://www.crowdhuman.org/download.html) explicitly separates visible and full boxes. [Bi-box Regression](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/CHUNLUAN_ZHOU_Bi-box_Regression_for_ECCV_2018_paper.pdf) learns separate full-body and visible-part outputs for pedestrians. These sources support keeping the target definition explicit. They neither locate a cassette boundary nor justify adding a second output head here.

Compare each candidate's four edge errors, its known-corner error, and the reference identity owning its native assignment. Nearest reference overlap in an evaluation audit need not be the target that supplied the training loss. For one-corner fronts, express the horizontal edge errors as the known-corner side and opposite side. This distinguishes a roughly correct visible anchor with excessive width from translation of the entire box. Check neighboring reference overlap separately. An overwide box does not by itself prove that the network inferred hidden geometry or shifted toward a neighboring object.

The reviewed labels remain the accepted evidence. The narrower question is whether the exact frozen PR158 training labels express the same visible-extent policy in representative partial fronts. The [training-label result](training-label-results.md) records that the earlier intervention did not introduce every subsequently clarified definition. A demonstrated mismatch in a training-eligible example would justify a bounded label correction. Evaluation photographs should remain outside any new training pool, and a poorly matched development output should not automatically become a background label.

If the training targets agree with the intended extent and have useful assignment and loss weight, the remaining issue is learning that extent. The native objective already contains CIoU and normalized L1. CIoU combines overlap, center separation and aspect ratio. A new distance would change the existing geometric penalty, rather than supply the first coordinate gradient. [CIoU paper](https://cdn.aaai.org/ojs/6999/6999-13-10228-1-10-20200525.pdf), [native loss contract](../../scripts/quality_focal_r61.py)

### 3.3 Nominal examples may receive limited useful exposure

Original image counts, final-checkpoint assignment and useful training exposure measure different things. A thin partial front can survive a transform while retaining little discriminative structure. The count of known lower corners is an annotation-availability category, not a measured occluded-area percentage. Area alone also fails to distinguish a short thin fragment from a similarly sized complete object.

SNIP studies the scale at which training instances contribute gradients. It retains appearance variation across scales while limiting the valid size range at each scale. Its paper also shows that simply ignoring larger examples can remove useful appearance variation. We borrow the need to inspect effective object scale and retained diversity. Its image-pyramid training and inference procedure is not proposed for this project. [SNIP, Sections 5–6](https://openaccess.thecvf.com/content_cvpr_2018/papers/Singh_An_Analysis_of_CVPR_2018_paper.pdf)

The earlier [augmentation audit](augmentation-audit.md) and [shape analysis](research-crop-context-r71.md) used the 142-photograph composition. Their findings should not silently become exposure measurements for the current 137-photograph training package. Start with current nominal width, height, aspect ratio, available-corner groups and source photographs. If the frozen diagnostic leaves an exposure question, a bounded replay of the actual training transforms can measure survival, clipping and transformed shape. Such newly drawn transforms describe the policy, not the historical random draws that produced this checkpoint.

A transform change is justified only by a specific adverse effect in representative training examples. Preserve image presentations, optimizer updates and difficult background when comparing it. Repeating partial-image oversampling under a new name would revisit an already tested intervention.

## 4. Reassessing the conditional NWD experiment

The earlier [CIoU/NWD mixture](research-next-models.md#4-one-conditional-localization-experiment) is a candidate to reassess, not the default next run. Wang et al.'s primary Table 1 separates regression from assignment. On their Faster R-CNN/AI-TOD setup, regression-only NWD reaches AP 12.1, compared with 10.6 for CIoU and 10.8 for IoU. The larger assignment gains answer a different question. The expanded study's NWD/RKA Table 7 also concerns assignment. Neither result establishes a benefit for a loss-only modification of the present pose model. [NWD, Table 1](https://arxiv.org/pdf/2110.13389), [NWD-RKA, Table 7](https://arxiv.org/pdf/2206.13996)

The geometry gives a useful inexpensive check before training. Let `e` contain the four predicted-minus-reference box-edge errors in input-image pixels. Expanding the Gaussian box distance gives

\[
r=W_2=\frac{\|e\|_2}{\sqrt{2}},\qquad
L_{\mathrm{NWD}}=1-\exp(-r/C).
\]

For nonzero `r`, direct differentiation gives

\[
\nabla_e L_{\mathrm{NWD}}
=\frac{\exp(-r/C)}{2Cr}\,e.
\]

Thus an exactly aligned edge has zero direct NWD gradient, while an incorrect edge is pushed toward its reference. Existing normalized L1 already supplies a corrective edge gradient. If only one edge is overextended by `d`, the NWD derivative magnitude is `exp(-|d|/(sqrt(2)C))/(sqrt(2)C)`. It decreases as that error becomes large. NWD therefore does not necessarily give a stronger correction to the severe opposite-edge errors of interest. These are box-coordinate derivatives, not a prediction of neural-network parameter updates.

The smallest meaningful follow-up, if current assignments support a regression hypothesis, is an offline gradient comparison on those assigned boxes. Use their actual owner labels and detached native target weights. Derive `C` once from the exact 3784 training boxes after nominal input resize. Compare native CIoU plus normalized L1 with the previously specified fixed 0.5 CIoU and 0.5 NWD mixture plus unchanged L1. Record the known-side and opposite-side corrective components, total objective magnitude and complete-front controls. This requires no new image inference or optimizer updates.

Proceed to a matched training notebook only if that comparison identifies a useful change in gradient allocation for the observed failure. Preserve the current 137-image reviewed training package, common initializer, native assignments, classification, pose losses, branch schedule and fixed evaluation settings. Do not import the older 142-image protocol or the papers' ranking-based assignment. Halving CIoU while adding a term with a different numerical scale is itself a consequential change and must be measured.

### Fixed cached-box gradient protocol

The [gradient module](../../scripts/compare_box_gradients_r74.py) operates after the frozen assignment pass. It reads cached boxes and creates independent box-coordinate leaves. It performs no additional image forwards, model-parameter backward passes or optimizer updates.

| Quantity | Fixed definition |
| --- | --- |
| Input scope | Every native `one2many` foreground assignment, including zero-weight assignments, from the exact training and development passes |
| Branch scope | Conditional one-image `one2many` box objective before the scheduled end-to-end branch multiplier. This does not reconstruct historical batch-training gradients |
| Native objective | `q/Z * [7.5(1-CIoU) + 1.5 normalized_L1]` |
| Candidate objective | `q/Z * [7.5(0.5(1-CIoU) + 0.5(1-NWD)) + 1.5 normalized_L1]` |
| CIoU implementation | Pinned native `bbox_iou`, evaluated after dividing boxes by each anchor's stride, retaining its epsilon and detached aspect-ratio coefficient |
| Normalized L1 | Mean absolute four-edge difference divided by `[input_width, input_height, input_width, input_height]`, equivalent to the native normalized left/top/right/bottom distance loss |
| Fixed target weight | Native detached `q` and per-image `Z=max(sum(q),1)` |
| NWD scale | Mean square-root box area over the exact 3784 unique nominal training boxes, before random augmentation, with no development fit |
| Derivatives | Float64 derivatives with respect to decoded box edges in input-image pixels, using the cached native FP32 boxes |
| Corrective projection | Inner product of the loss gradient with the unit box-error vector. A positive value means a local gradient-descent step reduces that error |
| Side comparison | One-corner targets retain the horizontal edge on the known-corner side and the opposite edge. This does not assert that the landmark coincides with the box edge |
| Near-aligned edges | Absolute edge error at most one input pixel, used only for descriptive gradient allocation |
| Case interpretation | The actual assigned-owner gradient is projected onto the separately recorded descriptive-reference error. An unassigned candidate receives zero native box supervision. No reference or weight is substituted. Cases without an overlapping descriptive reference retain their actual gradients, with reference errors and geometric projections left null |
| Reporting | All training assignments, all development assignments, each known-corner group, all 18 missed-front identities and all 50 unmatched-output identities. Multiple diagnostic anchor roles are reported separately |
| Aggregation | Report anchor statistics and one record per reference target. Per-target loss is summed over its assigned anchors. Joint gradient norms and projections use the concatenated box errors and gradients. Neither targets nor anchors are independent capture groups |

Before comparing the objectives, the module checks the native FP32 loss and gradients against actual `BboxLoss(reg_max=1)` on both six geometric fixtures and every cached image containing foreground. The fixtures cover exact agreement, left and right overextension, separated boxes, thin boxes, zero target weight and strides 8, 16 and 32. It also checks the NWD derivative against the analytic expression above. Values use absolute tolerance `2e-6` and relative tolerance `2e-5`. Native derivatives use absolute tolerance `2e-6` and relative tolerance `2e-4`. The FP64 NWD analytic check uses `1e-12` and `1e-10`. A nonpositive assigned box extent stops the comparison rather than silently clipping the geometry.

## 5. Completed diagnostic and decision

All four cells of the [current-checkpoint notebook](../../notebooks/baomai_current_assignment_r74.ipynb) have completed from published source `1b830a895493aace746188552b12e83d9948f18b`. The [result guide](current-assignment-results-r74.md) separates the 137 training photographs and 20 development photographs. The [independent replay](evidence/current-assignment-r74/independent-validation.json) reconstructs all 314 branch/image observations and 44086 primary foreground anchors. Every one of the 3784 training fronts and 658 development fronts has a positive-weight assignment in each native branch.

Twelve of the thirteen highest-scoring eligible confidence-miss candidates are assigned to their intended development reference, and all twelve have `p < q`. The thirteenth selected candidate is unassigned even though its reference has other assignments. Of the 50 unmatched outputs, 37 have foreground owners and 13 are unassigned. Thirty-nine have `p > q`. The loss already pushes many concerning scores in the desired direction at this frozen snapshot. These development targets are counterfactual diagnostic targets, not historical training supervision, and do not by themselves identify why the model did not learn them.

The NWD mixture reduces mean correction at the side opposite the known corner by 15.15% in training and 15.45% in development. Its relative allocation toward that side improves, but its absolute corrective strength falls. All 26 assigned miss-selector records have lower total corrective projection. This fixed mixture is not selected for training. The calculation does not establish that training with every possible NWD configuration would fail.

A [separate retrospective calculation](evidence/current-assignment-r74/l1-supplement/README.md) tests one fixed fourfold increase of the existing normalized-L1 gain, preserving CIoU. Opposite-side correction rises by only 1.62% in training and 1.42% in development, with additional gradient at nearly aligned edges and almost unchanged horizontal allocation. This coefficient is also not selected. No coefficient sweep or additional image inference was performed.

The native training schedule shifts one-to-many/one-to-one branch weights from 0.8/0.2 toward 0.1/0.9, while ordinary inference uses one-to-many. The coordinate-gradient diagnostic intentionally precedes those scheduled multipliers. This implemented choice supplies a more specific next question: first compare the two already-trained inference branches on the current checkpoint, then consider a matched branch-weight schedule intervention if the one-to-many path remains preferable. Neither the schedule nor a score gap alone establishes a defect. No further crop experiment is needed.

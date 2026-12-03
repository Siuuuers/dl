# R115: the smallest useful tests of scores, suppression and visible extent

3 December 2026, Asia/Hong_Kong. Research recommendation and independent saved-output review; no model execution, training, annotation change or publication by this researcher.

## Decision

Keep the corrected TRAIN release, current detector architecture, loss and ordinary stored-statistics inference. The two completed suppression replacements do not justify adoption. Next inspect the **current native assignment and quality targets from the saved dense arrays**. A new loss or larger model is not yet selected. The assignment replay can precede any new checkpoint forward or GPU notebook.

This recommendation uses repository commit `e28411474bb8acf33afa50708c33c40fc0e3fbe9`, its [R114 companion](https://github.com/Siuuuers/dl/blob/e28411474bb8acf33afa50708c33c40fc0e3fbe9/docs/thesis/research-training-label-return-r114.md), and the verified R113 return. Paper definitions are recorded below and in [sources.json](sources.json). The suppression parameters and initial recommendation were communicated before this researcher received the R115 treatment outcomes. The completed verification below is a later addition; the specified parameters were not changed.

### Completed suppression comparison: retain the existing rule

The parent executed the two frozen alternatives once. The subsequent independent scalar check reproduces all 40 baseline and 80 alternative image comparisons, every event and proposal identity, all measurements and all reference-level outcomes. No new setting, detector forward or training update was introduced by that review. See [independent-review.md](postprocess-independent-review.md).

| Primary checkpoint and rule | Misses | Duplicates | Other extras | 5px complete pairs | 10px complete pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh control, existing hard NMS | 11 | 3 | 18 | 567 | 582 |
| Fresh control, Gaussian sigma 0.5 | 13 | 0 | 13 | 567 | 582 |
| Fresh control, DIoU epsilon 0.5 | 11 | 4 | 18 | 567 | 582 |
| Corrected-label candidate, existing hard NMS | 10 | 0 | 15 | 570 | 583 |
| Corrected-label candidate, Gaussian sigma 0.5 | 12 | 0 | 10 | 570 | 583 |
| Corrected-label candidate, DIoU epsilon 0.5 | 10 | 2 | 16 | 570 | 583 |

Candidate Soft-NMS gains no reference and loses image 10/R032 and image 88/R043. DIoU changes no detection identity and adds unwanted outputs. Unchanged complete-pair counts do not cancel the partial-front losses. For R001, the center-distance correction is only about 0.000603, leaving DIoU about 0.790816; the useful Gaussian-decayed proposal finishes around 0.09566, below the unchanged score gate. This is a coupled score-decay trace, not merely one multiplication. Both tested replacements are rejected for current adoption. No further suppression setting is selected from these adverse results.

## What the present errors allow us to test

The corrected-label candidate has **10 misses, zero formal duplicates and 15 other extras** on the reused 20-photo, 666-front development reference. Its missed-front stages are eight score failures, one suppression failure and one failure of dense geometry. None first fails at top300 or final matching. All 583 complete fronts are detected. Complete-pair counts are 570/583 at 5 pixels and 583/583 at 10 pixels, but the common-endpoint mean, median and p95 are worse than in the fresh control. These are the current constraints, not paper results.

For image 8 R001, the eligible proposal at anchor 239 has score 0.355513 and reference IoU 0.545346. The retained competing proposal at anchor 14759 has score 0.413813 and reference IoU 0.468026; their mutual IoU is 0.791419. This establishes an output ordering and suppression mechanism. It does not establish the competing proposal's physical owner or its training assignment.

A score-nonincreasing suppression replacement cannot recover any of the eight references whose **maximum eligible dense score** is already below 0.25. A selection-only rule cannot produce eligible geometry for image 88 R057, whose maximum dense IoU is 0.464279. Thus the nine other misses are outside the direct recovery scope of the two suppression tests. These algorithms may still change other outputs, matching representatives and corner results.

## 1. Saved-output test: exactly two suppression replacements

Use both returned checkpoints, the same stored native one-to-one pools, original score gate, inverse-letterbox mapping, clipping, reference and scorer. Replace only the final postclip suppression step. Replay the complete eligible input pool, including candidates suppressed by the control; operating on final detections would make a recovery test invalid. Require exact control reproduction before either alternative. Record native pool/tie order and original as well as updated scores.

### A. Gaussian Soft-NMS, sigma = 0.5

Bodla et al. define a Gaussian update for every remaining proposal after selecting the current highest score:

\[
s_i\leftarrow s_i\exp[-\operatorname{IoU}(M,b_i)^2/0.5].
\]

Their main experiments use sigma 0.5. Re-select the maximum after each update; Gaussian Soft-NMS has no separate overlap cutoff. Retain the project's strict final score greater than 0.25. This measures a new operating score after decay, so retain both score versions. It is a fixed algorithm test, not proof of calibrated probabilities. [Paper, Eq. 4 and Section 6.1](https://openaccess.thecvf.com/content_ICCV_2017/papers/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.pdf).

**Falsifiable question:** does gradual removal reduce other extras or preserve a suppressed useful proposal without losing already detected references or accepted known-corner outcomes? The decay can lower useful overlapping fronts below the gate. In a single selection step survival requires `original_score * exp(-overlap**2 / 0.5) > 0.25`; additional steps can only reduce that score further. Do not add a confidence relaxation after seeing a failure.

### B. Plain DIoU-NMS, epsilon = 0.50

Zheng et al. define `D = IoU - center_distance_squared / enclosing_diagonal_squared`; suppress if `D >= epsilon`, following their Eq. 13 comparator. Use coefficient/exponent one and epsilon 0.50. Their experiments preserve each detector's existing NMS threshold: 0.45 for their YOLOv3/SSD and 0.50 for Faster R-CNN. Retaining 0.50 here follows that preservation principle; it is not the paper's claimed universal YOLO setting. [Paper, Eq. 13 and DIoU-NMS discussion](https://cdn.aaai.org/ojs/6999/6999-13-10228-1-10-20200525.pdf).

**Falsifiable question:** does accounting for separation between box centers avoid a harmful overlap-only suppression in this exact pool without extra duplicate outputs or corner losses? At identical centers the distance correction vanishes. The method leaves scores unchanged, so a higher-scored poorly fitting proposal remains first unless earlier selections alter its survival. This is an output-selection change, separate from the existing CIoU-based training machinery.

### Common limits and outcome ledger

Use the project's continuous-coordinate box convention, not an unannounced inclusive-pixel `+1` port. Preserve strictness at the existing score gate and explicitly report the DIoU equality rule. No sigma/epsilon/score grid, additional cap, view fusion, or post-hoc variant is proposed. Distinguish the intervention's cap from any already completed native cap.

For each checkpoint and rule, retain output identities, scores, suppressed-by trace, gained/lost references, duplicates, other extras, empty-image outputs, all complete-pair threshold crossings, and common known-endpoint distances. A lower extra count accompanied by lost true fronts is an adverse tradeoff, not an unqualified improvement. Do not collapse the detection/corner vector into a new invented scalar. A development-only win would still require confirmation before promotion.

## 2. Highest-information next diagnostic: current targets from cached outputs

The verified `evaluation/native-stage-arrays.npz` contains all 19,320 decoded anchors, with box, class score and corner fields, for both arms and all 20 images. Existing [audit_native_quality_r106.py](https://github.com/Siuuuers/dl/blob/e28411474bb8acf33afa50708c33c40fc0e3fbe9/scripts/audit_native_quality_r106.py) already demonstrates a hash-verified native assigner replay and independent NumPy arithmetic without loading or forwarding a model. Its old input hashes, R102 references and conclusions must not be reused as current results.

The initial recommendation was a native-only replay of both R114 arms against all R111 references, with full-image competition retained. The parent subsequently selected that baseline plus **one conditional alternative: use CIoU alone only for references with exactly one known corner**, leaving the zero- and two-corner formulas unchanged. This is 80 native assignment calls including 12 empty-image calls, zero model calls, and no parameter training. It differs from the historical global box-only treatment; it remains a target diagnostic rather than a selected training loss. Include the three empty images. Work in the original unclipped model coordinate system; preserve the native float32 reference/preprocessing round-trip and source hashes. Reconstruct anchors and strides exactly. Do not feed clipped final boxes to the assigner or restrict the reference set to missed targets.

For every missed front, every emitted extra, the R001 competition, and all detected partial-front controls, retain:

- Native foreground status and assigned reference index; use the actual foreground mask, not `q > 0`, to define foreground.
- Ordinary evaluation IoU separately from nonnegative CIoU, known-point OKS, their native mixed overlap Q, unnormalized alignment and final normalized class target q.
- Predicted p, p minus q, selected owner/anchor, current eligible rank, geometric eligibility and the final output stage.
- Each member of a competition, rather than a single convenient best-looking anchor. For cross-arm records, distinguish the same anchor from each arm's independently selected best eligible anchor.

The pinned native formula uses nonnegative CIoU and known-corner OKS, not plain evaluation IoU. For known corners Q is their mean; with none Q is the box component. Alignment uses `p**0.5 * Q**6`, native eligibility/conflict handling, and normalization. The native minimum candidate-search extent already protects very thin boxes against the simplistic assumption that no center can enter them. See the repository's [score/assignment contract](https://github.com/Siuuuers/dl/blob/e28411474bb8acf33afa50708c33c40fc0e3fbe9/docs/thesis/research-score-assignment.md).

TOOD motivates inspecting both assignment and quality weighting: its alignment is a score/overlap product, with positive targets normalized per instance. It does not imply that an already task-aligned pose implementation lacks task alignment, nor that changing its exponent is beneficial. [Primary paper, Section 3.2](https://openaccess.thecvf.com/content/ICCV2021/papers/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.pdf).

**Falsifiable branch A:** an overextended emitted extra receives a positive target that favors its current extent, while a geometrically useful alternative receives weaker or no positive assignment. That would support a specifically scoped target/ownership investigation. It would not yet support a global box-only loss or inference use of ground truth.

**Falsifiable branch B:** useful assigned candidates have p below q, while harmful competitors are actual background or have p above q. The local objective already requests the useful ordering. Stronger versions of the same pointwise gradient do not establish a better shared parameter update; this shifts the next question toward optimization and training exposure.

These are reference-conditioned, final-checkpoint assignments on unaugmented development images. They are not historical TRAIN masks or independent physical ownership labels. Report native results and the exactly-one-known-corner contrast separately. Its selection does not erase R106's adverse global box-only evidence or establish a gain in detection, corners or learned parameters.

### Completed assignment result: preserve native quality for now

The frozen contrast completed 80 native and 80 NumPy assignment calls, including the 12 empty-image calls in each implementation, with no detector execution. Foreground, owner, candidate-eligibility and final-mask checks pass exactly; maximum target difference is about 1.79e-7. The subsequent [retained-array review](assignment/saved-array-review.md) independently checks all 2,664 reference/role/condition rows, assigned score/target/owner fields and reference overlaps without another native call.

Every reference receives one native positive in both checkpoints. For the candidate's ten misses, eight positive owners have eligible box geometry and all ten have scores below their assigned targets. All fifteen emitted extras are native background with zero targets. However, **25 of the 656 correct final matches are also native background**, so the background label is not a runtime certificate that a prediction should be discarded.

For R001, the native positive is anchor 238 with score 0.168233, target 0.831095 and reference IoU 0.764116. Both the useful but suppressed anchor 239 and the extra anchor 14759 have zero final targets. The mixed pair quality already favors 239 over 14759. Stronger negative pressure on these two proposals would lower both; it does not by itself establish that the actual positive will rise or that shared classifier updates will improve the final ordering.

The one-known-corner CIoU alternative changes thirteen assignments per checkpoint: eleven currently detected references and two misses. All thirteen selected boxes improve their reference overlap. On the candidate's sixty one-corner references, eligible selected boxes increase 58→59, but selected boxes with current scores above 0.25 decrease 52→41 and mean normalized target decreases 0.873342→0.782862. These are **changes in which fixed predictions are selected for supervision**, not newly lowered model scores or measured recall losses. Zero/two-known assignments and targets remain identical in this executed contrast.

The informative exception is image 53/R022. Native assignment selects ineligible anchor 245, with score 0.307916, mixed quality 0.631652 and reference IoU 0.358647. Eligible anchor 242 already has higher mixed quality 0.760704, but much smaller score 0.001968; its alignment is 0.008596 versus 0.035244 at 245. The current confidence term participates in choosing the less accurate positive. The alternative selects 242 at IoU 0.645256 with target 0.543040. This isolates a score/quality-selection mechanism; it does not establish that this alternate supervision would be learned successfully or preserve the eleven detected controls whose owners change.

The evidence favors keeping native quality while examining how suitable positive targets are realized during training. The source-conditioned arithmetic does not justify another immediate loss switch or a further parameter sweep. A future passive training observer could examine positive-owner stability, transformed-label survival and score/quality ordering during the already motivated second paired-seed confirmation; such instrumentation would need its own unchanged-training guard and bounded capture plan.

## 3. Checkpoint diagnosis and training have separate entry conditions

**Checkpoint diagnosis, only after branch B evidence:** use a predetermined cohort of current failure competitions and detected partial controls to inspect combined classifier influence at fixed features, with one stored-statistics inference definition and a fixed batch composition. If testing TRAIN behavior, distinguish it from EVAL behavior explicitly. Do not compare derivatives produced by different BatchNorm modes as if they isolated a loss. Restore parameters, buffers, modes, RNG and caches. No updated checkpoint is deployed from such a probe. If actual saved optimizer state is absent, do not claim a reconstruction of its historical AdamW step.

The R100 observer already established that individual pointwise requests and actual shared classifier updates can disagree. R112 established mixed normalization sensitivity. Repeating either result on a few favorable current cases would be less informative than first determining current q and ownership.

**GPU use, if the user chooses a next training run:** the clean confirmation remains a separately frozen second paired seed of the same original-versus-corrected labels, initializer, 200-epoch recipe and final-epoch selection. The first pair used 463 actual optimizer updates per arm; epochs alone are not evidence of convergence. This tests seed sensitivity, not unseen-scene generalization. A new loss experiment would need its own demonstrated mechanism and a single changed factor; do not combine loss, augmentation, threshold and architecture changes.

VarifocalNet uses quality-weighted BCE on positive targets and a focal term on negatives. At its usual alpha 0.75 and gamma 2, its zero-target term is exactly 0.75 times exponent-two QFL under identical logits, targets and normalization. For a fixed positive q, the BCE optimum remains p=q. Thus VFL alone does not repair an inappropriate target or restore stronger negative pressure; it is not presently selected. [Primary paper, Eq. 2 and Section 5.1.1](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.pdf).

## Three unresolved blind spots that can change the decision

1. **Score meaning and joint accuracy are different.** The task already includes all identifiable visible fronts; downstream robot control remains outside scope. More 5-pixel successful pairs and worse typical endpoint distance coexist, so retain both detection coverage and complete/common-endpoint outcomes. A pose-quality score is not a calibrated probability of physical ownership, and a single known corner does not establish the opposite visible boundary. This requires clearer measurement, not a new target definition or a blocking deployment interview.
2. **Source labels and consumed supervision differ.** The top-boundary image-114 treatment changes consumed label tensors in 189/200 presentations; the remaining 11 are not absent image exposures. Current evidence lacks original-row survival mappings. A future observer can log those mappings at the actual transform, preserving the native recipe. This is not grounds to disable cropping or rotation now.
3. **The evaluation scenes have been repeatedly reused.** One paired seed controls this run, not new rack arrangements, capture sessions or illumination. The moving arm-mounted camera also makes a permanent image-row or border filter an unsupported assumption. A second seed and a separate acquisition cohort answer different questions; neither supplies the other's evidence.

The preceding three points use project evidence and explicit open questions. No new border filter, occlusion completion, hidden-corner invention, bigger network, or synthetic image augmentation is selected.

# After PR165: distinguish score pressure from the target and the surviving object

30 November 2026, Asia/Hong_Kong.

## Decision

The next experiment should remain small: **a frozen training-mode batch diagnostic comparing QFL with the already specified background-only 50:50 BCE/QFL mixture**, with model backward calculations but zero optimizer updates. The completed cache audit shows why this intermediate measurement is useful: per-image evaluation normalization amplifies empty photographs, while actual training also changes normalization, BatchNorm behavior and gradient routing. A full paired training run remains conditional on this diagnostic. Keep foreground targets and the inference pipeline fixed; do not combine a foreground-target change, stronger suppression and a new loss in one arm.

The returned diagnostic gives the background mixture a concrete mechanism to investigate, but its complete per-image background gradient budget increases much more than the selected-output table suggests. That ratio must not be presented as the ratio in real training batches. The diagnostic also identifies a separate problem that background weighting cannot directly solve: many unwanted outputs are native foreground, and some have targets above the operating score cutoff. The [independent case audit](evidence/qfl-assignment-r91/audit.md) and [complete cached analysis](evidence/qfl-assignment-r91/cache-analysis.json) make this separation concrete. A wider search over filters would obscure it.

Misses, duplicates and other unmatched outputs remain the primary outcomes. Five-pixel corner accuracy remains a secondary measurement. No numerical exchange rate between the three primary errors is assumed. This note interprets frozen, label-conditioned diagnostics; it does not report a newly trained model or a deployment improvement.

## 1. What the returned assignment diagnostic establishes

[PR165](https://github.com/Siuuuers/dl/pull/165) returns the r90 diagnostic for the original paired native/QFL checkpoints. The declared run contains forty image forwards, eighty branch outputs and 160 assignment records, with no optimizer updates or backward passes. The twenty development photographs have already been inspected repeatedly. They are not a new test set or a verified consecutive-frame sequence.

For the QFL checkpoint, the original operating outputs under the corrected 658-front r73 reference have the following assignment composition:

| Original evaluation category | Outputs | Native foreground | Native background | Target above 0.25 |
| --- | ---: | ---: | ---: | ---: |
| Matched | 643 | 639 | 4 | 637 |
| Duplicate | 17 | 10 | 7 | 8 |
| Other unmatched | 65 | 36 | 29 | 18 |
| All unmatched | 82 | 46 | 36 | 26 |

The native assignment and the evaluation matcher answer different questions. Native foreground means that the training assigner selects an anchor for a reference under its training rules. Evaluation matching judges the selected outputs, with its own overlap requirement and one-to-one ownership rule. Consequently, native background does not mean that the output depicts empty physical space: four evaluated matches are native background in this frozen reconstruction. Their scores range from about 0.726 to 0.863, so the proposed mixture actually weakens their direct downward derivative at these fixed values, as Section 3 explains. Their existence does not establish increased direct harm; it establishes that an unchanged foreground term alone cannot guarantee protection of all useful detections. Conversely, native foreground does not establish that an output is a correct unique detection.

The 82 unwanted original outputs separate into 36 background outputs, twenty foreground outputs with targets at or below 0.25, and 26 foreground outputs with targets above 0.25. These are **fixed-target compatibility groups**, not predictions that training would remove 56 outputs or retain exactly 26. Geometry, assignments, scores and competition can all change during training.

The previous complete-rule replay must remain distinct from these identity groups. On r73, unchanged QFL has 15 misses, seventeen duplicates and 65 other unmatched outputs; QFL with the existing additional 0.50 suppression has nineteen misses, zero duplicates and 41 other unmatched outputs. The returned table contains two retained identities that were duplicates **before** additional suppression. They are not two final duplicates. Once the surviving set is freshly matched, those identities can become the surviving matches for their references. The [complete recipe matrix](evidence/detection-priorities-r90/matrix.csv) and [case changes](evidence/detection-priorities-r90/corrected-reference-case-changes.json) preserve the distinction between output identities and final evaluation roles.

That distinction matters for intervention design. Penalizing an identity simply because it was once a duplicate can remove the valid representative that remains after another box is suppressed. A duplicate label belongs to a prediction together with its competing output set, score ordering and matching rule.

## 2. Why changing a loss coefficient cannot resolve every positive duplicate

Let the score be \(p=\sigma(z)\), the detached native target be \(q\), and

\[
B(p,q)=-q\log p-(1-q)\log(1-p).
\]

The project's beta-two Quality Focal Loss is

\[
L_Q(p,q)=(p-q)^2B(p,q).
\]

This is the continuous-target form introduced by Generalized Focal Loss [1], applied here to the project's native pose-aware targets. Those targets are not simply the raw box IoU used in the original paper's description. Differentiating with respect to the logit gives

\[
\frac{\partial L_Q}{\partial z}
=(p-q)\left[(p-q)^2+2p(1-p)B(p,q)\right].
\]

For interior scores, the bracket is nonnegative. The direct score-gradient direction therefore follows the sign of \(p-q\): the term pushes a score toward its target. The fixed-target global minimum is \(p=q\). BCE has the same fixed-target optimum, and multiplying either loss by a positive constant does not move it. These statements hold with the target, assignment, geometry and common positive normalization frozen; they are not descriptions of the complete coupled training trajectory.

A simple counterexample shows the limitation. Suppose two candidates for one physical front each receive \(q=0.8\). At \(p=0.8\), both QFL terms are minimized, and both scores exceed 0.25. Rescaling the loss does not teach which candidate should be the unique output. Suppression or an explicitly relational assignment/target mechanism must supply that distinction.

Varifocal Loss is a useful comparison, but it does not remove this logical limitation. Its positive branch is \(qB(p,q)\), and its negative branch is \(-\alpha p^\gamma\log(1-p)\) [2, Eq. 2]. A fixed positive target still has optimum \(p=q\). With \(\gamma=2\), its background branch is a scaled copy of QFL's zero-target branch; adopting a standard implementation does not automatically increase background suppression. Rank & Sort Loss orders positives by localization quality as well as ranking them above negatives [3]; ordering positive alternatives is also different from declaring all but one incorrect.

Nor does replacing a pose-aware quality with raw IoU automatically align a soft score target with the evaluation acceptance rule. For example, a hypothetical IoU target of 0.45 is above a score cutoff of 0.25 while failing an IoU matching requirement of 0.50. This is a mathematical counterexample, not a newly observed project case. A quality score, a probability of object presence and a probability of being the unique accepted output are different quantities.

The practical question for the 26 above-cutoff foreground extras is therefore: **which reference owns each candidate, what makes its target large, and which other candidates represent that same reference?** Changing a global coefficient cannot answer those questions.

## 3. The background mixture has a score-dependent effect

For actual native background, \(q=0\), so

\[
L_Q(p,0)=-p^2\log(1-p),\qquad
\frac{\partial B(p,0)}{\partial z}=p.
\]

The ratio of the QFL and BCE logit gradients is

\[
r(p)=\frac{\partial L_Q/\partial z}{\partial B/\partial z}
=p^2-2p(1-p)\log(1-p).
\]

Solving \(r(p)=1\) gives an interior crossover at approximately

\[
p_*=0.7023634450.
\]

For the fixed mixture \(L_M=(B+L_Q)/2\), the direct background gradient is \(p(1+r(p))/2\). Relative to QFL alone, the mixture strengthens downward score pressure below the crossover and weakens it above the crossover. It is not uniformly stronger background suppression. The crossover is derived from the equations; it is not a proposed score threshold or a new tuned parameter.

| Background score | QFL/BCE gradient ratio | Mixture/QFL gradient ratio |
| --- | ---: | ---: |
| 0.01 | 0.000299 | 1672.760 |
| 0.10 | 0.028965 | 17.762 |
| 0.25 | 0.170381 | 3.435 |
| 0.50 | 0.596574 | 1.338 |
| 0.70 | 0.995669 | 1.002 |
| 0.80 | 1.155020 | 0.933 |
| 0.90 | 1.224465 | 0.908 |

These are scalar derivatives before the common native gain and denominator. Identical positive scaling cancels in their ratios. A positive derivative means that gradient descent directly lowers that logit; actual shared-parameter updates need not change every logit in the same direction.

The reported r73 original-output gradient sums are consistent with this nonuniform behavior. Combining the duplicate and other-unmatched groups, downward logit-gradient mass changes from approximately 0.0153770 under QFL to 0.0219181 under the background mixture, a 42.54% increase. Matched-output downward mass changes from approximately 0.0134377 to 0.0129883, a 3.34% decrease. These are sums of selected, natively normalized direct score derivatives. They are not a gradient norm of the shared network, and they are not a forecast of a 42.54% reduction in extras.

The very large *relative* change at low scores is the reason to inspect every background anchor, including anchors absent from the operating outputs and anchors in empty photographs. For example, at \(p=0.01\), the unnormalized QFL derivative is approximately 0.00000299, while the mixture derivative is 0.00500149. The absolute value per anchor remains small, but many such anchors can accumulate. Focal Loss was developed specifically to reduce the collective influence of numerous easy negatives in dense detection [4]. The returned selected-output table alone therefore cannot establish an appropriate complete training gradient budget.

The complete returned r73 QFL cache makes that concern concrete. Summing the natively normalized terms across the twenty development photographs gives:

| Native branch and quantity | QFL | Background mixture | Mixture/QFL |
| --- | ---: | ---: | ---: |
| One-to-many background loss, 379,849 anchors | 0.294920 | 3.462087 | 11.74 |
| One-to-many background downward logit-gradient mass | 0.419617 | 3.337644 | 7.95 |
| One-to-many whole classification loss | 0.433023 | 3.600190 | 8.31 |
| One-to-one background loss | 0.221196 | 1.602751 | 7.25 |
| One-to-one background downward logit-gradient mass | 0.330482 | 1.524594 | 4.61 |

Foreground terms are unchanged in this calculation. The selected unwanted-output derivative increase of 42.54% must not stand in for the whole one-to-many background increase of about 695%. Equally, that whole-cache ratio must not stand in for a training-batch ratio. All table entries sum separately normalized single-image evaluation terms before the native branch-schedule weights.

The three empty development photographs account for **89.06% of the incremental one-to-many background downward mass**: their sum changes from 0.058343 to 2.657073. The seventeen nonempty photographs change from 0.361274 to 0.680571, a ratio of about 1.884. An empty image has no positive target sum, so its individual denominator is clamped to one. In a mixed training batch, native classification uses the total target sum over the entire batch, clamped once; the empty-image terms share the positive images' denominator. Summing clamped per-image normalizers would not reproduce that operation.

Pooling the cached numerators and unclamped target sums into fixed groups of four is therefore a useful algebraic sensitivity check. With the archived image order and native batch-size multiplier, the one-to-many background derivative sum changes from 0.395365 to 0.813179, approximately **2.057 times**, under the mixture. This is much smaller than the separately normalized 7.95-times ratio. The groups are fixed by archive order rather than chosen to improve the result. Such pooling does not rerun training-mode BatchNorm, rectangular batching, augmentations or assignment on changed predictions, so it remains a normalization counterfactual rather than a training replay.

These numbers justify measuring actual batch losses and shared-parameter gradients before a costly training pair. They do not prove that the mixture is unstable. For scale, the same-array BCE background derivative mass implied by the mixture identity is approximately 6.255672, so the mixture is still about 0.534 of that BCE value. This algebraic comparison is not evidence that the native-trained checkpoint and QFL checkpoint have identical optimization behavior.

A cap or adaptive mixture does not follow uniquely from the measured ratio. Choosing a cap would introduce a new gradient budget, and adaptive normalization would require specifying whether its scale participates in differentiation. Either could weaken the moderate-score background signal that motivates the experiment. Keep these as possible responses to an observed training failure, rather than introducing an untested extra mechanism before the fixed mixture has a controlled assessment.

The background condition must use the actual native foreground mask. A foreground anchor with a zero target remains foreground for this intervention. The [r90 implementation](../../scripts/analyze_qfl_assignment_r90.py) already makes that distinction and preserves the native target-sum denominator and gain for all four objectives.

## 4. One bounded next experiment

### 4.1 Preserve the cache-only decision record

Use the returned logits, masks, owners, quality components and geometry; no further image inference is required for this stage. The record should contain:

1. **The complete background budget.** For each checkpoint, native branch, reference and image, retain anchor counts and the native-normalized background gradient sums, with low-score contributions and empty photographs visible. Compare QFL and the already specified 50:50 background mixture. Keep signed foreground contributions separate; do not interpret their sum as a shared-parameter gradient.
2. **Useful detections alongside unwanted outputs.** Include every original match, the six useful QFL recoveries, the remaining misses and the actual final representatives after each existing output rule. Record native owner, evaluation owner, score, target, box quality and available-corner quality. Do not infer a training owner from the nearest evaluated box.
3. **Local suppression competition.** For the losses caused by additional 0.50 suppression, retain the selected box, its suppressor and the affected reference identities. Recompute matching after filtering. A connected overlap component must not be collapsed to one object: a broad prediction can connect two valid neighbors.

The purpose is a decision about one intervention, not selecting a new coefficient or cutoff from these twenty photographs. The existing native BCE objective supplies a useful scale reference for the complete budget. No universal acceptable ratio is invented.

### 4.2 Prospective notebook: frozen training-mode batches

This is a ready-to-implement protocol, not a validated or executed new GPU notebook. Its question is whether the background mixture materially changes the local parameter-gradient balance under the real batch computation, and how much of the evaluation-cache ratio was due to normalization.

| Item | Fixed protocol |
| --- | --- |
| Data | Original 142-photo cohort and native production loader, batch size four, existing 1280-pixel recipe, workers zero and a declared existing seed. Select by label composition, not by loss values: the first mixed empty/nonempty batch containing a one-known-corner front, and the first nonempty-only batch containing such a front. If either does not occur, report it rather than searching seeds. |
| Inputs | Materialize each selected batch once after native augmentation/preprocessing. Save exact image tensors, labels, image identities, augmentation seed/state, shapes and hashes. Reuse these bytes for both objectives and both weight snapshots. Record original and post-augmentation empty-image status separately. |
| Weight snapshots | Original common initializer and the returned QFL checkpoint. This gives four measured forward graphs in total. The latter is a frozen returned-model snapshot, not a reconstruction of its historical training trajectory. |
| Mode and state | Use native training mode. Enable deterministic algorithms and the pinned precision configuration; fail visibly if an unsupported nondeterministic operation occurs. Save every parameter, buffer, module-mode flag and relevant Python/NumPy/Torch CPU/CUDA RNG state. Restore the snapshot before each batch and restore buffers after gradient collection. Count all forwards, gradient calls and state restoration checks. |
| Objectives | One forward graph per snapshot/batch serves both objectives. Obtain native detached targets, masks and owners once per head. Reuse the same nonclassification terms. Form the candidate as QFL total plus half of the background BCE-minus-QFL term, preserving class gain, batch target-sum normalization and the native batch-size multiplier. Foreground with a zero target remains foreground. |
| Head schedule | Preserve both native heads. Store unweighted branch terms and the declared native weights used in each snapshot: epoch-one 0.8/0.2 at the initializer and the terminal 0.1/0.9 context for the returned snapshot. These are declared diagnostic contexts, not inferred historical optimizer states. |
| Updates | Use autograd to obtain the requested gradients; make no optimizer, scheduler or EMA update and perform no gradient clipping. Do not call the training loop merely to stop after an arbitrary number of steps. |

Training mode is essential for more than BatchNorm. The pinned Ultralytics 8.4.182 `Detect.forward`, inherited by `Pose26`, detaches the feature inputs to the one-to-one branch during training but not evaluation [8]. An evaluation-mode backward would therefore introduce a one-to-one gradient route into the backbone that is absent in native training. The existing [branch-schedule implementation](../../scripts/branch_schedule_r76.py) already verifies the pinned head-source hash. Reuse that check in the new diagnostic.

BatchNorm updates running buffers in training mode [9]. Computing both objectives from one forward graph gives them the same batch statistics and random draws. Restore the saved buffers only **after** all gradients from that graph are collected; modifying saved state while the graph is live can invalidate a backward computation. The final parameter/buffer hashes must match the initial snapshots after restoration. This is frozen-weight measurement with explicitly restored temporary state, not an assertion that training-mode forwards never change buffers.

Report two levels of derivatives. First, retain native-normalized direct derivatives with respect to both heads' raw logits, partitioned by foreground, background, empty-image membership and the already used score bins. Verify the fixed-foreground identity and scalar derivative formula using autograd. Second, obtain parameter gradients for classification, unchanged geometry/pose losses, and the mixture increment on that same graph. Report absolute norms, changes and dot products/cosines by actual parameter groups: shared backbone/neck, each classification head, and geometry/RLE parameters. Deduplicate parameters by identity and distinguish structural absence of a gradient from a connected numerical zero. The one-to-one classification term must not reach the shared backbone in the training graph; the shared RLE flow model can still receive geometry gradients from both branches.

For a parameter group, let \(g_Q\) denote the complete QFL gradient and \(\Delta g\) the mixture increment. Then \(g_M=g_Q+\Delta g\) can be checked directly. Their norms and alignment reveal local magnitude and cancellation under this precise computation. They do not predict detection gains, the AdamW update with its accumulated moments, behavior after clipping or gradient accumulation, future assignments, or generalization. Undefined cosines for zero-norm groups must remain undefined. No numerical norm-ratio or cosine threshold is introduced as an acceptance gate.

The outcome is a small, reproducible mechanism record. Finite gradients, correct routing and reproducible inputs are correctness requirements. Favorable gradient directions are not recognition results. The four matched/background development cases and six useful recoveries remain explicit evaluation cases for any later training comparison; two selected training batches cannot prove their preservation.

### 4.3 If the batch diagnostic supports it, test only the background mixture

The prospective controlled comparison is original QFL versus QFL on foreground plus \((B+L_Q)/2\) on background. Reuse the original 142-photo loss-pair cohort and initialization if the scientific claim concerns that pair; the later 137-photo classification-strength runs are a different experimental population. Fix the paired seed, source/runtime, data order, augmentation, optimizer schedule, checkpoint-selection rule and output rules before training. A second paired seed would test repeatability rather than select the nicer first result.

Report the full primary vector \((N_{miss},N_{duplicate},N_{other})\), per-reference gains and losses, empty-image outputs and the secondary corner measurements under the same exact output rules in both arms. Keep unchanged output and the already measured additional-0.50 output distinguishable. Changing the detector's native suppression threshold is not automatically equivalent to applying an extra rule to its saved outputs.

The hypothesis is supported only by the trained detection outcomes. An improvement in downward gradient mass is a mechanism check. If misses worsen while extras improve, the result is a trade-off unless the user supplies a cost preference; if every primary count is no better, the candidate does not improve that operating point. A five-pixel threshold crossing alone does not decide this comparison.

This training modification adds no inference component. It does not directly change the 46 foreground extra terms in the frozen r73 table, and it makes no promise to preserve all useful detections through shared-parameter training. It is the most limited intervention that tests the newly measured background mechanism.

## 5. What remains worth refining if foreground alternatives dominate

TOOD's task-alignment target uses instance-level normalization to retain supervision for difficult instances while reflecting localization quality [5]. The earlier project box-only replay already lowered one-known-corner mean targets from about 0.626 to 0.466 in the native model and 0.644 to 0.477 in QFL. Removing the known-corner contribution wholesale would repeat an existing counterfactual and could weaken the partial fronts this project needs to recover. The new target-quality analysis should instead compare the actual unwanted owners with useful partial-front owners.

The returned case audit narrows the question. All eleven final r73 additional-0.50 other extras whose target exceeds 0.25 have exactly one known corner. Their known-corner OKS values are approximately 0.9758–0.9989, while their clamped CIoU values are approximately 0.2078–0.4610. The native owner is the same reference as the greatest-overlap association in each case. This supports examining the quality combination on actual owners, rather than assuming these eleven cases are assigned to the wrong neighboring reference. It does not establish that removing corner quality improves training or preserves the useful partial fronts.

The accompanying fixed-owner counterfactual replaces mixed quality with clamped CIoU and recalculates the alignment/target normalization while preserving the original foreground membership and owners. Nine of these eleven unwanted targets fall to 0.25 or below, and their mean changes from approximately 0.518 to 0.117. However, three of 41 current matched one-corner targets also fall to 0.25 or below. For the useful recovery `new_000008/R001`, the counterfactual changes the direct classification direction from increasing to decreasing the current score. This exposes both the mechanism and a concrete cost. It neither reruns native top-k/conflict assignment nor predicts new detections; no blanket box-only target change is selected.

A distinct, later hypothesis is to change **secondary-candidate targets**, rather than multiply their losses. Align-DETR's published formulation ranks candidates for each reference and uses a target factor \(t_c=e^{-r/\tau}q\), preserving the rank-zero factor while decreasing later ones [6, Eq. 4]. This provides a primary-source example of making supervision express different confidence expectations for alternatives. Its final layer still uses one-to-one matching; the paper does not establish that copying target decay into this pose detector would remove duplicates. The published BMVC formulation also differs from the earlier IA-BCE preprint, so their loss equations must not be conflated.

Only investigate such a target change after the owner ledger shows unwanted same-reference alternatives and checks that a proposed ranking preserves useful or sole eligible representatives. An isolated diagnostic would distinguish changing the classification target on fixed owners from recomputing assignment or changing regression weights. Do not add a decay-parameter sweep to the background-mixture experiment. This is a reserve hypothesis, not an adopted loss or a newly measured result.

Learning NMS supplies a complementary conceptual lesson: whether a box should survive depends on its neighbors, and its supervision uses prediction-dependent matching to penalize excess detections [7]. The paper discusses Hungarian matching in prior work but uses score-ordered evaluation-style matching for its own labels. Its additional joint-rescoring network is not required for the next experiment. The immediate use of that literature is to make the project's competition audit correct.

The earlier partial-positive BCE increase and the recent whole-classification-gain trials already show why stronger foreground pressure is not an unexplored solution. The [two-seed classification-strength result](classification-gain-results-r89.md) did not repeat a detection benefit. The present investigation changes the scientific question from “can we push scores harder?” to “which native terms and output relationships create the unwanted predictions?”

## Primary sources

[1] X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” *NeurIPS*, 2020. Equation 2 and its fixed-target optimum. <https://papers.nips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf>. The derivatives and numerical crossover above are project derivations from the beta-two objective.

[2] H. Zhang, Y. Wang, F. Dayoub and N. Sunderhauf, “VarifocalNet: An IoU-Aware Dense Object Detector,” *CVPR*, 2021, pp. 8514–8523. Equation 2 separates quality-weighted positives and focal-weighted negatives. <https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.pdf>.

[3] K. Oksuz, B. C. Cam, E. Akbas and S. Kalkan, “Rank & Sort Loss for Object Detection and Instance Segmentation,” *ICCV*, 2021. Ranking positives above negatives and sorting positive localization qualities. <https://openaccess.thecvf.com/content/ICCV2021/papers/Oksuz_Rank__Sort_Loss_for_Object_Detection_and_Instance_Segmentation_ICCV_2021_paper.pdf>. Author implementation: <https://github.com/kemaloksuz/RankSortLoss>.

[4] T.-Y. Lin, P. Goyal, R. Girshick, K. He and P. Dollár, “Focal Loss for Dense Object Detection,” *ICCV*, 2017. Sections 3 and 3.2 on the collective influence of easy negatives. <https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf>.

[5] C. Feng, Y. Zhong, Y. Gao, M. R. Scott and W. Huang, “TOOD: Task-Aligned One-Stage Object Detection,” *ICCV*, 2021. Task alignment and instance-level normalization. <https://openaccess.thecvf.com/content/ICCV2021/papers/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.pdf>.

[6] Z. Cai et al., “Align-DETR: Enhancing End-to-end Object Detection with Aligned Loss,” *BMVC*, 2024. Section 3.3, especially Equations 3–4 and the final-layer one-to-one restriction. <https://bmva-archive.org.uk/bmvc/2024/papers/Paper_211/paper.pdf>. Publication record: <https://bmvc2024.org/proceedings/211/>.

[7] J. Hosang, R. Benenson and B. Schiele, “Learning Non-Maximum Suppression,” *CVPR*, 2017, pp. 4507–4515. Joint neighboring-box processing and matching-based supervision. <https://openaccess.thecvf.com/content_cvpr_2017/papers/Hosang_Learning_Non-Maximum_Suppression_CVPR_2017_paper.pdf>.

[8] Ultralytics, pinned version 8.4.182, `ultralytics/nn/modules/head.py`, `Detect.forward`; and `ultralytics/utils/loss.py`, `PoseLoss26.loss` and `E2ELoss`. Native train-mode one-to-one feature detachment, batch-size scaling and branch weighting. <https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/nn/modules/head.py>; <https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/utils/loss.py>. These source references specify the diagnostic graph; they are not detection-performance evidence.

[9] PyTorch, `BatchNorm2d` documentation and reproducibility guidance. Training/evaluation statistics and deterministic-run considerations. <https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.batchnorm.BatchNorm2d.html>; <https://docs.pytorch.org/docs/stable/notes/randomness.html>. The diagnostic must retain its actual pinned runtime; current documentation does not replace the runtime/source receipt.

# Head fusion and the next controlled training hypothesis

30 November 2026, Asia/Hong_Kong.

## Decision

Retain **QFL one-to-one with the existing IoU 0.50 suppression** as the simple reference recipe. The bounded cached fusion experiment recovers some additional fronts by accepting substantially more extra outputs; equal paired-box averaging makes the detection result worse. None of these results justifies replacing the current reference automatically. The next focused training hypothesis is the existing **50:50 BCE/QFL mixture on native background in the one-to-one branch only**, with a matched QFL control. PR166 supplies evidence that this intervention reaches its intended parameters, but no evidence yet that it improves trained recognition.

This note connects the [declared fusion protocol](evidence/head-fusion-r93/preregistration.json), [completed measurements](evidence/head-fusion-r93/summary.json), [R92 residual-case investigation](research-one2one-r92.md) and primary literature. The twenty photographs remain development data. The corrected R73 reference contains 658 fronts; R50 is a sensitivity reference on the same photographs, not an independent test set. Misses, duplicates and other extras lead the decision. Known-corner precision remains secondary.

## 1. What fusion has actually achieved

Both inputs are the saved predictions from the same QFL checkpoint returned in PR165. Each head already has the declared score cutoff, strictly above 0.25, and its existing IoU 0.50 suppression. The three policies were written before candidate scoring; they require no new model forwards or optimizer updates.

| Complete recipe, corrected R73 | Misses | Duplicate extras | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: |
| Current one-to-one, IoU 0.50 | 21 | 1 | 27 | 28 |
| Current one-to-many, IoU 0.50 | 19 | 0 | 41 | 41 |
| Score-ordered union, IoU 0.50 | 16 | 1 | 44 | 45 |
| One-to-one-priority supplementation | 16 | 2 | 44 | 46 |
| Equal paired-box averaging | 23 | 1 | 29 | 30 |

Source: [full matrix](evidence/head-fusion-r93/matrix.csv). Duplicate extras are a subset of total extras; they must not be added twice. Every row has fresh reference matching. Maximum-cardinality matching agrees with the official match count for each evaluated recipe, so an alternative matching order does not explain away these aggregate differences.

The score-ordered union gains six fronts and loses `new_000089/R043` relative to the one-to-one reference. Its five net recoveries cost seventeen additional other extras. One-to-one-priority supplementation gains five fronts and loses none in this replay; it adds seventeen other extras and one duplicate. Its preservation of all 665 original one-to-one rows is a property of the algorithm. Preservation of all 637 previously matched identities is a measured result here: retaining rows alone is not a general guarantee about a greedy evaluator after other rows are added.

The two input heads already share 633 matched fronts. One-to-many supplies six exclusive matches and one-to-one four; fifteen fronts are missed by both. A reference-informed maximum matching on the complete, unaveraged input union finds 643 matches. Thus a perfect selector restricted to those saved boxes could reach fifteen misses, but this is an oracle bound rather than an implemented recognition program. The measured unions reach sixteen misses while still retaining many unwanted boxes. The remaining problem is deciding which candidates deserve to survive, not merely making both candidate lists available.

Equal averaging pairs 654 outputs and keeps the one-to-one output count unchanged. It gains no fronts and loses `new_000009/R051` and `new_000056/R014`. Among 631 pairs whose two input rows independently matched a reference, their evaluation owners agree in every case. There are also three matched/other-extra pairs and twenty other-extra/other-extra pairs. **Both observed averaging losses come from matched/other-extra pairs**, so the agreement among the 631 dual-matched pairs does not validate those associations. For `R051`, both source rows have the same native owner, but only the one-to-one box passes evaluation. For `R014`, the paired one-to-many row is an extra even though a different one-to-many row successfully matches that front. High mutual IoU can attach a useful box to a poorer extra; it is not an identity or quality certificate.

On the three primary error counts, the one-to-one reference dominates this averaging treatment. The score union has one fewer duplicate than priority supplementation at the same aggregate misses and other extras, but the identity ledger distinguishes them: priority supplementation preserves `R043`, while the score union instead recovers `new_000008/R001`. A scalar score would hide this exchange. Retain both as measured trade-offs, with the exact [gained/lost front lists](evidence/head-fusion-r93/summary.json).

## 2. Why these three recipes are interpretable

Let \(O\) denote the existing one-to-one output pool and \(M\) the existing one-to-many pool. Cross-head overlap is computed from image-space boxes. Runtime selection uses predictions only; native foreground flags and reference owners are diagnostic information.

| Recipe | What changes | Question it isolates |
| --- | --- | --- |
| Score-ordered union | Sort \(O\cup M\) by descending original score and greedily suppress IoU greater than 0.50. Equal scores prefer one-to-one, then ascending anchor. | Can the two heads' existing scores select useful complementary outputs? |
| One-to-one-priority supplementation | Preserve all \(O\); consider \(M\) by descending score, accepting only boxes with IoU at most 0.50 against every kept row. | What recall and extra-output cost follows from preserving the preferred head while adding spatially separate candidates? |
| Paired-box average | Greedily pair cross-head boxes by descending IoU greater than 0.50, using each row at most once; replace paired \(O\) coordinates by their arithmetic mean. Retain \(O\) scores, keypoints, order and unpaired rows. Discard unpaired \(M\); apply no additional NMS. | Does this specific coordinate combination improve geometry without changing confidence or output presence? |

Pairing ties use ascending one-to-one anchor, then ascending one-to-many anchor. Pair IoU and reference-match IoU have different meanings: the former is an association heuristic between predictions, while the latter tests a prediction against an annotation. Passing one does not prove the other. Six eligible cross-head edges were skipped because a partner had already been consumed; that ambiguity is recorded rather than resolved using annotations.

The third policy is our adaptation of a box-refinement idea. Gidaris and Komodakis apply NMS to candidate detections, then refine each surviving box with score-weighted neighboring coordinates at IoU greater than 0.5 while preserving the survivor's score [1, Section 4]. Our policy instead uses one cross-head partner and equal coordinate weights. It is neither a reproduction of their detector nor their full voting rule. Equal weights avoid introducing an unvalidated confidence-to-localization-uncertainty mapping; they do not establish that the two heads have equal accuracy.

Keeping the one-to-one confidence also has a limit: once coordinates change, that score was not trained specifically for the averaged box. The recipe intentionally isolates geometry and does not claim to calibrate the new box's quality. The experiment's unfavorable result is specific to this declared average; it is not a proof that every possible box refinement is ineffective.

## 3. Why ordinary Weighted Boxes Fusion was not silently substituted

Weighted Boxes Fusion (WBF) clusters overlapping detections, updates cluster coordinates using confidence weights and combines confidence with a support-count adjustment. Its paper studies ensembling detector predictions and also discusses multiple predictions from test-time augmentation [2]. Those are useful algorithmic ideas, but a default library call would change several mechanisms at once in the present comparison.

The authors' implementation was inspected at commit `651884c5c7df13a920d286404b47c6fa86944782`, with `ensemble_boxes_wbf.py` blob `fabf0cff04f97abc72e19be449bdaf0f29024889` [3]. With two equally weighted inputs, default `conf_type='avg'` and `allows_overflow=False`:

| Implementation behavior | Consequence for this project |
| --- | --- |
| A singleton cluster's confidence becomes half its input confidence. | Reapplying score greater than 0.25 requires that singleton's original score to exceed 0.50. A complementary detection can disappear because of the scoring convention. |
| Cluster matching checks class and overlap, without requiring distinct source-model IDs. | Two boxes from one head can enter the same cluster. |
| Default confidence rescaling counts boxes rather than unique contributing heads. | Two same-head boxes can avoid the singleton penalty despite the other head being absent. |

The implementation provides alternative confidence conventions, including ones that inspect unique source IDs. Those are additional choices, not evidence that a selected setting improves this cassette task. The bounded panel therefore keeps confidence handling explicit and calls its coordinate treatment **paired-box averaging**, not WBF.

Source overlap is not independent corroboration. Both heads see the same image, use shared features and belong to the same checkpoint. The YOLOv10 paper's dual-assignment design trains the two heads together, ordinarily retaining only one-to-one for inference [4, Section 3.1]. Reading both outputs is a legitimate experimental extension, but independence does not follow from having two head names. A future deployment would also need to verify that both heads survive export and measure their additional inference cost; the cached experiment contains no runtime benchmark.

For a conceptual coordinate error \(e_O,e_M\) against the same intended box, direct expansion gives

\[
\mathbb E\left\|\frac{e_O+e_M}{2}\right\|^2
=\frac{\mathbb E\|e_O\|^2+\mathbb E\|e_M\|^2
+2\mathbb E[e_O^\top e_M]}{4}.
\]

The cross term matters. Shared biases can survive averaging; unequal errors can make the average worse than the better head. This identity is an explanatory calculation, not an estimated uncertainty model for the twenty photographs. More fundamentally, if two boxes describe distinct fronts or different visible extents, a common coordinate target cannot be assumed. Averaging would manufacture an intermediate extent. No fusion treatment reconstructs an unavailable corner or relabels a hidden point as known.

## 4. Scores, calibration and suppression remain separate questions

Quality Focal Loss learns a joint class/quality score with continuous supervision. In the original formulation, the positive target is predicted-box IoU with its assigned reference; the fixed-target loss has its minimum at predicted score equal to that target [5, Section 3]. Our pose-aware target and assignment details differ and are recorded in the [head-specific investigation](research-one2one-r92.md). Neither source establishes that each current head score is a calibrated probability of a correct cassette detection, or that equal numerical scores have equal correctness frequencies across heads.

The score union tests the existing cross-head ranking empirically. Priority supplementation avoids comparing one head's confidence against the other's to decide which overlapping primary row survives. Paired averaging does not combine confidence. These distinctions explain why the three policies answer different questions even though they start from the same checkpoint.

A strictly increasing transformation applied identically to every score preserves score order and therefore score-ordered hard-NMS decisions, with equivalent transformed cutoffs. It cannot by itself create a new ranking. Different transformations per head could change cross-head competition, but fitting them on these same repeatedly inspected twenty photographs would add another learned selection step. A head-specific calibration experiment needs an explicit correctness event, a training-eligible calibration partition and a separately declared comparison. The current score-union result is not evidence that temperature scaling would remove its seventeen additional other extras.

Soft-NMS is a different operation: it reduces scores as a function of overlap and repeats selection; detections can still disappear below a score cutoff [6, Section 4]. It does not average coordinates or establish object identity. The project's historical linear Soft-NMS result reduced one duplicate without recovering a front at a different checkpoint and operating point. That modest positive result remains valid, and its limits are preserved in the [historical reassessment](research-prior-findings-r91.md#41-soft-nms-has-a-small-historical-positive-result-with-narrow-relevance). It does not establish that another broad suppression sweep will solve the present head-selection problem.

## 5. What PR166 permits us to conclude about training

PR166 returns a frozen TRAIN-mode diagnostic, not a trained candidate. It compares existing QFL, background mixture in the one-to-one branch, and background mixture in both branches on the same four forward graphs: two batches at the initializer and two at the returned QFL checkpoint. There are zero optimizer updates. Complete-gradient summaries are reconstructed from saved per-parameter Gram matrices of component gradients. The component-gradient tensors themselves are not returned, and each full objective is not independently backpropagated. This supports checking the saved calculation while retaining its scope. See the [independent return audit](evidence/training-batch-r93/README.md) and [machine-readable calculations](evidence/training-batch-r93/audit.json).

At the returned checkpoint, the independently recomputed one-to-one-only comparison is:

| Gradient quantity | Mixed batch | Nonempty batch |
| --- | ---: | ---: |
| QFL full norm | 28.08314 | 28.40317 |
| One-to-one-mixture full norm | 30.98143 | 29.08288 |
| Cosine with full QFL gradient | 0.93537 | 0.97478 |
| Increment norm / full QFL norm | 39.15% | 22.85% |
| QFL one-to-one classification norm | 6.93037 | 2.85688 |
| Mixture one-to-one classification norm | 16.10501 | 7.51005 |
| Classification-gradient cosine | 0.70862 | 0.29264 |

Whole-model alignment therefore hides a substantial change within the intended classification group. Similarity of total gradients is not proof that the treatment is negligible. Conversely, a larger gradient or a lower cosine is not recognition improvement: a derivative describes a local objective response, while the detection outcome depends on subsequent optimization, learned boxes, changing assignments, scores and suppression.

The one-to-one increment reaches its 42 classification parameters and has no direct shared-feature gradient in these graphs. This matches the pinned implementation, which detaches features supplied to that branch during training [7, `Detect.forward`]. At the returned checkpoint, the both-head and one-to-one-only full gradients are almost aligned, with cosines approximately 0.999920 and 0.999946. Treating both heads nevertheless adds a direct shared route. The narrower one-to-one-only treatment is therefore the cleaner first training contrast; the two batches do not establish that treating the auxiliary branch can never help.

The native trainer clips the total parameter gradient at norm 10 before its optimizer step [8, `BaseTrainer.optimizer_step`]. For these individual saved graphs, prospective mixture-to-QFL clipping-factor ratios are approximately 0.90645 and 0.97663. A change confined directly to classification can therefore rescale other groups under global clipping. These numbers are not actual backbone-update ratios: the diagnostic performs no optimizer step, and native accumulation plus optimizer state must be respected in a real training comparison.

The earlier cached development-case diagnostic supplies the protection cases, separately from the PR166 training batches. In that diagnostic, the mixture strengthens downward local pressure on 23 of 24 background-assigned other extras, but also on twelve useful background-assigned matches. Eleven of those twelve have no replacement when their current row is removed individually from the fixed output pool. Reference-conditioned background status is consequently not a runtime deletion rule. A subsequent trained model must freshly evaluate these identities, all eighteen useful background matches, all six original QFL recoveries and the twenty-one current misses. Preserving the foreground loss algebraically does not guarantee preserving any particular prediction after training.

## 6. The next experiment and its stopping rule

The proposed comparison is existing QFL versus the same objective with the fixed background mixture in the one-to-one branch only. Preserve the training data, reviewed physical labels, initializer, randomization pairing, native branch schedule, assignment, nonclassification losses and declared output rules. Keep the one-to-many branch during training. Record the actual optimizer-update budget and clipping/accumulation semantics; choose the final-checkpoint rule before observing development results. This is a proposed training protocol: no new training runner or notebook has been implemented or executed in this investigation.

| Prospective setting | Fixed choice |
| --- | --- |
| Cohort and supervision | Original QFL experiment's 142 training photographs, 3,999 fronts and thirteen original empty photographs; exact archived image/label bytes in both arms |
| Evaluation population | Existing twenty development photographs; R73 primary and R50 sensitivity; no split substitution |
| Start and randomization | Both arms freshly start from the same epoch173 initializer; seed 46, identical sample order and consumed augmentation tensors |
| Schedule | Thirty epochs, batch four, input size 1280, existing FP32 AdamW recipe and native branch-weight schedule |
| Expected exposure | 1,080 batches, 4,260 image presentations and eighty optimizer updates per arm; verify actual update indices under the pinned accumulation implementation |
| Selection and output | Final epoch checkpoint; score strictly above 0.25, current one-to-one IoU 0.50 suppression; fixed one-to-many comparator reported separately |

These settings come from the existing [R61 runner](../../scripts/run_quality_focal_r61.py), its [142-photo staging utility](../../scripts/run_partial_classification_r51.py) and the declared recipe in [pose_checkpoint.py](../../scripts/pose_checkpoint.py). The new control must use beta-two QFL in **both** branches. Reusing the old native-BCE reference would answer a different question.

Evaluate both trained arms using the same one-to-one IoU 0.50 recipe, and retain the existing one-to-many comparator as a separate complete recipe. Report misses, duplicates and other extras together, then gained/lost reference identities and known-corner outcomes. An improvement in one count accompanied by deterioration in another remains a trade-off unless the user supplies a numerical exchange rate. A small five-pixel regression alone is not a rejection criterion under the current priority.

Do not combine this training intervention with a new fusion gate, a different quality target, a confidence sweep or an auxiliary-branch change in the same first contrast. The returned fusion panel has already identified the cost of uncomplicated candidate supplementation. A more selective rescue rule would need an observable feature that separates the five recoveries from the added unwanted outputs and a way to test that rule beyond selecting it on these same cases. Ordered consecutive frames may eventually supply additional evidence, but these photographs have no verified temporal order or track identities.

The essential full papers and implementation sources were accessible. No unavailable book or paywalled paper blocks this decision. The remaining uncertainty is empirical: whether the isolated one-to-one training change lowers unwanted outputs while protecting and recovering useful fronts.

### Implementation feasibility and real validation gates

Reuse R61's verified data, initializer, budget, recipe and packaging utilities while leaving its historical files unchanged. Its existing `train`/`run_pair` is not directly reusable as the new experiment: it hard-codes a beta-zero reference, imports the historical QFL controller, validates the historical loss specification, launches its own script path and evaluates ordinary one-to-many inference. Changing only an experiment label would not change those semantics. The new entry point must own its new treatment manifest, controller, source closure, guards and dual-head evaluation.

The [R92 criterion capture](../../scripts/analyze_training_batch_r92.py) supplies the appropriate mechanism. A forward hook on each native assigner obtains the actual foreground mask from assignment result element three before classification BCE is called. A branch-local wrapper can reuse the [existing QFL elementwise function](../../scripts/quality_focal_r61.py). Only candidate one-to-one background terms return \(\tfrac12(B+Q)\); its foreground terms and every other branch return \(Q\). Foreground with a zero soft target must stay foreground. Keep the native assignment body, denominator, classification gain and E2E schedule intact, and install the criterion on the training model after EMA construction. Captured masks must be consumed once and cleared for every call, including empty batches.

Before a future notebook is declared ready, the necessary gates are:

1. Verify the pinned native code and initializer, the complete new source closure, exact 142/20 membership and archived labels, with no new data export or silent split change.
2. Check elementwise values and derivatives against the explicit mixture formula, including foreground targets equal to zero, empty images, mixed batches and the unchanged one-to-many branch. Verify the native denominator and nonclassification terms on real criterion graphs.
3. Verify that loss routing, branch scheduling, EMA separation and mask consumption match the intended treatment; keep the native optimizer, accumulation and global clipping path unchanged.
4. Run the existing style of disposable resource trial before full training, then require paired initializer-state, sample-order and consumed-tensor hashes and the exact declared batch/update budget. R61 checks image order; the [later branch-schedule runner](../../scripts/run_branch_schedule_r76.py) supplies the stronger consumed-tensor fingerprint pattern.
5. Decode both final-checkpoint heads without accidentally fusing away the auxiliary head, apply the declared output policies, save candidate identities and protection-case outcomes, and replay every reported count from the returned evidence.

These are implementation requirements for a future prepared experiment, not claims that those new gates have already passed.

## Primary sources

1. S. Gidaris and N. Komodakis, “Object Detection via a Multi-Region and Semantic Segmentation-Aware CNN Model,” ICCV, 2015. Section 4, bounding-box voting. [Published paper](https://www.cv-foundation.org/openaccess/content_iccv_2015/papers/Gidaris_Object_Detection_via_ICCV_2015_paper.pdf).
2. R. Solovyev, W. Wang and T. Gabruseva, “Weighted boxes fusion: Ensembling boxes from different object detection models,” *Image and Vision Computing*, 2021, article 104117. DOI: [10.1016/j.imavis.2021.104117](https://doi.org/10.1016/j.imavis.2021.104117). [Full author manuscript](https://ar5iv.labs.arxiv.org/html/1910.13302), [version record](https://arxiv.org/abs/1910.13302).
3. WBF authors, `ensemble_boxes/ensemble_boxes_wbf.py`, commit `651884c5c7df13a920d286404b47c6fa86944782`. [Pinned official implementation](https://github.com/ZFTurbo/Weighted-Boxes-Fusion/blob/651884c5c7df13a920d286404b47c6fa86944782/ensemble_boxes/ensemble_boxes_wbf.py). Functions `get_weighted_box`, `find_matching_box_fast` and `weighted_boxes_fusion`; source blob recorded above.
4. A. Wang et al., “YOLOv10: Real-Time End-to-End Object Detection,” NeurIPS, 2024. Section 3.1. [Full camera-ready author manuscript](https://arxiv.org/html/2405.14458v2).
5. X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” NeurIPS, 2020. Section 3, QFL. [Published record](https://proceedings.neurips.cc/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html), [full author manuscript](https://ar5iv.labs.arxiv.org/html/2006.04388).
6. N. Bodla, B. Singh, R. Chellappa and L. S. Davis, “Soft-NMS — Improving Object Detection With One Line of Code,” ICCV, 2017. Section 4. [Published paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.pdf).
7. Ultralytics 8.4.182, `ultralytics/nn/modules/head.py`, `Detect.forward`. [Pinned implementation](https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/nn/modules/head.py). Source blob `59a25b41e6b83648381bbace4c908aeae7bca4e6`.
8. Ultralytics 8.4.182, `ultralytics/engine/trainer.py`, `BaseTrainer.optimizer_step`. [Pinned implementation](https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/engine/trainer.py). Source blob `9e65940eafd68932e83c5e4505d7d1ea5f514cca`.

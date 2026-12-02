# R108 literature: revisiting partial-foreground weighting

Prepared 2 December 2026, Asia/Hong_Kong. This note motivates the fixed experiment. Its results belong in the execution record, not in the cited papers.

## A changed setting justifies a new measurement

The selected diagnostic uses two saved R93 training batches at the latest R104 supplied-start checkpoint. It partitions the one-to-one classifier objective into partial foreground, complete foreground and native background, with 12 prespecified partial and complete probes. Partial means fewer than two known reference corners, not a measured occlusion fraction.

The sole sensitivity doubles partial-foreground QFL terms while retaining the original native target-sum denominator and every other coefficient. Earlier PR146 used partial-positive weighting with BCE in both heads and a different output policy, with an extra-output cost. Applying factor 2 to the current one-to-one QFL branch is therefore a project adaptation. The earlier result supplies a hypothesis, not a prediction of current benefit.

## Individual requests and shared classification contributions

Bengio, Pineau and Precup [1] describe first-order gradient interference and distinguish loss-gradient interaction from output-gradient interaction. That distinction supports measuring how each objective component changes a selected logit. Their empirical temporal-difference learning and generalization conclusions do not transfer to cassette detection.

For this project, hold assignments, targets, masks and normalization fixed. Let $z_j$ be classification logit $j$, $a_j=\partial L/\partial z_j$ its weighted scalar derivative, and $J_j=\nabla_\theta z_j$ its Jacobian over the measured classifier parameters. Our chain-rule decomposition is

$$G=\sum_j a_jJ_j,\qquad d_i=-J_i^\top G=-\sum_j a_j(J_i^\top J_j).$$

Here $d_i$ is the selected logit's first-order response per unit ordinary gradient-descent step. Its own term contributes $-a_i\lVert J_i\rVert^2$. Other foreground and background predictions contribute through their respective interactions with $J_i$. A large background population alone does not establish the sign of its net contribution.

QFL uses continuous quality targets [2]. With exponent 2 and a detached target, an under-target probability requests a higher logit, while an over-target probability requests a lower one. Foreground membership therefore does not mean that every foreground score should increase. Native foreground with a zero target also remains foreground for this partition. Use the actual assignment mask rather than a shortcut based on whether the target is positive.

## The one fixed sensitivity and its interpretation

Write the classifier gradient as $G=G_P+G_C+G_B$, for partial foreground, complete foreground and background. Keeping the native normalization unchanged gives

$$G'=2G_P+G_C+G_B=G+G_P,\qquad d'_i=d_i-J_i^\top G_P.$$

This identity is our project-specific arithmetic, not a trained result from a paper. It requires scalar and parameter-gradient closure checks. Renormalizing after doubling the partial terms would rescale the other components and define a different intervention.

The added partial contribution can favour one partial probe and oppose another. Record the selected target's own contribution separately from other partial foreground. Preserve complete-front controls, including any adverse direction. Do not choose a new multiplier after seeing which value would reverse a selected sign.

Raw and unit-norm responses answer different questions. The raw projection $-J_i^\top G$ includes gradient magnitude. The unit-norm projection $-J_i^\top G/\lVert G\rVert$ describes response per unit parameter displacement within the measured block. Comparing both helps distinguish increased scale from changed direction. Neither supplies an actual AdamW step, whose history and coordinate scaling are separate.

Also measure $-G_P^\top G$ and $-G_C^\top G$ for the aggregate group objectives. Some individual scores can move adversely while the aggregate foreground objective decreases. The [earlier R97 diagnostic](../../research-foreground-background-r97.md) already demonstrated why this distinction matters. Loss magnitudes or a negative foreground/background cosine alone cannot settle that question.

## Ranking and duplicate identity remain separate

Rank & Sort Loss [3] distinguishes ranking positives above background from ordering positives by localization quality. That motivates preserving quality and recognition outcomes alongside score-direction diagnostics. It does not establish that a larger partial weight or a different ranking loss will improve this detector. Current detached quality targets and assignment ownership still require their own interpretation.

RMPE's parametric pose NMS [4] combines joint-location and confidence information to identify redundant human poses. It provides a pose-similarity precedent, not validation of our two-corner thresholds. Its parameters were optimized on its validation data, so the cassette rule must not be described as a reproduction.

There is also a project-specific reason not to append the old corner rule now. That rule requires mutual box IoU greater than 0.60. The current primary pipeline already applies hard NMS above 0.50 to the same clipped boxes, so retained pairs cannot satisfy the old overlap gate. This is a deduction from the [retained rule](../../research-next-methods-r89.md) and [current output policy](../../research-initialization-return-r105.md), not an RMPE finding. Replacing suppression would be a different experiment.

The present classifier-only derivative study does not measure feature changes elsewhere in the model, historical R104 optimizer updates or final recognition. It uses familiar repository material and does not establish independent-capture generalization.

## Continuation: output identity, retained fragments and normalization

YOLOv10 [5] motivates consistent one-to-many and one-to-one assignment for efficient inference. It is a methodological precedent, not a guarantee that every trained one-to-one output set contains exactly one prediction per physical front, nor a substitute for inspecting this project's pinned YOLO26 implementation. The R108 pair audit directly tests the current output geometry: overlap with a shared reference and overlap between two predictions are different relations. A pair can qualify as a formal duplicate while remaining below the hard-NMS threshold.

Soft-NMS [6] replaces immediate overlap-based deletion with score decay. The fixed current-model transfer already completed in R105 returns the original outputs. That project-specific negative result remains relevant even though the paper reports improvements on other datasets. It does not justify an unbounded decay or threshold search on the same development photographs.

The pinned native augmentation implementation [7] uses strict transformed width and height greater than 2 pixels in `box_candidates`, together with retained-area and aspect-ratio conditions. The two stored strip heights exceed 2 pixels, but their individual original-row provenance and all historical transform decisions are not reconstructed by that observation. The completed saved-vector edge attribution supplies a limited interaction measurement, not a minimum-size policy or proof that these two strips were created by cropping.

PyTorch's versioned BatchNorm documentation [8] distinguishes training mini-batch/spatial statistics from stored statistics used in evaluation when tracking is enabled. R108's native TRAIN-mode derivative therefore need not equal an inference-mode derivative. A future same-state comparison must record buffers, mode, assignment correspondence and scope. It would test normalization-mode sensitivity, not reconstruct the historical cause of a missed front.

## Primary sources

1. E. Bengio, J. Pineau and D. Precup, “Interference and Generalization in Temporal Difference Learning,” ICML, 2020. Equations 1, 7 and 8 distinguish first-order loss and output interactions. [Paper](https://proceedings.mlr.press/v119/bengio20a/bengio20a.pdf).
2. X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” NeurIPS, 2020. QFL precedent. The pose-aware target and weighting sensitivity are project adaptations. [Paper](https://proceedings.neurips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf).
3. K. Oksuz et al., “Rank & Sort Loss for Object Detection and Instance Segmentation,” ICCV, 2021. Positive/background ranking and quality ordering are distinct objectives. [Paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Oksuz_Rank__Sort_Loss_for_Object_Detection_and_Instance_Segmentation_ICCV_2021_paper.pdf).
4. H.-S. Fang, S. Xie, Y.-W. Tai and C. Lu, “RMPE: Regional Multi-Person Pose Estimation,” ICCV, 2017. Section 3.2 describes parametric pose NMS. [Paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Fang_RMPE_Regional_Multi-Person_ICCV_2017_paper.pdf).
5. A. Wang et al., “YOLOv10: Real-Time End-to-End Object Detection,” NeurIPS, 2024. Consistent dual-assignment precedent. [Paper](https://arxiv.org/abs/2405.14458).
6. N. Bodla, B. Singh, R. Chellappa and L. S. Davis, “Soft-NMS—Improving Object Detection with One Line of Code,” ICCV, 2017. [Paper](https://openaccess.thecvf.com/content_iccv_2017/html/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.html).
7. Ultralytics, `RandomPerspective.box_candidates`, source commit `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`, version 8.4.182. [Pinned source](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/data/augment.py). The local pin governs this project's implementation claim; [current official documentation](https://docs.ultralytics.com/reference/data/augment/) is supporting context.
8. PyTorch, “BatchNorm2d,” version 2.14 documentation. [Documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm2d.html).

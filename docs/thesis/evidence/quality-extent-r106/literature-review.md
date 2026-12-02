# R106 literature: score ordering and visible-front extent

Prepared 2 December 2026, Asia/Hong_Kong. This note motivates a current assignment and quality diagnostic. It does not report the diagnostic's results or establish a new recognition improvement.

## Start from the existing evidence

R105 identifies eligible low-score boxes and one supplied-model suppression failure in which a broader, higher-scoring box removes a better-fitting box. That output order does not establish what the training objective currently requests.

The earlier [R96 assignment study](../../research-returned-assignments-r96.md) found that its useful suppression candidate was foreground with score below target, while its worse suppressor was background with target zero. The pointwise objectives already favoured the desired directions. Another inadequate-extent positive instead received substantial quality from accurate known-corner geometry. The [R97 gradient study](../../research-foreground-background-r97.md) further separated individual logit directions from aggregate foreground descent. These older checkpoints justify refreshing the measurement; their findings cannot be assigned to the new models without checking.

## The native quantity is pose quality

The official immutable [assigner source](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/tal.py) and [loss source](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/loss.py) were downloaded and their SHA-256 identities independently checked against the repository contract:

```text
utils/tal.py
7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd

utils/loss.py
f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2
```

The implementation uses nonnegative-clamped CIoU, although some surrounding docstrings call it IoU. For a reference with known corners, its pair quality is

\[
Q=(\operatorname{CIoU}_{+}+\operatorname{OKS}_{\mathrm{known}})/2.
\]

Without known corners, it uses clamped CIoU alone. The OKS denominator uses reference-box area multiplied by 0.53. Its visibility mask comes from the reference; predicted keypoint confidence does not enter this overlap quality. The actual sigma values must be checked because the loss permits a model-specific override.

Keep three quantities separate: **ordinary evaluation IoU**, native pair quality **Q**, and normalized classification target **q**. Assignment combines score and quality, selects owners and normalizes the retained alignment. Consequently, Q is not automatically the final q, and neither is the evaluation match criterion. A box may have accurate known corners while its visible-front extent is inadequate.

## Relevant primary papers

**TOOD — assignment and normalization.** C. Feng et al., [“TOOD: Task-Aligned One-Stage Object Detection,” ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.pdf), combines classification and localization in an alignment measure, selects positive anchors, and normalizes classification targets per instance. It motivates recording owners and normalization alongside scores. The native pose extension has its own quality definition; adding “classification-aware assignment” would not supply a currently absent feature.

**IoU-Net — localization-aware ordering.** B. Jiang et al., [“Acquisition of Localization Confidence for Accurate Object Detection,” ECCV 2018](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Borui_Jiang_Acquisition_of_Localization_ECCV_2018_paper.pdf), learns localization confidence and uses it to preserve better-localized boxes during suppression. It motivates an extent-aware ordering question. Reference-IoU ordering is only a hindsight sensitivity calculation: it is unavailable at deployment and is not a trained IoU-Net result. The [R95 probe](../../research-quality-followups-r95.md) already shows that replacing a representative can expose another duplicate, so evaluate the whole selected set.

**Rank & Sort — an explicit relational objective.** K. Oksuz et al., [“Rank & Sort Loss for Object Detection and Instance Segmentation,” ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Oksuz_Rank__Sort_Loss_for_Object_Detection_and_Instance_Segmentation_ICCV_2021_paper.pdf), ranks positives above negatives and sorts positives by localization quality. It supports distinguishing positive-versus-background competition from ordering among positives. It does not establish that another loss would help this detector when existing pointwise targets already request the desired directions. Valid training pairs, effects on other true fronts and the combined parameter update would still need justification.

**GFLv2 — an architectural boundary.** X. Li et al., [“Generalized Focal Loss V2: Learning Reliable Localization Quality Estimation for Dense Object Detection,” CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalized_Focal_Loss_V2_Learning_Reliable_Localization_Quality_Estimation_for_CVPR_2021_paper.pdf), estimates quality from statistics of learned box-coordinate distributions. The [current Pose26 contract](../../../../scripts/one2one_background_r94.py) has `reg_max=1`, so those multi-bin distributions are absent. Its distribution-guided quality predictor is therefore not a direct small addition to this checkpoint; reproducing that input would change box representation and training.

## Falsifiable questions before another training run

Measure current assignment on the saved R104 arrays using the fixed reviewed reference. Include matched partial fronts as controls, rather than examining failures alone. For relevant anchors, retain ordinary box overlap, CIoU, known-only OKS, Q, alignment, owner, foreground status, q and score p.

- If the better-fitting candidate is background while a broader candidate owns the reference, inspect how eligibility and pose quality select that owner.
- If an adequate positive has p below q and its inferior rival is background, the pointwise objectives already request useful directions. This supports an optimization question, not an unsupported increase in targets.
- If a positive failing the box criterion receives high Q through OKS, a box-quality counterfactual can measure that mismatch. State whether owners are fixed or assignment is rerun: these interventions answer different questions.
- If changed ordering improves a local pair, rescore all references and retain any newly exposed duplicates, other extras or corner losses.

These are possible outcomes, not asserted R106 findings. A scalar target difference is not a learned improvement or the direction of the full shared-parameter update.

## Scope and physical interpretation

Native CPU assignment on saved evaluation arrays is **current reference-conditioned assignment**, not replay of historical augmented training masks or a new training-mode model forward. Keep numerical reconstruction, native assigner execution and model inference distinct.

A predicted box crossing the gripper also does not demonstrate that classification relied on gripper pixels. Box extent, available image context and causal pixel dependence are different questions. A later context perturbation would need declared counterfactual images, matched controls and distribution-shift qualifications. The present quality diagnostic can answer a narrower question without claiming visual attention, altering annotations or launching another long training run.

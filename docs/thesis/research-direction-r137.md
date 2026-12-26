# R137: a small system and a better next data experiment

26 December 2026, Asia/Hong_Kong.

## Decision and scope

**Close the current fixed HOG-verifier family and prioritize one qualified real-data treatment.** The completed evidence is sufficient to make this decision. It does not establish that data scarcity is the sole cause of the remaining errors, or that the current system is reliable on unseen recordings.

This continuation contributes a source-bound failure synthesis, an exact replay of the existing R133 outputs, a deterministic next review queue, and a literature-supported experiment design. It makes **zero detector forwards, classifier fits or optimizer updates**. It supplies no new recognition improvement and no training-ready notebook. The currently reviewed labels, application defaults and historical R100 manuscript remain unchanged.

The practical research question is:

> Under a fixed optimization budget, can a completely reviewed addition of real visible-front photographs reduce misses or total extras without increasing the other, with the model and inference policy held fixed?

That question is narrower and more useful now than another search over verifier kernels, padding or thresholds. Simplicity is maintained by improving supervision before adding another runtime component.

## 1. What is already settled

The completed [R133](research-proposal-verifier-r133.md), [R134](research-proposal-adequacy-r134.md), [R135](research-proposal-rbf-r135.md) and [R136](research-proposal-context-r136.md) results are:

| Fixed policy | Misses | Total extras | Decision |
| --- | ---: | ---: | --- |
| Bare R127 zero-added-rotation output | 7 | 19 | Original helper comparator |
| R133 appearance rejection | 7 | 18 | Retain as the simplest optional helper |
| R134 expanded inadequate-proposal supervision | 7 | 18 | Same output records as R133 |
| R135 fixed RBF classifier | 7 | 19 | No improvement |
| R136 expanded-image context | 9 | 17 | Loses two real fronts and one successful complete-corner pair |
| Existing score-floor control above 0.10 | 2 | 101 | Five recoveries cost 82 additional extras |

Every proposed admission policy abstains under its calibration requirement. The studies reject their specified treatments, not every possible use of context or nonlinear models. Their null and adverse outcomes remain part of the research contribution.

Several other apparently new suggestions also have project precedents. R53 tested CLAHE and increased inference resolution, R71 tested crops and enlargement, R115 tested suppression alternatives, R118/R119 tested temporal support, and R129 tested local size. Their recorded limitations should be read before proposing another version. TIDE supports decomposing errors to choose mechanisms rather than optimizing a single opaque summary [1]. R137 does not implement TIDE or claim its oracle error decomposition.

The older seed-46 result of 10 misses / 15 extras remains a separate detection and corner tradeoff. R127/R133 is not an unconditional replacement for it.

## 2. An important correction to the proposal interpretation

The [executed synthesis](evidence/research-direction-r137/failure-cohort.json) replays all 20 R133 rejection images exactly against the authenticated R116 reference. It reproduces 659 matched fronts, seven misses, eighteen extras and all endpoint statistics. Dense maxima and eligible counts are joined from the retained R128 case records. One retained diagnostic proposal's IoU per miss and all extra/reference overlaps are recomputed. This is not another dense-detector execution.

**All seven misses already have dense boxes meeting IoU at least 0.50.** None has an eligible score above 0.25. Two do not reach the helper's fixed 0.10 input floor. Absence from that restricted pool is therefore different from absence of adequate decoded geometry.

| Missed front | Known corners | Visible width × height, px | Highest eligible dense score | Existing 0.10 control recovers it |
| --- | ---: | ---: | ---: | --- |
| `new_000008/R033` | 1 | 53 × 53 | 0.239028 | Yes |
| `new_000008/R036` | 0 | 84 × 17 | 0.170806 | Yes |
| `new_000010/R034` | 0 | 142.16 × 8.52 | 0.220426 | Yes |
| `new_000053/R022` | 1 | 47 × 10 | 0.003988 | No |
| `new_000058/R019` | 0 | 37 × 22 | 0.094058 | No |
| `new_000058/R020` | 0 | 26 × 17 | 0.244225 | Yes |
| `new_000088/R057` | 1 | 7 × 17 | 0.231549 | Yes |

The highest-score eligible proposal need not have the maximum IoU. The recorded scores are not calibrated probabilities. Existing geometry does not prove adequate visual discrimination, and this result does not identify the training mechanism that would raise the right scores without raising confusers.

The current group counts are 583/583 detections with two known corners, 57/60 with one, and 19/23 with none. TRAIN already contains 465 one-known and 136 zero-known fronts. Of these 601 incomplete-corner fronts, sixteen have a shorter side at most twelve original pixels, using the earlier R120 descriptive definition. Three of the seven current misses satisfy that definition. These are source-label counts, not independent scenes or measurements of the augmented targets actually consumed throughout training.

Consequently, neither “partial fronts were absent from training” nor “all misses are tiny” fits the evidence. Missing coverage of specific appearances remains a hypothesis.

## 3. Extras need different treatment according to their meaning

Recomputing every R133 extra against all references in its photograph gives:

| Relation to the current reference | Outputs |
| --- | ---: |
| Formal duplicate of a matched reference | 1 |
| Positive reference overlap, maximum IoU below 0.50 | 12 |
| No overlap with any reference | 5 |

For eleven of the twelve positive-overlap extras, the maximum-overlap reference is already detected. The remaining output is `new_000088/A12384`, associated geometrically with the missed `R057` at IoU about 0.415931. These are geometric associations, not adjudicated physical ownership.

An extra may contain real cassette material with an inadequate extent. Suppressing it as if all its pixels were background teaches a different problem. Even zero overlap does not establish physical background. The [R109 original-pixel review](research-failure-properties-r109.md#3-extra-boxes-are-not-one-physical-failure-type) left the target status of image-89 A377/A398 unresolved, and those outputs remain among the current five zero-overlap extras.

ObjectLab distinguishes overlooked, badly located and misclassified labels and uses out-of-sample predictions to prioritize review [2]. Its role here is to motivate careful review. Neither model disagreement nor an unmatched output automatically authorizes a negative training label. No ObjectLab implementation or new hard-negative treatment is introduced.

## 4. Turn the data hypothesis into a concrete review task

The four complete unused review candidates contain 161 fronts but only five with fewer than two known corners:

| Reviewed subset | Photographs | Fronts | Incomplete-corner fronts |
| --- | ---: | ---: | ---: |
| Earlier `frame_0001` candidate | 1 | 43 | 2 |
| R132 `frame_0035`, `frame_0107`, `frame_0166` | 3 | 118 | 3 |
| Combined complete candidates | 4 | 161 | 5 |

They can support a narrow real-image addition. They do not yet support calling that addition a broad occlusion curriculum. The existing ownership holds remain attached to their whole photographs, and no current candidate is automatically admitted to TRAIN.

The next bounded queue uses the remaining 302 of the 320 source photographs. Its [protocol](evidence/research-direction-r137/review-protocol.json) is written before reading their source-label counts. Each of six contiguous numeric-filename rank strata contributes the photograph with the largest raw count of rows having fewer than two known corners. Ties use the smaller numeric filename. The rule excludes the twelve R52 and six R131 reviewed identities, uses no DEV outputs, and makes no substitutions after selected pixels or review outcomes are seen.

The [selection ledger](evidence/research-direction-r137/review-queue.json) authenticates all 320 source TXT files against the original intake, retains all per-image counts and shows the six selected identities and their ranks. The source labels remain unreviewed proposals. The upstream branch-head check in [the evidence index](evidence/research-direction-r137/README.md) also confirms that the three currently available upstream branches still match the retained intake. This queue uses existing data, not a newly discovered recording.

| Selected photograph | Raw source rows | Two known corners | One known corner | No known corners |
| --- | ---: | ---: | ---: | ---: |
| `frame_0005` | 42 | 32 | 7 | 3 |
| `frame_0127` | 43 | 33 | 10 | 0 |
| `frame_0179` | 43 | 35 | 8 | 0 |
| `frame_0226` | 43 | 32 | 9 | 2 |
| `frame_0263` | 38 | 32 | 1 | 5 |
| `frame_0363` | 42 | 33 | 8 | 1 |
| Total | 251 | 197 | 43 | 11 |

There are 54 raw incomplete-corner rows to investigate. No pixels from these selected photographs were inspected in R137, no semantic review was completed, and no source row is newly accepted for training. This quantity cannot be compared with the earlier five reviewed incomplete-corner fronts as if it were a measured gain in qualified data.

Kao et al. show that detection-data selection can use localization informativeness in addition to classification uncertainty [3]. Sener and Savarese motivate considering batch coverage, with empirical results in image classification [4]. The present count-and-rank selector implements neither algorithm. It is a small review-priority rule with filename spread. That spread does not establish visual diversity, temporal separation or independent capture sessions.

Raw incomplete counts can favor densely annotated, mislabeled or duplicate-containing photographs. The ledger therefore also reports total rows, each corner-availability group and incomplete proportion without introducing an outcome-selected new ranking rule. Corner availability is not an occlusion percentage.

The next review must inspect every selected whole photograph. Record actual image-edge clipping, gripper overlap, disconnected visible material and confusing surfaces, alongside added/removed/corrected rows and unresolved ownership. A held photograph remains a result. Omitting its unresolved occupied region under the current loader would teach that region as background. Reviewed usable yield cannot establish that this selector beats uniform sampling without a separately reviewed comparison batch.

## 5. The next notebook should answer one question

After a fixed bank qualifies, the smallest informative training comparison is:

| Control | Treatment |
| --- | --- |
| Existing accepted TRAIN cohort | The same cohort with a fixed, completely reviewed real-image bank allocated some training slots |

Keep initialization, architecture, loss, zero-added-rotation policy, optimization schedule, final-checkpoint rule, image processing and inference settings fixed. Use the same optimizer-update budget. Reserve a declared fraction of image slots: the control fills them with existing TRAIN draws and the treatment with the new bank. Shared slots keep the same source/augmentation decisions where applicable. Treatment slots intentionally differ and must not be incorrectly forced through a label-only equal-pixel gate.

The fraction and final image identities must be frozen after qualification and before training. Record image presentations, batches, accumulation and actual optimizer updates. Equal epochs with a longer dataset do not provide this control. A fixed-budget addition reallocates some old-image exposure, so describe the measured intervention as a new-data sampling policy, not as unchanged old exposure plus free additional information.

The native pilot must exercise every newly introduced label case. Check transformed box extent, visibility masks, image clipping and retained targets. Merely proving that the notebook launches would not establish that the new partial targets survive. Show the planned epochs or virtual passes, update count and measured per-arm/total runtime estimate before a long run. The previous 200-epoch / 463-update recipe is a historical resource reference, not a runtime promise for an unimplemented sampler.

Evaluate the fixed final checkpoints at the established operating point. Report misses and total extras, duplicate subsets, every gained/lost reference, complete/partial groups, the empty images, corner availability, fixed-denominator pair success and common-endpoint errors. The primary improvement rule lowers at least one of misses/extras without increasing the other. A trained model's corner changes remain secondary tradeoffs. The exact unchanged-coordinate preservation rule used for a rejection-only helper is not a universal training veto.

One paired seed is an informative pilot, not an estimate of seed variability. If it improves, replicate the same frozen treatment once before broadening the method. If it is null or mixed, retain the result and decide whether a distinct hypothesis has enough support. Do not adjust the cutoff or relabel the answer key to rescue it.

## 6. Two conditional extensions, with clear boundaries

**Reviewed synthetic occlusion.** If useful real appearances remain unavailable, test one separate TRAIN-only gripper-occlusion policy. Copy-Paste updates partially occluded masks/boxes and removes fully occluded instances in its instance-segmentation setting [5]. For the current visible-front target, a covered physical corner becomes unknown. It does not move to the gripper boundary. Visible boxes must follow remaining owned material. A rectangle alone does not determine that material mask. The earlier C01 fixture remains excluded, and photorealism is not claimed as a universal requirement or proven benefit. Measure transfer on unchanged real photographs and keep brightness changes separate.

**An optional uncertain-output channel.** If the user wants it, an interface could distinguish accepted detections from uncertain visible proposals. This is an output-contract change, not a new true positive or recovered miss in the current metric. It requires its own evaluation of accepted coverage and uncertain outputs. No tracker, unseen-object persistence or downstream robot policy is assumed. The existing single accepted set remains the working default while this preference is unresolved.

There is no current evidence requiring a segmentation head, rotated boxes, depth input or a larger detector. Those alternatives need a task-specific information or representation hypothesis and their own comparison. They remain deferred.

## 7. The blind spots that matter for the thesis

**Data coverage and label reproducibility are different questions.** A thin fragment may be rare, ambiguously owned, or geometrically sensitive. Murrugarra-Llerena et al. show how small annotation differences can affect IoU and AP, particularly for small objects [6]. This motivates a small independent, prediction-hidden repeat review of unresolved cases and matched controls if another reviewer is available. It does not justify moving labels toward predictions or loosening the accepted IoU after seeing results. Existing boundary-sensitivity studies need not be repeated as a prerequisite.

**More rows are not more independent capture conditions.** All twenty DEV photographs and 106 TRAIN photographs share the confirmed source recording. Initializer selection also used DEV, and verifier-calibration photographs trained the detector. A prospective protocol limits new outcome-driven choices but cannot make this collection an untouched test. Cawley and Talbot explain finite-sample model-selection bias [7]. A genuinely separate recording would improve confirmation. Its absence does not prevent useful, explicitly scoped development work.

**Conditional accuracy can hide lost coverage.** R136's slightly lower median corner error followed removal of a harder detected front. No common coordinate improved. Preserve availability and fixed denominators with every conditional error statistic.

**Information visible to the reviewer is not automatically available to the system.** The live application may receive ordered frames, but the exported photographs have unknown-duration gaps. No verified depth stream or session map is supplied by the current RGB collection. Extra information must be established before designing a method around it.

**A thesis can be sufficient without another component.** There is already enough completed work for a coherent account of target definition, annotation correction, controlled learning, failure-stage analysis and bounded negative results. It is not enough for a demonstrated unseen-recording reliability claim or for declaring data scarcity the sole cause. Whether a particular assessment rubric requires algorithmic novelty remains a question for the user, not a fact inferred from more experiments.

The main narrative should group those contributions by question and consequence. The detailed sequence of internal experiment codes belongs in the evidence notes. The current R100 Word edition remains separately source-bound until a coherent manuscript revision is requested and validated.

## References and their roles

1. D. Bolya, S. Foley, J. Hays and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” ECCV, 2020. [Primary publication](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/849_ECCV_2020_paper.php). Supports error decomposition, not the particular physical interpretation of a cassette output.
2. U. Tkachenko, A. Thyagarajan and J. Mueller, “ObjectLab: Automated Diagnosis of Mislabeled Images in Object Detection Data,” ICML Workshop on Data-centric Machine Learning Research, 2023. [Primary manuscript](https://arxiv.org/abs/2309.00832). Supports structured review prioritization with out-of-sample predictions.
3. C.-C. Kao, T.-Y. Lee, P. Sen and M.-Y. Liu, “Localization-Aware Active Learning for Object Detection,” ACCV, 2018. [Author publication](https://research.nvidia.com/publication/2018-12_localization-aware-active-learning-object-detection). Supports localization-aware selection questions, not this selector's effectiveness.
4. O. Sener and S. Savarese, “Active Learning for Convolutional Neural Networks: A Core-Set Approach,” ICLR, 2018. [Primary manuscript](https://arxiv.org/abs/1708.00489). Supports considering batch coverage, with empirical scope in classification.
5. G. Ghiasi et al., “Simple Copy-Paste Is a Strong Data Augmentation Method for Instance Segmentation,” CVPR, 2021. [Primary manuscript](https://arxiv.org/abs/2012.07177). Supports a separate augmentation hypothesis with maintained targets.
6. N. Murrugarra-Llerena et al., “Can We Trust Bounding Box Annotations for Object Detection?,” CVPR Workshops, 2022. [Primary paper](https://openaccess.thecvf.com/content/CVPR2022W/VDU/papers/Murrugarra-Llerena_Can_We_Trust_Bounding_Box_Annotations_for_Object_Detection_CVPRW_2022_paper.pdf). Supports distinguishing annotation uncertainty from model error.
7. G. C. Cawley and N. L. C. Talbot, “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,” JMLR, vol. 11, pp. 2079–2107, 2010. [Primary publication](https://www.jmlr.org/papers/v11/cawley10a.html). Supports the distinction between development selection and independent confirmation.

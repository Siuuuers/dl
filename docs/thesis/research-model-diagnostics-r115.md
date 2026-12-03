# R115: suppression, assignment quality and the remaining errors

3 December 2026, Asia/Hong_Kong. Research companion to the verified [R113 training return](research-training-label-return-r114.md). The separately validated R100 Word manuscript remains bound to its historical reference.

## Decision and review PDF

Keep the corrected TRAIN release, present architecture, beta-two QFL and ordinary stored-statistics inference. Neither of the two fixed suppression alternatives improves the current detection vector. Gaussian Soft-NMS removes some extras while losing real fronts. DIoU-NMS adds extras without recovering a front. These results favor examining how the model assigns and learns its scores before selecting another inference filter or training treatment.

The [five-page cropped review](evidence/model-diagnostics-r115/cropped-review/missed-extras-cropped-review-r115.pdf) shows all **10 candidate misses and 15 other extras**, with the same original-image crop in reference and prediction columns. Yellow denotes the reference and known corners, solid magenta a final output, and dashed cyan a dense diagnostic proposal. The latter is not a returned detection. The no-eligible-geometry case is explicitly retained. A maximum-overlap reference beside an extra is a geometric comparison, not an assertion of physical ownership.

All five PDF pages were rendered and visually inspected. Its [case manifest](evidence/model-diagnostics-r115/cropped-review/case-manifest.json) preserves full-precision coordinates, scores, crop bounds, identities and source hashes. The captions round values for readability. No image synthesis or reference amendment is involved.

## 1. What needs improvement

The primary comparison remains the fresh paired control against the corrected-label candidate, on the same 20 development photographs and R111 reference:

| Returned checkpoint | Missed fronts | Duplicate extras | Other extras | Complete pairs within 5 px | Complete pairs within 10 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original-label control | 11 | 3 | 18 | 567/583 | 582/583 |
| Corrected-label candidate | 10 | 0 | 15 | 570/583 | 583/583 |

All 583 complete-corner fronts are detected. The candidate detects 73 of the 83 fronts with fewer than two known corners. Here “partial” describes annotation availability, not a measured physical occlusion fraction. The first paired seed has two partial-front gains and one loss. Common-endpoint median error nevertheless increases from 1.596637 to 1.805324 pixels, so the greater number of successful 5-pixel pairs is not uniform localization improvement.

The ten remaining candidate misses divide into eight score-gated cases, one suppression case and one without a dense box meeting the evaluation overlap requirement. No current miss first fails at top-300 selection or final matching competition. This stage decomposition bounds a proposed intervention's direct reach. A suppression method that only preserves or reduces scores cannot raise the eight maximum eligible scores above the strict 0.25 gate, and a selection-only change cannot create missing box geometry.

These are fixed-checkpoint observations. They do not identify the historical training cause of any error. The [R114 evidence](evidence/training-label-return-r114/README.md) retains all gains, losses, corner changes and the earlier score/geometry swaps.

## 2. Two fixed suppression experiments

### Protocol

The [protocol](evidence/model-diagnostics-r115/postprocess-protocol.json) was frozen before scoring the alternatives. Both returned one-to-one output sets use the same native top-300 pool, strict score greater than 0.25, inverse letterbox mapping, clipping, R111 reference, matching and corner rules. The intervention replaces only the final postclip suppression. All proposed boxes entering that stage are available, including boxes suppressed by the baseline. The test does not operate on the already reduced final-output set.

The two alternatives are:

1. **Gaussian Soft-NMS with sigma 0.5.** After selecting the current highest score, multiply each remaining score by `exp(-IoU²/0.5)` and select the next maximum again. There is no Gaussian overlap cutoff. The final score must still be greater than 0.25. This follows Bodla and colleagues' Gaussian definition and their principal sigma setting [1].
2. **DIoU-NMS with epsilon 0.50.** Suppress a remaining box when `IoU - squared_center_distance / squared_enclosing_diagonal >= 0.50`, with coefficient and exponent one [2]. This preserves the project's existing numerical threshold while explicitly adopting the paper's inclusive comparator. The baseline uses strict `IoU > 0.50`. No exact DIoU threshold ties occur in these inputs.

Both use continuous box coordinates, without the inclusive-pixel `+1` convention in some older implementations. Scores, indices, decay and suppression traces are retained. There is no parameter grid or follow-up setting selected from these outcomes. Soft-NMS scores after decay are operating scores, not newly calibrated probabilities.

The root execution comprises 40 baseline image scores and 80 alternative image scores. An independent implementation repeats those calculations from the retained inputs. Both executions make zero model loads, forwards, backwards or optimizer updates. Baseline predictions, anchor identities, suppression and all measurements must reproduce exactly before treatment comparisons are accepted.

### Results

| Checkpoint and output rule | Misses | Duplicate extras | Other extras | Total extras | Pairs within 5 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control, current hard NMS | 11 | 3 | 18 | 21 | 567/583 |
| Control, Gaussian Soft-NMS | 13 | 0 | 13 | 13 | 567/583 |
| Control, DIoU-NMS | 11 | 4 | 18 | 22 | 567/583 |
| Candidate, current hard NMS | 10 | 0 | 15 | 15 | 570/583 |
| Candidate, Gaussian Soft-NMS | 12 | 0 | 10 | 10 | 570/583 |
| Candidate, DIoU-NMS | 10 | 2 | 16 | 18 | 570/583 |

Neither alternative recovers a reference in either checkpoint. Gaussian Soft-NMS loses candidate `new_000010/R032` and `new_000088/R043`. In the control it loses `new_000008/R033` and `new_000088/R043`. These lost references remain included in the evaluation. Candidate known-endpoint availability falls from 1213 to 1212 of 1226 under Soft-NMS. Complete-pair counts at both 5 and 10 pixels remain unchanged in all conditions, and there are no empty-image outputs or invalid boxes.

Candidate DIoU-NMS adds anchors 12220 in image 55 and 9195 and 9861 in image 89, removing no baseline output. These contribute two duplicates and one other extra, with no detection gain. The control adds one duplicate. This fixed DIoU setting is dominated by the current rule for these measurements. The Soft-NMS result is a tradeoff rather than a scalar ranking: five fewer candidate extras accompany two more misses. No numerical exchange rate between those errors is assumed.

The [summary](evidence/model-diagnostics-r115/postprocess-summary.json) and [full details](evidence/model-diagnostics-r115/postprocess-details.json.gz) retain every image, output and reference outcome. Independent algorithm replay agrees on all discrete records and 125,796 numeric comparisons, with maximum absolute difference 4.44e-16. See the [review receipt](evidence/model-diagnostics-r115/postprocess-independent-review.json).

### Why the suppression miss persists

For image 8 R001, useful anchor 239 has score 0.355513 and reference IoU 0.545346. Anchor 14759 has the higher score 0.413813 but reference IoU only 0.468026, below the 0.50 matching requirement. Their mutual prediction IoU is 0.791419. The latter output survives as extra E01, while the former is suppressed, producing miss M01 in the PDF. These relations establish the selection mechanism, not the physical ownership of either box.

DIoU's normalized center-distance correction is only 0.000603, leaving its criterion at 0.790816. The box centers are too close for this particular correction to preserve anchor 239 at the fixed threshold. Gaussian Soft-NMS also starts with the higher-scored competitor. That one decay alone would reduce the useful score to approximately 0.101583. After all actual updates it is 0.095656, below the unchanged gate. The competing output remains at 0.373262.

This illustrates why changing suppression does not repair an unsuitable score ordering by itself. It also explains why lowering the gate after observing this result would constitute another experiment, not completion of the declared one.

## 3. Assignment quality diagnostic

### Question and execution

The [separate protocol](evidence/model-diagnostics-r115/assignment/protocol.json) compares native pose quality with exactly one alternative: use nonnegative CIoU alone for references with exactly one known corner. The zero-known and two-known quality formulas remain unchanged. Assignment is recomputed with every reference competing, rather than editing the target of a hand-picked positive. The classification loss, predictions and evaluation reference do not change.

The runner uses all 19,320 saved unclipped anchors per image, both returned checkpoints and all 666 references. It reproduces the native float32 reference conversion, anchor grids and parameters. Predicted corner confidence and RLE uncertainty channels are not inputs to this native assigner. The prepared cohort includes all ten candidate misses, all fifteen extras, the three preceding detection transitions and fixed detected controls. A same-image detected-partial control is unavailable for image 53 and is recorded as unavailable.

The completed run makes exactly 80 native and 80 independent NumPy assignment calls, comprising 68 nonempty and 12 empty calls of each implementation. It makes no detector load, forward, autograd call or optimizer update. Native and NumPy foreground masks, owners, center eligibility and final positive masks agree exactly. Maximum target-score discrepancy is 1.79e-7, within the fixed 2e-6 absolute and 2e-5 relative bounds. The computation plus result serialization takes approximately 5.53 seconds. These are current assignments from saved inference outputs, not a replay of historical TRAIN masks.

### Current targets already request higher scores for the missed fronts

Both definitions assign one positive to every reference in both checkpoints. In the candidate's native replay, all ten missed fronts have an assigned positive with p below q. Eight of those positives have box IoU at least 0.50. The two exceptions are image 53 R022 and image 88 R057. The latter has no eligible dense proposal anywhere, so no reassignment can supply one at this fixed geometry.

Among the eight score-gated misses, only three highest-scoring eligible proposals are their reference's native positive. The other five are unassigned because another anchor wins. Image 58 R020, image 86 R057 and image 87 R048 are the three direct-positive cases. Thus “the best eligible proposal has a low score” and “its own positive loss asks it to rise” cannot be treated as interchangeable statements.

All fifteen final candidate extras have zero native targets under both definitions. However, 25 of the 656 correctly matched final outputs are also unassigned, with the remaining 631 serving as their own reference's native positive. **Native background is an assignment status for a proposal, not a physical background annotation.** A blanket attempt to eliminate all such proposals would also concern correct outputs. Ground-truth-conditioned masks are not available as an inference filter.

### Image 8 R001: the assigner selects a third proposal

| Proposal | Role in the saved output | Current score p | Reference IoU | Native class target q |
| --- | --- | ---: | ---: | ---: |
| A238 | Native positive, below score gate | 0.168233 | 0.764116 | 0.831095 |
| A239 | Highest-scoring eligible proposal, suppressed | 0.355513 | 0.545346 | 0 |
| A14759 | Retained other extra | 0.413813 | 0.468026 | 0 |

The native pair quality already prefers A239 over A14759, 0.715078 versus 0.671332, but neither is the final positive. Their independent-logit negative terms both ask their scores to fall. The true native positive A238 has a better-fitting box and an upward isolated-logit request, while its score remains below the output gate. This does not support the specific explanation that the criterion positively rewards the surviving extra for R001.

The one-corner CIoU alternative chooses A237 instead, with p 0.091795, q 0.710292 and reference IoU 0.784352. A239 and A14759 remain unassigned. It does not directly change or rescue this saved suppression pair.

### Image 53 R022: a concrete assignment hypothesis

The native positive A245 has reference IoU 0.358647, p 0.307916 and q 0.631652. Eligible A242 instead has IoU 0.645256 and p only 0.001968. Native mixed pair quality actually favors A242, 0.760704 versus 0.631652. Nevertheless, the score-conditioned alignment `p**0.5 * Q**6` is approximately 0.008596 for A242 and 0.035244 for A245, so the poorly fitting proposal wins.

Using CIoU alone for this one-corner reference increases their relative geometric discrimination and switches the positive to A242, with q 0.543040. This changes which proposal would receive a positive training request. It does not raise its current score of 0.001968 or count the front as detected. The mechanism is the combination of quality definition and score-conditioned assignment, not a native quality ordering that simply ranks the poorer box higher. A245 is also distinct from the final extra A246 shown alongside this missed region.

### Full-cohort effects and limits

| Candidate one-known-corner assignments | Native pose quality | CIoU-only for one known corner |
| --- | ---: | ---: |
| References with a positive | 60/60 | 60/60 |
| Assigned boxes with evaluation IoU at least 0.50 | 58/60 | 59/60 |
| Assigned proposals whose existing score exceeds 0.25 | 52/60 | 41/60 |
| Mean assigned target q | 0.873342 | 0.782862 |
| Positive isolated-logit directions | 59/60 | 51/60 |

Thirteen of the candidate's one-corner assignments change, including eleven already detected fronts and two missed fronts. All thirteen newly selected boxes have greater reference IoU. Only image 53 R022 crosses the 0.50 eligibility boundary. The existing scores of those newly selected proposals are lower. The 52-to-41 comparison therefore counts current scores at different selected anchors, not eleven newly lost detections or a measured decrease in the model's scores.

The control also changes thirteen one-corner assignments, all toward greater reference IoU, including the same two missed identities. Its eligible assigned boxes change from 58 to 59, and above-gate selected scores from 52 to 42. These two checkpoints come from the same paired seed and photographs, so this is context across models, not independent replication.

Zero-known and two-known references retain exactly the same assigned anchor identities and q values in each arm. Their scaled isolated-logit derivative magnitudes can still change because all classification terms share the per-image target-sum normalizer. This positive scaling does not reverse an unchanged isolated derivative's sign. No assigned target is at or below 0.25 in either definition. All recognition outputs remain unchanged throughout this assignment-only study.

The native classification and box-regression terms share the target-score-sum normalizer, which decreases in 14 of the 20 images per checkpoint. Pose and RLE terms consume the positive masks, owners and assigned target boxes, affecting selected corner samples and area normalization. They do not all use q as a direct universal weight. A future assignment treatment would therefore be neither box-loss-only nor classification-strength-only. No full pose or RLE gradient is computed here.

This gives a specific hypothesis worth carrying forward: **for a front with only one known corner, a box-focused assignment may direct supervision toward a more suitable visible extent.** It is still not a selected loss or a trained improvement. The change reaches many already detected fronts, lowers the target scale and gives no direct remedy for absent geometry. Before another long paired run, the useful next check is whether this assignment behavior also occurs on the actual corrected TRAIN supervision, with the unchanged corner objective and full group accounting. The [assignment evidence](evidence/model-diagnostics-r115/assignment/README.md) retains all references, probes, changes and the independent review.

## 4. What the literature changes in our reasoning

**Suppression and ranking address different parts of the pipeline.** Soft-NMS progressively changes scores after a maximum is selected [1]. DIoU-NMS modifies which neighboring boxes are suppressed using their center separation [2]. Neither paper implies that a score-gated cassette front will be recovered at the same confidence threshold. The present complete replays test those specific transfers rather than treating a published COCO improvement as a cassette result.

**Task alignment already exists in the current implementation.** TOOD uses a product of classification score and localization quality to select and weight training positives [3]. The pinned pose implementation has a task-aligned assigner whose quality combines nonnegative CIoU with known-corner OKS. Its native `p**0.5 * Q**6` alignment, candidate search, conflict handling and normalization must be inspected together. Merely adding the name “task alignment” would not introduce a missing mechanism.

**A continuous quality score is not a probability of correct object ownership.** Generalized Focal Loss motivates learning continuous class/quality targets [4]. The project's final normalized target is not ordinary evaluation IoU. A prediction can fit a labeled corner well while enclosing an unsuitable visible extent. Conversely, a useful box can be a native background anchor because a different anchor wins the assignment. These possibilities must be checked from actual masks and targets before changing loss strength.

**Varifocal Loss is a distinct weighting rule, not an automatic target repair.** Its positive term is quality-weighted binary cross entropy and its negative term is focal-weighted [5]. For a fixed positive target q, the BCE optimum remains p=q. With the paper's alpha 0.75 and gamma 2, the zero-target term is 0.75 times beta-two QFL under identical logits, targets and normalization. This algebra does not predict the shared network update. It gives no current reason to replace the loss merely because extras remain.

The [prior-work ledger](evidence/model-diagnostics-r115/prior-work.md) also records previous linear Soft-NMS, larger images, crops, contrast enhancement, partial weighting, background-loss changes, box-only quality, head-score sharing and normalization probes. Those results are checkpoint- and protocol-specific, not impossibility proofs. They nevertheless require a new mechanism and controlled question before repeating the expense. The current Gaussian comparison is not the project's first Soft-NMS experiment.

## 5. Next decisions and blind spots

Preserve the physical target of every identifiable visible front, including fronts with unknown corners. A border or size filter would change that task unless separately justified. Zero reference overlap does not certify physical background, and a maximum-overlap comparison does not adjudicate ownership. In the crop review, E02 and E04 therefore show no selected reference rather than an invented one.

Distinguish the score's individual training request from the shared model response. Earlier native-gradient and optimizer studies already demonstrate that those can disagree. A fresh local assignment can tell us what the current criterion would ask, but cannot replay augmented historical TRAIN batches or prove why the returned model learned its score. Any follow-up must add information beyond repeating that known distinction.

The corrected labels have one completed paired seed. A separately frozen second paired seed would test reproducibility of that treatment under the same recipe. It would not establish independence from capture session or scene. A new loss or assignment treatment would instead need its own equal-budget control and all misses, extras and corner outcomes. The two questions should not be combined into one uncontrolled run.

For model development, prioritize the one-corner assignment hypothesis's transfer to actual TRAIN data, and then inspect the combined update only if its intended positive/negative requests are clear. For thesis confirmation, prioritize the second paired label seed. These serve different purposes. No new GPU notebook is required to reproduce this completed R115 study, and no unvalidated long training run is requested here.

All 20 evaluation photographs have been repeatedly used in development. No claim of independent scene generalization follows from these local tests. No new photographs or downstream robot-control design is made a prerequisite for the present recognition work. The moving camera also gives no basis for treating a fixed image row as permanently empty background.

## Primary references

1. N. Bodla, B. Singh, R. Chellappa and L. S. Davis, “Soft-NMS: Improving Object Detection With One Line of Code,” ICCV, 2017, pp. 5561–5569. [Paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.pdf). Gaussian update in Eq. 4 and sigma choice in Section 6.1.
2. Z. Zheng, P. Wang, W. Liu, J. Li, R. Ye and D. Ren, “Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression,” AAAI, vol. 34, no. 7, 2020, pp. 12993–13000. [Paper](https://cdn.aaai.org/ojs/6999/6999-13-10228-1-10-20200525.pdf). DIoU-NMS in Eq. 13.
3. C. Feng, Y. Zhong, Y. Gao, M. R. Scott and W. Huang, “TOOD: Task-Aligned One-Stage Object Detection,” ICCV, 2021, pp. 3510–3519. [Paper](https://arxiv.org/abs/2108.07755). Assignment and normalized targets in Section 3.2.
4. X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” NeurIPS, vol. 33, 2020, pp. 21002–21012. [Paper](https://arxiv.org/abs/2006.04388). Continuous class/quality targets and quality focal loss.
5. H. Zhang, Y. Wang, F. Dayoub and N. Sünderhauf, “VarifocalNet: An IoU-Aware Dense Object Detector,” CVPR, 2021, pp. 8514–8523. [Paper](https://arxiv.org/abs/2008.13367). Asymmetric positive/negative weighting in Eq. 2.

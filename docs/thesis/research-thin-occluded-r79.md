# Thin visible fronts and unavailable corners

The useful research distinction is between detecting supported visible material, estimating an object's hidden extent, and locating its actual lower corners. The present target remains the visible cassette-front rectangle and whichever physical lower corners can be identified. The sources below motivate questions and mechanisms. They do not establish an improvement on the cassette photographs.

The [completed cached intrusion diagnostic](evidence/occlusion-intrusion-r79/README.md) asks whether overwide assigned boxes actually enter another front's annotation, as required by a cross-target repulsion rationale. Expansion into unannotated space is kept separate. This uses the historical reviewed-label checkpoint's cached assignments, not newly inferred assignments for the four later intensity-probe checkpoints. Its fixed local probe leaves the motivating horizontal error unchanged in most relevant records, so a general repulsion term is not selected for training.

## 1. A front can be identifiable without an observable lower corner

The [accepted annotation definition](../annotation-definition.md) separates front identity, visible extent and lower-corner availability. Absence of a known corner does not establish absence of all object evidence. Conversely, a network's plausible coordinate behind an occluder does not make that coordinate an observed physical landmark. A filter cannot expose material hidden from the camera.

CrowdHuman explicitly supplies different visible-region and full-body boxes [1]. Bi-box Regression learns those two outputs separately, using both label types to train its pedestrian detector [2]. Their useful lesson is that visible and inferred complete extent are distinct targets. Transferring the complete-body branch would require a new target and additional supervision. It would not be a correction of the current visible-front labels.

The pinned pose assignment already excludes unavailable points from known-corner agreement and uses box quality when no point is known. Its [completed R74 diagnostic](current-assignment-results-r74.md) found positive-weight assignments for all 3,784 training fronts and 658 development fronts in each native branch. This final-checkpoint observation rules out a blanket claim that zero-known-corner targets cannot receive supervision. It does not measure every historical augmented training step or prove that the front was learned successfully.

The correct development accounting therefore retains zero-, one- and two-known-corner groups. Complete-pair accuracy alone omits the first two groups. The recent [size and brightness analysis](size-brightness-r78.md) shows why this is material: all four compared checkpoints detect the 583 complete fronts, while all their misses are in the incomplete-corner groups.

## 2. Small height, small width and small area are different cases

For a rectangle of width `w` and height `h`, area is `w*h`, but a long thin fragment and a small compact patch can have the same area. Report width, height, short side, aspect ratio and known-corner group before assigning an error to small scale. The six complete fronts below 16 pixels in height were detected by every checkpoint in the recent diagnostic. Its within-photograph comparison also does not support a universal smaller-is-missed rule.

The IoU geometry nevertheless explains one source of sensitivity. For equal boxes shifted vertically by `d`, where `0 <= d < h` and horizontal alignment is exact,

\[
\operatorname{IoU}=\frac{h-d}{h+d}.
\]

A two-pixel shift gives IoU 0.60 for an eight-pixel-high box, but approximately 0.882 for a 32-pixel-high box. At the fixed IoU 0.50 criterion, the allowed displacement in this idealized example is `h/3`. The analogous relation uses width for horizontal displacement. This is a geometric illustration, not a fit to the cassette results or a reason to change the scoring threshold after seeing failures.

Wang et al.'s Normalized Wasserstein Distance paper studies the resulting sensitivity for tiny-object detectors and evaluates a Gaussian box distance in assignment, suppression and regression [3]. These are separate interventions. The project's earlier [native-objective comparison](research-synthesis-r74-r76.md) already found that the specified half-CIoU/half-NWD mixture weakened correction at the opposite horizontal edge. Native regression also already contains normalized L1. NWD remains relevant explanatory literature, but that fixed mixture is not a new, untested remedy.

Feature Pyramid Networks combines spatially detailed features with stronger semantic features across scales [4]. This motivates examining effective feature scale, but does not establish that an additional pyramid level will fix these data. The cached cassette assignment records already contain strides of 8, 16 and 32 pixels. A short-side-to-stride ratio describes sampling geometry, not the number of independent visible details, the receptive field or the existence of positive assignments.

SNIP studies training and testing scale and restricts which instance sizes supply gradients at each image scale [5]. Its useful diagnostic implication is to inspect the actual scale and survival of training examples after transformation. The existing augmentation audit used an older 142-photograph composition, while the later reviewed package contains 137 photographs. Replaying the current transformation policy would be a new exposure measurement. It would not reconstruct historical random draws, and it supplies no automatic reason to disable transformations.

## 3. When occlusion-aware losses match the error

Repulsion Loss adds penalties for intrusion toward other target instances [6]. Its RepGT term penalizes overlap with a nonowner ground-truth object. Its RepBox term concerns predictions assigned to **different** objects. Same-owner duplicate proposals are excluded from that term. The completed cassette diagnostic tests no RepBox term. Neither its adapted RepGT probe nor the paper's RepBox directly tests same-owner duplicate elimination.

The useful hypothesis is conditional: if an assigned cassette box overextends into another cassette's reference region, a cross-target geometric term might alter its local correction. If the box extends into gripper, rack or unannotated space without another front annotation there, the proposed mechanism may be inactive. Bounding-box overlap alone cannot identify the physical material inside the overlap. The [fixed intrusion diagnostic](evidence/occlusion-intrusion-r79/protocol.json) retains those distinctions and tests derivative direction before proposing training.

Occlusion-aware R-CNN combines proposal compactness with visibility-weighted part pooling based on human-body structure [7]. It demonstrates a way to learn from visible parts, but its part prior and two-stage detector are substantial changes here. Two lower landmarks do not supply the human-part visibility supervision used by that system. A new cassette-part branch would need an explicit target, annotation and controlled architecture comparison.

## 4. Practical order of investigation

| Candidate | Useful question | Present decision |
| --- | --- | --- |
| Cached intrusion and owner analysis | Is the overwide error a different-target collision, and would repulsion correct the owner boundary? | Completed, opposite-side correction is absent for most relevant records, no general repulsion training arm selected |
| Exact current-package augmentation/scale audit | Do the actual transforms remove or excessively shrink recognizable partial fronts? | Conditional follow-up if a scale/exposure mechanism remains unresolved |
| Higher-resolution prediction feature | Does a finer feature level preserve useful thin-fragment information? | Architecture hypothesis requiring new training and a matched control, not justified by height alone |
| Complete/visible dual boxes or part-aware branches | Does a new representation improve occluded detection? | Requires added targets or architecture, not the smallest current change |
| New masking or Copy-Paste | Can realistic missing-material patterns improve learning? | Needs a visible-extent and point-availability contract, existing generic occlusion training already has an adverse clean-image result |
| NWD mixture, larger inference input, more cropping, partial oversampling | Could a familiar method help? | Preserve their completed comparisons, do not present them as untried ideas |

The existing [augmentation analysis](augmentation-audit.md) explains the label issue for artificial occlusion. Hiding a corner while retaining its source coordinate trains hidden-geometry reconstruction. Marking the point unavailable changes the supervised task. If the mask removes an extremal visible part, the visible box must also be reconsidered. Rectangular paste operations do not reveal the precise ownership of cassette, gripper and rack pixels inside existing boxes.

A successful later method must preserve missed-front coverage and known-corner localization while reducing the relevant extra-output category. Suppression can remove an extra without improving extent, and one poorly localized box can contribute both an unmatched prediction and a missed reference. Report changed identities as well as counts. No method is selected solely because a paper improves a different benchmark.

## 5. Primary references and metadata

Primary texts and publication records were checked on 29 November 2026. Accepted-version pagination differs from final publication pagination for some conference records, as recorded below.

1. S. Shao, Z. Zhao, B. Li, T. Xiao, G. Yu, X. Zhang and J. Sun, “CrowdHuman: A Benchmark for Detecting Human in a Crowd,” arXiv:1805.00123, 2018. [Paper](https://arxiv.org/abs/1805.00123), [official annotation format](https://www.crowdhuman.org/download.html). Used for the explicit visible/full-box distinction.
2. C. Zhou and J. Yuan, “Bi-box Regression for Pedestrian Detection and Occlusion Estimation,” in *Computer Vision—ECCV 2018*, LNCS, vol. 11205, pp. 138–154, 2018, doi: 10.1007/978-3-030-01246-5_9. [Primary full text](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/CHUNLUAN_ZHOU_Bi-box_Regression_for_ECCV_2018_paper.pdf), [publisher](https://link.springer.com/chapter/10.1007/978-3-030-01246-5_9). The ECVA accepted-version page lists pp. 135–151, while the publisher gives 138–154.
3. J. Wang, C. Xu, W. Yang and L. Yu, “A Normalized Gaussian Wasserstein Distance for Tiny Object Detection,” arXiv:2110.13389v2, 2022 revision of the 2021 preprint, doi: 10.48550/arXiv.2110.13389. [Primary full text](https://arxiv.org/html/2110.13389v2), [official implementation](https://github.com/jwwangchn/NWD). Section 3 distinguishes assignment, suppression and regression use.
4. T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan and S. Belongie, “Feature Pyramid Networks for Object Detection,” in *Proc. IEEE CVPR*, pp. 936–944, 2017, doi: 10.1109/CVPR.2017.106. [Primary full text](https://arxiv.org/html/1612.03144v2), [IEEE record](https://doi.org/10.1109/CVPR.2017.106), [institutional publication record](https://researchprofiles.ku.dk/en/publications/feature-pyramid-networks-for-object-detection/). The CVF accepted version uses pp. 2117–2125.
5. B. Singh and L. S. Davis, “An Analysis of Scale Invariance in Object Detection—SNIP,” in *Proc. IEEE/CVF CVPR*, pp. 3578–3587, 2018, doi: 10.1109/CVPR.2018.00377. [Primary full text](https://openaccess.thecvf.com/content_cvpr_2018/papers/Singh_An_Analysis_of_CVPR_2018_paper.pdf), [IEEE record](https://ieeexplore.ieee.org/abstract/document/8578475).
6. X. Wang, T. Xiao, Y. Jiang, S. Shao, J. Sun and C. Shen, “Repulsion Loss: Detecting Pedestrians in a Crowd,” in *Proc. IEEE/CVF CVPR*, pp. 7774–7783, 2018, doi: 10.1109/CVPR.2018.00811. [Primary full text](https://arxiv.org/html/1711.07752v2), [CVF record](https://openaccess.thecvf.com/content_cvpr_2018/html/Wang_Repulsion_Loss_Detecting_CVPR_2018_paper.html), [IEEE record](https://ieeexplore.ieee.org/abstract/document/8578909). Section 4 defines actual target ownership and excludes same-owner RepBox pairs.
7. S. Zhang, L. Wen, X. Bian, Z. Lei and S. Z. Li, “Occlusion-Aware R-CNN: Detecting Pedestrians in a Crowd,” in *Computer Vision—ECCV 2018*, LNCS, vol. 11207, pp. 657–674, 2018, doi: 10.1007/978-3-030-01219-9_39. [Primary full text](https://arxiv.org/pdf/1807.08407), [publisher](https://link.springer.com/chapter/10.1007/978-3-030-01219-9_39). The ECVA accepted version lists pp. 637–653, while the publisher gives 657–674.

# Enhancement and duplicate control: match the intervention to the error

29 November 2026, Asia/Hong_Kong.

**Decision:** retain the established full-image path. Treat a filter as a testable change to detector input, and judge misses, duplicate extras, other extras and corner errors together. The returned [intensity probe](intensity-probe-r78.md) supplies cassette evidence. The papers below explain possible mechanisms and do not substitute for that evidence. No enhancement, suppression setting, learned ranker or model family is selected by this note.

## 1. Brightness, contrast, noise, blur and occlusion are different problems

Brightness concerns the level of recorded pixel values. Contrast concerns differences among values. Noise is variation superimposed on the signal. Blur mixes spatial detail. Occlusion removes the view of a surface. A method aimed at one of these can damage evidence useful for another. Calling all of them poor clarity hides the mechanism a new experiment should test.

The current diagnostic uses encoded image values, not calibrated illumination. Its one-known-corner association does not establish that the scene was underexposed or that sensor noise caused a miss. The original photographs and fixed visible-front reference remain the evidence for each physical boundary. A processed image can help expose a visible edge to a detector, but cannot turn a hidden corner into an observed point.

The last statement also follows from identifiability. Two different hidden-corner positions can produce the same visible photograph when the gripper covers both. Every deterministic filter applied to that photograph receives the same data in the two cases. A predicted hidden position would therefore depend on an added assumption or learned prior. It is not a new observation supplied by enhancement.

| Candidate | What it changes | Evidence needed before a cassette comparison | Main task-specific risk |
| --- | --- | --- | --- |
| Fixed gain or gamma | Pixel levels through a global monotone mapping | A repeatable response to tone changes, with improved coverage or edge accuracy | Highlight clipping for gain, changed local contrast for either mapping, and altered network responses |
| CLAHE | Local intensity histograms, with a contrast limit [1] | Weak visible boundaries that survive in the original pixels and are not explained primarily by wrong instance extent | Amplified texture/noise and altered appearance of rack, gripper and cassette edges |
| Mild unsharp masking | Adds a scaled high-frequency residual | Visible edge spread consistent with blur, plus a fixed kernel and scale chosen before evaluating outcomes | Noise and halos can become stronger, while a sharper-looking edge need not be a more accurate physical boundary |
| Denoising | Suppresses variations according to an assumed noise model | Measured or visually supported noise at the relevant spatial scale | Thin rims and corner cues may be smoothed with noise. Even edge-preserving filtering has parameters and assumptions [2] |
| Deblurring | Estimates a latent sharp image from a blurred observation | A supported blur model or suitable training data and a fidelity check | Inverse reconstruction can change edge position or add detail unsupported by the observation |
| Learned local enhancement | Predicts spatially varying corrections | Evidence that simple interventions leave a useful appearance-related failure, plus an independent training/evaluation design | Another model, objectives and training distribution, with no automatic guarantee of box or corner improvement |

For a normalized pixel value x in [0,1], the conventional mapping x^gamma with 0<gamma<1 lifts intermediate values while fixing 0 and 1. It is mathematically different from multiplying by a gain and clipping. This makes gamma a possible distinct hypothesis if clipping is implicated. It does not make gamma an automatically superior treatment. A new sweep over many gamma values on the same development photographs would add selection bias without identifying a physical cause.

OpenCV's documentation explains that local histogram equalization can amplify noise and uses contrast limiting to reduce it [1]. Its filtering guide distinguishes Gaussian smoothing, which can blur edges, from bilateral filtering, which also considers intensity differences [2]. These are implementation explanations, not detector performance guarantees. No particular kernel or contrast setting is inferred from them.

The [completed R53 comparison](r53-results.md) already tested fixed Lab-L CLAHE on an older checkpoint. Under its R50 reference, misses/extras/duplicates change from 15/84/13 to 14/85/22, while five-pixel complete pairs fall from 566/583 to 564/583. Its separate 1600-input comparison also failed the joint quality screen. Those are checkpoint-specific adverse tradeoffs. They neither support repeating the same suggestion as an untried method nor establish that every contrast or scale method fails.

## 2. What the primary enhancement papers actually establish

### 2.1 Zero-DCE: a learned curve is feasible without reference targets

Guo et al. [3] learn spatially varying enhancement curves with losses for spatial consistency, exposure, colour and smoothness. Zero-reference describes the absence of enhancement target images. Training still uses input images, including 2,422 training images in the stated SICE split. Section 4.2.3 evaluates a WIDER-FACE-trained DSFD on 6,000 DARK FACE training/validation images and reports improved face-detection performance after enhancement. This supports testing downstream recognition, while its face boxes and image-quality objectives provide no evidence about cassette corners or visible-front extent.

### 2.2 IA-YOLO: optimize the image processing for the detector

Liu et al. [4] jointly train YOLOv3 with a small network that predicts differentiable filter parameters. Their filters include white balance, gamma, contrast, tone and sharpening, with defogging used for fog. Table 4 gives a useful counterexample to automatic benefit: Zero-DCE preprocessing with a normally trained YOLOv3 yields 33.57/34.41 mAP on synthetic-dark VOC/ExDark, compared with 45.92/36.42 for the unprocessed baseline. Joint IA-YOLO reaches 59.40/40.37. Training conditions differ across methods, so those gains do not isolate one filter. The applicable idea is task-directed evaluation and, if justified, task-directed learning. Copying the whole architecture would change several components before this project has established that appearance is its main remaining limitation.

These two papers are compatible. Enhancement helped one published detector/data setting and hurt another. Visual improvement, generic quality scores and detection improvement are separate claims. Our required outcomes include corner localization as well as boxes, so image attractiveness cannot serve as the acceptance test.

## 3. Duplicate mechanisms and their existing cassette evidence

The scorer and NMS answer different questions. The scorer associates outputs with reference fronts. NMS compares predictions with each other. A scored duplicate can survive NMS when its overlap with another prediction is too small for suppression. A wrongly extended box can simultaneously leave a reference unmatched and count as an extra. These counts must not be added as if they enumerate distinct physical errors. The project's [duplicate audit](duplicate-audit-r66.md) defines the categories and preserves individual identities.

### Soft-NMS changes removal through score decay

Bodla et al. [5] reduce overlapping predictions' scores instead of immediately discarding them. A final score floor still affects retention. The method can preserve nearby objects that hard NMS would remove. It does not inherently make duplicate removal more aggressive. A faithful experiment needs proposals before the suppression stage being replaced.

This is already a completed cassette method. The [retrospective Soft-NMS record](research-duplicates-r66.md#retrospective-addendum-28-november-2026) binds the PR143 and PR144 returns. On their R50 comparison, misses remain 15, extras change 84 to 83 and duplicates 13 to 12. A generic Soft-NMS rerun is not a new proposal. A different variant needs a specific failure-stage rationale on the checkpoint being evaluated.

### Quality ranking aims to retain the better geometry

IoU-Net [6] predicts box overlap quality to guide selection and separately proposes box refinement. Its mechanism addresses disagreement between classification confidence and localization quality. It does not establish that a box-quality predictor preserves pose landmarks. The current cassette model already has quality-related assignment targets, and QFL was tested. A new ranker would need to correct a measured residual ranking problem without sacrificing corners, rather than introduce quality awareness for the first time.

The [current supervision diagnostic](current-assignment-results-r74.md) and [loss synthesis](research-synthesis-r74-r76.md) are the relevant local controls. They found available assignments and locally useful score correction in many concerning cases. Those snapshots do not establish successful historical optimization, but they prevent assuming that no supervision existed.

### One-to-one training discourages redundant outputs

YOLOv10 [7] combines one-to-many and one-to-one training with consistent matching, then uses the one-to-one inference branch. This is a learned mechanism, not a logical guarantee of one prediction per physical object. The cassette implementation already contains both branches and has been measured directly.

The completed [R75 comparison](evidence/current-heads-r75/results.md) changes the averaged primary result from 18 misses, 50 extras and 14 duplicates to 22 misses, 17 extras and two duplicates. Ten-pixel complete pairs fall from 583/583 to 582/583. Both heads still detect all 583 complete fronts, so the loss in partial-front coverage cannot be seen in that complete-pair denominator alone. This does not support selecting the head on duplicate count alone. The later [two-seed branch-weight comparison](branch-schedule-results-r77.md) likewise reduces duplicates while its recall effects change direction.

## 4. Smallest justified next steps

1. **Complete the returned intensity analysis first.** Preserve the actual gained/lost reference identities, partial-front groups, duplicate and other-extra identities, corner transitions and clipping measurements. A global average cannot decide whether a recovered front was exchanged for a lost complete front.
2. **Use unchanged original pixels to inspect the changed cases.** Show the exact gain-transformed copies alongside them, then add the corresponding boxes and known corners in separate panels. The display is a diagnostic, not another inference crop.
3. **Do not stack filters after an adverse gain result.** Gain, gamma, CLAHE, sharpening and denoising are different interventions. A new filter requires a supported residual mechanism. If a later clipping analysis supports a gamma comparison, freeze one mapping and all detector settings in advance. If edge spread or noise is not established, no sharpening or denoising experiment is justified by the word clarity alone.
4. **Keep geometric errors in their own investigation.** Examine whether overwide partial-front boxes extend into another annotated front or into gripper/background. That difference determines whether an inter-instance repulsion objective even addresses the error. It also prevents treating every unmatched box as a duplicate.
5. **Preserve the current compact inference path unless a joint improvement is measured.** Learned enhancement or an added localization-quality head creates a larger training problem. Current papers explain why such architectures can work in their settings. Their additional complexity has not earned a place in this cassette pipeline.

These are ordered research decisions. This note prepares no new filter grid, training run or deployment policy. The existing collection supports bounded development comparisons, and the repeated use of its 20 evaluation photographs remains a limitation when interpreting another selected method.

## 5. Focused reading and verified sources

[1] OpenCV, “Histograms - 2: Histogram Equalization,” official documentation,
accessed 29 November 2026.
[CLAHE mechanism and noise discussion](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html).

[2] OpenCV, “Smoothing Images,” official documentation, accessed 29 November 2026.
[Gaussian, median and bilateral filtering](https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html).

[3] C. Guo, C. Li, J. Guo, C. C. Loy, J. Hou, S. Kwong, and R. Cong,
“Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement,”
in *Proc. IEEE/CVF CVPR*, 2020, pp. 1780–1789.
[Official proceedings metadata](https://openaccess.thecvf.com/content_CVPR_2020/html/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.html) ·
[Author preprint, Sections 3 and 4.2.3](https://arxiv.org/pdf/2001.06826).

[4] W. Liu, G. Ren, R. Yu, S. Guo, J. Zhu, and L. Zhang,
“Image-Adaptive YOLO for Object Detection in Adverse Weather Conditions,”
in *Proc. AAAI*, vol. 36, no. 2, 2022, pp. 1792–1800,
doi:10.1609/aaai.v36i2.20072.
[Official full paper, Section 3 and Table 4](https://cdn.aaai.org/ojs/20072/20072-13-24085-1-2-20220628.pdf) ·
[Author-institution metadata](https://researchportal.hkust.edu.hk/en/publications/image-adaptive-yolo-for-object-detection-in-adverse-weather-condi-2/).

[5] N. Bodla, B. Singh, R. Chellappa, and L. S. Davis,
“Soft-NMS — Improving Object Detection With One Line of Code,”
in *Proc. IEEE ICCV*, 2017, pp. 5561–5569.
[Official proceedings](https://openaccess.thecvf.com/content_iccv_2017/html/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.html) ·
[Author preprint](https://arxiv.org/abs/1704.04503).

[6] B. Jiang, R. Luo, J. Mao, T. Xiao, and Y. Jiang,
“Acquisition of Localization Confidence for Accurate Object Detection,”
in *Proc. ECCV*, 2018, pp. 784–799.
[Official ECVA proceedings](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Borui_Jiang_Acquisition_of_Localization_ECCV_2018_paper.php).

[7] A. Wang, H. Chen, L. Liu, K. Chen, Z. Lin, J. Han, and G. Ding,
“YOLOv10: Real-Time End-to-End Object Detection,” arXiv:2405.14458v2, 2024.
[Full paper, Section 3.1](https://arxiv.org/html/2405.14458v2#S3.SS1).

For a connected textbook treatment, R. Szeliski's *Computer Vision: Algorithms and Applications*,
2nd ed., Springer, 2022, separates image formation, image processing and recognition.
Its [author page](https://szeliski.org/Book/) and
[publisher contents and metadata](https://link.springer.com/book/10.1007/978-3-030-34372-9)
are the appropriate starting points. This is background reading, not cassette enhancement evidence.

# Improving Embedding Cassette Detection with Reviewed Annotations and Quality Focal Loss

Final Year Project I Report

Department of Electronic Engineering

## Abstract

This project investigates recognition of embedding cassette fronts and their lower corners in camera images for subsequent robotic localization. Closely arranged cassettes, rack boundaries and partial occlusion cause missed fronts and unwanted detections. The primary objective is to reduce misses, duplicates and other extra outputs. Corner precision is evaluated separately.

The detection method reviews visible-front annotations, fine-tunes a supplied pose model with Quality Focal Loss and uses its one-to-one prediction head with overlap suppression. On 20 development photographs with 658 corrected front annotations, this complete method reduces misses from 37 to 21, duplicates from 5 to 1 and other extras from 55 to 27 relative to the supplied model. These are relative reductions of 43.2%, 80.0% and 50.9%. Compared with an earlier adapted detector, the miss count remains 21 while extras decrease. A separate reflected-image study improves corner precision on the earlier adapted model.

Controlled comparisons reveal limits. Reviewed training labels improve agreement with reviewed evaluation annotations, while earlier references can reverse the ranking. Increasing background-classification pressure reduces extras but loses partial fronts, and the tested head combinations do not improve all primary counts together. The results support the proposed detection method as a development candidate, while retaining explicit error trade-offs. Independent capture data and physical positioning tests are still required.

## Contents

<!-- DOCX_TOC_START -->
- [1 Introduction](#1-introduction)
  - [1.1 Problem and aim](#11-problem-and-aim)
  - [1.2 Research basis](#12-research-basis)
- [2 Background](#2-background)
  - [2.1 Detection measurements](#21-detection-measurements)
  - [2.2 Corner measurements](#22-corner-measurements)
  - [2.3 Quality aware classification and assignment](#23-quality-aware-classification-and-assignment)
- [3 Methodology and Implementation](#3-methodology-and-implementation)
  - [3.1 Data and annotation definition](#31-data-and-annotation-definition)
  - [3.2 Detection method](#32-detection-method)
  - [3.3 Separate corner-refinement study](#33-separate-corner-refinement-study)
  - [3.4 Controlled comparisons](#34-controlled-comparisons)
- [4 Simulation Results](#4-simulation-results)
- [5 Experimental Results](#5-experimental-results)
  - [5.1 Main detection comparison](#51-main-detection-comparison)
  - [5.2 What the controlled studies establish](#52-what-the-controlled-studies-establish)
  - [5.3 Background-loss and fusion alternatives](#53-background-loss-and-fusion-alternatives)
  - [5.4 Corner precision and remaining failures](#54-corner-precision-and-remaining-failures)
- [6 Discussions](#6-discussions)
  - [6.1 Contributions and interpretation](#61-contributions-and-interpretation)
  - [6.2 Evidence limits and further work](#62-evidence-limits-and-further-work)
- [7 Conclusions](#7-conclusions)
- [8 References](#8-references)
- [9 Appendices](#9-appendices)
  - [9.1 Reproduction settings and output rules](#91-reproduction-settings-and-output-rules)
  - [9.2 Reference inventories and sensitivity](#92-reference-inventories-and-sensitivity)
<!-- DOCX_TOC_END -->

## List of Figures

Figure 1.1 Camera image and enlarged embedding cassette front

## List of Tables

Table 5.1 Main detection comparison on 20 development photographs

Table 9.1 Detection sensitivity to annotation reference

## Acknowledgements

I would like to express my sincere gratitude to my supervisor, Professor Hongsheng LI, for providing me with the opportunity to explore the application of deep learning in object recognition, particularly in the detection of embedding cassettes. As an electronic engineering student with limited prior knowledge of deep learning, I greatly appreciate his guidance and provision of valuable learning materials and datasets, which have enabled me to develop my understanding and practical skills in this field.

I would also like to thank Professor Huxin GAO for his valuable guidance throughout the development of this project. His constructive feedback during progress meetings and suggestions regarding the research direction, particularly in data annotation and model development, have helped me identify problems and improve my approach to the project.

Finally, I would like to express my gratitude to my associate examiner, Professor Thierry BLU, for his time and effort in assessing this project.

## 1 Introduction

### 1.1 Problem and aim

This project studies embedding cassettes, also called tissue cassettes, held in the rack in Figure 1.1. The system must detect each identifiable front and locate its image-left and image-right lower corners. These points describe the front's lower edge in the camera image and support subsequent robotic localization. The camera moves with the robotic arm, so its view can change.

Neighbouring cassettes, the gripper and image boundaries can hide part of a front. Rack edges can also resemble cassette boundaries. The recognition task therefore includes identifiable partial fronts even when their lower corners cannot be located. Reporting the same front twice or reporting background as a front also creates an incorrect output.

The engineering objective is to reduce missed fronts, duplicate outputs and other extra outputs under a fixed evaluation procedure. Corner availability and coordinate error are assessed separately. The implemented output is a set of image coordinates for subsequent processing. This study evaluates recognition in recorded photographs and does not measure physical grasping performance.

![A cassette front and its two lower corners](figures-r57/figure-1-target.png)

Figure 1.1. Camera image and enlarged embedding cassette front. The box follows visible cassette material and the points mark its actual lower corners. A corner is unavailable when its position cannot be identified reliably.

The project starts from supplied photographs, human annotations and a trained pose model. Annotations are the boxes and known corner positions used for training or evaluation. The unchanged supplied model is the benchmark. An earlier reviewed-label adaptation retains native classification and provides an intermediate comparison. The QFL one-to-one method is the main detection candidate. Reflected-corner averaging is evaluated separately on the earlier adapted model.

### 1.2 Research basis

YOLO predicts object boxes and scores from a complete image [1]. The supplied YOLO26s-Pose family also predicts landmarks [2]. This project configures 1 cassette category and 2 lower corners.

ObjectLab motivates using prediction-label disagreements to direct manual annotation review [3]. Research on uncertain box boundaries motivates checking results against alternative references [4]. TIDE motivates separating error types [5]. This project uses its own fixed-threshold counts rather than reproducing those complete systems.

Quality Focal Loss (QFL) provides the continuous-target classification objective [6]. YOLOv10 motivates examining one-to-many and one-to-one output branches [7]. Their names describe training assignments, not a guarantee that every final output is correct or unique. The term native denotes the supplied implementation without the particular change being tested.

## 2 Background

### 2.1 Detection measurements

A prediction is a model-produced candidate. Here it contains a front box, an object score and 2 corner coordinates with scores. A reference is the corresponding human annotation. Coordinates use the original 1280 by 720 image, with x increasing rightwards and y downwards. Object scores rank candidates and determine whether they pass the operating cutoff. They have not been validated as probabilities of physical correctness.

Intersection over union (IoU) measures the overlap between a predicted box B and reference box G:

$$
\operatorname{IoU}(B,G)=\frac{|B\cap G|}{|B\cup G|}. \tag{2.1}
$$

Predictions are matched in descending score order to the greatest-overlap unused reference, requiring IoU at least 0.50. An unmatched reference is a miss. An unmatched prediction is an extra. An extra overlapping an already matched reference by at least 0.50 is a duplicate. The remaining extras are reported separately. A misplaced prediction can cause both a miss and an extra.

Greedy non-maximum suppression (NMS) instead compares predictions with each other. It retains higher-scoring boxes and discards a candidate when its overlap with an already retained box exceeds a threshold [8]. This limits repeated outputs, but can also remove a useful box. The thresholds used here are project settings.

### 2.2 Corner measurements

Equation (2.2) gives the pixel error between a predicted corner p and its annotated position g. A complete pair succeeds only when both errors are within tolerance epsilon:

$$
e_k=\sqrt{(p_{x,k}-g_{x,k})^2+(p_{y,k}-g_{y,k})^2},\qquad \max(e_L,e_R)\leq\epsilon. \tag{2.2}
$$

L and R identify the image-left and image-right corners. Results use 5- and 10-pixel tolerances. Success also requires a matched box and 2 finite in-image corner predictions with scores at least 0.50. All 583 references with 2 known corners remain in the denominator, including missed fronts. Partial fronts remain in detection measurements. An unknown reference corner supplies no coordinate target.

### 2.3 Quality aware classification and assignment

The network converts image pixels into learned spatial features from which it predicts boxes, scores and corners. Training adjusts network weights to reduce losses for classification, box position and corner position. Quality Focal Loss replaces the classification term with a continuous-target objective [6]. The exponent-two form used here is

$$
\mathcal L_{\mathrm{QFL}}(p,q)=-|p-q|^2\left[q\log p+(1-q)\log(1-p)\right]. \tag{2.3}
$$

Here p is the predicted score and q is the quality target, held constant when differentiating the loss. Background candidates receive q = 0. The modulation factor increases the relative contribution of predictions farther from their targets. The original QFL work uses box localization quality. This project retains the supplied pose model's target, which combines box overlap and agreement with known corners. It adapts the classification term without reproducing the complete GFL detector.

A head is a network output branch. The one-to-many branch can assign several candidates to a front during training, while the one-to-one branch retains at most 1 positive candidate per front [7]. Assignment specifies supervision, whereas NMS selects final outputs. Neither choice guarantees that a trained model will detect every front exactly once. Their value must be established by the measured misses and extras.

## 3 Methodology and Implementation

### 3.1 Data and annotation definition

The supplied training set contains 137 photographs and 3772 fronts. Review and 5 supplementary photographs produce 142 photographs, 3999 fronts and 7259 known corners. Training and evaluation membership remain fixed, with no identical photographs shared between the 142 training and 20 development images. There are 13 training photographs and 3 evaluation photographs without fronts.

The main evaluation uses 20 development photographs with 658 corrected front annotations, including 583 complete corner pairs. The earlier reviewed reference contains 654 fronts on the same photographs. The corrected version restores 4 identifiable partial fronts and tightens 1 box edge. Existing corner coordinates and availability are unchanged. Alternative references remain in Appendix 9.2.

Each box encloses visible cassette front material, including its own rim or tab. Rack, gripper and neighbouring-cassette boundaries do not define its extent. A rectangular box may nevertheless contain occluder pixels. Corners mark actual physical endpoints, and an identifiable front receives a box even when neither corner is locatable. Review uses original photographs and prediction overlays to resolve omissions, repeated labels and misplaced boundaries.

### 3.2 Detection method

The supplied epoch-173 checkpoint initializes fine-tuning, which continues learning from the reviewed annotations. The detector is trained for 30 epochs and the final checkpoint is evaluated. The architecture, assignment procedure and geometry objectives remain native. Both output branches use the QFL classification term in Equation (2.3). This isolates the loss change within the paired comparison and retains the supplied full-image architecture.

At inference, the proposed method processes the complete original image and uses the one-to-one branch's highest-scoring 300 candidates. It retains scores above 0.25, clips boxes to the image and applies NMS above IoU 0.50. The branch is selected explicitly in the recorded inference procedure. It is not inferred from a software default. This final suppression is retained because the trained branch still produces duplicates without it.

The unchanged supplied model and earlier adapted detector use their established IoU 0.70 suppression. Their comparison with the proposed method evaluates complete recognition recipes. Separate matched-filter comparisons isolate the effect of output rules.

### 3.3 Separate corner-refinement study

Simple Baselines averages landmark-response grids, called heatmaps, from original and reflected images [9]. This project tests an adaptation that averages associated corner coordinates on the earlier adapted detector. Equation (3.1) maps the reflected estimates back before averaging:

$$
\widetilde{x}=W-x',\quad \widetilde{y}=y',\qquad \mathbf p_k^{\mathrm{final}}=\frac{\mathbf p_k^{\mathrm{original}}+\widetilde{\mathbf p}_k}{2}. \tag{3.1}
$$

W is the image width in continuous coordinates. Reflected box edges and corner slots are exchanged. Detections must be mutual greatest-overlap partners with IoU at least 0.50 and have 2 accepted corners in each view. Otherwise, the original estimates remain. Original boxes and object scores are retained, so averaging changes corner coordinates without changing detection coverage. Its measured benefit is not assumed to transfer to the QFL one-to-one method.

### 3.4 Controlled comparisons

Each training pair holds the initializer, seed, epoch sample order, augmentation settings, optimizer settings and 30-epoch budget fixed. The label comparison uses the same 137 photographs with 3772 supplied-label fronts or 3784 reviewed-label fronts. Individual augmentation draws were not archived for that older pair. The classification and later background-loss pairs use 142 photographs and 3999 fronts. The background-loss pairs additionally verify identical consumed augmented tensors.

Every final output set is freshly matched to its reference. Misses are traced through box generation, score filtering and suppression. Native training assignment is interpreted separately: an unassigned candidate may still overlap a real front at evaluation when another candidate owns that front's positive assignment. Reproduction and output details are in Appendix 9.1.

## 4 Simulation Results

A numerical check evaluates the coordinate representation of an unselected local heatmap refiner. A 64 by 64 heatmap on a 256 by 256 canvas places grid locations 4 canvas pixels apart. Ideal Gaussian peaks are placed at the reference corners, passed through the crop and decoder, and mapped back to the original image. The decoder selects the strongest valid response and adjusts it by a quarter cell toward stronger neighbours [9].

All 583 complete targets pass the 5-pixel criterion, with a maximum corner error of approximately 1.50 pixels. The grid and coordinate conversion can therefore represent these positions accurately enough. Because correct positions are supplied to the simulation, this is not a recognition result. It rules out grid spacing alone as the explanation for the learned refiners' poorer performance.

## 5 Experimental Results

### 5.1 Main detection comparison

Table 5.1 evaluates all methods against the corrected 658-front reference. Saved predictions are rescored with identical matching and error definitions. The supplied and earlier adapted outputs share an original CPU run. The QFL output comes from a separate recorded CPU run with the same image pixels and native package but a different PyTorch version. This is a complete-method comparison, not a newly executed common-runtime or isolated-loss experiment.

Table 5.1. Main detection comparison on 20 development photographs. Entries are counts, with relative reductions from the supplied model in parentheses. Lower counts are better. Other extras exclude duplicates.

| Method | Misses | Duplicate extras | Other extras |
| --- | ---: | ---: | ---: |
| Supplied model | 37 | 5 | 55 |
| Earlier adapted detector | 21 (43.2%) | 5 (0.0%) | 45 (18.2%) |
| QFL one-to-one with NMS | 21 (43.2%) | 1 (80.0%) | 27 (50.9%) |

The proposed method detects 637 of 658 fronts, or 96.8%. Relative to the earlier adapted detector, it preserves the aggregate miss count while reducing duplicates by 80.0% and other extras by 40.0%. It gains 4 detected fronts and loses 4 different fronts. It is therefore a main detection candidate under the project's priorities, without preserving every earlier detection. Percentages describe changes in specified errors, not a single overall accuracy score.

### 5.2 What the controlled studies establish

Under the corrected reference, changing only the 137-photo training annotations reduces misses from 50 to 18, a 64.0% reduction, and total extras from 84 to 50, a 40.5% reduction. It gains 33 detected fronts and loses 1. Duplicates nevertheless increase from 6 to 13. Earlier evaluation references favour supplied-label training, so the result establishes agreement with the reviewed visible-front definition rather than a reference-independent ranking.

Changing only the classification term to QFL on the one-to-many output reduces misses from 21 to 15, or 28.6%, but increases total extras from 48 to 82, or 70.8%. All 6 recovered partial fronts already have eligible low-score boxes in the control. QFL also loses 1 complete-pair success at 10 pixels. This supports examining the loss together with the output selection rule.

With the same one-to-one head and IoU 0.50 suppression, the paired native-loss model gives 34 misses, 0 duplicates and 19 other extras. QFL gives 21, 1 and 27. QFL alone therefore trades fewer misses for more extras. Filtered QFL one-to-many gives 19 misses, 0 duplicates and 41 other extras. Choosing one-to-one reduces those other extras to 27 but incurs 2 more misses and 1 duplicate. The complete method is not superior at every operating preference.

### 5.3 Background-loss and fusion alternatives

The earlier paired runs test stronger background classification while retaining foreground and one-to-many QFL. An equal cross-entropy/QFL mixture reduces other extras from 27 to 20 but increases misses from 24 to 33. A later exponent-one background term reduces other extras from 28 to 20, or 28.6%, but increases misses from 21 to 28, or 33.3%. Each removes its control's 1 duplicate. The latter loses 7 fronts and gains none in its one-to-one output. All 7 retain eligible top-300 boxes below the score cutoff. Its one-to-many output improves modestly from 21 misses and 45 other extras to 20 and 44, with 0 duplicates in both arms.

A fresh 30-epoch exponent-one repetition records actual optimizer updates. Other extras fall from 27 to 23, but misses rise from 24 to 29, with 5 lost fronts and no gains. Every loss retains an eligible top-300 box below the score cutoff. The sole duplicate disappears together with its owner front. Both models also miss 1 front with 2 annotated corners, unlike the historical main candidate.

All 3 intended one-to-one changes reduce unwanted outputs while losing real fronts. Their fresh controls differ, so candidates are judged against their own controls. For the earlier exponent-one pair, the first retrospective cutoff event recovering all 7 losses gives 21 misses, 1 duplicate and 29 other extras. No candidate cutoff attains its control's 3 error limits together. It does not support replacing the main QFL method.

Combining heads also gives a trade-off. A score-ordered union reduces misses from 21 to 16 but increases other extras from 27 to 44, with 1 duplicate in both cases. An equal paired-box average, motivated by coordinate voting [10], instead increases misses to 23 and other extras to 29. A corner-agreement safeguard prevents 1 loss but adds no recovery. None of these fusion rules improves all 3 primary counts together.

### 5.4 Corner precision and remaining failures

The QFL one-to-one method detects all 583 complete fronts. Both corners are within 5 pixels for 565 pairs (96.9%) and within 10 pixels for 582 (99.8%). The earlier adapted detector gives 566 and 582. Separate reflected-corner averaging raises those counts to 569 and 583, a gain of 3 at 5 pixels without changing boxes. The QFL method therefore retains a small secondary precision cost.

All 21 misses in the main QFL benchmark have incomplete corner annotations. The detector therefore finds 54 of the 75 partial fronts, or 72.0%, compared with 583 of 583 complete fronts. The 96.8% overall detection rate conceals this difference. Corner availability describes the annotation group and is not a direct measurement of occlusion severity.

Of the 21 misses, 18 have an eligible raw box below the score cutoff, 2 lack a box reaching reference IoU 0.50, and 1 loses its useful box through suppression. The dominant remaining failure is rejection of low-scoring partial-front candidates. A change to NMS alone cannot recover candidates already removed by the score cutoff. Among 64 partial fronts with a shorter box side above 16 pixels, 14 are still missed, all through score filtering. This descriptive size check excludes no fronts from the main evaluation.

A retrospective saved-output check tightens NMS from IoU 0.50 to 0.44. Duplicates fall from 1 to 0, but misses rise from 21 to 23 and other extras remain at 27. Higher-scoring inaccurate boxes suppress the 2 newly lost partial fronts. This setting is not retained.

Other alternatives are not retained. Learned local refiners reach 547–564 of 583 pairs within 5 pixels, below the earlier averaged method's 569. Crop inference roughly doubles extras from 50 to 106 for 1 net recovered front under its earlier reference. Global or selective intensity changes provide no joint detection improvement. Branch-loss weighting and classification-strength changes reverse their miss effects across 2 paired seeds.

## 6 Discussions

### 6.1 Contributions and interpretation

The project contributes a visible-front annotation procedure, a QFL one-to-one detection candidate and controlled evidence about partial-front errors. Its improvement combines training and output selection. QFL alone does not explain every gain, and choosing one-to-one trades some recall for fewer extras.

Annotation review changes what the system is asked to recognize. The controlled study holds each evaluation reference fixed while changing training labels. Separate rescoring changes only the reference. The adverse rankings in Appendix 9.2 are retained because improvement against reviewed annotations does not establish superiority under every target definition.

### 6.2 Evidence limits and further work

The same 20 photographs were used to select the supplied epoch-173 checkpoint by validation loss and subsequently guided annotation and method development. They are development data throughout this study. Exact-photo separation from training does not establish independence between capture conditions, and the 658 fronts are not 658 independent scenes. Most training contrasts have 1 paired seed, while branch weighting and classification strength have 2. Conditions are matched within each pair, but some pairs differ in GPU as well as seed. The main saved-output comparison also spans recorded software runtimes.

Measurements during the fresh training run show that a positive's own loss can request a score increase while the actual shared-classifier update lowers its logit. These probes hold the extracted features fixed and do not establish which updates caused later misses. Image review also shows that a large reference rectangle may contain gripper pixels and disconnected cassette fragments. Box area therefore does not measure visible cassette material. Further work should examine these visibility patterns, preserve detections under fixed evaluation and use independent captures. Geometry failures require attention to box extent independently of corner agreement. Physical positioning remains outside the measured recognition task.

## 7 Conclusions

The QFL one-to-one method with IoU 0.50 suppression is the main detection candidate. Against the supplied model on the corrected 658-front reference, it reduces misses by 43.2% (37 to 21), duplicates by 80.0% (5 to 1) and other extras by 50.9% (55 to 27). It matches the earlier adapted detector's miss count with fewer extras. Reflection offers a separate corner benefit on the earlier detector.

Annotation references can reverse rankings, and the tested background-loss and fusion alternatives introduce errors. Partial-front detection remains the main limitation, at 72.0% (54 of 75). Further work should improve their scores and box extent while preserving detections. Independent-capture and physical positioning performance remain untested.

## 8 References

[1] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You only look once: Unified, real-time object detection,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 779–788, doi: 10.1109/CVPR.2016.91.

[2] Ultralytics, “Ultralytics YOLO26,” Ultralytics Docs. Accessed: Nov. 28, 2026. [Online]. Available: https://docs.ultralytics.com/models/yolo26/

[3] U. Tkachenko, A. Thyagarajan, and J. Mueller, “ObjectLab: Automated diagnosis of mislabeled images in object detection data,” in ICML Workshop on Data-centric Machine Learning Research, 2023. [Online]. Available: https://arxiv.org/abs/2309.00832

[4] J. Murrugarra-Llerena and C. R. Jung, “Noise-aware evaluation of object detectors,” in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2025, pp. 9322–9331, doi: 10.1109/WACV61041.2025.00903.

[5] D. Bolya, S. Foley, J. Hays, and J. Hoffman, “TIDE: A general toolbox for identifying object detection errors,” in Computer Vision – ECCV 2020, Lecture Notes in Computer Science, vol. 12348. Springer, 2020, pp. 558–573, doi: 10.1007/978-3-030-58580-8_33.

[6] X. Li et al., “Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection,” in Advances in Neural Information Processing Systems, vol. 33, 2020, pp. 21002–21012. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf

[7] A. Wang et al., “YOLOv10: Real-time end-to-end object detection,” in Advances in Neural Information Processing Systems, vol. 37, 2024, pp. 107984–108011, doi: 10.52202/079017-3429.

[8] R. Girshick, J. Donahue, T. Darrell, and J. Malik, “Rich feature hierarchies for accurate object detection and semantic segmentation,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2014, pp. 580–587, doi: 10.1109/CVPR.2014.81.

[9] B. Xiao, H. Wu, and Y. Wei, “Simple baselines for human pose estimation and tracking,” in Computer Vision – ECCV 2018, Lecture Notes in Computer Science, vol. 11210. Springer, 2018, pp. 472–487, doi: 10.1007/978-3-030-01231-1_29.

[10] S. Gidaris and N. Komodakis, “Object detection via a multi-region and semantic segmentation-aware CNN model,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2015, pp. 1134–1142. [Online]. Available: https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Gidaris_Object_Detection_via_ICCV_2015_paper.html

## 9 Appendices

### 9.1 Reproduction settings and output rules

Training uses batch size 4, input size 1280 and 30 epochs. AdamW uses learning rate 0.0001, final factor 0.01, weight decay 0.0005 and 3 warmup epochs. Augmentation includes rotations up to 5 degrees, translation 0.05, scale 0.15 and horizontal reflection probability 0.50. Mosaic, mixup, vertical reflection, shear and perspective are disabled. The final checkpoint is evaluated without selecting an epoch by reviewed development scores.

The 142-photo cohort produces 4260 image presentations, 1080 batches and 80 optimizer updates through native accumulation. The 137-photo comparisons produce 4110 presentations, 1050 batches and 78 updates. All use the supplied epoch-173 initializer and seed 46, with seed 47 for the second paired studies where stated.

Ultralytics 8.4.182 supplies the native implementation. Supplied/adapted comparison inference used CPU FP32 with PyTorch 2.9.0, and the historical QFL capture used CPU FP32 with PyTorch 2.14.1. The original loss pair trained on an A100 and the label pair on an L4. The earlier exponent-one pair trained and evaluated on an L4. The optimizer-observed repetition used a T4. These records support reproduction, not a timing comparison.

The supplied/adapted rule applies native NMS above IoU 0.70, keeps at most 300 outputs, clips boxes and repeats suppression at 0.70. The proposed one-to-one rule uses native top-300 selection and postclip suppression above 0.50. Both require score above 0.25. A clipped zero-area box counts as an extra. The filtered one-to-many comparison adds 0.50 suppression after its native and postclip 0.70 passes.

The score-ordered fusion pools both filtered heads and suppresses above mutual IoU 0.50. Paired averaging associates cross-head boxes by descending IoU above 0.50, uses each once and averages only box coordinates. It retains one-to-one scores and corners, adds no unpaired one-to-many boxes and applies no further suppression.

### 9.2 Reference inventories and sensitivity

The reviewed training set has 3397 fronts with 2 known corners, 465 with 1 and 137 with neither. The earlier 654-front reference has 583 complete fronts, 54 with 1 corner and 17 with neither. The corrected 658-front reference has 583 complete fronts, 57 with 1 and 18 with neither. The supplied and earlier fixed references contain 664 and 666 fronts. These references annotate the same photographs and are not independent datasets.

Table 9.1. Detection sensitivity to annotation reference. Each cell gives misses / total extras, including duplicates. The same saved predictions are matched separately to each reference on the same 20 photographs.

| Reference | Supplied model | Earlier adapted | QFL one-to-one |
| --- | ---: | ---: | ---: |
| Supplied, 664 fronts | 39 / 56 | 46 / 69 | 45 / 46 |
| Earlier fixed, 666 fronts | 26 / 41 | 34 / 55 | 32 / 31 |
| Reviewed, 654 fronts | 34 / 61 | 18 / 51 | 18 / 29 |
| Corrected, 658 fronts | 37 / 60 | 21 / 50 | 21 / 28 |

The QFL method has no more misses and fewer extras than the earlier adapted detector under every reference. Against the supplied model, however, each older reference gives 6 more misses despite 10 fewer extras. Its advantage under the reviewed definition is not universal.

The controlled label study is also sensitive. Supplied-label to reviewed-label training changes misses from 34 to 50 and total extras from 62 to 76 under supplied evaluation labels. Under the earlier fixed reference, the changes are 23 to 38 and 49 to 62. These adverse rankings contrast with 50 to 18 and 84 to 50 under the corrected reference. Corner comparisons can also reverse, so reviewed-label agreement must not be presented as reference-independent accuracy.

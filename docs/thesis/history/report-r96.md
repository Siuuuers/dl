# Cassette Front Detection and Corner Localization

Final Year Project I Report

Department of Electronic Engineering

## 1 Abstract

This project investigates detection of tissue cassette fronts and localization of their two lower corners in camera images for subsequent robotic localization. Closely arranged cassettes, rack boundaries and gripper occlusion cause missed fronts, duplicate detections and inaccurate boxes. The objective is to reduce these detection errors through simple full-image recognition, with corner precision measured separately.

The benchmarked method reviews visible-front annotations, fine-tunes a supplied pose-estimation model and optionally averages original and reflected corner estimates. On twenty development photographs with 654 reviewed fronts, it reduces misses from 34 to eighteen and total extras from 61 to 51 relative to the unchanged supplied model. Duplicates remain at five. Both corners lie within five pixels for 569 of 583 complete pairs, compared with 555 for the supplied model. Averaging contributes three successes beyond the adapted single-view detector.

Separate controlled experiments examine training labels, classification loss and output selection. Reviewed training labels improve agreement with reviewed evaluation labels, while earlier references favour supplied-label training. Quality Focal Loss recovers six partial fronts but adds 34 extras. Stronger background classification and combinations of prediction heads also introduce detection trade-offs. The results support explicit partial-front annotations and separate measurements of missed fronts, duplicates, other extras and corner errors. They establish behaviour on the development collection, while generalization and physical positioning require further evaluation.

## 2 Table of Contents

<!-- DOCX_TOC_START -->
- [1 Abstract](#1-abstract)
- [2 Table of Contents](#2-table-of-contents)
- [3 Introduction](#3-introduction)
  - [3.1 Problem and aim](#31-problem-and-aim)
  - [3.2 Research basis](#32-research-basis)
- [4 Background](#4-background)
  - [4.1 Detection measurements](#41-detection-measurements)
  - [4.2 Corner measurements](#42-corner-measurements)
- [5 Methodology and Implementation](#5-methodology-and-implementation)
  - [5.1 Data and annotation definition](#51-data-and-annotation-definition)
  - [5.2 Recognition method](#52-recognition-method)
  - [5.3 Controlled training comparisons](#53-controlled-training-comparisons)
  - [5.4 Output comparisons and error diagnosis](#54-output-comparisons-and-error-diagnosis)
- [6 Simulation Results](#6-simulation-results)
- [7 Experimental Results](#7-experimental-results)
  - [7.1 Comparison with the supplied model](#71-comparison-with-the-supplied-model)
  - [7.2 Effects of training labels and classification loss](#72-effects-of-training-labels-and-classification-loss)
  - [7.3 Prediction heads and suppression](#73-prediction-heads-and-suppression)
  - [7.4 Remaining partial fronts and extras](#74-remaining-partial-fronts-and-extras)
  - [7.5 Combining the prediction heads](#75-combining-the-prediction-heads)
  - [7.6 Other tested changes](#76-other-tested-changes)
- [8 Discussions](#8-discussions)
  - [8.1 Contributions and interpretation](#81-contributions-and-interpretation)
  - [8.2 Evidence limits and further work](#82-evidence-limits-and-further-work)
- [9 Conclusions](#9-conclusions)
- [10 References](#10-references)
- [11 Appendices](#11-appendices)
  - [11.1 Reproduction settings](#111-reproduction-settings)
  - [11.2 Annotation reference sensitivity](#112-annotation-reference-sensitivity)
  - [11.3 Additional comparison procedures](#113-additional-comparison-procedures)
<!-- DOCX_TOC_END -->

## 3 Introduction

### 3.1 Problem and aim

This project studies the small rectangular tissue cassettes held in the rack shown in Figure 1. The recognition system detects their visible front faces and locates the image-left and image-right lower corners. These points describe the position and orientation of the front's lower edge in the camera image. The resulting image coordinates support subsequent robotic cassette localization. The camera is mounted on the robotic arm, so the view can change with its position and orientation.

Cassettes are closely arranged in a rack. A neighbouring cassette, gripper or image boundary may hide part of a front. Rack edges and cassette rims can resemble the required boundaries. A reliable system must distinguish an identifiable partial front from background, avoid reporting the same front twice and locate only those physical corners supported by the image. Figure 1 illustrates the target definition.

![A cassette front and its two lower corners](figures-r57/figure-1-target.png)

Figure 1. Camera image and enlarged cassette front. The rectangle encloses the visible front material and the points mark its actual lower corners. The rack and neighbouring objects provide context. A corner is unavailable when its position cannot be identified reliably.

The project starts from supplied photographs, annotations and a trained pose-estimation model. Annotations are the human-marked front boxes and known corner positions used to train or evaluate the model. The study asks whether reviewing these labels and changing training or output selection improves recognition over the unchanged supplied model. Missed fronts, duplicate extras and other extras are the primary outcomes. Corner accuracy is measured separately, so a high complete-corner score cannot conceal missed partial fronts.

The benchmarked method fine-tunes the supplied detector using reviewed labels and optionally refines corners through a reflected image. It processes complete images. Later loss, prediction-head and fusion comparisons are separate experiments, rather than additional stages of this method. An experimental reference used to diagnose errors is not automatically a selected application model.

### 3.2 Research basis

YOLO predicts object boxes and scores from a complete image [1]. The supplied YOLO26s-Pose model also predicts specified landmarks [2]. Here it returns one cassette category and two lower corners. The term native denotes the supplied implementation without the change being tested.

ObjectLab motivates using prediction-label disagreements to direct annotation review [3]. This project applies manual photograph review rather than the complete ObjectLab algorithm. Research on uncertain box boundaries also motivates checking whether an apparent improvement depends on the evaluation annotations [4].

TIDE motivates separating detection error types [5]. This report uses its own fixed-threshold counts of misses, duplicates and other extras, rather than reproducing TIDE's average-precision analysis. Quality Focal Loss supplies the continuous-target classification objective tested in one controlled comparison [6]. YOLOv10 motivates examining one-to-many and one-to-one prediction heads [7]. A head is an output branch of the network, and these names describe its training assignments rather than guaranteeing correct or unique final detections.

## 4 Background

### 4.1 Detection measurements

The model returns a rectangle for each candidate cassette front, an object score used to rank it and two lower-corner coordinates with scores. A reference annotation records the visible front and whichever physical corners can be identified. All coordinates use the original 1280 by 720 image, with x increasing rightwards and y downwards.

Intersection over union (IoU) measures the overlap between a predicted box B and reference box G:

$$
\operatorname{IoU}(B,G)=\frac{|B\cap G|}{|B\cup G|}. \tag{1}
$$

Predictions are matched in descending score order to the greatest-overlap unused reference, requiring IoU at least 0.50. An unmatched reference is a missed front. An unmatched prediction is an extra. An extra overlapping an already matched reference by at least 0.50 is a duplicate, and the remaining extras are reported separately. A misplaced prediction can cause both a miss and an extra.

Non-maximum suppression (NMS) instead compares predictions with each other and removes strongly overlapping lower-scoring boxes. Its purpose is to limit repeated outputs. The three error counts remain separate because reducing duplicates while losing real fronts is a trade-off.

### 4.2 Corner measurements

Equation (2) gives the pixel error between a predicted corner p and its annotated position g. A complete pair succeeds only when both errors are within tolerance epsilon:

$$
e_k=\sqrt{(p_{x,k}-g_{x,k})^2+(p_{y,k}-g_{y,k})^2},\qquad \max(e_L,e_R)\leq\epsilon. \tag{2}
$$

The subscripts L and R identify the image-left and image-right lower corners. Results use five- and ten-pixel tolerances. A successful pair also requires a matched box and two accepted predictions: finite coordinates inside the image with corner scores at least 0.50. All references with two known corners remain in the denominator, including missed fronts. Partial fronts contribute to detection and any known-corner measurements. An unknown reference corner supplies no coordinate target, regardless of the model's confidence.

## 5 Methodology and Implementation

### 5.1 Data and annotation definition

Table 1 summarises the photographs and labels. Photographs, initial labels and the pretrained model were supplied with the project. Training and evaluation membership remain fixed. The reviewed training set includes thirteen photographs without fronts, and the evaluation set includes three, so both crowded scenes and background responses are evaluated.

Table 1. Image and annotation counts. Both evaluation references describe the same twenty development photographs.

| Set | Photographs | Annotated fronts | Known corners |
| --- | ---: | ---: | ---: |
| Supplied training data | 137 | 3772 | 6839 |
| Reviewed and expanded training data | 142 | 3999 | 7259 |
| Reviewed evaluation reference | 20 | 654 | 1220 |
| Corrected extended evaluation reference | 20 | 658 | 1223 |

The box encloses visible cassette front material, including its own rim or tab. Rack, gripper and neighbouring-cassette boundaries do not define its extent. A rectangular box may nevertheless contain occluder pixels around a partly visible front. The points mark the actual lower corners. An identifiable front receives a box even when neither corner is observable.

Review used original photographs and prediction overlays to correct omitted fronts, repeated entries and misplaced boxes or points. The main benchmark uses the 654-front reference. Later detection analyses use the corrected 658-front reference, which includes four restored partial fronts. These are alternative annotations of the same images. Their inventories and adverse comparisons against earlier annotations are retained in Appendix 11.2.

### 5.2 Recognition method

The benchmarked method continues training the supplied YOLO26s-Pose detector on reviewed annotations, a process called fine-tuning. Training adjusts its weights to agree with the labelled boxes and available corners. The unchanged supplied epoch-173 checkpoint is both the comparison baseline and the initializer. Training makes thirty passes through the photographs, called epochs, retains the native box and pose objectives and evaluates the final epoch. Detailed settings are in Appendix 11.1.

At inference, the adapted detector processes the complete photograph. Object scores above 0.25 and the common IoU 0.70 NMS procedure select its detections. An optional second pass processes the horizontal reflection. Simple Baselines averages heatmaps, or grids of landmark responses, from original and reflected images [8]. This project adapts the idea by averaging associated corner coordinates. Equation (3) maps the reflected estimates back before averaging:

$$
\widetilde{x}=W-x',\quad \widetilde{y}=y',\qquad \mathbf p_k^{\mathrm{final}}=\frac{\mathbf p_k^{\mathrm{original}}+\widetilde{\mathbf p}_k}{2}. \tag{3}
$$

Here W is image width, and the mapping uses continuous image coordinates. Reflected box edges and corner slots are exchanged. Detections are associated only when they are mutual greatest-overlap partners with box IoU at least 0.50. Averaging requires two accepted corners in each view. Otherwise, the original estimates remain. Original-view boxes and scores are always retained, so averaging changes corner positions without changing front coverage. The adapted single-view control measures its added contribution.

### 5.3 Controlled training comparisons

The following comparisons test candidate changes separately from the benchmark method. Each training pair starts afresh from the same initializer and shares its seed, image order, consumed augmentations, optimizer settings, training budget and final-epoch selection.

The label comparison uses the same 137 supplied photographs in both arms, with 3772 supplied-label fronts or 3784 reviewed-label fronts. Excluding the five supplementary photographs isolates the label change. The classification comparison instead uses the same 142 photographs and 3999 fronts in both arms. It replaces the native classification term with Quality Focal Loss [6]:

$$
\mathcal L_{\mathrm{QFL}}(p,q)=-|p-q|^2\left[q\log p+(1-q)\log(1-p)\right]. \tag{4}
$$

Here p is the predicted score and q is the native quality target, held constant when differentiating the loss. The factor increases the relative contribution of predictions farther from their targets and remains differentiable. Assignment, normalization and geometry terms remain native. This comparison adapts the QFL classification term while retaining the supplied detector architecture.

The native trainer matches candidate predictions to labelled fronts and supplies their continuous quality targets. These targets and assignments are retained. A candidate assigned to background can still overlap a real front at evaluation, because another candidate may provide that front's positive training assignment. Assignment requires annotations and is not an inference-time truth label.

### 5.4 Output comparisons and error diagnosis

A prediction head is the network branch that produces candidate outputs. The supplied architecture has a one-to-many branch, which can assign multiple candidates per front, and a one-to-one branch, which retains at most one final positive per front. The first path uses native NMS. The second selects its highest-scoring candidates, capped at 300. Both use score above 0.25. Additional IoU 0.50 suppression is evaluated separately, and each resulting output set is freshly matched to the reference.

Further comparisons combine the two heads by pooling detections or averaging paired boxes. Appendix 11.3 records their exact rules. They are not additional stages of the benchmark method. Changes to branch-loss weighting and classification strength are also assessed in matched pairs. Section 7 reports their useful findings and costs.

Error diagnosis traces missed fronts through raw box generation, score filtering and suppression. It also distinguishes native training assignment from final evaluation matching. An unassigned prediction may still match a real front at evaluation. Frozen assignment and gradient measurements explain local learning signals, while recognition benefits require completed training and evaluation.

## 6 Simulation Results

A numerical check examines a local corner-refinement alternative that was not selected. A heatmap is a grid whose response indicates a candidate corner position. The check asks whether that grid can represent coordinates accurately enough for the five-pixel criterion. A 64 by 64 heatmap on a 256 by 256 canvas places grid locations four canvas pixels apart. Ideal Gaussian peaks centred on the reference corners are passed through the same crop and decoder used by the local heatmap models. The decoder selects the strongest valid response, adjusts it by a quarter cell toward stronger neighbouring responses and maps the result back using the actual resize scales.

All 583 complete targets pass the five-pixel criterion, with a largest corner error of approximately 1.50 pixels. This establishes that grid resolution and coordinate conversion can represent these supplied positions accurately enough. Because the correct positions are provided to the simulation, it does not measure recognition. The local models' poorer results therefore cannot be explained solely by the spacing of this output grid.

## 7 Experimental Results

### 7.1 Comparison with the supplied model

Table 2 compares the unchanged supplied model, the adapted detector without corner refinement and the same detector with reflected-corner averaging. All rows use the original reviewed 654-front reference. The two adapted rows return the same boxes, making their corner comparison a direct measurement of averaging's contribution.

Table 2. Main benchmark on the same twenty photographs. Other extras exclude duplicates. Each corner column counts successful complete pairs out of all 583 eligible fronts.

| Method | Misses | Duplicate extras | Other extras | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supplied model | 34 | 5 | 56 | 555/583 | 577/583 |
| Adapted detector | 18 | 5 | 46 | 566/583 | 582/583 |
| Adapted detector with averaging | 18 | 5 | 46 | 569/583 | 583/583 |

Relative to the supplied model, the averaged method reduces misses by sixteen and total extras from 61 to 51. Averaging alone adds three five-pixel successes and one ten-pixel success over the same adapted single-view detector. Its contribution concerns corner coordinates because both adapted rows retain identical boxes.

The adapted method detects all 583 complete fronts. Detection among the 71 fronts with fewer than two known corners rises from forty to 53, leaving eighteen partial fronts missed. Complete-pair success therefore does not describe the remaining detection problem. The method returns no detections on the three evaluation photographs without annotated fronts.

Three learned local corner refiners achieve between 547 and 564 five-pixel successes, below the 569 obtained by averaging. They are not selected. One improves mean coordinate error while reducing the number within tolerance, showing why mean error alone is insufficient.

### 7.2 Effects of training labels and classification loss

Table 3 reports two separate controlled pairs under the same 654-front evaluation reference. The classification pair uses 142 photographs, while the label pair uses 137. Rows from different pairs are not treated as a controlled comparison of their objectives.

Table 3. Controlled training comparisons with two-view corner averaging. Other extras exclude duplicates. The complete-pair denominator is 583 in every row.

| Comparison and arm | Misses | Duplicate extras | Other extras | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classification, native loss | 18 | 4 | 45 | 568/583 | 583/583 |
| Classification, QFL | 12 | 17 | 66 | 570/583 | 582/583 |
| Labels, supplied training labels | 47 | 6 | 79 | 541/583 | 566/583 |
| Labels, reviewed training labels | 15 | 13 | 38 | 572/583 | 583/583 |

QFL recovers six fronts with incomplete corner annotations and loses no previously matched front, but adds 34 total extras, including thirteen duplicates. Every recovery already has an eligible box in the native control's saved low-score pool, below the operating cutoff. The treatment therefore changes which existing object evidence reaches the final output. Raising the final confidence cutoff removes only six extras before losing a recovery, so a global threshold increase does not resolve the trade-off.

QFL also loses one ten-pixel complete-pair success, although corner precision is secondary to the detection objective.

Changing only training labels reduces misses from 47 to fifteen and total extras from 85 to 51 under reviewed evaluation annotations. It recovers 33 fronts and loses one, while gaining 37 five-pixel successes and losing six. Some recovered fronts already have a prediction in the control, but that box is too broad to reach IoU 0.50. Improving visible-front extent can therefore turn an existing response into a valid detection.

The label comparison also increases duplicates from six to thirteen. Twelve of the latter concern incomplete fronts. Moreover, the supplied and earlier fixed evaluation references favour supplied-label training, as Appendix 11.2 shows. Reviewed training improves agreement with the reviewed target definition, rather than establishing a reference-independent ranking. This adverse comparison is necessary when interpreting annotation work as part of the contribution.

### 7.3 Prediction heads and suppression

Table 4 uses the corrected 658-front reference and original-view outputs from the paired native and QFL checkpoints. It distinguishes a complete recipe comparison from an isolated loss comparison under identical filtering.

Table 4. Existing prediction heads and output rules. The one-to-many path includes its native suppression. The one-to-one path uses native top-score selection. Other extras exclude duplicates.

| Checkpoint and output | Misses | Duplicate extras | Other extras |
| --- | ---: | ---: | ---: |
| Native one-to-many, existing rule | 21 | 4 | 44 |
| Native one-to-many, additional IoU 0.50 | 26 | 0 | 25 |
| QFL one-to-many, existing rule | 15 | 17 | 65 |
| QFL one-to-many, additional IoU 0.50 | 19 | 0 | 41 |
| QFL one-to-one, no suppression | 20 | 50 | 33 |
| QFL one-to-one, IoU 0.50 | 21 | 1 | 27 |

QFL one-to-many with the additional 0.50 rule improves all three primary counts over unchanged native output: misses fall from 21 to nineteen, duplicates from four to zero and other extras from 44 to 41. Four fronts are gained and two are lost. Applying the same 0.50 rule to the native control instead gives 26 misses and 25 other extras. Under identical filtering, QFL therefore still trades fewer misses for more extras. The complete-recipe improvement must not be attributed solely to the classification loss.

The filtered QFL one-to-one recipe returns 637 matches and 28 total extras. Compared with unchanged native output, it has the same number of misses, three fewer duplicates and seventeen fewer other extras. Four fronts are gained and four different fronts are lost. Compared with filtered QFL one-to-many, it has two more misses and one more duplicate, with fourteen fewer other extras.

This one-to-one recipe is the reference for subsequent experiments because it substantially reduces extras. Its recall cost prevents treating it as an unconditional winner. The fifty duplicates before suppression also show that a one-to-one training branch does not guarantee unique outputs after finite training.

### 7.4 Remaining partial fronts and extras

The filtered QFL one-to-one output in Table 4 misses 21 fronts. Eighteen retain an eligible raw box below the score cutoff, two lack a raw box reaching reference IoU 0.50, and one loses an eligible box through suppression. Sixteen have one known corner and five have neither. All complete fronts remain detected, so complete-pair accuracy cannot describe these remaining failures.

A reference-conditioned diagnostic classifies 24 of the 27 other extras as native background assignments, but also assigns eighteen useful matched predictions to background. A useful box can receive no positive assignment when another candidate is responsible for its front. Training assignment and final matching therefore require separate interpretation.

A subsequent fresh paired run changes only one-to-one background classification to an equal mixture of native cross-entropy and QFL. On the corrected 658-front reference, its fresh QFL control gives 24 misses, one duplicate and 27 other extras. The mixture gives 33 misses, no duplicates and twenty other extras. All nine newly lost fronts retain eligible boxes inside the native top-300 pool, but below the 0.25 cutoff. The training change reduces unwanted outputs at the cost of losing real partial fronts, and is not adopted as an overall improvement.

### 7.5 Combining the prediction heads

The two QFL heads share 633 detected fronts under the corrected reference. Six are detected only by one-to-many and four only by one-to-one. Table 5 tests whether combining their coverage improves the result. Coordinate voting motivates the paired box-average comparison [9], which uses a simpler equal two-box average while retaining the selected score. The procedures are specified in Appendix 11.3.

Table 5. Cached head-fusion comparison on the corrected 658-front reference. Every final output set is freshly matched. Other extras exclude duplicates.

| Output rule | Misses | Duplicate extras | Other extras |
| --- | ---: | ---: | ---: |
| One-to-one reference | 21 | 1 | 27 |
| Score-ordered union | 16 | 1 | 44 |
| One-to-one-priority union | 16 | 2 | 44 |
| Paired box average | 23 | 1 | 29 |

Both unions give five net fewer misses and seventeen more other extras. The score-ordered union gains six fronts but loses one when a higher-scoring inaccurate box suppresses a useful detection. Giving one-to-one predictions priority preserves all 637 baseline matches and gains five, but adds one duplicate.

Paired box averaging loses two fronts without recovering another. Each failed pair combines a valid one-to-one box with an inaccurate one-to-many box, and their average falls below reference IoU 0.50. A follow-up requiring corner agreement prevents one loss but still produces no recovery. No tested fusion rule improves the three primary counts together, so fusion is not part of the benchmarked method.

### 7.6 Other tested changes

Crop-based inference provides limited extra coverage with costs in extras or corner accuracy. Enlarged crops increase total extras from fifty to 106 while giving one net recovered front. Global intensity changes and selective enhancement of darker regions also provide no joint detection improvement. Complete images with their original pixel values remain the default.

A corner-agreement rule removes six extras from an earlier reviewed-label checkpoint and seven from each model in a later paired comparison while preserving their measured matches and corners. Its reach is limited by unavailable or unaccepted corners. Requiring two accepted corners from every detection would reject legitimate partial fronts.

Holding the loss weights of the two prediction branches constant reduces duplicates in two paired seeds, but its miss and precise-corner effects reverse. Increasing the classification coefficient from 0.5 to 1.0 also reverses its miss effect between seeds. These results do not support selecting either broad training change from one favourable run.

## 8 Discussions

### 8.1 Contributions and interpretation

The project contributes a visible-front annotation procedure, an adapted full-image recognition method and controlled comparisons of the remaining errors. The unchanged supplied model is the principal benchmark. The adapted single-view control isolates reflected-corner averaging, which adds three five-pixel successes without changing the detected fronts.

Partial fronts are central to the recognition problem. A high complete-pair score excludes fronts without two known corners and can conceal their misses. Reporting all fronts, duplicates and other extras separately exposes this limitation and prevents a lost front from being counted as a successful duplicate reduction.

The annotation comparison changes training labels while keeping each evaluation reference fixed. Rescoring changes only the reference. Earlier annotations favour supplied-label training, so the results establish improved agreement with the reviewed visible-front definition rather than a reference-independent ranking. The original photographs determine whether a label is justified.

Classification loss, output filtering and box averaging affect different stages. QFL changes which low-score fronts reach the output, additional suppression changes which competing boxes survive, and averaging changes geometry. Their benefits cannot be pooled without checking the complete recipe. The supplied-model benchmark and later experimental controls therefore remain distinct throughout the comparisons.

### 8.2 Evidence limits and further work

The same twenty photographs have informed annotation and method development. They are development data, and their fronts share scene conditions. Repeated scoring does not provide an independent test of new capture conditions.

The original classification-loss and training-label studies each use one paired seed, as does the background-mixture comparison. Branch-weight and classification-strength studies each use two. Initial conditions and consumed inputs are matched within each pair. In the classification-strength studies, GPU model also changes between the two seeds, so the between-pair difference cannot be attributed solely to random seed.

Reference-conditioned assignments and frozen gradient measurements explain current local learning signals. They do not reconstruct historical training assignments or prove that a new loss will preserve useful detections. The background-mixture return demonstrates why a completed recognition comparison is necessary.

Further work should distinguish weak scores from inaccurate visible extent and test any change under the same output policy. Independent capture groups are needed for generalization claims. Image-pixel accuracy also requires a separate mapping and physical acceptance evaluation before it can establish robotic positioning accuracy.

## 9 Conclusions

Reviewed-label adaptation and reflected-corner averaging improve the main benchmark under the reviewed 654-front reference. Misses decrease from 34 to eighteen and total extras from 61 to 51, while duplicates remain at five. Five-pixel complete-pair success increases from 555 to 569 of 583. The adapted single-view control shows that averaging supplies three of these additional successes.

Controlled comparisons reveal remaining trade-offs. Reviewed training labels improve agreement with reviewed evaluation annotations, while earlier references favour supplied-label training. QFL recovers six partial fronts but adds 34 extras. A filtered one-to-one output reduces extras relative to several alternatives but still misses partial fronts. Strengthening its background loss in a fresh paired run loses nine fronts, and the tested head-fusion rules provide no joint detection improvement.

The supported method remains full-image recognition with explicit visible-front annotations and separately measured corner refinement. Small partial fronts remain difficult. Future changes must preserve useful detections and be checked on independent captures.

## 10 References

[1] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You only look once: Unified, real-time object detection,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 779–788, doi: 10.1109/CVPR.2016.91.

[2] Ultralytics, “Ultralytics YOLO26,” Ultralytics Docs. Accessed: Nov. 28, 2026. [Online]. Available: https://docs.ultralytics.com/models/yolo26/

[3] U. Tkachenko, A. Thyagarajan, and J. Mueller, “ObjectLab: Automated diagnosis of mislabeled images in object detection data,” in ICML Workshop on Data-centric Machine Learning Research, 2023. [Online]. Available: https://arxiv.org/abs/2309.00832

[4] J. Murrugarra-Llerena and C. R. Jung, “Noise-aware evaluation of object detectors,” in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2025, pp. 9322–9331, doi: 10.1109/WACV61041.2025.00903.

[5] D. Bolya, S. Foley, J. Hays, and J. Hoffman, “TIDE: A general toolbox for identifying object detection errors,” in Computer Vision – ECCV 2020, Lecture Notes in Computer Science, vol. 12348. Springer, 2020, pp. 558–573, doi: 10.1007/978-3-030-58580-8_33.

[6] X. Li et al., “Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection,” in Advances in Neural Information Processing Systems, vol. 33, 2020, pp. 21002–21012. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf

[7] A. Wang et al., “YOLOv10: Real-time end-to-end object detection,” in Advances in Neural Information Processing Systems, vol. 37, 2024, pp. 107984–108011, doi: 10.52202/079017-3429.

[8] B. Xiao, H. Wu, and Y. Wei, “Simple baselines for human pose estimation and tracking,” in Computer Vision – ECCV 2018, Lecture Notes in Computer Science, vol. 11210. Springer, 2018, pp. 472–487, doi: 10.1007/978-3-030-01231-1_29.

[9] S. Gidaris and N. Komodakis, “Object detection via a multi-region and semantic segmentation-aware CNN model,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2015, pp. 1134–1142. [Online]. Available: https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Gidaris_Object_Detection_via_ICCV_2015_paper.html

## 11 Appendices

### 11.1 Reproduction settings

The adapted detector and classification-loss pair use thirty epochs, batch size four and input size 1280. AdamW uses learning rate 0.0001, final factor 0.01, weight decay 0.0005 and three warmup epochs. Training augmentation includes rotations up to five degrees, translation 0.05, scale 0.15 and horizontal reflection probability 0.50. Mosaic, mixup, vertical reflection, shear and perspective are disabled. The final epoch is evaluated without choosing a checkpoint by the reviewed development scores.

The 142-photo cohort gives 4260 image presentations and 1080 batches over thirty epochs, combined into eighty optimizer updates by native accumulation. The label, branch-weight and classification-strength comparisons use the same 137 photographs within each pair, giving 4110 presentations, 1050 batches and 78 updates. All paired comparisons share the same epoch-173 initializer and use seed 46, with seed 47 as the second pair where stated. Supplied evaluation labels monitor training, and named reviewed references score the final outputs.

Ultralytics 8.4.182 supplies the native model and assignment implementation. The common supplied-versus-adapted rerun uses PyTorch 2.9.0 with 32-bit CPU inference. The classification-loss pair uses an A100 GPU and the label pair an L4, both with PyTorch 2.14.1 and 32-bit training. Branch-weight pairs use a T4. Classification strength uses an L4 for the first pair and a T4 for the second. No timing comparison is inferred from these different devices.

All output coordinates are mapped back to the original photograph before scoring. Reflected coordinates follow Equation (3), including left-right slot exchange. Predictions outside the valid image range or with nonfinite coordinates are not accepted as corners. Unavailable annotation coordinates are never inferred from a neighbouring corner.

### 11.2 Annotation reference sensitivity

The reviewed training set contains 3397 fronts with two known corners, 465 with one and 137 with neither. The 654-front reference contains 583 complete fronts, 54 with one corner and seventeen with neither. The corrected 658-front reference contains 583 complete fronts, 57 with one corner and eighteen with neither. Four identifiable partial fronts were restored, three ambiguous regions remained unannotated, and one right box edge was tightened without changing its known corner. The supplied and earlier fixed references contain 664 and 666 fronts.

Table 6 retains the adverse reference comparisons needed to interpret the main benchmark and controlled label study. Each arrow shows the first arm followed by the second. All rows rescore the same twenty photographs. These are alternative annotation references, not additional independent datasets.

Table 6. Detection and five-pixel complete-pair results under three annotation references. Benchmark arrows compare the supplied model with the adapted averaged method. Label-study arrows compare supplied-label with reviewed-label training. Total extras include duplicates.

| Comparison and reference | Misses | Total extras | Within 5 pixels |
| --- | ---: | ---: | ---: |
| Benchmark, supplied labels | 39 → 46 | 56 → 69 | 521 → 514 of 584 |
| Benchmark, earlier fixed labels | 26 → 34 | 41 → 55 | 534 → 525 of 584 |
| Benchmark, reviewed labels | 34 → 18 | 61 → 51 | 555 → 569 of 583 |
| Label study, supplied labels | 34 → 50 | 62 → 76 | 531 → 513 of 584 |
| Label study, earlier fixed labels | 23 → 38 | 49 → 62 | 544 → 523 of 584 |
| Label study, reviewed labels | 47 → 15 | 85 → 51 | 541 → 572 of 583 |

The adapted method gains fourteen five-pixel successes under reviewed labels but loses seven under supplied labels and nine under the earlier fixed version. The label intervention shows the same direction of reference dependence. Differences in included fronts, visible box boundaries and corner positions affect matching and coordinate error. Reporting these reversals prevents the reviewed-reference improvements from being presented as universal across annotation definitions.

### 11.3 Additional comparison procedures

The common benchmark applies native NMS above IoU 0.70, keeps at most 300 outputs, clips boxes to the image and repeats suppression at 0.70. Clipped zero-area boxes count as extras. This differs from the later IoU 0.50 suppression comparison.

The score-ordered head union pools both already filtered heads and applies mutual-IoU suppression above 0.50. The one-to-one-priority union retains every one-to-one output and adds a one-to-many box only when its IoU with every retained box is at most 0.50. Paired averaging associates cross-head boxes by descending mutual IoU above 0.50, using each prediction once. It averages only box coordinates, retains one-to-one scores and corners, and adds neither unpaired one-to-many boxes nor further suppression.

Branch-weight comparisons fix the two prediction-branch loss weights instead of allowing scheduled decay. Classification-strength comparisons increase the native coefficient from 0.5 to 1.0. Both use two paired seeds. The later background-loss pair retains 142 photographs and foreground and one-to-many QFL with exponent two. It changes only actual one-to-one background to equal cross-entropy/QFL mixing. Both arms use score above 0.25 and suppression above IoU 0.50. This fresh pair is separate from Table 4.

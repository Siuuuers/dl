# Cassette Front Detection and Corner Localization

Final Year Project I Report

Department of Electronic Engineering

## 1 Abstract

This project investigates tissue cassette front detection and the location of two lower corners in camera images. Closely arranged objects and partial occlusion cause missed fronts, repeated detections and inaccurate coordinates. The primary aim is to reduce missed fronts, duplicate outputs and other unmatched outputs. Corner precision is a secondary measurement. The method combines annotation review, adaptation of a supplied pose-estimation model and equal averaging of original and reflected corner estimates.

On 20 development photographs with 654 reviewed fronts, the proposed method reduces misses from 34 to 18 and extras from 61 to 51 relative to the unchanged supplied model. Duplicates remain at five. Both corners lie within five pixels for 569 of 583 complete pairs, compared with 555 for the supplied model. Three local corner models do not improve this complete-pair result.

Controlled comparisons separate training changes. Quality Focal Loss recovers six fronts but adds 34 extras over its paired native control. Changing only training labels on 137 photographs reduces misses from 47 to 15 and extras from 85 to 51 under reviewed annotations. Older references favour supplied-label training. Classification-strength changes do not repeat their detection benefit across two paired runs.

Replaying existing output rules under the corrected 658-front reference identifies a useful complete recipe. Quality Focal Loss followed by additional suppression reduces misses from 21 to 19 and extras from 48 to 41 compared with unchanged native output, with duplicates falling from four to zero. Four detections are gained and two are lost. A completed frozen assignment diagnostic separates background rejection from positive targets that reward poor front extent. The alternative output head reduces extras while losing detections. Frozen training-batch gradients support a narrower loss test, while combining the heads gives no joint detection improvement.

## 2 Table of Contents

<!-- DOCX_TOC_START -->
- [1 Abstract](#1-abstract)
- [2 Table of Contents](#2-table-of-contents)
- [3 Introduction](#3-introduction)
  - [3.1 Problem and aim](#31-problem-and-aim)
  - [3.2 Related research](#32-related-research)
- [4 Background](#4-background)
  - [4.1 Annotations and detection measurements](#41-annotations-and-detection-measurements)
  - [4.2 Corner accuracy and confidence](#42-corner-accuracy-and-confidence)
- [5 Methodology and Implementation](#5-methodology-and-implementation)
  - [5.1 Data and annotation review](#51-data-and-annotation-review)
  - [5.2 Proposed recognition method](#52-proposed-recognition-method)
  - [5.3 Local corner models](#53-local-corner-models)
  - [5.4 Common evaluation procedure](#54-common-evaluation-procedure)
  - [5.5 Controlled comparisons](#55-controlled-comparisons)
- [6 Simulation Results](#6-simulation-results)
- [7 Experimental Results](#7-experimental-results)
  - [7.1 Comparison with the supplied model](#71-comparison-with-the-supplied-model)
  - [7.2 Results of the local corner models](#72-results-of-the-local-corner-models)
  - [7.3 Effect of classification loss](#73-effect-of-classification-loss)
  - [7.4 Effect of training annotations](#74-effect-of-training-annotations)
  - [7.5 Removing extra predictions](#75-removing-extra-predictions)
  - [7.6 Including identifiable partial fronts](#76-including-identifiable-partial-fronts)
  - [7.7 Remaining misses and reflected detections](#77-remaining-misses-and-reflected-detections)
  - [7.8 Using corner agreement in suppression](#78-using-corner-agreement-in-suppression)
  - [7.9 Effect of overlapping crops](#79-effect-of-overlapping-crops)
  - [7.10 Comparing the prediction heads](#710-comparing-the-prediction-heads)
  - [7.11 Effect of branch training weights](#711-effect-of-branch-training-weights)
  - [7.12 Size and brightness of remaining errors](#712-size-and-brightness-of-remaining-errors)
  - [7.13 Effect of image intensity](#713-effect-of-image-intensity)
  - [7.14 Training transformations on the current photographs](#714-training-transformations-on-the-current-photographs)
  - [7.15 Spatial brightness and selective enhancement](#715-spatial-brightness-and-selective-enhancement)
  - [7.16 Where current predictions are lost](#716-where-current-predictions-are-lost)
  - [7.17 Repeating the corner agreement rule](#717-repeating-the-corner-agreement-rule)
  - [7.18 Examining current score targets](#718-examining-current-score-targets)
  - [7.19 Effect of classification strength](#719-effect-of-classification-strength)
  - [7.20 Confirmation of classification strength](#720-confirmation-of-classification-strength)
  - [7.21 Comparing recipes by detection outcomes](#721-comparing-recipes-by-detection-outcomes)
  - [7.22 Current assignments and output heads](#722-current-assignments-and-output-heads)
  - [7.23 Remaining errors in the one-to-one output](#723-remaining-errors-in-the-one-to-one-output)
  - [7.24 Frozen training-batch gradients](#724-frozen-training-batch-gradients)
  - [7.25 Combining the prediction heads](#725-combining-the-prediction-heads)
- [8 Discussions](#8-discussions)
  - [8.1 Findings and interpretation](#81-findings-and-interpretation)
  - [8.2 Further work](#82-further-work)
- [9 Conclusions](#9-conclusions)
- [10 References](#10-references)
- [11 Appendices](#11-appendices)
  - [11.1 Sensitivity to the annotation reference](#111-sensitivity-to-the-annotation-reference)
  - [11.2 Training and coordinate settings](#112-training-and-coordinate-settings)
  - [11.3 Training-label results under all references](#113-training-label-results-under-all-references)
<!-- DOCX_TOC_END -->

## 3 Introduction

### 3.1 Problem and aim

The system detects tissue cassette fronts and locates their lower-left and lower-right corners. These points describe the lower edge's position and orientation in the image. The implemented vision stage returns boxes and corner coordinates in image pixels for subsequent robotic-arm integration. The camera is mounted on the robotic arm and moves with it, so the view depends on the arm position and orientation.

Cassettes are closely arranged in a rack. Another cassette or a gripper may cover part of a front, and the image boundary may cut it off. The target rectangle encloses the cassette's visible front material. Figure 1 illustrates this definition.

![A cassette front and its two lower corners](figures-r57/figure-1-target.png)

Figure 1. Camera image and enlarged cassette front. The rectangle marks the annotated front and the two points mark its actual lower corners. Neighbouring cassettes and the rack provide context. A corner is marked unavailable when its position cannot be identified reliably.

The aim is to detect every identifiable front, including a partial front, and locate each corner supported by the image, using a simple processing method. The supplied image collection and trained model provide the starting point. The main comparison evaluates that unchanged model and the proposed method using the same measurement rules.

The proposed method first detects fronts and estimates their corners in the original photograph. It then processes a horizontal reflection, or left–right mirror image, of the same photograph. Corresponding corner estimates are mapped back and averaged. The original-view boxes define the output detections. Separate experiments examine local corner models, a different classification loss and revised training annotations.

### 3.2 Related research

Redmon et al. introduced You Only Look Once, or YOLO, which predicts object rectangles and class scores from a complete image through one neural network [1]. The supplied model belongs to the later YOLO26 family. Its pose-estimation variant also predicts landmarks, meaning specified points on an object [2]. Here, the pose consists of the two lower cassette corners in the two-dimensional image.

Annotation research guides the review process. ObjectLab compares detector predictions with labels and ranks images that may contain missing, misplaced or wrongly classified boxes [3]. This helps direct a reviewer to possible errors, which must then be checked in the photograph. Murrugarra-Llerena and Jung show that uncertain box boundaries can raise or lower measured performance, especially for small objects and strict overlap requirements [4]. Their findings motivate comparing annotation references, while the original photographs establish the cassette boundaries.

TIDE groups detection errors and estimates how correcting each group would affect average precision, a summary of performance across confidence thresholds [5]. This shows why an overall score can hide distinct failures. The cassette evaluation follows that principle by reporting misses, extras, duplicates and corner accuracy separately. It uses the fixed-threshold counts in Section 4 rather than TIDE's full average-precision analysis.

For landmark localization, Xiao et al. extract image features and enlarge them through learned upsampling layers to produce a heatmap for each landmark [6]. A heatmap is a grid of spatial scores, with a high score indicating a likely landmark position. This design guides the local image model. PoseFix also supplies an initial pose to a refinement network and trains it with synthetic errors based on measured human-pose mistakes [7]. It motivates using initial cassette corners as input and examining whether the training errors resemble those seen in use. Both papers study human landmarks. Their adaptations to cassettes are evaluated here.

## 4 Background

### 4.1 Annotations and detection measurements

Annotations mark each cassette front with a rectangle and its known lower corners. They form the evaluation reference used to score predictions. Rectangle edges follow the image axes, while the points follow the cassette's actual corners. A well-placed box can therefore contain inaccurate corner estimates. Evaluation measures positions and errors in the original 1280 by 720 image, with x increasing to the right and y downwards.

Intersection over union (IoU) measures how well a predicted box B overlaps a reference box G. Equation (1) divides their shared area by their combined area, counted once:

$$
\operatorname{IoU}(B,G)=\frac{|B\cap G|}{|B\cup G|}. \tag{1}
$$

The evaluator processes predictions from highest to lowest object confidence. Each is matched to the remaining reference with greatest IoU, provided IoU is at least 0.50. Each reference receives at most one prediction.

A missed front has no matched prediction. An extra prediction has no matched reference. A duplicate is an extra that overlaps an already matched reference by at least 0.50. Duplicates are therefore included in extras. A poorly placed prediction can produce both a miss and an extra.

Non-maximum suppression (NMS) removes lower-scoring predictions that overlap a retained prediction too strongly. It compares predictions with each other. Evaluation compares predictions with annotations, while the two-view method associates predictions across original and reflected images. These different comparisons explain why a duplicate can survive NMS.

Equation (2) uses matched fronts C, misses M and extras E to calculate precision P and recall R:

$$
P=\frac{C}{C+E},\qquad R=\frac{C}{C+M}. \tag{2}
$$

Precision is the fraction of returned boxes that match a reference front. Recall is the fraction of reference fronts detected. Together, they show whether recovering more fronts also introduces more extras.

### 4.2 Corner accuracy and confidence

Equation (3) measures each predicted corner p's distance from its annotated position g in pixels. Subscripts L and R identify the lower-left and lower-right corners. Testing the larger error against tolerance epsilon requires both ends of the lower edge to be accurate:

$$
e_k=\sqrt{(p_{x,k}-g_{x,k})^2+(p_{y,k}-g_{y,k})^2},\qquad \max(e_L,e_R)\leq\epsilon. \tag{3}
$$

Results use five- and ten-pixel tolerances. A predicted corner is accepted when its coordinate is finite, lies inside the image and has a score of at least 0.50. A successful pair requires a matched box and two accepted corners within the tolerance. Every reference front with two known corners stays in the denominator, including fronts missed by the detector.

Annotation availability records whether a corner can be located in the photograph. Predicted confidence determines whether the model's point is accepted. Guo et al. show that confidence scores can differ from observed correctness [8]. This project therefore uses confidence for selection and pixel error for accuracy. Fronts with unavailable corners still contribute to detection results and to measurements of any known corner.

## 5 Methodology and Implementation

The supplied model is the benchmark. The proposed method continues its training with reviewed annotations, then averages corner estimates from original and reflected images. Three local models test alternative ways to refine the adapted detector's corners. Comparing each with its unrefined input identifies the added step's contribution.

### 5.1 Data and annotation review

Table 1 summarises the data. Whole photographs retain their training or evaluation membership. The expanded training set includes 13 images without annotated fronts, and the evaluation set includes three, allowing responses to background to be checked.

Table 1. Image and annotation counts. The main benchmark and first two training comparisons use the 654-front reviewed reference. Section 7.6 introduces the 658-front extension.

| Set | Photographs | Annotated fronts | Known corners |
| --- | ---: | ---: | ---: |
| Supplied training data | 137 | 3772 | 6839 |
| Reviewed and expanded training data | 142 | 3999 | 7259 |
| Reviewed evaluation reference | 20 | 654 | 1220 |
| Extended reference after inclusion review | 20 | 658 | 1223 |

Boxes enclose the cassette's visible front material, including its own rim or tab. Visible target material determines each outer extent. A sloping occlusion boundary can leave gripper pixels inside the rectangle. Points mark the actual lower corners. An identifiable partial front receives a box even when both corners are hidden. An unavailable corner supplies no coordinate target during training.

The completed review corrected omitted fronts, repeated entries and inaccurate boxes or points using the original photographs, assisted by prediction overlays. The reviewed training set contains 3397 fronts with two known corners, 465 with one and 137 with neither. The 654-front evaluation reference contains 583, 54 and 17 in these groups.

Two earlier annotation versions cover the same 20 evaluation photographs: the supplied labels contain 664 fronts and an earlier revision contains 666. Appendix 11.1 measures how these versions affect the scores of the same predictions.

A focused review of seven previously excluded regions in five photographs restored four identifiable fronts across three photographs. Three regions remained excluded because their visible material could not be assigned confidently to a separate front. The extended reference contains 583 fronts with two known corners, 57 with one and 18 with neither.

### 5.2 Proposed recognition method

The supplied YOLO26s-Pose model predicts one object category and two corners per cassette. Its checkpoint, the learned parameters saved after epoch 173, provides both the unchanged benchmark and the starting point for fine-tuning.

Fine-tuning makes 30 passes through the reviewed and expanded training data, called epochs, with seed 46, input size 1280 and batches of four. AdamW updates the parameters using loss gradients and applies weight decay separately [9]. The existing training objectives are retained, including residual log-likelihood estimation, which learns a flexible distribution of coordinate errors [10]. The final epoch supplies the evaluated model. Appendix 11.2 records the remaining settings.

The adapted detector processes the original photograph and its horizontal reflection. Simple Baselines averages original and reflected heatmaps [6], while research on test-time augmentation shows that aggregation can improve overall classification results while worsening individual cases [11]. Here, equal averaging combines two coordinate estimates of the same visible corners.

Equation (4) maps a reflected position x', y' back to the original image of width W:

$$
x=W-x',\qquad y=y'. \tag{4}
$$

This follows the detector's continuous coordinate convention. The box boundaries are reversed and the lower-left and lower-right point slots exchanged, aligning corresponding corners before averaging.

Original and reflected detections are associated when each is the other's greatest-overlap partner and their IoU is at least 0.50. All detections belong to the cassette class. If both have two accepted corners, Equation (5) takes the midpoint of each corresponding pair:

$$
\mathbf p_k^{\mathrm{final}}=\frac{\mathbf p_k^{\mathrm{original}}+\mathbf p_k^{\mathrm{reflected}}}{2},\qquad k\in\{L,R\}. \tag{5}
$$

The original-view boxes define the detections. Their scores are retained, including the corner scores used for acceptance. If association or corner checks fail, the original coordinates are used. This step therefore refines corner positions without changing which fronts are returned.

### 5.3 Local corner models

The local models receive crops around the adapted detector's predictions. Each crop expands the box to 1.5 times its width and height, then fits within a padded 256 by 256 canvas while preserving its shape.

Two models use a ResNet50 feature extractor initialized with ImageNet weights. ResNet's shortcut connections help train deep networks [12]. Three upsampling stages produce a 64 by 64 heatmap for each corner, following Simple Baselines [6]. The first model receives the colour crop. The second also receives smooth Gaussian peaks marking the detector's initial corners, adapting PoseFix's image-and-pose input [7]. Both have five input channels, with the first model's two hint channels set to zero.

Training compares the heatmaps with Gaussian peaks at known corners inside the crop, using mean squared error. Padding is excluded from training and decoding. The decoder converts each heatmap into a point by selecting its strongest valid response, adjusting it using neighbouring responses and mapping it back to the photograph with the actual resize scales. Both models use the same 3815 training crops, initial weights, sample order and 30-epoch budget.

The third model predicts a displacement from each initial corner. Iterative Error Feedback repeatedly predicts and applies pose corrections [13]. The cassette model uses one correction step:

$$
\mathbf p_k^{\mathrm{new}}=\mathbf p_k^{\mathrm{initial}}+\Delta\mathbf p_k. \tag{6}
$$

The model receives the colour crop and initial-corner maps. A ResNet50 feature extractor and pooling layer predict horizontal and vertical offsets for both points. Dividing these offsets by the crop's resize scales converts them to original-image pixels before Equation (6) adds them to the starting coordinates.

Correction training uses 3809 crops with known reference corners and usable initial estimates. SmoothL1 loss gives quadratic penalties to small errors and linear penalties to larger errors [14]. This design changes the output layer, loss and eligible training points together. All three local models retain the detector's boxes and scores. Appendix 11.2 gives their training and decoding settings.

### 5.4 Common evaluation procedure

Evaluation uses input size 1280, object confidence strictly above 0.25, corner confidence at least 0.50 and matching IoU at least 0.50. NMS removes overlaps above 0.70 and retains at most 300 outputs per image. A second suppression pass uses the same threshold after clipping boxes to the image. A clipped box with zero area counts as an extra.

The supplied and proposed methods were run on all 20 photographs in the same environment using 32-bit tensors. Both views are filtered before association. The proposed method averages corners for 648 of 687 original-view detections. The local models use the same detector outputs and evaluation thresholds.

The main comparisons use the 654-front reviewed annotations. Later evaluations use the 658-front extension. The appendices report results under the earlier annotation versions and give the computing settings.

Method selection prioritizes missed fronts, duplicate extras and other extras. A joint detection improvement reduces at least one of these counts without increasing another under the same reference. When the counts move in opposite directions, the trade-off is reported without assigning an arbitrary numerical cost. Corner availability and coordinate errors remain secondary measurements. A decrease in five-pixel success alone does not reject a detection improvement.

### 5.5 Controlled comparisons

Four training interventions use the same starting checkpoint, image order, seed, 30-epoch budget, AdamW settings and final-epoch selection within each comparison pair. Each pair also shares its GPU, software and numerical precision settings.

The first changes classification loss on the same 142 photographs and 3999 fronts. Quality Focal Loss gives more relative weight to predictions farther from their quality targets [15]. The cassette implementation already derives targets from box and known-corner agreement. The candidate multiplies each binary cross-entropy term by the squared score–target difference. Assignment rules and other losses stay the same. This also reduces the total classification-loss scale, so the experiment tests both the weighting and its strength relative to the other objectives.

The second changes only the training annotations on the same 137 supplied photographs. Supplied and reviewed labels contain 3772 and 3784 fronts, with differences in 92 files. Both runs use the same 13 empty images and exclude the five supplementary photographs. This comparison measures the effect of the label revision during fine-tuning from a shared supplied checkpoint.

The third changes the allocation of training supervision between the existing prediction heads. Native training reduces the one-to-many loss weight from 0.8 to 0.1 while increasing the one-to-one weight from 0.2 to 0.9. The candidate keeps weights of 0.8 and 0.2. Both use the same reviewed labels and consumed augmented inputs. The one-to-one head receives detached shared features, so the treatment also changes the learning signal reaching the shared feature extractor. It scales detection and corner objectives together within the one-to-many branch. Both final checkpoints use the established one-to-many inference path. A second predeclared seed repeats this pair with the same initializer and changes no other recipe setting.

The fourth changes only native classification strength, increasing its coefficient from 0.5 to 1.0 on the same 137 reviewed training photographs. It doubles foreground and background classification terms together in both branches, while preserving native target construction and the established branch schedule. Box and corner loss formulas stay unchanged, although shared feature learning can change their predictions. Both predeclared paired seeds are complete.

All four experiments report detection and corner outcomes at the common operating thresholds. The classification-loss comparison also reports original-view AP50, which summarises precision across recall levels at matching IoU 0.50. It uses 101 recall levels, a preset score floor of 0.001 and at most 300 predictions per image. The classification-strength return contains only predictions above 0.25 and does not support that low-floor AP comparison. Appendix 11.2 records the computing settings according to PyTorch's reproducibility guidance [16].

Further diagnostics hold the trained models fixed. A replay without augmentation or parameter updates records assignments, predicted scores and supervision targets, the scores training asks the model to predict. Recalculating assignments and targets with box agreement alone tests the corner term's contribution. A separate inference trace follows all candidate boxes through confidence filtering and suppression to locate the remaining misses.

Output comparisons test three ways to remove extras: require a reflected partner, add suppression above IoU 0.60, or add suppression above 0.50. A separate test adds reflected detections without a mutual box partner, then applies the usual suppression above 0.70. Added detections retain their own corners and scores and can suppress an original detection.

A further rule uses corner agreement to guide removal. RMPE compares estimated human poses to suppress repeated detections [17]. The cassette rule removes a lower-scoring output only when box IoU exceeds 0.60, both outputs have two accepted corners, and each pair of corresponding corners is at most five pixels apart. It uses Equation (1) for box overlap and the distance calculation in Equation (3) between predictions. The thresholds were fixed before the comparison. Every output rule uses predictions alone and is evaluated by fresh matching to the annotations.

AutoFocus identifies false detections caused by objects cut at crop boundaries [18]. A fixed cassette comparison adds two overlapping full-height crops, first at their original scale and then enlarged. Boxes within one pixel of an artificial cut are rejected. Valid crop coordinates are mapped back to the photograph, and score-ranked suppression selects complete box-and-corner records from the pooled predictions. This tests local image presentation while keeping the detector fixed.

A targeted variant requests a crop around a group containing a removal proposed by the corner rule. The crop can approve removal only when exactly one local detection overlaps either original box, overlaps both sufficiently and agrees with both corner pairs. Surviving full-image coordinates are retained. Appendix 11.2 records the crop and agreement settings.

A final frozen comparison selects either trained prediction head from the same checkpoint. YOLOv10 uses one-to-many supervision during training and a one-to-one head for inference [19]. Here, a fresh CPU comparison evaluates both native pose heads from shared unfused forwards of the original and reflected image tensors. One-to-many predictions receive ordinary suppression, while one-to-one predictions use the native top-300 selection. Both retain the same subsequent suppression, box association and corner averaging, so the comparison changes only the native prediction path.

The intensity comparison applies gains of 0.8, 1.0 and 1.2 to stored colour values in each photograph, using the four branch-weight checkpoints. Changed values are rounded to the nearest integer and clipped to the range zero to 255. Image geometry and all recognition settings remain fixed. Each checkpoint first repeats both views of every unchanged photograph. These controls must preserve the recorded decisions and corner-tolerance outcomes before the altered images are evaluated. Clipping is recorded separately from detection and corner results.

## 6 Simulation Results

A numerical check asks whether the heatmap grid can represent corners accurately enough for the five-pixel criterion. A 64 by 64 map on a 256 by 256 canvas spaces grid locations four canvas pixels apart. For every matched complete target, ideal Gaussian heatmaps centred on the reference corners pass through the same crop and decoder as learned outputs. The decoder selects the highest valid response, shifts it by a quarter cell towards larger neighbouring responses in each direction and converts it back using the actual rounded resize scales.

All 583 complete targets pass the five-pixel criterion, with a largest corner error of approximately 1.50 pixels. The grid and decoder therefore represent these known positions accurately enough. This check separates the resolution of the output representation from the learned localization results in Section 7.2.

## 7 Experimental Results

### 7.1 Comparison with the supplied model

Table 2 compares the supplied checkpoint and proposed method under the common settings. Duplicates are included in extras throughout the report.

Table 2. Recognition on the same 20 photographs and reviewed annotations. Pair counts use all 583 fronts with two known corners.

| Measure | Supplied model | Proposed method |
| --- | ---: | ---: |
| Matched fronts out of 654 | 620 | 636 |
| Missed fronts | 34 | 18 |
| Extra predictions | 61 | 51 |
| Duplicate predictions | 5 | 5 |
| Both corners within 5 pixels | 555/583 | 569/583 |
| Both corners within 10 pixels | 577/583 | 583/583 |

Precision increases from 91.04% to 92.58%, and recall from 94.80% to 97.25%. Five-pixel pair success rises from 95.20% to 97.60%.

The proposed method detects all 583 fronts with two known corners. Detection among the 71 fronts with fewer known corners rises from 40 to 53. All 18 remaining misses belong to this latter group, which complete-pair accuracy alone does not describe. The two earlier annotation versions favour the supplied model, as shown in Appendix 11.1.

### 7.2 Results of the local corner models

Table 3 includes the adapted detector before refinement, allowing each added stage to be judged against its input. All adapted methods retain 636 matched fronts, 18 misses, 51 extras and five duplicates.

Table 3. Complete-pair results for the supplied benchmark, adapted controls and local models. All rows use the reviewed reference and 583 eligible targets.

| Method | Both corners within 5 pixels | Both within 10 pixels |
| --- | ---: | ---: |
| Supplied model | 555/583 | 577/583 |
| Adapted detector without refinement | 566/583 | 582/583 |
| Proposed two-view method | 569/583 | 583/583 |
| Local image model | 547/583 | 582/583 |
| Local image and initial-corner model | 558/583 | 581/583 |
| Local coordinate-correction model | 564/583 | 582/583 |

None of the local models exceeds the two-view method. Coordinate correction reduces five-pixel successes from its input's 566 to 564, although the mean larger-of-two corner error improves from 2.32 to 2.27 pixels. Small improvements across many fronts can coexist with a few pairs crossing the failure threshold. The two-view method achieves 569 successes and a lower mean error of 2.16 pixels.

Some heatmap outputs select a neighbouring cassette feature, producing an error above 20 pixels in one examined case. Together with the successful grid check in Section 6, this points towards the learned localization and its training examples as the more useful refinement question.

### 7.3 Effect of classification loss

Table 4 compares Quality Focal Loss with its paired native-loss control.

Table 4. Paired classification-loss comparison. Detection and corner counts use two-view predictions at object confidence above 0.25. AP50 uses original-view predictions above the preset 0.001 floor.

| Measure | Native loss | Quality Focal Loss |
| --- | ---: | ---: |
| Missed fronts | 18 | 12 |
| Extra predictions | 49 | 83 |
| Duplicates included in extras | 4 | 17 |
| Both corners within 5 pixels | 568/583 | 570/583 |
| Both corners within 10 pixels | 583/583 | 582/583 |
| Original-view AP50 | 0.983865 | 0.983953 |

The candidate recovers six fronts with incomplete corner annotations and loses no previously matched front. Each recovery already has an overlapping native-control box in the saved low-score pool, but below the 0.25 cutoff. Nine of the candidate's twelve remaining misses also have eligible low-score boxes. The other three have no eligible box in that saved pool, which begins after native suppression. Raising the final confidence cutoff can remove only six extras, including three duplicates, before losing a recovery.

The candidate adds 34 extras, including 13 duplicates, and loses one ten-pixel success. Its seventeen duplicate owners include seven complete fronts, nine one-corner fronts and one without known corners. The corner regression is already present in the original view, with maximum error increasing from 7.16 to 14.96 pixels. Two-view averaging changes these errors to 7.53 and 18.10 pixels. AP50 changes by only 0.000088. The main effect is more detected fronts and more extras at the chosen confidence threshold.

In the fixed-model replay, all 3999 training fronts receive assignments with positive target scores in both models and both prediction branches. Assignment is therefore available to every corner-availability group in this replay.

The one-to-many branch can assign several candidates to a front. Recalculating its assignments and targets with box agreement alone lowers the mean target for fronts with one known corner from 0.626 to 0.466 in the control and from 0.644 to 0.477 in the focal-loss model. These averages cover assigned candidates in each recalculation. The corner term supports stronger targets for these fronts, favouring its retention while low inference scores are investigated.

### 7.4 Effect of training annotations

Table 5 holds the evaluation annotations fixed and changes the training labels.

Table 5. Paired training-label comparison on the same 137 training photographs. Both models use two-view corner averaging and the reviewed 654-front evaluation reference.

| Measure | Supplied training labels | Reviewed training labels |
| --- | ---: | ---: |
| Missed fronts | 47 | 15 |
| Extra predictions | 85 | 51 |
| Duplicates included in extras | 6 | 13 |
| Detected fronts with two known corners | 569/583 | 583/583 |
| Detected fronts with fewer than two known corners | 38/71 | 56/71 |
| Both corners within 5 pixels | 541/583 | 572/583 |
| Both corners within 10 pixels | 566/583 | 583/583 |

Reviewed-label training recovers 33 fronts and loses one. It gains 37 five-pixel successes and loses six, giving a net increase of 31. Some recovered fronts already had a prediction from the control, but its box was too broad to reach matching IoU 0.50. Better box extent can therefore improve detection coverage.

Extras fall while duplicates rise. Twelve of the 13 duplicates concern incomplete reference fronts. Their overlap with the retained prediction does not exceed the suppression threshold, so removing them requires care around neighbouring partial fronts.

The earlier annotation versions favour supplied-label training. Appendix 11.3 gives those results. Training labels change what the model predicts, while the evaluation annotations determine how those predictions are scored.

### 7.5 Removing extra predictions

Table 6 tests the three output restrictions described in Section 5.5.

Table 6. Output restrictions on the same reviewed-label predictions. The reviewed reference contains 654 fronts, including 583 complete corner pairs.

| Final-output rule | Misses | Extras | Duplicates | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged outputs | 15 | 51 | 13 | 572/583 | 583/583 |
| Require reflected partner | 19 | 27 | 6 | 572/583 | 583/583 |
| Additional suppression at 0.60 | 16 | 32 | 2 | 572/583 | 583/583 |
| Additional suppression at 0.50 | 19 | 23 | 1 | 572/583 | 583/583 |

Suppression at 0.60 removes 19 extras, including 11 duplicates, but loses one detected incomplete front. The other rules each lose four. Incomplete-front coverage falls from 56 of 71 to 55 or 52, although every complete-pair score stays the same.

For the focal-loss model, the same 0.60 rule changes misses, extras and duplicates from 12/83/17 to 14/58/4. It preserves the six recoveries over its native control but loses two other partial fronts. A third partial front remains matched to a different output, worsening its known-corner error from 2.43 to 15.26 pixels. Complete-pair counts remain unchanged because these fronts are outside that denominator. Individual known-corner results are therefore needed beside the complete-pair scores.

The largest possible one-to-one match count equals the reported count for all five model output sets. Changing evaluation matching cannot recover more fronts from these saved boxes at the same IoU requirement. The boxes themselves limit the number of detectable reference fronts at this threshold.

### 7.6 Including identifiable partial fronts

Table 7 measures the effect of adding the four reviewed partial fronts to the evaluation annotations. Predictions and operating thresholds stay fixed.

Table 7. Reference-inclusion effect. Arrows show the 654-front reference followed by the 658-front extension. Each corner count has denominator 583.

| Method | Misses | Extras | Duplicates | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supplied model | 34 → 37 | 61 → 60 | 5 | 555 | 577 |
| Proposed method | 18 → 21 | 51 → 50 | 5 | 569 | 583 |
| Paired native-loss control | 18 → 21 | 49 → 48 | 4 | 568 | 583 |
| Focal-loss candidate | 12 → 15 | 83 → 82 | 17 | 570 | 582 |
| Supplied-label training | 47 → 50 | 85 → 84 | 6 | 541 | 566 |
| Reviewed-label training | 15 → 18 | 51 → 50 | 13 | 572 | 583 |

Every method detects one added front and misses the other three. One former extra becomes a match, while three misses enter the count. Duplicate counts, complete-pair results and differences between methods stay the same. For the reviewed-label model, incomplete-front coverage becomes 57 of 75. These changes measure the expanded annotation set's effect on scoring.

### 7.7 Remaining misses and reflected detections

Candidate boxes are the detector's predictions before confidence filtering and suppression. On the corrected 658-front reference, thirteen of the reviewed-label model's 18 original-view misses have an eligible box but no eligible score above 0.25. Five have no candidate box reaching IoU 0.50. The fixed above-threshold pool covers only the 640 already matched fronts, so changing suppression cannot recover another front from that pool.

The 50 unmatched outputs contain 14 duplicates and 36 other extras. For 29 of the latter, the greatest-overlap reference has one known corner, representing 16 fronts in seven photographs. Twenty-seven return that corner within five pixels, although their boxes fail the overlap requirement. Their median width is 1.98 times the reference width, with the larger horizontal edge error opposite the known corner in every case. This descriptive association motivates testing visible-front extent and its supervision.

A frozen diagnostic evaluates the current checkpoint on its 137 training photographs and 3784 fronts. Every front receives an assignment with a positive supervision weight. A separate diagnostic using the 658 development references also assigns every front. For twelve of the thirteen confidence-filter misses, the highest-scoring eligible candidate is assigned to its intended reference but scores below its constructed target. The remaining selected candidate is unassigned, although its reference receives other assignments. Missing reference assignment therefore does not explain these misses as a group. The development targets describe the current loss response, not historical training supervision.

Table 8 tests adding reflected detections without an existing box partner. Each method finds more fronts while also producing more extras and duplicates. The three newly included missed fronts remain undetected.

Table 8. Adding reflected detections on the 658-front reference. Each arrow shows the unchanged method followed by the combined output. Duplicates are included in extras.

| Method | Misses | Extras | Duplicates |
| --- | ---: | ---: | ---: |
| Proposed method | 21 → 16 | 50 → 62 | 5 → 9 |
| Paired native-loss control | 21 → 15 | 48 → 60 | 4 → 9 |
| Focal-loss candidate | 15 → 11 | 82 → 115 | 17 → 33 |
| Supplied-label training | 50 → 48 | 84 → 93 | 6 → 8 |
| Reviewed-label training | 18 → 10 | 50 → 60 | 13 → 18 |

The reviewed-label model recovers eight fronts and loses none, increasing incomplete-front coverage from 57 to 65 of 75. Six recoveries have one known corner and two have neither. Of the six known corners returned, four are within five pixels and five within ten.

Five-pixel complete-pair counts stay unchanged for all models. Supplied-label training gains one ten-pixel success, while the other ten-pixel counts stay unchanged. The main method retains original-view detections because the added coverage comes with more extras and duplicates.

### 7.8 Using corner agreement in suppression

Table 9 tests whether corner agreement reduces repeated outputs while retaining nearby fronts.

Table 9. Additional suppression on the same reviewed-label outputs and 658-front reference. Duplicates are included in extras.

| Output rule | Misses | Extras | Duplicates |
| --- | ---: | ---: | ---: |
| Unchanged outputs | 18 | 50 | 13 |
| Suppression at 0.60 | 19 | 31 | 2 |
| Suppression at 0.60 with corner agreement | 18 | 44 | 11 |

The corner condition removes six extras, including two duplicates, and preserves every matched front and returned corner. Incomplete-front coverage stays at 57 of 75, with 572 of 583 complete pairs within five pixels and all 583 within ten. It also retains the partial front lost by box suppression alone.

The same rule increases misses from 50 to 51 for the supplied-label model, removing a useful prediction whose known corner was within two pixels. The outcome therefore depends on the model's predictions. For the reviewed-label model, it provides a small improvement using corners the system already predicts.

For the focal-loss model, the corner-qualified rule removes six extras, including one duplicate, while preserving every match and known-corner outcome under the reviewed references. It removes fewer extras than box-only suppression. Under each earlier annotation version it loses a one-corner target, so preservation depends on both the model and reference.

### 7.9 Effect of overlapping crops

Table 10 tests the reviewed-label model with two additional cropped views per photograph. The fresh CPU control reproduces the earlier CPU outputs, including its 14 duplicates.

Table 10. Fixed crop comparison on the 658-front reference. Each corner column counts successes among 583 complete pairs. Duplicates are included in extras.

| Input views | Misses | Extras | Duplicates | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full images | 18 | 50 | 14 | 572 | 583 |
| Add crops at original scale | 17 | 51 | 11 | 572 | 581 |
| Add enlarged crops | 17 | 106 | 44 | 566 | 581 |

Crops at the original scale recover one partial front, but two previously successful corner pairs exceed ten pixels. Enlarged crops recover two fronts and lose one, add 56 extras and reduce five-pixel pair successes by six. Neither arm recovers the five fronts without an eligible full-image candidate box. Every arm produces zero detections on the three empty photographs.

A higher detection score can select worse corners during merging. For one front, the maximum corner error rises from 8.88 pixels to 12.54 with original-scale crops and 13.42 with enlarged crops, despite increasing detection confidence. The small detection gain comes with worse corner accuracy, so the method retains full-image inference.

Targeted crops offer little added benefit. Six local views confirm one of six proposed removals for the reviewed-label model, reducing extras from 50 to 49 and duplicates from 14 to 13. Misses and corner results stay unchanged. Three supplied-label crops confirm none of four proposed removals and preserve the partial front lost by the simpler rule. Reducing the requested padding to ten percent per side, with a 256-pixel minimum, confirms no removals for either model. The existing corner rule removes six extras from the reviewed-label outputs without local inference. Full-image inference remains the selected approach.

### 7.10 Comparing the prediction heads

Table 11 compares the two trained heads from the current reviewed-label checkpoint on identical full-image inputs. Each uses its native output path, followed by the same clipping, suppression and optional corner averaging. The complete candidate pipeline therefore retains suppression.

Table 11. Prediction-head comparison on the corrected 658-front reference. Each corner column counts successes among 583 complete pairs. Duplicates are included in extras.

| Prediction head and output | Misses | Extras | Duplicates | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-to-many, original | 18 | 50 | 14 | 570 | 582 |
| One-to-many, averaged | 18 | 50 | 14 | 572 | 583 |
| One-to-one, original | 22 | 17 | 2 | 572 | 581 |
| One-to-one, averaged | 22 | 17 | 2 | 570 | 582 |

The one-to-one path reduces extras by 33, including twelve duplicates. It recovers two missed fronts but loses six previous matches, giving four more misses. All eight changed matches have fewer than two known corners. Both heads still detect every front with two known corners, and neither returns detections on the three empty photographs.

With averaging, the one-to-one path loses two five-pixel and one ten-pixel pair successes. Its original-view five-pixel gain therefore does not carry over to the existing two-view method. The result is a trade-off between extra outputs, partial-front coverage and corner accuracy on these development photographs. The established one-to-many path remains the control for further training.

### 7.11 Effect of branch training weights

Tables 12 and 13 compare fresh native-training controls with the constant-weight candidate under two seeds. Both arms use the same inference procedure within each pair. This isolates the training intervention from the prediction-head change in Section 7.10.

Table 12. Branch-weight training comparison with seed 46 on the corrected 658-front reference. Each corner column counts successes among 583 complete pairs. Duplicates are included in extras.

| Training weights and output | Misses | Extras | Duplicates | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native decay, original | 18 | 51 | 15 | 571 | 582 |
| Native decay, averaged | 18 | 51 | 15 | 573 | 583 |
| Constant, original | 16 | 46 | 12 | 568 | 582 |
| Constant, averaged | 16 | 46 | 12 | 570 | 583 |

The candidate recovers two partial fronts without losing an existing match. One recovered front has one known corner, with an error of 8.68 pixels. The other has no known corners, so its recovery establishes detection coverage without a corner-accuracy claim. Extras fall by five, including three duplicates. Neither arm returns outputs on the three empty photographs.

With averaging, two complete pairs gain five-pixel success and five lose it. All seven retain matched boxes, accepted endpoints and unambiguous reflected-view partners. Their changed outcomes come from coordinates crossing the tolerance. Across all 583 complete pairs, mean maximum-corner error improves slightly from 2.120 to 2.112 pixels, while every pair remains within ten pixels. The small average improvement and the loss at the declared five-pixel threshold describe different aspects of corner accuracy.

Under supplied and earlier fixed annotations, detection coverage is unchanged, extras fall by three, and averaged five- and ten-pixel successes decrease by five and one respectively. Under the detection-first priorities, the first pair improves all three primary counts on the corrected reference. Its three fewer five-pixel successes remain a secondary result.

Table 13. Second paired branch-weight comparison, using seed 47 and the same corrected 658-front reference. Corner columns again count successes among 583 complete pairs. Duplicates are included in extras.

| Training weights and output | Misses | Extras | Duplicates | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native decay, original | 15 | 54 | 14 | 570 | 583 |
| Native decay, averaged | 15 | 54 | 14 | 571 | 583 |
| Constant, original | 16 | 52 | 11 | 570 | 583 |
| Constant, averaged | 16 | 52 | 11 | 573 | 583 |

In the second pair, the candidate gains no detection and loses one front with a known corner. The native arm's matched box has IoU 0.6135 and score 0.262. The candidate's best-overlapping retained box has IoU 0.457 and score 0.739. Its greater confidence does not compensate for insufficient overlap with the visible front. Both arms still detect every complete-pair front and produce no outputs on the three empty photographs.

Two averaged corner pairs cross from just above to just below five pixels, with no losses at that tolerance. Their boxes remain matched and their reflected partners remain unambiguous. Across all complete pairs, mean maximum-corner error instead increases slightly from 2.155 to 2.171 pixels. All 583 remain within ten pixels. Threshold success and average error describe different aspects of the coordinate changes.

Duplicate counts fall by three in each seed, while the signs of the miss and five-pixel effects reverse. Other extras fall by two in the first seed but rise by one in the second. The constant schedule therefore has no repeated joint advantage. The established schedule remains the control.

### 7.12 Size and brightness of remaining errors

On the unchanged photographs, the four models miss only fronts with fewer than two known corners. Table 14 separates height from corner availability using the same reference rectangles in every comparison. The bands are reused from an earlier diagnostic. There are no fronts below eight pixels in height.

Table 14. Missed fronts divided by reference-front counts, grouped by original-image height and known corners. Each seed compares native decay with constant weighting on the same photographs.

| Known corners | Height, pixels | Native 46 | Constant 46 | Native 47 | Constant 47 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 8 to below 16 | 1/3 | 1/3 | 1/3 | 1/3 |
| 0 | 16 to below 32 | 2/12 | 2/12 | 3/12 | 3/12 |
| 0 | 32 or more | 2/3 | 1/3 | 1/3 | 1/3 |
| 1 | 8 to below 16 | 4/8 | 4/8 | 5/8 | 5/8 |
| 1 | 16 to below 32 | 6/33 | 5/33 | 3/33 | 4/33 |
| 1 | 32 or more | 3/16 | 3/16 | 2/16 | 2/16 |
| 2 | 8 to below 16 | 0/6 | 0/6 | 0/6 | 0/6 |
| 2 | 16 to below 32 | 0/372 | 0/372 | 0/372 | 0/372 |
| 2 | 32 or more | 0/205 | 0/205 | 0/205 | 0/205 |

The thinnest one-corner fronts are often missed, while all six equally thin complete fronts are detected. Rounding heights extremely close to a band boundary changes a few group counts but preserves both observations. Size alone is insufficient. Within photographs containing both missed and detected one-corner fronts, the median of their height differences is positive, between 0.84 and 2.42 pixels across the four runs. The pooled thin-front pattern does not establish a common within-photograph size effect.

Encoded brightness is measured by the median of 0.2126 R′ + 0.7152 G′ + 0.0722 B′ inside each reference box, using stored RGB values from zero to 255. Missed one-corner fronts have a median of 163.3, compared with about 172.7 for detected ones. Restricting comparison to the same photograph and corner-availability group gives median missed-minus-detected differences of −6.9 to −7.8 across only four or five comparable photographs per run. Zero-corner fronts do not show the same pattern. These region measurements can include text, neighbouring material or the gripper and do not measure physical illumination.

For unmatched predictions, box extent remains the clearest repeated geometric discrepancy. Between 27 and 34 nonduplicate extras per run have their greatest overlap with a one-corner reference, representing 16 to 18 fronts. Their median predicted-to-reference width ratio is 1.95 to 1.97, compared with 1.02 to 1.04 for matched outputs associated with that group. Brightness measured in a predicted box also depends on its incorrect extent. The analysis therefore keeps reference-region comparisons separate from prediction-region measurements.

### 7.13 Effect of image intensity

All four unchanged-image controls reproduce the saved predictions exactly. Table 15 reports the completed 480-call comparison, with each checkpoint compared against its own gain of 1.0. Other extras exclude duplicates.

Table 15. Fixed image-intensity comparison on the corrected 658-front reference. Corners use the established two-view average and all 583 eligible complete pairs as the success denominator. Duplicates are included in extras.

| Seed and schedule | Gain | Misses | Extras | Duplicates | Other extras | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46 native | 0.8 | 21 | 41 | 5 | 36 | 571 | 582 |
| 46 native | 1.0 | 18 | 51 | 15 | 36 | 573 | 583 |
| 46 native | 1.2 | 18 | 54 | 18 | 36 | 572 | 583 |
| 46 constant | 0.8 | 20 | 43 | 5 | 38 | 570 | 582 |
| 46 constant | 1.0 | 16 | 46 | 12 | 34 | 570 | 583 |
| 46 constant | 1.2 | 16 | 54 | 16 | 38 | 569 | 583 |
| 47 native | 0.8 | 21 | 49 | 11 | 38 | 571 | 582 |
| 47 native | 1.0 | 15 | 54 | 14 | 40 | 571 | 583 |
| 47 native | 1.2 | 17 | 52 | 10 | 42 | 571 | 582 |
| 47 constant | 0.8 | 20 | 48 | 10 | 38 | 570 | 582 |
| 47 constant | 1.0 | 16 | 52 | 11 | 41 | 573 | 583 |
| 47 constant | 1.2 | 17 | 55 | 13 | 42 | 571 | 582 |

Darkening reduces duplicates in every checkpoint but recovers no missed front and loses between three and six existing matches. Other extras fall in two checkpoints, rise in one and remain unchanged in one. A detected complete front loses ten-pixel corner accuracy in all four models, with maximum averaged error increasing from 5.75–6.84 pixels to 11.16–18.66 pixels. Its reference box is about 157 by 45 pixels, showing that the adverse response also affects a larger front.

Brightening gives no net detection gain. Its only recovered front has one known corner and moves from a greatest retained IoU of 0.4944 to 0.50002, just above the matching requirement. That run also loses a zero-corner front. Both seed-47 models lose a complete front approximately 74.5 by 10 pixels at the top image boundary. Mean maximum-corner error increases under both altered gains for every checkpoint. For the brightened seed-47 models, that mean covers 582 returned pairs, while success counts retain the full denominator of 583.

Gain 1.2 clips at least one channel in 1.71% of pixels across the equal-sized photographs. In the lost thin front, 168 of 740 reference-region pixels clip, or 22.70%, compared with 2.08% across its photograph. This local concentration does not establish the cause of its loss, as both seed-46 models retain the same front. Digital gain changes pixel appearance and can discard highlight differences. It does not measure scene illumination.

Eleven fronts remain missed across all twelve checkpoint and gain combinations. Neither altered gain improves detection and corners jointly, so the recognition method retains the original image values. The result concerns these fixed global gains, leaving other tone, contrast and noise treatments as separate hypotheses.

### 7.14 Training transformations on the current photographs

The current 137 training photographs form an exact image-and-label subset of an earlier 142-photograph augmentation diagnostic, with identical transformation settings. Reusing its three recorded passes gives 411 transformed views and 11,352 source-front presentations. A presentation counts one labelled front in one transformed image. The original random seeds are retained. These views are diagnostic draws, not reconstructions of historical training batches.

Native filtering retains 11,240 front presentations and removes 112. Of those removed, 103 have zero clipped box area, while the other nine retain thin edge slivers. Among retained fronts, 363 boxes are clipped. Cropping changes 99 retained source-complete presentations to incomplete ones, leaving 78 with one known corner and 21 with neither. No source-unavailable corner becomes known, and all 39 empty-image presentations remain empty. The counts describe ordinary changes in training supervision and do not establish that augmentation caused the detector's remaining errors.

Before clipping, the median ratio of enclosing-box area to transformed source-rectangle area is 1.143, 1.135 and 1.165 for zero, one and two known corners respectively. The corresponding maxima are 3.807, 3.070 and 3.216, each occurring in a retained, unclipped presentation. These ratios measure rectangle geometry, not visible cassette material or recognition accuracy.

### 7.15 Spatial brightness and selective enhancement

A spatial analysis divides each original photograph into upper, middle and lower thirds. The median encoded brightness of the whole lower third is below the upper third in seven of the twenty photographs. Restricting the same comparison to pixels inside the reference rectangles gives a lower value in all thirteen photographs with reference pixels in both outer thirds. The median of these within-photograph differences is −30.67 units on the stored zero-to-255 scale. Reference rectangles are not material masks and can include adjacent content. Grouping whole fronts by their centre and holding corner availability constant gives a lower-region difference in eight of nine eligible photographs for complete fronts, and two of only three for one-corner fronts. The pooled location pattern therefore does not establish a common lighting cause.

Twenty distinct fronts are missed by at least one of the four unchanged checkpoints. Their centres place three in the upper third, ten in the middle and seven in the lower third. All twenty-four complete fronts centred in the lower third are detected by all four checkpoints despite their relatively low brightness. A fixed lower-image region would therefore omit several existing misses, and darkness alone does not identify a recognition failure.

A fixed comparison then applies a bounded quadratic curve to the largest colour-channel value, using one gain for all three channels. The global treatment uses strength 0.5 throughout the image. The local treatment reduces this strength using a Gaussian-smoothed brightness map, with a 193-by-193-pixel kernel, standard deviation 32 pixels and a smooth transition between normalized brightness values 0.25 and 0.75. Original image coordinates are preserved. All 160 unchanged-image control calls preserve the archived discrete decisions, with continuous differences within the fixed numeric tolerances, followed by 320 treatment calls.

Table 16. Global and spatially weighted value curves on the corrected 658-front reference. Corners use the established two-view average and all 583 eligible complete pairs. Duplicates are included in extras. Each checkpoint is compared with its own unchanged-image control.

| Seed and schedule | Treatment | Misses | Extras | Duplicates | Other extras | Within 5 pixels | Within 10 pixels |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 46, native decay | Identity | 18 | 51 | 15 | 36 | 573 | 583 |
| 46, native decay | Global curve | 18 | 50 | 13 | 37 | 568 | 582 |
| 46, native decay | Local curve | 16 | 54 | 16 | 38 | 570 | 583 |
| 46, constant | Identity | 16 | 46 | 12 | 34 | 570 | 583 |
| 46, constant | Global curve | 18 | 50 | 10 | 40 | 568 | 582 |
| 46, constant | Local curve | 17 | 54 | 15 | 39 | 569 | 583 |
| 47, native decay | Identity | 15 | 54 | 14 | 40 | 571 | 583 |
| 47, native decay | Global curve | 18 | 57 | 15 | 42 | 572 | 582 |
| 47, native decay | Local curve | 15 | 54 | 14 | 40 | 570 | 583 |
| 47, constant | Identity | 16 | 52 | 11 | 41 | 573 | 583 |
| 47, constant | Global curve | 18 | 55 | 15 | 40 | 573 | 582 |
| 47, constant | Local curve | 16 | 56 | 14 | 42 | 573 | 583 |

The local curve recovers two partial fronts without a new miss for the first native-schedule checkpoint. Its extras rise from 51 to 54, duplicates from 15 to 16, and five-pixel successes fall from 573 to 570. The corresponding constant-weight checkpoint gains one front and loses two. Neither second-seed checkpoint changes its detected-front set under the local curve. All four local treatments retain 583 ten-pixel successes, but three lose five-pixel successes and three increase extras. There is no repeated joint improvement.

The global curve loses the same thin complete front in every checkpoint, reducing ten-pixel success from 583 to 582 despite its bounded output range and absence of hard clipping. The local curve retains that front in all four. Avoiding numeric clipping is therefore insufficient to preserve recognition. The local treatment changes between 85.67% and almost 100% of image pixels, with a median of 97.67%, so locality here means spatially varying strength rather than a small isolated region. These fixed settings do not justify selecting either treatment, and the original image values are retained.

### 7.16 Where current predictions are lost

A proposal trace records the four later checkpoints before confidence filtering and after each suppression step. Eighty original-image calls reproduce their preceding native outputs exactly. Each image supplies 19,320 decoded candidates. Table 17 identifies the first stage without a box reaching reference IoU 0.50 for each finally missed front.

Table 17. First lost support stage for the four current checkpoints on the corrected 658-front reference. Each row uses original-view predictions. No further loss occurs in the later suppression or matching steps.

| Seed and schedule | Misses | No eligible box | Confidence gate | Native suppression |
| --- | ---: | ---: | ---: | ---: |
| 46, native decay | 18 | 5 | 13 | 0 |
| 46, constant | 16 | 5 | 10 | 1 |
| 47, native decay | 15 | 4 | 10 | 1 |
| 47, constant | 16 | 4 | 11 | 1 |

Across the four checkpoints, the 65 missed-front presentations comprise 44 confidence rejections, 18 cases without eligible decoded geometry and three native-suppression losses. They concern 20 distinct partial fronts in the same photographs. These are repeated model responses rather than 65 independent objects. At each stage, the number of references with an eligible candidate equals the largest possible one-to-one match count, so candidate sharing does not reduce these coverage bounds.

Above the fixed confidence cutoff, the maximum match counts are 640, 643, 644 and 643 in table order. Final counts are 640, 642, 643 and 642. Changing suppression alone could therefore recover at most one additional match in each of three checkpoints and none in the first. This annotation-informed bound does not specify a usable selection rule. Confidence rejection and insufficient box overlap account for most remaining misses. A stage label locates the loss of geometric support in this computation and does not establish its training cause.

### 7.17 Repeating the corner agreement rule

The rule from Section 7.8 is applied without retuning to saved two-view outputs of all four later checkpoints. The box-only control removes a lower-scoring prediction when its overlap with a retained box exceeds 0.60. The corner-agreement rule adds the requirements that both predictions have two accepted corners and that each corresponding pair is at most five pixels apart. Surviving records retain their coordinates and scores. The comparison requires no additional model call.

Table 18. Transfer of the fixed suppression rule to four later checkpoints on the corrected 658-front reference. Arrows show unchanged output followed by suppression with corner agreement. Misses and corner-success counts remain unchanged. Every complete-pair denominator is 583, and duplicates are included in extras.

| Seed and schedule | Misses | Extras | Duplicates | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 46, native decay | 18 | 51 → 46 | 15 → 13 | 573 | 583 |
| 46, constant | 16 | 46 → 42 | 12 → 10 | 570 | 583 |
| 47, native decay | 15 | 54 → 47 | 14 → 12 | 571 | 583 |
| 47, constant | 16 | 52 → 46 | 11 → 10 | 573 | 583 |

Corner agreement removes four to seven extras per checkpoint, including one or two duplicates. It preserves every matched reference, the prediction assigned to that reference and each measured known-corner error. The same absence of target changes holds under all four evaluated annotation references. The three empty photographs remain empty. This is a repeated improvement for the tested current checkpoints, while ten to thirteen duplicates per checkpoint remain.

The box-only control loses one valid one-corner front in each of the first three checkpoints. For seed 46 with native decay, extras fall from 51 to 31 while misses rise from 18 to 19. The other final miss counts are 17, 16 and 16 in table order. Complete-pair scores do not reveal these losses because the affected fronts are outside that denominator. The corner condition preserves those fronts, although agreement between predictions does not prove that a hidden physical corner is visible. The earlier supplied-label failure in Section 7.8 remains relevant when transferring the rule to another model. The result supports this small output filter for the tested development setting while confidence and visible-front extent remain separate problems.

### 7.18 Examining current score targets

A frozen diagnostic measures native assignment and classification derivatives for each checkpoint on 137 training and 20 development photographs. It makes 628 image calls, recording both branches, without an optimizer update. At each confidence-rejected front, it examines the highest-scoring candidate whose box reaches reference IoU 0.50. Development targets are reconstructed for this diagnostic and do not represent historical training signals.

Table 19. Direction of the native classification term for the selected one-to-many candidates. The first numeric column counts confidence-rejected candidates pushed upward out of all such candidates. The last two columns partition all unmatched outputs, including duplicates. These are current logit derivatives, not measured training outcomes.

| Seed and schedule | Miss candidates raised | Extras raised | Extras lowered |
| --- | ---: | ---: | ---: |
| 46, native decay | 12/13 | 13 | 38 |
| 46, constant | 9/10 | 8 | 38 |
| 47, native decay | 9/10 | 15 | 39 |
| 47, constant | 10/11 | 13 | 39 |

Forty of 44 confidence-rejected candidates are assigned to the intended front and have a target above their present score. The four exceptions select an unassigned candidate for the same front across checkpoints. A separate cached inspection finds ten other assigned candidates for that front in each checkpoint, but none reaches reference IoU 0.50. Candidate-level absence of assignment therefore does not establish that the whole front lacks supervision, and confidence rejection can coexist with inaccurate assigned boxes. The selected candidates cross neither the confidence nor reference-overlap boundary between the original inference trace and this unfused diagnostic.

Among 203 unmatched outputs, the native term pushes 154 scores downward and 49 upward. The upward group includes 22 of 52 duplicates. Multiple candidates are deliberately assigned to a front in this branch, so upward pressure on an extra does not by itself identify an annotation mistake. Relative to the fixed Quality Focal Loss comparator, the fixed asymmetric alternative discussed in Section 8.2 gives about 1.03 times the upward derivative magnitude at the selected confidence misses but only 0.57 times the downward magnitude at extras. Both sums retain each image's native classification normalization and omit branch-schedule multipliers. They do not measure cancellation in shared network parameters. The comparison does not support selecting that alternative as a joint remedy for misses and extras.

### 7.19 Effect of classification strength

Table 20 reports the completed first seed of the classification-strength comparison. Increasing the coefficient recovers one front and reduces other extras by two, while the duplicate count remains unchanged. All 583 fronts with two known corners remain detected. The three empty photographs remain empty.

Table 20. Native classification-strength comparison with seed 46 on the corrected 658-front reference. Each corner column counts successes among 583 complete pairs. Duplicates are included in extras.

| Classification coefficient and output | Misses | Extras | Duplicates | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5, original | 18 | 50 | 13 | 570 | 582 |
| 0.5, averaged | 18 | 50 | 13 | 572 | 583 |
| 1.0, original | 17 | 48 | 13 | 569 | 582 |
| 1.0, averaged | 17 | 48 | 13 | 570 | 583 |

The recovered front has one known corner. Its box has IoU 0.642 and confidence 0.2545, just above the fixed 0.25 cutoff. Its known-corner error is 8.01 pixels in both views. Recovery therefore adds a ten-pixel known-corner success without establishing five-pixel accuracy or the position of its unavailable corner. The saved original-view outputs contain no eligible control box, but their confidence filtering prevents separating low scores, absent decoded geometry and earlier suppression.

The candidate gains one averaged complete-pair success at five pixels and loses three, giving the net decrease of two. One loss changes the maximum error from 4.959 to 5.049 pixels. The other losses change 4.619 to 5.086 and 4.709 to 5.325 pixels, while the gain changes 5.282 to 4.871. Mean maximum-corner error also increases slightly, from 2.121 to 2.130 pixels. Across all 1223 known individual corners, five-pixel successes change from 1196 to 1194 and ten-pixel successes from 1209 to 1210. These denominators include partial fronts rather than only complete pairs.

The thirteen duplicates in each arm concern the same eleven reference fronts with the same counts per front. Ten duplicate outputs belong to one-corner references, two to zero-corner references and one to a complete reference. Unchanged totals therefore conceal no improvement in duplicate ownership in this pair. Other extras decrease from 37 to 35, with three zero-overlap outputs in each arm. Their remaining overlaps fall below the matching requirement.

The existing corner-agreement rule is then applied separately to both trained outputs. It reduces control extras from 50 to 44 and candidate extras from 48 to 45, leaving eleven duplicates in each. Within each arm, every previously matched output identity and known-corner measurement is preserved under all four annotation references. After the same rule, stronger classification has one fewer miss but one more extra than the control. The box-only rule at the same overlap threshold instead loses a one-corner front in both arms, whose known-corner errors were 2.60 and 2.11 pixels. Complete-pair totals cannot expose that loss.

Under supplied annotations, the stronger arm reduces misses from 50 to 47 and extras from 76 to 72, while averaged five-pixel successes stay at 513 of 584 and ten-pixel successes rise from 566 to 568. Earlier fixed annotations give 38 to 35 misses, 62 to 58 extras, unchanged 523 five-pixel successes and 575 to 577 ten-pixel successes. These are alternative references for the same photographs. The first seed offers a small detection and corner trade-off. Section 7.20 evaluates its predeclared confirmation.

### 7.20 Confirmation of classification strength

The second pair uses seed 47 with the same data, initializer, settings and training budget. Within the pair, consumed sample order and augmented inputs are identical. Table 21 shows one additional miss, unchanged extras and duplicates, and three additional averaged five-pixel complete-pair successes. The detection and five-pixel effects therefore reverse relative to the first pair. All complete fronts remain detected and the empty photographs remain empty.

Table 21. Second native classification-strength comparison on the corrected 658-front reference. Corner columns count successes among 583 complete pairs. The final two rows apply the existing corner-agreement rule separately after averaging. Duplicates are included in extras.

| Classification coefficient and output | Misses | Extras | Duplicates | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5, original | 15 | 54 | 14 | 570 | 583 |
| 0.5, averaged | 15 | 54 | 14 | 571 | 583 |
| 1.0, original | 16 | 54 | 14 | 571 | 582 |
| 1.0, averaged | 16 | 54 | 14 | 574 | 583 |
| 0.5, averaged and filtered | 15 | 47 | 12 | 571 | 583 |
| 1.0, averaged and filtered | 16 | 47 | 11 | 574 | 583 |

The lost front has one known left corner. Its control box reaches IoU 0.6135 at confidence 0.2624, and its averaged known-corner error is 0.80 pixels. The candidate's greatest-overlap saved original box has higher confidence, 0.7406, but IoU 0.4529. Its width is about 77.6 pixels against the reference width of 46 pixels. A higher score therefore does not establish a sufficiently accurate visible-front rectangle. The reflected candidate contains an eligible box, but the established averaging method retains original-view detections rather than adding boxes from the reflection.

A different partial front remains detected while its known right-corner score falls from 0.5028 to 0.4980, below the fixed 0.50 acceptance requirement. This is an acceptance loss rather than evidence that the coordinate itself became distant. Together, these cases reduce returned known corners from 1213 to 1211 out of 1223. Averaged ten-pixel known-corner successes also fall by two, despite unchanged ten-pixel complete-pair success. Averaged five-pixel individual-corner successes rise only from 1198 to 1199.

The net gain of three five-pixel complete pairs comprises four gains and one loss. Mean maximum error falls from 2.155 to 2.133 pixels after averaging. Original-view ten-pixel success loses one complete front, whose maximum error exceeds ten pixels, while averaging brings that pair within tolerance. These changes make the inference recipe part of the comparison.

Each arm has fourteen duplicate outputs concerning twelve reference fronts, but only ten owners are common. Two owners disappear and two appear. All duplicates belong to partial references, twelve to one-corner fronts and two to zero-corner fronts. Forty other extras remain in each arm. Most have positive overlap below the matching requirement, including 33 and 34 respectively associated by greatest overlap with one-corner references. Their median width ratios are about 1.95 and 1.96. These associations describe geometry rather than establishing physical ownership.

The fixed corner-agreement rule removes seven extras from each arm, including two and three duplicates respectively. Within each arm, every matched prediction identity and known-corner outcome is preserved under all four references. The box-only rule instead loses the accurate partial front from the control. Across both classification-strength pairs, corner agreement removes six, three, seven and seven extras from the four models without changing their matched fronts or measured corners. It leaves eleven or twelve duplicates, so visible-front extent and duplicate identity remain unresolved.

Reference sensitivity remains material. Under the 654-front reviewed reference, second-pair misses stay at twelve and extras fall from 55 to 54. The same partial front is included in both reviewed references, but its right box edge changes from 620 to 615 pixels. The candidate qualifies against the wider earlier box, showing sensitivity to the visible-boundary correction. Under supplied and earlier fixed annotations, misses and extras increase and averaged five-pixel successes decrease by five in each case. Across all four trained models, thirteen extended-reference fronts remain missed and eight reference fronts retain duplicate outputs. These repeated cases identify a stable diagnostic set on the same photographs. The first pair improves detection counts before filtering, while the second pair loses one detection without reducing extras or duplicates. The detection benefit therefore does not repeat, independently of the five-pixel result, so the established coefficient is retained.

### 7.21 Comparing recipes by detection outcomes

The existing output rules are reassessed using misses, duplicates and other extras as the primary outcomes. The twelve native and Quality Focal Loss recipes are replayed against the corrected 658-front reference without changing their outputs or thresholds. Table 22 shows selected comparisons. Additional suppression acts on the already retained two-view outputs, so it is a separate stage from the model's original non-maximum suppression.

Table 22. Existing output recipes under the corrected 658-front reference on the same 20 photographs. Extras include duplicates. The final column counts the remaining extras, avoiding double counting in the three primary outcomes.

| Model and output rule | Misses | Extras | Duplicates | Other extras |
| --- | ---: | ---: | ---: | ---: |
| Native, unchanged | 21 | 48 | 4 | 44 |
| Native, additional IoU 0.50 | 26 | 25 | 0 | 25 |
| Quality Focal Loss, unchanged | 15 | 82 | 17 | 65 |
| Quality Focal Loss, corner agreement | 15 | 76 | 16 | 60 |
| Quality Focal Loss, additional IoU 0.60 | 17 | 57 | 4 | 53 |
| Quality Focal Loss, additional IoU 0.50 | 19 | 41 | 0 | 41 |

Quality Focal Loss with additional suppression above IoU 0.50 reduces misses by two, duplicates by four and other extras by three relative to unchanged native output. The same count improvements occur under the earlier 654-front reference. This identifies a complete recipe with better primary counts under both reviewed references. It does not isolate the loss change, because training and output handling both differ. When the same 0.50 rule is applied to both models, Quality Focal Loss has seven fewer misses but sixteen more other extras.

The complete recipe gains four fronts and loses two relative to unchanged native output. One partial front remains detected but its known-corner error changes from 2.75 to 15.26 pixels. The within-Quality-Focal-Loss change caused by the filter is 2.43 to 15.26 pixels. A separate complete-pair error of 18.10 pixels is already present before the filter. These secondary outcomes remain visible without imposing a five-pixel selection veto.

Other recipes retain different trade-offs. The corner-qualified native recipe has 21 misses, four duplicates and forty other extras. The filtered Quality Focal Loss recipe improves its miss and duplicate counts but has one more other extra. Under supplied and earlier fixed annotations, the filtered Quality Focal Loss recipe has two more misses than unchanged native output. No single recipe is better on every primary count across every comparison. The new result supports focused investigation of detection quality while retaining case identities and reference sensitivity.

### 7.22 Current assignments and output heads

Forty frozen model calls inspect the native and Quality Focal Loss checkpoints on the same twenty original photographs. Both heads are observed in each call, and the two reviewed references reuse those predictions. The diagnostic records the actual foreground assignment flag, assigned front and continuous classification target for every candidate. It changes no model parameters. Independent calculations reproduce the saved targets, case associations and scalar loss derivatives.

Table 23 separates two mechanisms among the Quality Focal Loss extras. Background assignments have a zero target, while a foreground assignment can reward an output that remains unmatched by the evaluation rule. Classification loss changes therefore need to consider the native target as well as the final error category.

Table 23. Native assignments of Quality Focal Loss extras under the corrected 658-front reference. The last column counts foreground outputs with a target greater than the operating confidence cutoff of 0.25. Rows describe different output pools and must not be added.

| Output pool and category | Outputs | Foreground | Background | Target above 0.25 |
| --- | ---: | ---: | ---: | ---: |
| Before additional suppression, duplicates | 17 | 10 | 7 | 8 |
| Before additional suppression, other extras | 65 | 36 | 29 | 18 |
| After additional IoU 0.50, other extras | 41 | 22 | 19 | 11 |

Two retained predictions originally classified as duplicates become valid matches after another prediction is suppressed. Fresh evaluation therefore gives zero final duplicates, as in Table 22. Removing those two predictions using their old category would remove useful detections. The same suppression step loses four fronts relative to unchanged Quality Focal Loss. No alternative assignment of the remaining boxes can restore these four matches.

All eleven remaining foreground extras with targets above 0.25 are assigned to one-corner fronts. Their known-corner agreement ranges from 0.9758 to 0.9989, while their clamped box CIoU ranges from 0.2078 to 0.4610. Their assigned owner is also the reference with greatest box overlap. The discrepancy concerns quality within the same owner rather than confusion between owners. The native arithmetic mean of box and known-corner quality allows a good endpoint to support a poor visible-front rectangle.

A fixed-owner calculation replaces that combined quality with box CIoU and recomputes normalized targets without changing foreground membership. Nine of the eleven unwanted targets fall below 0.25, but three of 41 currently matched one-corner foreground outputs also fall below it. All six earlier recovered outputs retain targets above 0.25, although one changes from upward to downward score pressure. This calculation supports studying box extent while identifying risks in simply removing corner quality. It neither reruns assignment nor changes recognition outputs.

An equal background-only BCE and QFL mixture strengthens downward direct score pressure on seventeen of the nineteen remaining background extras and weakens it on two. All four matched outputs assigned as background fall in the latter group. For a zero target, exponent-two QFL has a larger derivative than BCE above a score of approximately 0.7024. This crossover describes the loss and is not a new detection threshold.

Across all one-to-many background candidates, the per-image normalized downward derivative sum changes from 0.4196 to 3.3376. The three empty photographs account for 89.06 percent of this increase because their target-sum normalizers are clamped at one. Pooling the same saved targets in fixed groups of four changes the mixture-to-QFL ratio from 7.95 to 2.06. This denominator calculation does not repeat training. Actual training inputs, batch normalization and native batch-level normalization are needed before interpreting these sums as a gradient on shared parameters.

The saved raw predictions also permit a new comparison of the existing heads for these checkpoints. Table 24 uses the original-view decoded coordinates, strict confidence above 0.25 and the same existing suppression settings. No selected one-to-one pool reaches the 300-output cap or has tied scores above the cutoff. This reconstruction uses no additional model calls.

Table 24. Current checkpoint and head recipes under the corrected 658-front reference. The one-to-many rows include their original native suppression. One-to-one rows select the highest scores before the stated additional postclip rule. Extras include duplicates.

| Checkpoint and output recipe | Misses | Extras | Duplicates | Other extras |
| --- | ---: | ---: | ---: | ---: |
| Native, one-to-many, existing output | 21 | 48 | 4 | 44 |
| Quality Focal Loss, one-to-many, existing output | 15 | 82 | 17 | 65 |
| Quality Focal Loss, one-to-many, IoU 0.50 | 19 | 41 | 0 | 41 |
| Quality Focal Loss, one-to-one, no suppression | 20 | 83 | 50 | 33 |
| Quality Focal Loss, one-to-one, IoU 0.70 | 20 | 39 | 9 | 30 |
| Quality Focal Loss, one-to-one, IoU 0.50 | 21 | 28 | 1 | 27 |

With IoU 0.50 suppression, the Quality Focal Loss one-to-one recipe has the same miss count as unchanged native output, three fewer duplicates and seventeen fewer other extras. Four fronts are gained and four different fronts are lost. Against Quality Focal Loss one-to-many with the same additional threshold, it has two more misses and one more duplicate, but fourteen fewer other extras. These recipes offer different detection trade-offs. A head called one-to-one does not guarantee duplicate-free predictions after finite training.

### 7.23 Remaining errors in the one-to-one output

The Quality Focal Loss one-to-one recipe with suppression at IoU 0.50 is examined separately because its remaining errors have a different assignment pattern. Under the corrected 658-front reference, it returns 637 matches, one duplicate and 27 other extras. Table 25 shows that most remaining extras are unassigned by the native training procedure. Eighteen useful matches are also unassigned. These labels depend on the reference annotations and cannot be used directly as a runtime rejection rule.

Table 25. Native assignments of the final Quality Focal Loss one-to-one outputs after IoU 0.50 suppression. Categories are recomputed from the surviving prediction set under the corrected 658-front reference.

| Final output category | Foreground | Background | Total |
| --- | ---: | ---: | ---: |
| Matched front | 619 | 18 | 637 |
| Duplicate extra | 1 | 0 | 1 |
| Other extra | 3 | 24 | 27 |

Eighteen of the 21 missed fronts have an eligible raw box whose confidence does not exceed 0.25. Two have no raw box reaching reference IoU 0.50, and one loses its eligible prediction through suppression. Sixteen misses have one known corner and five have none. All eighteen confidence-limited fronts have a native positive target above 0.25 and above that positive's current score. However, four of those assigned positive boxes fail the evaluation overlap requirement. Suitable geometry elsewhere in the raw pool therefore does not establish that the selected positive already has suitable geometry.

The native assignment retains exactly one positive candidate for each of the 658 references. The remaining duplicate has confidence 0.2606 and target 0.7697, while its higher-scoring matched competitor is unassigned at confidence 0.2700. Their mutual IoU is 0.4416, below the suppression threshold, and the existing corner-agreement rule lacks the accepted pairs needed to remove either. If the current winning output disappears, the other output may become the match. Its original duplicate category alone is therefore insufficient for choosing a training penalty.

The three foreground other extras belong to one-corner fronts and overlap their respective owners by IoU 0.4016, 0.4800 and 0.4935. Their owners agree with their greatest-overlap references. Substituting box quality while retaining those owners gives targets 0.3043, 0.4734 and 0.4613, all still above the 0.25 score cutoff. The target reduction found for the one-to-many subgroup therefore does not transfer to these three outputs.

At the fixed current values, the equal background-only BCE and QFL mixture strengthens downward score pressure on 23 of 24 background other extras, but also on twelve of eighteen background matches. It weakens pressure on the remaining one extra and six matches. The protection seen for all four background matches in the one-to-many comparison does not transfer to this head.

Relative to the filtered Quality Focal Loss one-to-many recipe, the one-to-one recipe gains four fronts and loses six. It retains two of the six original Quality Focal Loss recoveries. Its smaller extra count therefore motivates a controlled score-learning comparison while keeping these front identities visible. Under the earlier 654-front reference, it has eighteen misses, one duplicate and 28 other extras. These are reference-sensitive development measurements from saved predictions.

### 7.24 Frozen training-batch gradients

The equal background-only BCE and QFL mixture is measured on two consumed augmented training batches from the original 142-photograph cohort. One batch includes an empty image and contains 95 fronts across four images. The other contains 103 fronts across four nonempty images. Each batch is processed at the initializer and the trained Quality Focal Loss checkpoint, giving four forward graphs and no optimizer updates. The same graph supports three objectives: unchanged QFL, the mixture in both heads, and the mixture only in the one-to-one head. Native assignments, foreground terms, target-sum normalization and geometry losses remain unchanged.

Table 26. Complete parameter-gradient measurements when the background mixture is restricted to the one-to-one head. The Euclidean norm measures gradient magnitude. A cosine of one indicates the same direction. These are frozen batch measurements, not recognition scores.

| Snapshot and batch | QFL norm | Mixture norm | Direction cosine |
| --- | ---: | ---: | ---: |
| Initializer, mixed | 53.8758 | 53.8885 | 0.999914 |
| Initializer, nonempty | 56.8697 | 56.8837 | 0.999930 |
| Trained QFL, mixed | 28.0831 | 30.9814 | 0.935369 |
| Trained QFL, nonempty | 28.4032 | 29.0829 | 0.974782 |

At the trained snapshot, the added gradient has magnitude 39.15% and 22.85% of the complete QFL gradient in the two batches. A moderate change in the total norm therefore does not imply a small intervention. Within the one-to-one classification term, its norm changes from 6.930 to 16.105 and from 2.857 to 7.510, with direction cosines 0.709 and 0.293. Classification is affected more strongly than the complete-objective cosine alone suggests.

The added one-to-one term has no direct gradient through the detached common features. Applying the mixture to both heads also changes their shared-feature gradient. Although the two treated complete gradients are almost parallel at the trained snapshot, this does not establish identical effects on every parameter group. A prospective clipping calculation changes the scale of each selected graph, but actual training accumulates batches and maintains optimizer state. It therefore does not establish the scale of a future parameter update.

The initializer uses one-to-many and one-to-one weights of 0.8 and 0.2, while the trained snapshot uses 0.1 and 0.9. Snapshot and weighting differences prevent attributing the larger late effect solely to learning. The two batches also differ in image content, so their contrast does not isolate the effect of an empty image. Independent checks reproduce saved scalar derivatives and aggregate gradient arithmetic. Full parameter-gradient tensors are unavailable for an independent backward replay. The result supports a controlled one-to-one-only training comparison, with useful background matches retained as evaluation cases.

### 7.25 Combining the prediction heads

The two Quality Focal Loss heads are combined using their saved original-view outputs on the same 20 photographs. Each input pool retains its existing confidence cutoff and IoU 0.50 suppression. Three rules are fixed before scoring. The score-ordered union combines both pools and applies the same suppression to their combined scores. The one-to-one-priority union retains every one-to-one output, then adds one-to-many boxes only when their mutual IoU with all retained boxes is at most 0.50. The paired average associates boxes across heads by descending mutual IoU above 0.50, using each box at most once, and averages their four box coordinates. It retains the one-to-one confidence and corners, keeps unpaired one-to-one outputs and adds no unpaired one-to-many outputs.

Table 27. Fixed head-fusion comparison under the corrected 658-front reference. Every output set is freshly matched to the reference. Extras include duplicates, while other extras exclude them. No new model inference or training is required.

| Output rule | Misses | Extras | Duplicates | Other extras |
| --- | ---: | ---: | ---: | ---: |
| One-to-one, IoU 0.50 | 21 | 28 | 1 | 27 |
| One-to-many, IoU 0.50 | 19 | 41 | 0 | 41 |
| Score-ordered union | 16 | 45 | 1 | 44 |
| One-to-one-priority union | 16 | 46 | 2 | 44 |
| Paired box average | 23 | 30 | 1 | 29 |

The heads share 633 detected fronts. Six are detected only by one-to-many and four only by one-to-one. Their combined pools support at most 643 matches, leaving fifteen misses even with reference-guided selection. This is a diagnostic bound, not an implementable rule using unseen annotations. Both unions reach 642 matches and trade five fewer misses for seventeen more other extras relative to one-to-one.

The score-ordered union gains all six one-to-many-only fronts but loses one one-to-one front, including a recovery from the original QFL comparison. It also changes the representing prediction for 485 retained matched fronts. The priority rule preserves all 637 previously detected fronts and gains five, while adding 23 outputs and one duplicate. Preserving input rows alone would not prove preservation of matched identities, so this outcome is verified by fresh matching. All three fusion rules retain the eighteen fronts whose useful one-to-one matches were native background.

The paired average forms 654 pairs. Among the 631 pairs whose two original boxes are both matched, their reference owners agree. The two lost fronts instead pair a matched one-to-one box with a one-to-many other extra. These losses do not show that averaging two independently correct boxes caused a miss. They show that high mutual overlap can admit an ineligible partner and move a useful rectangle below the matching requirement. Each head contains three rows with multiple possible cross-head partners, so overlap remains an association heuristic rather than proof of physical identity.

Under the earlier 654-front reference, the same five rules give 18, 16, 13, 13 and 20 misses. The directions are unchanged. Neither union improves all three primary detection counts, and paired averaging worsens misses and other extras. These completed comparisons retain the simpler one-to-one recipe as the reference for the next focused experiment, without selecting a fused output as the new default.

## 8 Discussions

### 8.1 Findings and interpretation

At the declared operating point, the proposed method improves detection and corner accuracy over the supplied model under the reviewed reference. Later comparisons reveal different trade-offs. Focal weighting finds more fronts but adds extras. Reviewed-label training improves several measures while adding duplicates.

The contribution is a cassette-front annotation procedure and a recognition method evaluated against the supplied model. The single-view control isolates averaging's contribution: five-pixel successes rise from 566 to 569, and ten-pixel successes from 582 to 583. The adaptation combines reviewed labels, additional photographs and further training. The paired experiments then test classification loss, training-label revision, branch-weight allocation and classification strength separately.

The annotation comparisons distinguish two effects. Rescoring measures agreement with a reference while leaving predictions fixed. Revising training labels changes what the model learns. Reporting both follows the motivation for annotation sensitivity analysis [4] and connects the reviewed target definition to the measured model behaviour.

The comparisons use 20 photographs that informed annotation and method development. Classification loss and training-label revision each use one paired seed, while branch weighting and classification strength each use two. The classification-strength pairs use different GPU models, with hardware matched within each pair, so their between-pair difference cannot be attributed solely to the seed. Fronts within a photograph share lighting and viewpoint, and repeated predictions are not independent evaluation sets. The annotation reference also affects which model scores better.

The score 569/583 measures success among reference fronts with two known corners. The emitted-output audit asks how those results relate to the pairs returned by the system. After pair acceptance and fresh matching, the proposed method emits 678 pairs: 569 pass five pixels, 14 matched pairs fail, 48 match incomplete references and 47 are unmatched. The latter two categories describe the annotation support available for the outputs. The 97.60% result uses the 583 eligible reference pairs, keeping reference-front success and emitted-output coverage distinct.

The proposed method produces no detections on the three evaluation photographs without annotated fronts.

### 8.2 Further work

For the earlier reviewed-label checkpoint, the corrected above-threshold original-view pool supports at most 640 reference matches, equal to its final count. Changing only suppression cannot recover another front from that fixed pool. The later four-checkpoint trace finds a one-match suppression bound in three checkpoints, with confidence rejection and absent eligible geometry accounting for 62 of 65 missed-front presentations. The fixed corner-agreement rule gives a smaller, repeated reduction of extras without target changes in those four checkpoints. The available photographs support focused comparisons of partial-front box extent and confidence learning. Training comparisons should match optimizer updates and image presentations.

Soft-NMS reduces overlapping proposals' scores gradually [20]. An earlier cassette test, at confidence above 0.13 and suppression IoU 0.70, recovered no missed fronts and removed one final unmatched output. IoU-Net predicts localization quality to guide which competing box survives [21]. The corrected candidate-pool result places confidence learning ahead of an additional suppression ranker.

Normalized Wasserstein distance compares Gaussian representations of boxes [22]. A fixed candidate replaces half of the existing CIoU overlap loss with this distance and retains normalized L1 edge loss. On cached assigned boxes, it improves gradient direction but reduces mean correction at the side opposite the known corner by 15.2% in training and 15.4% in development. Every assigned missed-case selector also has a weaker total corrective projection. These are local box-coordinate derivatives, rather than measured training outcomes. The fixed mixture is not selected.

The two branch-weight pairs demonstrate why a promising result needs repetition. Bouthillier et al. explain how matching randomized conditions within a comparison pair reduces avoidable variation [23]. Here, photograph order and consumed augmented tensors agree within each pair and differ between seeds. The duplicate reduction repeats, but the miss and five-pixel effects change direction. A new corner-loss intervention would need a persistent measured problem and a separate diagnostic of the relevant training gradients.

Hoiem et al. diagnose detectors by object attributes and error types, separating size, aspect ratio and visibility [24]. The present retrospective analysis follows that principle using fixed reference boxes and known-corner groups. Its results favour continued attention to visible-front extent. Corner availability is not a measured occlusion fraction, and the small within-photograph comparisons do not isolate a brightness or size cause.

The W3C relative-luminance definition linearizes sRGB channels before weighting them [25]. The simpler encoded-brightness proxy used here deliberately measures stored pixel appearance. Even a linearized image statistic would need camera and scene information before it could establish physical illumination. Local contrast measurements using a five-pixel surrounding ring also include neighbouring material and do not consistently retain their direction after photograph controls.

Michaelis et al. evaluate detector robustness by comparing unchanged images with controlled corruptions [26]. The completed intensity comparison follows that principle and finds no joint advantage from either altered gain. A visually lighter image therefore cannot be accepted as an improvement without checking detection and coordinates. Native training already varies brightness, so a later augmentation change must be compared with the existing setting.

Liu et al. jointly train differentiable image filters and a detector in IA-YOLO [27]. Their low-light comparison also shows that an enhancement model applied before a separately trained detector can reduce detection accuracy. This supports evaluating image processing through the intended recognition task. The completed bounded-curve comparison avoids hard output clipping but still offers no repeated joint improvement. Neither its global nor spatially weighted recipe is selected. Noise removal and sharpening likewise require evidence of the degradation they address, since thin visible edges are part of the required signal.

Occlusion-aware R-CNN combines visibility-weighted part features with more compact proposals [28]. Its human-body structure and part supervision do not transfer directly to two cassette landmarks. Here, identifying a visible front and observing its lower corners remain separate tasks. A hidden corner requires an assumption about unseen geometry, while the current labels record only identifiable physical corners. Adding a hidden-shape target would require a new annotation definition and validation.

Feature Pyramid Networks combines spatially detailed and semantically stronger features at several scales [29]. The present detector already assigns fronts to candidates at strides of eight, sixteen and thirty-two pixels. An additional finer feature level is an architecture hypothesis, and the successful detection of six thin complete fronts prevents attributing every partial-front miss to stride alone. SNIP studies which instance scales supply training gradients [30]. The current-cohort transformation audit follows that motivation by measuring the actual recorded dimensions and survival of fronts under the present labels and settings.

Repulsion Loss discourages a box from moving toward a different target, and excludes same-target pairs from its prediction-pair repulsion term [31]. A cached diagnostic of the earlier reviewed-label checkpoint tests whether that mechanism addresses the observed width error. It retains actual assigned owners and selects the competing reference by decoded-box overlap, a declared adaptation because the original pre-regression proposals are unavailable. Among 455 training candidates for one-corner targets with predicted width over 1.5 times the reference width, the term corrects the opposite horizontal side in 117 and pushes it the wrong way in two, using a fixed derivative tolerance of 10⁻¹². The remaining 336 fall below this tolerance, including 335 exactly zero gradients. Among 25 assigned one-corner candidates selected from other extras, only six receive corrective signal at that side. All three assigned candidates selected for one-corner geometry misses receive exactly zero signal there. These local coordinate derivatives do not establish training behaviour, and the term is not selected as a general remedy for overwide fronts or same-front duplicates.

Kalra et al. show that rotating an axis-aligned box without an object silhouette creates uncertainty about the tight box around the transformed object [32]. This motivates separating geometric enclosure growth from physical annotation error. A long thin rectangle can require a much taller enclosing box after a small rotation, even when the box is mathematically correct. The saved transformation matrices permit that growth to be measured without another model run. An elliptical shape prior from that paper cannot be assumed for cassette fronts. The moving arm-mounted camera makes a fixed-view assumption inappropriate. Its required in-plane rotation range is not established by arm mounting alone, so the current rotation setting is retained.

Guo, Li and Ling estimate a spatial illumination map in LIME, starting from each pixel's largest colour-channel value and refining it with a structural prior [33]. The present selective-enhancement comparison uses a Gaussian-smoothed maximum-channel value as a simpler brightness proxy. Its smooth weight depends only on the input photograph, so reference boxes and detector outputs cannot decide which regions receive processing. Dark material and weak lighting can produce similar pixel values, and the proxy is not a physical illumination measurement.

Zero-DCE uses a trained network to estimate spatially varying quadratic enhancement curves [34]. The present comparison instead fixes one quadratic curve and applies a common gain to the three colour channels. This preserves their encoded ratios before rounding and keeps the maximum channel within the original numeric range without clipping. One treatment applies the curve throughout the image, while the other reduces its strength using the smooth brightness weight. Smoothing changes the weight map rather than averaging the detector's input pixels. The mask also reduces the overall enhancement amount, so the comparison evaluates the two complete recipes without isolating spatial placement from strength. Detection and known-corner outcomes remain the acceptance measures.

TOOD aligns classification and localization through a combined assignment metric and continuous score targets [35]. The current pose trainer already uses this principle, combining box overlap with agreement at the known corners. Unknown corners are omitted, and fronts without known corners use box overlap alone. A foreground candidate therefore need not have a target of one. For detached native targets, the classification logit's derivative has the sign of the predicted probability minus its target. Increasing a score helps that term only when the prediction is below its target. The completed target diagnostic examines these actual directions without changing the model.

VarifocalNet gives positive predictions a quality-weighted classification term and reduces the contribution of easier background predictions [36]. The present diagnostic substitutes the native pose-aware target into that weighting, preserving the native target-sum normalization and differentiating the probability-dependent weights. It tests a loss mechanism rather than the complete VarifocalNet architecture. Both useful missed-front candidates and unwanted outputs can receive upward score pressure. The two completed classification-strength pairs double the existing coefficient from 0.5 to 1.0 while retaining native targets and both branch schedules. This changes classification strength relative to geometry learning without changing foreground-to-background weighting within classification. Its miss and five-pixel effects reverse, while duplicates remain unchanged within both pairs.

Increasing this coefficient preserves each fixed score target and its correction direction. Downward score pressure on an extra does not mean that the output will fall below the detection cutoff. If its fixed target remains above that cutoff, minimizing this classification term alone still favours a score above the detection cutoff. Targets and assignments change as the network learns, so the frozen comparison diagnoses a current learning signal without predicting the full training trajectory.

Focal Loss reduces the contribution of well-classified examples to address dense detection's foreground-background imbalance [37]. The implemented Quality Focal Loss adaptation also changes gradient magnitude. For a fixed zero target and score 0.25, its exponent-two logit derivative is 0.1704 times native BCE, including differentiation of the modulation. A fixed equal mixture of BCE and QFL raises that ratio to 0.5852. The completed case diagnostic connects these scalar effects to actual assignments. The frozen training-batch comparison then measures the change with native batch-level normalization. Reconstructed development targets describe the frozen model rather than its historical supervision.

A narrower hypothesis applies that mixture only to anchors marked unassigned by the native training procedure, keeping QFL on assigned anchors. Foreground membership must be read from the assignment mask, as a zero target alone does not define the treatment. The completed scalar and batch diagnostics verify unchanged direct foreground logit gradients at fixed predictions and targets. They do not guarantee preservation of useful detections through training. Eighteen current one-to-one matches are native background, including twelve receiving stronger downward pressure. Their identities must remain visible in a subsequent evaluation.

The next proposed training comparison applies the mixture only in the one-to-one head. Both arms retain QFL elsewhere and start from the same initializer, with the same 142 photographs, consumed augmentation order, training budget and native schedule. Evaluation uses the same confidence and suppression rules in both arms. The one-to-many head remains unchanged in the objective, but global clipping and optimizer state can still couple future parameter updates. Adding fusion at the same time would obscure the loss intervention's effect. This comparison is proposed rather than a completed training result.

Yu et al. study interference between task gradients and propose projecting away conflicting components [38]. The second classification-strength pair reverses the first pair's detection and corner pattern, so these counts do not provide a repeated reason to prioritise gradient surgery. The completed frozen-batch diagnostic records classification, box and corner gradient norms and cosine similarities, including their shared-parameter components. The one-to-one branch receives detached shared features, so its head gradients remain distinct from gradients reaching the common feature extractor. Four local graphs do not establish a historical cause or justify adding gradient surgery.

Hosang, Benenson and Schiele train a network to rescore neighbouring detections jointly, with score-ordered evaluation matching producing positive and negative labels [39]. Their method makes uniqueness depend on the competing outputs, while changing a pointwise classification weight leaves each fixed target unchanged. This distinction motivates inspecting assignment and duplicate relationships before adding another loss. Their learned suppression network is not implemented here. With fixed boxes that remain above the score cutoff, changing score order cannot make two boxes suppress each other when their mutual IoU stays below the suppression threshold. The existing corner rule adds a modest identity cue, but prediction agreement alone cannot establish hidden-corner truth or justify removing a separate partial front.

Weighted Boxes Fusion combines overlapping boxes through confidence-weighted coordinates and revised scores [40]. Its standard equal-weight two-input rule halves the confidence of a box supported by only one input. A later fixed confidence cutoff can therefore remove single-head recoveries independently of coordinate averaging. Its clusters may also contain multiple boxes from one input, so cluster size is not necessarily agreement between distinct heads. The present head comparison separates score-ordered selection, additional detections and box geometry instead of attributing their combined effects to fusion alone. Shared features and common training mean that agreement between these two heads is not independent probability evidence.

Gidaris and Komodakis refine retained detections through nearby boxes voting for their coordinates while retaining the selected score [41]. The paired equal average tested here is a narrower adaptation, with one partner from the other head, unchanged one-to-one confidence and no corner averaging. It is not a reproduction of their full detector or of Weighted Boxes Fusion. Its two losses show why a high-overlap partner still requires scrutiny: each useful box is averaged with an unmatched box. Both union rules recover fronts at the cost of more extras, while this geometry-only rule offers no detection benefit. The completed fusion comparison therefore supports keeping additional output machinery separate from the next loss experiment.

For local refinement, comparing training and development errors can guide perturbations, following PoseFix's use of measured error patterns [7]. When new captures become available, reserve a separate capture group for evaluation and include varied partial fronts. An independent refiner comparison should exclude those test photographs from the detector's complete training history, including its starting checkpoint.

## 9 Conclusions

The method combines reviewed-label fine-tuning and averaged original and reflected corners. Against the supplied model on 20 photographs with 654 reviewed fronts, misses fall from 34 to 18 and extras from 61 to 51. Five-pixel successes rise from 555 to 569 of 583, and ten-pixel successes from 577 to 583. Duplicates remain at five.

None of three learned local corner models exceeds the method. Coordinate correction lowers mean error but reduces five-pixel success. Quality Focal Loss recovers six fronts over its paired control but adds 34 extras, with almost unchanged AP50.

Changing training labels on 137 photographs gives 32 fewer misses, 34 fewer extras and 31 more five-pixel successes under the reviewed reference. Duplicates increase, and older references favour supplied-label training. Corner agreement removes six extras from the earlier reviewed-label model and four to seven from each of four later checkpoints, preserving matches and corners. Crops add little benefit, and the alternative prediction head reduces extras but loses partial fronts.

Branch weighting repeatedly reduces duplicates but has mixed effects on misses and corner precision. Intensity changes, repulsion and stronger classification give no repeated joint benefit. Overwide boxes remain a limitation. Quality Focal Loss plus additional suppression improves all three detection counts over unchanged native output under both reviewed references, with four gains and two losses. The alternative head reduces extras further while changing the missed fronts. Its assignment and training-batch diagnostics support testing a narrower background-loss change while tracking useful unassigned detections. Head unions recover five additional fronts but add seventeen other extras. Paired box averaging loses two matches. These findings favour a controlled training comparison while retaining simple inference and the named reference-sensitive results.

## 10 References

[1] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You only look once: Unified, real-time object detection,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 779–788, doi: 10.1109/CVPR.2016.91.

[2] Ultralytics, “Ultralytics YOLO26,” Ultralytics Docs. Accessed: Nov. 28, 2026. [Online]. Available: https://docs.ultralytics.com/models/yolo26/

[3] U. Tkachenko, A. Thyagarajan, and J. Mueller, “ObjectLab: Automated diagnosis of mislabeled images in object detection data,” in ICML Workshop on Data-centric Machine Learning Research, 2023. [Online]. Available: https://arxiv.org/abs/2309.00832

[4] J. Murrugarra-Llerena and C. R. Jung, “Noise-aware evaluation of object detectors,” in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2025, pp. 9322–9331, doi: 10.1109/WACV61041.2025.00903.

[5] D. Bolya, S. Foley, J. Hays, and J. Hoffman, “TIDE: A general toolbox for identifying object detection errors,” in Computer Vision – ECCV 2020, Lecture Notes in Computer Science, vol. 12348. Springer, 2020, pp. 558–573, doi: 10.1007/978-3-030-58580-8_33.

[6] B. Xiao, H. Wu, and Y. Wei, “Simple baselines for human pose estimation and tracking,” in Computer Vision – ECCV 2018, Lecture Notes in Computer Science, vol. 11210. Springer, 2018, pp. 472–487, doi: 10.1007/978-3-030-01231-1_29.

[7] G. Moon, J. Y. Chang, and K. M. Lee, “PoseFix: Model-agnostic general human pose refinement network,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2019, pp. 7765–7773, doi: 10.1109/CVPR.2019.00796.

[8] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in Proc. 34th Int. Conf. Mach. Learn. (ICML), Proceedings of Machine Learning Research, vol. 70, 2017, pp. 1321–1330. [Online]. Available: https://proceedings.mlr.press/v70/guo17a.html

[9] I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in Proc. Int. Conf. Learning Representations (ICLR), 2019. [Online]. Available: https://arxiv.org/abs/1711.05101

[10] J. Li et al., “Human pose regression with residual log-likelihood estimation,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 11005–11014, doi: 10.1109/ICCV48922.2021.01084.

[11] D. Shanmugam, D. Blalock, G. Balakrishnan, and J. Guttag, “Better aggregation in test-time augmentation,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 1194–1203, doi: 10.1109/ICCV48922.2021.00125.

[12] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.

[13] J. Carreira, P. Agrawal, K. Fragkiadaki, and J. Malik, “Human pose estimation with iterative error feedback,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 4733–4742, doi: 10.1109/CVPR.2016.512.

[14] PyTorch Contributors, “SmoothL1Loss,” PyTorch Documentation, ver. 2.14. Accessed: Nov. 28, 2026. [Online]. Available: https://docs.pytorch.org/docs/2.14/generated/torch.nn.SmoothL1Loss.html

[15] X. Li et al., “Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection,” in Advances in Neural Information Processing Systems, vol. 33, 2020, pp. 21002–21012. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf

[16] PyTorch Contributors, “Reproducibility,” PyTorch Documentation, ver. 2.14. Accessed: Nov. 28, 2026. [Online]. Available: https://docs.pytorch.org/docs/2.14/notes/randomness.html

[17] H.-S. Fang, S. Xie, Y.-W. Tai, and C. Lu, “RMPE: Regional multi-person pose estimation,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 2334–2343. [Online]. Available: https://openaccess.thecvf.com/content_ICCV_2017/papers/Fang_RMPE_Regional_Multi-Person_ICCV_2017_paper.pdf

[18] M. Najibi, B. Singh, and L. S. Davis, “AutoFocus: Efficient multi-scale inference,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2019, pp. 9745–9755. [Online]. Available: https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf

[19] A. Wang et al., “YOLOv10: Real-time end-to-end object detection,” in Advances in Neural Information Processing Systems, vol. 37, 2024, pp. 107984–108011, doi: 10.52202/079017-3429.

[20] N. Bodla, B. Singh, R. Chellappa, and L. S. Davis, “Soft-NMS — Improving object detection with one line of code,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 5562–5570, doi: 10.1109/ICCV.2017.593.

[21] B. Jiang, R. Luo, J. Mao, T. Xiao, and Y. Jiang, “Acquisition of localization confidence for accurate object detection,” in Computer Vision – ECCV 2018, Lecture Notes in Computer Science, vol. 11218. Springer, 2018, pp. 816–832, doi: 10.1007/978-3-030-01264-9_48.

[22] J. Wang, C. Xu, W. Yang, and L. Yu, “A normalized Gaussian Wasserstein distance for tiny object detection,” arXiv:2110.13389v2, 2022, doi: 10.48550/arXiv.2110.13389.

[23] X. Bouthillier et al., “Accounting for variance in machine learning benchmarks,” in Proceedings of Machine Learning and Systems, vol. 3, 2021, pp. 747–769. [Online]. Available: https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf

[24] D. Hoiem, Y. Chodpathumwan, and Q. Dai, “Diagnosing error in object detectors,” in Computer Vision – ECCV 2012, Lecture Notes in Computer Science, vol. 7574, 2012, pp. 340–353, doi: 10.1007/978-3-642-33712-3_25.

[25] World Wide Web Consortium, “MathML version of the relative luminance definition,” Web Accessibility Initiative. Accessed: Nov. 29, 2026. [Online]. Available: https://www.w3.org/WAI/WCAG21/Understanding/relative-luminance.html

[26] C. Michaelis et al., “Benchmarking robustness in object detection: Autonomous driving when winter is coming,” arXiv:1907.07484v2, 2020, doi: 10.48550/arXiv.1907.07484.

[27] W. Liu, G. Ren, R. Yu, S. Guo, J. Zhu, and L. Zhang, “Image-adaptive YOLO for object detection in adverse weather conditions,” in Proc. AAAI Conf. Artificial Intelligence, vol. 36, no. 2, 2022, pp. 1792–1800, doi: 10.1609/aaai.v36i2.20072.

[28] S. Zhang, L. Wen, X. Bian, Z. Lei, and S. Z. Li, “Occlusion-aware R-CNN: Detecting pedestrians in a crowd,” in Computer Vision – ECCV 2018, Lecture Notes in Computer Science, vol. 11207, 2018, pp. 657–674, doi: 10.1007/978-3-030-01219-9_39.

[29] T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, and S. Belongie, “Feature pyramid networks for object detection,” in Proc. IEEE CVPR, 2017, pp. 936–944, doi: 10.1109/CVPR.2017.106.

[30] B. Singh and L. S. Davis, “An analysis of scale invariance in object detection – SNIP,” in Proc. IEEE/CVF CVPR, 2018, pp. 3578–3587, doi: 10.1109/CVPR.2018.00377.

[31] X. Wang, T. Xiao, Y. Jiang, S. Shao, J. Sun, and C. Shen, “Repulsion loss: Detecting pedestrians in a crowd,” in Proc. IEEE/CVF CVPR, 2018, pp. 7774–7783, doi: 10.1109/CVPR.2018.00811.

[32] A. Kalra, G. Stoppi, B. Brown, R. Agarwal, and A. Kadambi, “Towards rotation invariance in object detection,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 3530–3540. [Online]. Available: https://openaccess.thecvf.com/content/ICCV2021/papers/Kalra_Towards_Rotation_Invariance_in_Object_Detection_ICCV_2021_paper.pdf

[33] X. Guo, Y. Li, and H. Ling, “LIME: Low-light image enhancement via illumination map estimation,” IEEE Trans. Image Process., vol. 26, no. 2, pp. 982–993, 2017, doi: 10.1109/TIP.2016.2639450.

[34] C. Guo, C. Li, J. Guo, C. C. Loy, J. Hou, S. Kwong, and R. Cong, “Zero-reference deep curve estimation for low-light image enhancement,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2020, pp. 1780–1789. [Online]. Available: https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf

[35] C. Feng, Y. Zhong, Y. Gao, M. R. Scott, and W. Huang, “TOOD: Task-aligned one-stage object detection,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 3510–3519, doi: 10.1109/ICCV48922.2021.00349.

[36] H. Zhang, Y. Wang, F. Dayoub, and N. Sünderhauf, “VarifocalNet: An IoU-aware dense object detector,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2021, pp. 8514–8523. [Online]. Available: https://openaccess.thecvf.com/content/CVPR2021/html/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.html

[37] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, “Focal loss for dense object detection,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 2980–2988. [Online]. Available: https://openaccess.thecvf.com/content_iccv_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html

[38] T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, and C. Finn, “Gradient surgery for multi-task learning,” in Advances in Neural Information Processing Systems, vol. 33, 2020, pp. 5824–5836. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf

[39] J. Hosang, R. Benenson, and B. Schiele, “Learning non-maximum suppression,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2017, pp. 4507–4515. [Online]. Available: https://openaccess.thecvf.com/content_cvpr_2017/html/Hosang_Learning_Non-Maximum_Suppression_CVPR_2017_paper.html

[40] R. Solovyev, W. Wang, and T. Gabruseva, “Weighted boxes fusion: Ensembling boxes from different object detection models,” Image Vis. Comput., vol. 107, Art. no. 104117, 2021, doi: 10.1016/j.imavis.2021.104117.

[41] S. Gidaris and N. Komodakis, “Object detection via a multi-region and semantic segmentation-aware CNN model,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2015, pp. 1134–1142. [Online]. Available: https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Gidaris_Object_Detection_via_ICCV_2015_paper.html

## 11 Appendices

### 11.1 Sensitivity to the annotation reference

All three references describe the same 20 photographs. Supplied labels contain 664 fronts, earlier fixed labels 666, and reviewed labels 654. Table 28 gives complete-pair counts.

Table 28. Effect of changing the scoring reference while keeping predictions fixed. Each arrow shows the supplied model followed by the proposed method. Corner-success denominators are the complete-pair counts in the first column.

| Annotation reference | Misses | Extra predictions | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: |
| Supplied, 584 pairs | 39 → 46 | 56 → 69 | 521 → 514 | 568 → 565 |
| Earlier fixed, 584 pairs | 26 → 34 | 41 → 55 | 534 → 525 | 580 → 574 |
| Reviewed, 583 pairs | 34 → 18 | 61 → 51 | 555 → 569 | 577 → 583 |

The proposed method loses seven five-pixel successes under supplied labels and nine under earlier fixed labels, but gains 14 under reviewed labels. Changes to included fronts, boxes and corners affect both matching and coordinate error. This table measures sensitivity to the evaluation reference. Section 7.4 separately examines changing training labels.

### 11.2 Training and coordinate settings

The common inference rerun used Python 3.12.14, PyTorch 2.9.0+cpu, and Ultralytics 8.4.182.

The later reviewed-label trace and crop comparisons used PyTorch 2.10.0+cpu, the same Ultralytics version and 32-bit inference. All four references preserve the archived L4 matched-front, corner-availability and five- and ten-pixel outcomes. One reviewed-reference extra becomes a duplicate, giving 14 instead of 13 duplicates. The corner rule removes six outputs in either runtime, leaving 44 extras and respectively 12 or 11 duplicates.

The fixed windows span x = 0–768 and x = 512–1280 over the full 720-pixel height, retaining 256 pixels of overlap. Inputs of 768 and 1280 give scale factors of 1 and 5/3. Corners outside a crop before native clipping become unavailable. Cropping changes context and candidate exposure. Enlargement adds interpolation and candidate locations using the same photograph.

Targeted crops enclose connected output groups with box IoU above 0.60. The requested square side is the greater of 256 pixels and three times the group's larger dimension, bounded by the photograph. The smaller-padding comparison replaces the factor of three with 1.2. Its 256-pixel minimum leaves six of nine windows unchanged. Input size is 768. Exactly one local output must overlap either original box by IoU at least 0.50, overlap both by that amount and place both corresponding corners within five pixels of each original estimate. All four artificial boundaries use the one-pixel exclusion rule.

The classification-loss pair used one NVIDIA A100-SXM4-40GB and the training-label pair one NVIDIA L4. Both used Python 3.13.16, PyTorch 2.14.1+cu130 and Ultralytics 8.4.182, with matched runtimes within each pair [16]. Mixed-precision training was disabled, as was TensorFloat32 for classification inference.

The adapted detector uses AdamW with learning rate 0.0001, final factor 0.01, weight decay 0.0005 and three warmup epochs. Augmentation uses rotations up to five degrees, translation 0.05, scale 0.15 and horizontal reflection probability 0.50. Mosaic, mixup, vertical reflection, shear and perspective are disabled. Gradient accumulation combines 1080 batches into 80 updates. Supplied 664-front labels monitor training, with reviewed references used for final evaluation.

Both branch-weight pairs use an NVIDIA Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130 and Ultralytics 8.4.182 with 32-bit training and inference. Each arm uses 137 reviewed training photographs, 4110 image presentations, 1050 batches and 78 optimizer updates over 30 epochs. The first pair uses seed 46 and the second seed 47. All four start from the same supplied checkpoint and use the final epoch. Initial states, consumed augmented tensors and optimizer step indices agree within each pair. The new seed changes photograph order and augmented inputs. Supplied 664-front labels monitor training, and the corrected 658-front reference is primary for the final comparison.

The classification-strength pairs use an NVIDIA L4 for seed 46 and an NVIDIA Tesla T4 for seed 47, with Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0 and Ultralytics 8.4.182. Each arm uses 137 reviewed training photographs with 3784 fronts, 4110 presentations, 1050 batches and 78 optimizer updates over 30 epochs. All four start from the same parameter state. Photograph-order and consumed-input hashes agree for all thirty epochs within each pair, while the new seed changes those sequences. Mixed precision is disabled, and inference uses 32-bit values. Only the classification coefficient differs numerically within a pair. Hardware and seed vary together between pairs, so the comparison tests transfer of the treatment direction without isolating either source of variation. The earlier classification-loss experiment used 142 photographs, so its outcomes are not a paired comparison with these models.

The frozen assignment diagnostic used Python 3.13.18, PyTorch 2.14.1+cpu, torchvision 0.29.1+cpu and Ultralytics 8.4.182. Both unfused checkpoints ran in 32-bit evaluation mode, with forty original-image forwards, no backward passes and no optimizer updates.

Both heatmap models use an NVIDIA Tesla T4, batch size 32 and AdamW with learning rate 0.0001, weight decay 0.0001 and cosine decay to 0.000001 over 30 epochs. Each receives 3815 crops per epoch, totalling 114450 presentations. Colour augmentation is disabled. Hint and training-only position-noise standard deviations are eight and four canvas pixels. Target standard deviation is two heatmap cells, spaced four canvas pixels apart. Loss and decoding exclude padding.

If a heatmap yields no valid point inside the crop, the corner is unavailable. Coordinate correction updates only usable initial points.

The correction model uses an NVIDIA L4, the same optimizer, schedule, batch size and epoch budget, and no hint noise. Its 7204 eligible endpoints produce 114270 presentations and 3600 updates. Eight known corners lack usable initial estimates and are excluded. Nonfinite corrections and out-of-image points become unavailable. Training uses PyTorch 2.14.1+cu130, and selected CPU replay uses PyTorch 2.9.0+cpu.

### 11.3 Training-label results under all references

Table 29 holds each evaluation reference fixed and compares supplied-label training with reviewed-label training. Both models use two-view averaging. All three rows rescore the same 20 photographs, providing three reference-sensitive comparisons.

Table 29. Training-label intervention under all three evaluation references. The first column gives the complete-pair denominator for both corner columns.

| Evaluation reference | Misses | Extra predictions | Within 5 pixels | Within 10 pixels |
| --- | ---: | ---: | ---: | ---: |
| Supplied, 584 pairs | 34 → 50 | 62 → 76 | 531 → 513 | 572 → 566 |
| Earlier fixed, 584 pairs | 23 → 38 | 49 → 62 | 544 → 523 | 584 → 575 |
| Reviewed, 583 pairs | 47 → 15 | 85 → 51 | 541 → 572 | 566 → 583 |

# Cassette Front Detection and Corner Localization

Final Year Project I Report

Department of Electronic Engineering

## 1 Abstract

This project investigates tissue cassette front detection and localization of two lower corners in camera images. Closely arranged cassettes, rack boundaries and gripper occlusion create missed fronts, duplicate detections and inaccurate visible-front boxes. The primary objective is to reduce missed fronts, duplicate extras and other unmatched outputs through a simple full-image recognition method. Corner precision is a secondary measurement.

The implemented method combines annotation review, fine-tuning of a supplied pose-estimation model and optional averaging of original and reflected corner estimates. On 20 development photographs with 654 reviewed fronts, the adapted method reduces misses from 34 to 18 and total extras from 61 to 51 relative to the unchanged supplied model. Duplicates remain at five. Both corners lie within five pixels for 569 of 583 complete pairs, compared with 555 for the supplied model.

Controlled comparisons show that reviewed training labels improve agreement with reviewed evaluation labels, while older references favour supplied-label training. Quality Focal Loss recovers six partial fronts but also adds 34 extras. Under the corrected 658-front reference, its one-to-one head with IoU 0.50 suppression gives 21 misses, one duplicate and 27 other extras. Most remaining misses are confidence-limited, and some valid detections receive background assignments in the diagnostic. Combining the heads reduces misses while increasing extras, and paired box averaging loses two matches. The findings support explicit partial-front annotations, separate detection-error measurements and controlled confidence-learning changes while retaining simple inference.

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
<!-- DOCX_TOC_END -->

## 3 Introduction

### 3.1 Problem and aim

The recognition software receives a camera image and returns a rectangle, an object-confidence score and up to two accepted lower-corner coordinates for each reported cassette front. These image coordinates describe the front's lower edge and support subsequent robotic localization. The camera moves with the robotic arm. Camera-to-robot mapping and arm control lie outside this recognition study.

Cassettes are closely arranged in a rack. A neighbouring cassette, gripper or image boundary may hide part of a front. Rack edges and cassette rims can resemble the required boundaries. A reliable system must distinguish an identifiable partial front from background, avoid reporting the same front twice and locate only those physical corners supported by the image. Figure 1 illustrates the target definition.

![A cassette front and its two lower corners](figures-r57/figure-1-target.png)

Figure 1. Camera image and enlarged cassette front. The rectangle encloses the visible front material and the points mark its actual lower corners. The rack and neighbouring objects provide context. A corner is unavailable when its position cannot be identified reliably.

The project starts from supplied photographs, annotations and a trained pose-estimation model. It asks whether annotation review and focused changes to training or output selection improve recognition over that unchanged model. Missed fronts, duplicate extras and other extras are the primary outcomes. Corner availability and pixel accuracy are measured separately, so a high complete-corner score cannot conceal missed partial fronts.

The implemented method retains full-image inference. Reviewed-label fine-tuning adapts the supplied detector, and a reflected view optionally refines its corners. Controlled comparisons then examine the training labels, classification objective, prediction head and suppression rule. These comparisons identify useful changes and explain why apparently attractive additions, including head fusion, can introduce new errors.

### 3.2 Research basis

Redmon et al. introduced You Only Look Once, or YOLO, which predicts object rectangles and class scores from a complete image through one neural network [1]. The supplied model belongs to the later YOLO26 family, whose pose variant also predicts specified landmarks [2]. The cassette task uses one object category and two landmarks per front.

Annotation quality is part of the method. ObjectLab uses prediction-label disagreements to identify possible missing or misplaced boxes [3]. Its principle supports directing manual review toward suspicious regions, while the photograph determines whether an amendment is justified. Murrugarra-Llerena and Jung show that uncertain box boundaries affect measured detector performance, especially for small objects and strict overlap requirements [4]. This motivates retaining the distinction between changing training labels and rescoring against a different reference.

TIDE separates detection error types instead of relying on a single summary score [5]. The present evaluation follows that diagnostic principle with fixed-threshold counts of missed fronts, duplicates and other extras. It does not reproduce TIDE's full average-precision analysis. For this application, distinguishing a missed cassette from an additional report of the same cassette is more informative than treating both changes as an unexplained score difference.

Quality Focal Loss learns a joint class and localization-quality score with a continuous target, adjusting learning according to the prediction-target difference [6]. It provides an alternative to the supplied trainer's standard classification term. YOLOv10 combines one-to-many supervision with a one-to-one inference head, an output branch of the network [7]. This motivates examining the supplied model's two heads before adding another network. Their names describe training and selection procedures, rather than guaranteeing unique or accurate outputs.

## 4 Background

### 4.1 Detection measurements

An annotation contains an axis-aligned front rectangle and up to two known lower corners. Coordinates and errors are measured in the original 1280 by 720 image, with x increasing to the right and y downwards. A prediction can locate a corner accurately while placing the rectangle poorly, so detection and corner localization require different measurements.

Intersection over union (IoU) measures the overlap between a predicted box B and reference box G. Equation (1) divides their shared area by their combined area, counted once:

$$
\operatorname{IoU}(B,G)=\frac{|B\cap G|}{|B\cup G|}. \tag{1}
$$

Predictions are processed from highest to lowest object confidence. Each is matched to the remaining reference with greatest IoU, provided IoU is at least 0.50. Every reference can receive at most one prediction. A missed front has no matched prediction. An extra prediction has no matched reference. A duplicate extra overlaps an already matched reference by at least 0.50, while an other extra does not. Total extras equal duplicate extras plus other extras. A misplaced box can therefore cause both a miss and an extra.

Precision is the matched-front count divided by all predictions. Recall is the matched-front count divided by all reference fronts. The main decision nevertheless uses the three separate error counts, because one precision-recall pair does not distinguish duplicates from other extras. A joint detection improvement reduces at least one primary count without increasing another. Opposing changes are reported as trade-offs without assigning an arbitrary exchange rate.

Non-maximum suppression (NMS) compares predictions with each other and removes lower-scoring boxes that overlap a retained prediction too strongly. Evaluation instead compares predictions with annotations. Two boxes can both qualify against the same front while overlapping each other too little to trigger NMS. This explains why duplicates can survive a correctly implemented suppression rule.

### 4.2 Corner measurements

Equation (2) measures the distance between a predicted corner p and its annotated position g in pixels. Subscripts L and R identify the lower-left and lower-right corners. Testing the larger error requires both ends of the lower edge to lie within tolerance epsilon:

$$
e_k=\sqrt{(p_{x,k}-g_{x,k})^2+(p_{y,k}-g_{y,k})^2},\qquad \max(e_L,e_R)\leq\epsilon. \tag{2}
$$

Results use five- and ten-pixel tolerances. A predicted corner is accepted when its coordinate is finite, lies inside the image and has a score of at least 0.50. A successful complete pair requires a matched box and two accepted corners within tolerance. All reference fronts with two known corners remain in the denominator, including missed fronts. Partial fronts still contribute to detection evaluation and to measurements of any known individual corner.

Annotation availability records whether a physical corner can be identified in the photograph. Predicted confidence controls whether a point is accepted. Guo et al. show that classification confidence can differ from observed correctness [8]. Their study does not calibrate this model's corner scores. Here, measured pixel error determines localization accuracy. Neither an accepted score nor agreement between predictions establishes the position of an unobservable corner.

## 5 Methodology and Implementation

### 5.1 Data and annotation definition

Table 1 summarises the data used in the main benchmark and later detection analysis. Whole photographs retain their training or evaluation membership. The expanded training set includes thirteen images without annotated fronts, while the evaluation set includes three. These images allow responses to background to be measured alongside crowded cassette scenes.

Table 1. Image and annotation counts. The two evaluation references describe the same twenty photographs, not independent evaluation sets.

| Set | Photographs | Annotated fronts | Known corners |
| --- | ---: | ---: | ---: |
| Supplied training data | 137 | 3772 | 6839 |
| Reviewed and expanded training data | 142 | 3999 | 7259 |
| Reviewed evaluation reference | 20 | 654 | 1220 |
| Corrected extended evaluation reference | 20 | 658 | 1223 |

The target is the cassette's visible front material, including its own rim or tab. Visible material determines the outer box extent. Rack or gripper boundaries do not define the target. However, an axis-aligned rectangle around a partly occluded front can contain some occluder pixels, particularly when the occlusion boundary slopes. This is a consequence of the rectangular representation rather than a reason to enlarge the box around neighbouring material.

The two points mark the actual lower corners. An identifiable partial front receives a box even when neither corner is visible. An unavailable corner has no coordinate target during training. The review corrected omitted fronts, repeated entries and inaccurate boxes or points by checking the original photographs with prediction overlays. The reviewed 142-image training set contains 3397 fronts with two known corners, 465 with one and 137 with neither.

The 654-front evaluation reference contains 583 complete fronts, 54 with one known corner and seventeen with neither. A focused inclusion review subsequently restored four identifiable partial fronts and retained three other regions as unannotated because they could not be assigned confidently to separate fronts. A later correction tightened one front's right box edge without changing its known corner. The resulting 658-front reference contains 583 complete fronts, 57 with one corner and eighteen with neither.

The main benchmark retains its original 654-front reference. The later head, suppression and fusion analyses use the corrected 658-front reference. Supplied labels with 664 fronts and an earlier fixed version with 666 fronts provide alternative scoring references for the same photographs. Their adverse comparisons are retained in Appendix 11.2 rather than treating the reviewed reference as the only possible measurement.

### 5.2 Recognition method

The unchanged supplied YOLO26s-Pose checkpoint, saved after epoch 173, is the main benchmark and the starting point for fine-tuning. The adapted detector trains for thirty epochs on the 142 reviewed photographs, using seed 46, input size 1280, batches of four and AdamW, which separates weight decay from the adaptive gradient update [9]. Native box and pose objectives are retained, and the final epoch supplies the evaluated model. Appendix 11.1 gives the reproduction settings. This detector, with optional reflected-corner averaging, is the method benchmarked in Section 7.1. The QFL one-to-one recipe in Section 7.3 is a separate reference for later experiments.

The full-image method predicts boxes and corners in the original photograph. An optional second pass processes its horizontal reflection. Simple Baselines averages original and reflected heatmaps before locating landmarks [10]. This implementation instead averages associated corner coordinates. A classification study shows that test-time aggregation can improve overall accuracy while worsening individual predictions [11]. Reflection is therefore compared against the same adapted detector without averaging.

Equation (3) maps reflected coordinates back to the original image of width W and averages each associated corner with its original-view estimate:

$$
\widetilde{x}=W-x',\quad \widetilde{y}=y',\qquad \mathbf p_k^{\mathrm{final}}=\frac{\mathbf p_k^{\mathrm{original}}+\widetilde{\mathbf p}_k}{2}. \tag{3}
$$

This mapping follows the detector's continuous coordinate convention. Reflected box edges are reversed and the left and right corner slots are exchanged. Two detections are associated only when each is the other's greatest-overlap partner and their box IoU is at least 0.50. Averaging is applied when both views provide two accepted corners. Otherwise, the original coordinates are retained. Original-view boxes and confidence scores define the output detections, so this operation refines corners without adding or removing fronts.

The common benchmark uses object confidence strictly above 0.25, corner confidence at least 0.50 and matching IoU at least 0.50. Native NMS removes prediction overlaps above 0.70 and retains at most 300 outputs per image. A second pass applies the same suppression threshold after boxes are clipped to the image. A clipped zero-area box counts as an extra. The supplied and adapted models are evaluated on the same photographs in the same numerical environment.

### 5.3 Controlled training comparisons

Controlled pairs distinguish changes to the learning objective from changes to the annotations. Both arms in each pair share the initializer, seed, photograph order, consumed augmentations, optimizer settings, training budget and final-epoch selection. A label comparison uses the same 137 supplied photographs, excluding the five supplementary images. The supplied labels contain 3772 fronts and the reviewed labels 3784. Only those training labels change between its two arms.

The classification comparison instead uses the same 142 photographs and 3999 fronts in both arms. Its candidate applies Quality Focal Loss to the native continuous classification targets. With predicted probability p and target q held fixed when calculating gradients, Equation (4) multiplies binary cross-entropy by the squared prediction-target difference:

$$
\mathcal L_{\mathrm{QFL}}(p,q)=-|p-q|^2\left[q\log p+(1-q)\log(1-p)\right]. \tag{4}
$$

The modulation remains differentiable. Native assignment, normalization and geometry terms are retained. The intervention changes both the relative weighting of examples and classification strength relative to the other objectives. It is a QFL-style classification adaptation, rather than a reproduction of the complete Generalized Focal Loss detector [6].

TOOD relates classification supervision to box-localization quality [12]. The inspected native pose trainer extends this principle using box overlap and agreement at available corners. Unknown corners are omitted, and fronts without known corners use box quality alone. Assignment selects candidate predictions to learn from an annotated front. Selected candidates are called foreground and the others background. A foreground quality target need not equal one. One-to-many can assign several candidates to a front, while one-to-one retains at most one final positive per front. These assignments require annotations and provide training supervision or diagnosis, not inference-time truth.

Two additional paired studies test broad training changes: holding the native branch weights constant instead of allowing their scheduled decay, and increasing the native classification coefficient from 0.5 to 1.0. Each uses two seeds with matched conditions within a pair. These studies assess whether a simple allocation of existing learning signals produces a repeatable detection benefit. Their decision-relevant findings are summarised in Section 7.6.

### 5.4 Output comparisons and error diagnosis

Fixed-model comparisons evaluate the existing heads and suppression rules before adding model complexity. The one-to-many path includes native NMS. The one-to-one path selects its highest-scoring candidates, with a cap of 300, before any stated additional suppression. Both use the same strict confidence cutoff above 0.25. Additional IoU 0.50 suppression removes a box only when its overlap with a retained prediction is greater than 0.50. Each surviving output set is freshly matched to the reference.

Head fusion separates selection from coordinate refinement. A score-ordered union pools both already filtered heads and applies the same suppression rule. A one-to-one-priority union retains every one-to-one output and adds a one-to-many box only when its IoU with all retained boxes is at most 0.50. A paired box average forms cross-head pairs by descending mutual IoU above 0.50, using each prediction at most once. It averages only box coordinates, retains one-to-one scores and corners, and adds no unpaired one-to-many boxes or further suppression.

Weighted Boxes Fusion combines confidence-weighted coordinates with revised confidence scores [13]. Box voting provides a different precedent by refining selected coordinates using neighbouring predictions while retaining the selected score [14]. The paired equal average here is an explicit narrower adaptation. It avoids attributing a confidence-rescaling effect to geometry alone. All three fusion rules were fixed before scoring, and no annotation or native assignment label selects their runtime outputs.

Error diagnosis traces eligible raw boxes through confidence filtering and suppression. It also compares native foreground assignments and quality targets with final evaluation categories. The two categories answer different questions: training assignment determines supervision, while evaluation matching determines whether a returned box represents a reference front. A short frozen training-batch diagnostic measures a proposed background-loss change without updating parameters. Its gradients are interpreted as local learning signals, separately from the trained recognition results.

## 6 Simulation Results

This numerical check concerns the local heatmap refiners later rejected in Section 7.1. A heatmap represents a corner by a peak on a two-dimensional grid within a cropped front. A 64 by 64 heatmap on a 256 by 256 canvas places grid locations four canvas pixels apart. Ideal Gaussian peaks centred on the reference corners pass through the same crop and decoder as the local models. The decoder selects the strongest valid response, adjusts it by a quarter cell toward stronger neighbouring responses and maps it back using the actual resize scales.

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

Relative to the supplied model, the averaged method reduces misses by sixteen and total extras from 61 to 51. Precision increases from 91.04% to 92.58%, and recall from 94.80% to 97.25%. Five-pixel complete-pair success rises from 95.20% to 97.60%. Averaging alone adds three five-pixel successes and one ten-pixel success over the adapted single-view detector.

The adapted method detects all 583 complete fronts. Detection among the 71 fronts with fewer than two known corners rises from forty to 53, leaving eighteen partial fronts missed. Complete-pair success therefore does not describe the remaining detection problem. The method returns no detections on the three evaluation photographs without annotated fronts.

Three learned local refiners do not exceed this simple averaging result. The image-only heatmap model, image-and-initial-corner heatmap model and coordinate-correction model achieve respectively 547, 558 and 564 five-pixel complete-pair successes, compared with 566 before refinement and 569 after averaging. Coordinate correction slightly improves mean maximum-corner error while reducing the number within five pixels. This shows why mean error and threshold success must be interpreted together. The local refiners are not selected.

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

The QFL pair's original-view AP50 changes from 0.983865 to 0.983953. This measure integrates ranking over thresholds using a preset low-score floor, whereas the primary counts describe the actual operating point. Its small change does not explain away the additional detections or extras. QFL also loses one ten-pixel complete-pair success, although corner precision is secondary to the detection objective.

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

This one-to-one recipe is the simple reference for subsequent focused experiments because it substantially reduces extras. It is not an unconditional winner over every alternative. Its fifty duplicates before suppression also show that a one-to-one training branch does not guarantee duplicate-free output after finite training. None of the selected pools reaches the 300-output cap, so the cap does not explain these observed differences.

### 7.4 Remaining partial fronts and extras

The filtered QFL one-to-one output misses 21 fronts: eighteen have an eligible raw box below the confidence cutoff, two lack a raw box reaching reference IoU 0.50, and one loses its eligible prediction through suppression. Sixteen misses have one known corner and five have neither. All complete fronts remain detected.

Every confidence-limited front has a native assigned positive whose quality target exceeds both 0.25 and its current score. However, four of those assigned positive boxes fail the evaluation overlap requirement, even though another eligible raw box exists. Available supervision and available geometry therefore do not establish that the same candidate is both well placed and sufficiently scored.

Among the 27 other extras, three are native foreground and 24 background. Among the 637 valid matches, eighteen are also native background. These assignments are reconstructed using reference labels. They diagnose the assignment and learning objective and cannot serve as an automatic runtime rule for removing detections. The remaining duplicate is foreground and has a positive quality target. Its higher-scoring competitor is background, and their mutual IoU of 0.4416 is too low for the 0.50 suppression rule. If the current winner is removed, the former duplicate can become the valid match.

The three foreground other extras belong to one-corner targets. Their boxes have reference IoUs of 0.4016, 0.4800 and 0.4935, although their native targets remain above the confidence cutoff. The native quality combines box and known-corner agreement, so a well-localized endpoint can coexist with an insufficient front rectangle. This points to confidence and visible extent as related but distinct problems.

A fixed background-only half mixture of BCE and QFL increases downward score pressure on 23 of the 24 background other extras, but also on twelve useful background matches. A completed four-graph training-batch diagnostic confirms that restricting this change to one-to-one materially changes its classification gradient and adds no direct gradient through detached shared features. It performs no optimizer updates. The saved scalar derivatives and gradient arithmetic support a narrower learning hypothesis, while the useful background matches show why improvement still requires a controlled training result.

### 7.5 Combining the prediction heads

The two QFL heads share 633 detected fronts under the corrected reference. Six fronts are detected only by one-to-many and four only by one-to-one. This complementarity motivates fusion, but combining useful coverage also combines errors. Table 5 tests the three fixed fusion rules against the one-to-one reference.

Table 5. Cached head-fusion comparison on the corrected 658-front reference. Every final output set is freshly matched. Other extras exclude duplicates.

| Output rule | Misses | Duplicate extras | Other extras |
| --- | ---: | ---: | ---: |
| One-to-one reference | 21 | 1 | 27 |
| Score-ordered union | 16 | 1 | 44 |
| One-to-one-priority union | 16 | 2 | 44 |
| Paired box average | 23 | 1 | 29 |

Both unions give five net fewer misses and seventeen more other extras. The score-ordered union gains six fronts but loses one previously detected one-to-one front, including a recovery from the original QFL comparison. In that case, an inaccurate one-to-many box has higher confidence and sufficient overlap to suppress the useful box. The priority union empirically preserves all 637 baseline matched fronts and gains five, but adds one duplicate.

The paired average loses two fronts without recovering another. Both failed pairs combine a valid one-to-one box with a one-to-many other extra. Their averaged boxes cross below reference IoU 0.50. In one case, the one-to-many head contains a different valid box for the front, but the maximum-overlap association chooses the extra instead. Strong agreement between two predictions does not necessarily identify the best partner for the actual front.

A fixed follow-up requiring accepted-corner agreement before pairing prevents one of these losses, but still returns 22 misses, one duplicate and 28 other extras, with no recovered front.

The combined prepared input pools support at most 643 matches, leaving fifteen misses even with reference-guided selection. This is a diagnostic bound, not an executable rule with access to unseen annotations. Both unions reach 642 matches, so rejection of unwanted outputs is a substantial part of the unresolved fusion problem. All three candidates preserve the eighteen useful background-matched front identities, but none improves all three primary counts together. The older reviewed reference gives the same directions. No fused recipe is selected.

### 7.6 Other tested changes

The remaining experiments help justify the simple full-image method. Overlapping crops at original scale recover one front but lose two ten-pixel complete-pair successes. Enlarging the crops retains that net recovery while increasing total extras from fifty to 106. Targeted crop confirmation removes fewer extras than a cheaper corner-agreement rule. These findings do not support adding a crop stage.

A fixed corner-agreement rule removes an output only when its box and both accepted corners closely agree with a higher-scoring output. It removes six extras from the earlier reviewed-label checkpoint and seven from each model in the second classification-strength pair while preserving their matched fronts and measured corners. Its benefit is limited by unavailable or unaccepted corners, including the current remaining duplicate. A general requirement for two accepted corners would also reject legitimate partial fronts.

Global intensity changes and selective enhancement of darker regions provide no joint improvement across the tested checkpoints. A brighter or smoother image is therefore not accepted as a recognition improvement without detection evidence. The image statistics do not establish physical illumination, and original image values remain the default.

Under the corrected 658-front reference, holding branch weights constant reduces duplicates in both paired seeds, but the miss and precise-corner effects reverse. Doubling native classification strength also reverses its miss effect between seeds while leaving duplicate totals unchanged within each pair. These results favour a targeted diagnosis over another broad coefficient change. They do not establish that every related weighting method would fail.

## 8 Discussions

### 8.1 Contributions and interpretation

The project contributes an explicit visible-front annotation procedure, an adapted full-image recognition method and a controlled analysis of its remaining errors. The unchanged supplied model is evaluated on the same photographs and measurement rules. The single-view adapted control then isolates reflected-corner averaging, which adds three five-pixel successes without changing the detected fronts. This separates improvement from fine-tuning and improvement from the added inference step.

The detection-first analysis changes how candidate methods are judged. Complete-pair success remains useful for coordinate quality, but it excludes fronts without two known corners. All remaining misses of the current filtered one-to-one recipe are partial fronts. Reporting their detection coverage prevents a nearly complete corner score from being mistaken for nearly complete recognition.

Training labels and evaluation labels have different roles. The paired label experiment changes what the model learns while keeping each scoring reference fixed. The reference-sensitivity comparison changes only how saved predictions are scored. The fact that the ranking reverses under earlier annotations is evidence about the dependence on the target definition. The reviewed annotations are justified by visible front material, rather than by selecting the version that makes a model score best.

The QFL findings also separate learning from output selection. Changing classification loss recovers low-confidence fronts and increases extras. Additional suppression can reduce those extras, but may remove useful partial fronts. Selecting the one-to-one head reduces other extras further while changing the identities that are detected. These complete recipes should be compared under named references, with per-front gains and losses retained beside aggregate counts.

The fusion comparison illustrates why additional predictions and averaged geometry are not automatically beneficial. A higher-scoring extra can suppress a valid box, and the closest overlapping partner can be inaccurate. The heads share features and training, so their agreement is not independent probability evidence. The tested simple fusion rules reveal useful complementarity but do not offer a joint detection improvement. Keeping them out of the selected inference path follows the measured trade-off rather than a general objection to ensembles.

### 8.2 Evidence limits and further work

The twenty photographs have informed annotation and method development. Repeated scoring does not create independent evaluation data. Fronts within one photograph share viewpoint, lighting and occlusion. A later capture group is needed to estimate performance on new scenes. The study also does not quantify independent annotator agreement, so reference sensitivity remains a limitation of the recognition comparisons.

The classification-loss and training-label studies each use one paired seed. Branch weighting and classification strength each use two. Bouthillier et al. explain how matching randomized conditions within comparison pairs reduces avoidable benchmark variation [15]. Here, the paired order and consumed augmented inputs are checked. The classification-strength pairs also use different GPU models between seeds, with hardware matched within each pair, so their between-pair difference cannot be assigned solely to the seed. Reversed effects therefore discourage selecting a broad training change from one favourable result.

Frozen assignments, scalar derivatives and gradient comparisons answer local mechanism questions. They do not reconstruct the complete training trajectory or prove that a useful detection will survive a changed loss. Some valid predictions receive background assignments in the diagnostic even though their targets receive positive assignments elsewhere. Direct training evidence is therefore needed to establish the effect of changing the background learning signal.

The next scientific question is whether a background-specific classification change can reduce other extras without losing the useful background matches or low-confidence partial fronts. It should be evaluated as a controlled training contrast with the same inference policy. A future sequence-based comparison is also possible when verified consecutive frames are available. The present photographs do not establish temporal association accuracy. Physical robotic positioning additionally requires a separate mapping and acceptance evaluation beyond image-pixel error.

## 9 Conclusions

Reviewed-label adaptation and reflected-corner averaging improve the main benchmark under the reviewed 654-front reference. Misses decrease from 34 to eighteen and total extras from 61 to 51, while duplicates remain at five. Five-pixel complete-pair success increases from 555 to 569 of 583. The adapted single-view control shows that averaging supplies three of these additional successes.

Controlled comparisons show both benefits and costs. Reviewed training labels improve agreement with reviewed evaluation annotations, while earlier references favour supplied-label training. QFL recovers six partial fronts but adds 34 extras. Under the corrected 658-front reference, QFL with additional suppression improves the three primary counts over unchanged native output, while identical filtering reveals a remaining recall-extra trade-off. Its filtered one-to-one head reduces other extras further but loses some partial-front detections.

The remaining errors concern low confidence, inaccurate visible extent and competing outputs. Native background assignments include both unwanted predictions and useful matches. Both head unions produce five more matches overall at the cost of seventeen more other extras, while paired averaging loses two matches. These findings support retaining simple full-image inference, explicit partial-front annotations and separate detection-error measurements while investigating a focused confidence-learning change.

## 10 References

[1] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You only look once: Unified, real-time object detection,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 779–788, doi: 10.1109/CVPR.2016.91.

[2] Ultralytics, “Ultralytics YOLO26,” Ultralytics Docs. Accessed: Nov. 28, 2026. [Online]. Available: https://docs.ultralytics.com/models/yolo26/

[3] U. Tkachenko, A. Thyagarajan, and J. Mueller, “ObjectLab: Automated diagnosis of mislabeled images in object detection data,” in ICML Workshop on Data-centric Machine Learning Research, 2023. [Online]. Available: https://arxiv.org/abs/2309.00832

[4] J. Murrugarra-Llerena and C. R. Jung, “Noise-aware evaluation of object detectors,” in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2025, pp. 9322–9331, doi: 10.1109/WACV61041.2025.00903.

[5] D. Bolya, S. Foley, J. Hays, and J. Hoffman, “TIDE: A general toolbox for identifying object detection errors,” in Computer Vision – ECCV 2020, Lecture Notes in Computer Science, vol. 12348. Springer, 2020, pp. 558–573, doi: 10.1007/978-3-030-58580-8_33.

[6] X. Li et al., “Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection,” in Advances in Neural Information Processing Systems, vol. 33, 2020, pp. 21002–21012. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf

[7] A. Wang et al., “YOLOv10: Real-time end-to-end object detection,” in Advances in Neural Information Processing Systems, vol. 37, 2024, pp. 107984–108011, doi: 10.52202/079017-3429.

[8] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in Proc. 34th Int. Conf. Mach. Learn. (ICML), Proceedings of Machine Learning Research, vol. 70, 2017, pp. 1321–1330. [Online]. Available: https://proceedings.mlr.press/v70/guo17a.html

[9] I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in Proc. Int. Conf. Learning Representations (ICLR), 2019. [Online]. Available: https://arxiv.org/abs/1711.05101

[10] B. Xiao, H. Wu, and Y. Wei, “Simple baselines for human pose estimation and tracking,” in Computer Vision – ECCV 2018, Lecture Notes in Computer Science, vol. 11210. Springer, 2018, pp. 472–487, doi: 10.1007/978-3-030-01231-1_29.

[11] D. Shanmugam, D. Blalock, G. Balakrishnan, and J. Guttag, “Better aggregation in test-time augmentation,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 1194–1203, doi: 10.1109/ICCV48922.2021.00125.

[12] C. Feng, Y. Zhong, Y. Gao, M. R. Scott, and W. Huang, “TOOD: Task-aligned one-stage object detection,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 3490–3499, doi: 10.1109/ICCV48922.2021.00349.

[13] R. Solovyev, W. Wang, and T. Gabruseva, “Weighted boxes fusion: Ensembling boxes from different object detection models,” Image Vis. Comput., vol. 107, Art. no. 104117, 2021, doi: 10.1016/j.imavis.2021.104117.

[14] S. Gidaris and N. Komodakis, “Object detection via a multi-region and semantic segmentation-aware CNN model,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2015, pp. 1134–1142. [Online]. Available: https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Gidaris_Object_Detection_via_ICCV_2015_paper.html

[15] X. Bouthillier et al., “Accounting for variance in machine learning benchmarks,” in Proceedings of Machine Learning and Systems, vol. 3, 2021, pp. 747–769. [Online]. Available: https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf

## 11 Appendices

### 11.1 Reproduction settings

The adapted detector and classification-loss pair use thirty epochs, batch size four and input size 1280. AdamW uses learning rate 0.0001, final factor 0.01, weight decay 0.0005 and three warmup epochs. Training augmentation includes rotations up to five degrees, translation 0.05, scale 0.15 and horizontal reflection probability 0.50. Mosaic, mixup, vertical reflection, shear and perspective are disabled. The final epoch is evaluated without choosing a checkpoint by the reviewed development scores.

The 142-photo cohort gives 4260 image presentations and 1080 batches over thirty epochs, combined into eighty optimizer updates by native accumulation. The label, branch-weight and classification-strength comparisons use the same 137 photographs within each pair, giving 4110 presentations, 1050 batches and 78 updates. All paired comparisons share the same epoch-173 initializer and use seed 46, with seed 47 as the second pair where stated. Supplied evaluation labels monitor training, and named reviewed references score the final outputs.

Ultralytics 8.4.182 supplies the native model and assignment implementation. The common supplied-versus-adapted rerun uses PyTorch 2.9.0 with 32-bit CPU inference. The classification-loss pair uses an A100 GPU and the label pair an L4, both with PyTorch 2.14.1 and 32-bit training. Branch-weight pairs use a T4. Classification strength uses an L4 for the first pair and a T4 for the second. No timing comparison is inferred from these different devices.

All output coordinates are mapped back to the original photograph before scoring. Reflected coordinates follow Equation (3), including left-right slot exchange. Predictions outside the valid image range or with nonfinite coordinates are not accepted as corners. A local heatmap with no valid point inside its crop reports the corner as unavailable. Unavailable annotation coordinates are never inferred from a neighbouring corner.

### 11.2 Annotation reference sensitivity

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

# R126: seed-47 descriptive results and what the rotation experiment means

6 December 2026, Asia/Hong_Kong.

## Decision

The new [PR203 descriptive return](evidence/training-recovery-r124/r121-seed47-descriptive-evaluation.md) is unfavorable for its corrected-label checkpoint. The primary one-to-one comparison changes from **11 misses / 1 duplicate / 18 other extras** to **15 / 1 / 19**. Total extras increase from 19 to 20. Keep the previous verified seed-46 candidate, with **10 / 0 / 15**, as the working research baseline. This return does not justify promotion.

The failed original training-input pairing remains failed. These are outcomes of two completed checkpoints, not an identified causal effect of the annotation corrections. The result also does not measure a rotation treatment. Both original recipes used degrees 5, and their augmentation streams differed during training. The earlier CPU continuation repair result remains a separate successful bounded test.

The proposed degrees 5 versus 0 comparison concerns **extra random rotation during training**. It does not add an automatic decision to straighten a camera image during inference. The user's clarification that most views are nearly horizontal motivates this single-setting experiment. A new all-reference coordinate census supports a precise description of the observed lower-edge slopes, without estimating camera roll or proving that reduced augmentation improves recognition.

## 1. What the new evaluation reports

PR203 commit `2551912440984c02cba4e01a3711b517a323af53` adds the report and [machine-readable summary](evidence/training-recovery-r124/r121-seed47-descriptive-summary.json). The producer reports authenticated final epoch-200 checkpoint hashes, 40 unfused FP32 CPU forwards over the same twenty images, both native heads, unchanged parameters/buffers and zero warmup forwards, backward calls, updates or tuning. R116 and R111 are scored from the same predictions.

The [public audit](evidence/descriptive-seed47-r126/public-audit.md) checks the two public file identities, available source/reference bindings, all eight aggregate rows and the reported gained/lost identities. Original weights, final receipts, decoded arrays, mapped predictions and detailed matching records remain private. The public summary identifies hashes for those artifacts but does not expose their bytes. It also does not publish a separate hash or diff for the new descriptive-evaluation entry point. Consequently, public aggregate consistency is independently verified here, while final-checkpoint authentication and full native-stage replay remain producer-reported.

| Head and checkpoint | Misses | Duplicate extras | Other extras | Total extras | Complete pairs within 5 px | Within 10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One-to-one reference | 11 | 1 | 18 | 19 | 570/583 | 582/583 |
| One-to-one candidate | 15 | 1 | 19 | 20 | 567/583 | 580/583 |
| One-to-many reference | 9 | 1 | 38 | 39 | 576/583 | 582/583 |
| One-to-many candidate | 9 | 2 | 40 | 42 | 566/583 | 582/583 |

Both evaluation references give identical reported aggregate measurements and gained/lost lists. This agreement is a sensitivity result on the same outputs, not an independent experiment.

The one-to-one candidate gains `new_000008/R034` and `new_000009/R057`, while losing six previously detected fronts: `new_000007/R050`, `new_000010/R034`, `new_000056/R016`, `new_000059/R009`, `new_000086/R051` and `new_000087/R048`. Two gains and six losses reconcile the increase of four misses.

The one-to-many head has zero net miss change but does not preserve exactly the same detections. It gains `new_000008/R001` and `new_000008/R033`, and loses `new_000008/R007` and `new_000087/R048`. Its empty-image outputs decrease from two to zero, even as total extras increase. Preserve those favorable observations alongside the unfavorable aggregate tradeoff. No invalid outputs are reported.

### Two new misses have both corners annotated

The one-to-one candidate detects 581 of 583 complete-corner fronts, versus 583 in the reference. The lost complete fronts are `new_000007/R050` and `new_000059/R009`. The candidate's one-to-many head still detects every complete-corner front, so those two fronts are detected there.

This is a concrete branch-specific diagnostic clue. It does not identify whether the one-to-one failures occur at dense geometry, score, top-300 selection, clipping, suppression or final matching. The private decoded arrays can answer that question without new model calls. Do not transfer the accepted seed-46 model's 8-score/1-suppression/1-geometry breakdown onto these fifteen misses.

Changing the candidate's output head would give six fewer misses in aggregate but 22 more total extras, from 15/20 to 9/42. That is a measured tradeoff, not a free improvement. The public summary does not expose the full cross-head identity intersection, so the six-count difference must not be described as exactly six individually recovered fronts with no losses.

### The smaller conditional median does not establish better same-endpoint accuracy

For one-to-one, the reported conditional median decreases from 1.764441 to 1.658917 pixels. However, returned known endpoints decrease from 1214 to 1207 of 1226, p95 increases from 3.705866 to 3.950814 pixels, and complete-pair success falls at both cutoffs. One-to-many has the same qualitative median/coverage/p95 tension.

The public summary does not contain error comparisons on an identical common-endpoint set. Therefore retain the conditional median as reported, without calling it uniform or same-endpoint improvement. A common-endpoint comparison can be calculated from the existing private matching records, with no additional forwards. It is not needed to recognize that the primary miss/extra vector is worse.

## 2. Training rotation, natural tilt and automatic straightening are different

| Procedure | What happens | Effect on the application |
| --- | --- | --- |
| Current degrees 5 training | Each training presentation samples an added angle between minus and plus five degrees, alongside the existing transforms. | The detector learns from these transformed images. The live inference path is unchanged. |
| Proposed degrees 0 training | The added rotation angle is zero. Existing natural slants remain in the source photographs. | One training setting changes. The live inference path is unchanged. |
| Automatic straightening, or deskew | A new estimator infers an angle from each image and rotates it toward a chosen orientation. | Adds an estimator, resampling, border handling and coordinate mapping if used in deployment. |

The degree setting is chosen in the experiment configuration. The proposed notebook would execute two fixed recipes and report their results. It would not learn when an individual photograph ought to be straightened. The native source draws a rotation parameter even when its range is zero, which helps preserve the subsequent random-draw sequence, but full non-rotation transformation pairing still needs execution checks [1].

During ordinary augmentation, known corner coordinates and boxes must transform with the image, and unavailable corners must remain unavailable. Setting degrees to zero does not disable scaling, translation, color variation or the other unchanged transformations. The established original-view inference still performs its normal resize/padding and normalization. It does not estimate a deskew angle.

Automatic straightening would be a different hypothesis. Rotation uses interpolation and a border policy, and detections would need to return to original camera coordinates [2]. Inverting a transformed axis-aligned box produces a quadrilateral, whose new axis-aligned enclosure can enlarge again. A rotation also cannot generally undo perspective or independently tilted objects. Those are reasons to evaluate an added deskew stage separately, not evidence that it necessarily helps or hurts.

## 3. A completed all-reference census of visible lower-edge slopes

The user's observation is now checked against every current R116 front, using only public annotation coordinates. The [orientation protocol](evidence/descriptive-seed47-r126/orientation/protocol.json) was written before computing the angles. It includes all twenty images and all 666 fronts, with no selection by detector result. The two newly lost complete fronts were named from the returned result before their angles were calculated.

For two known normalized lower corners, the calculation restores their original pixel dimensions:

\[
\Delta x=1280(x_R-x_L),\qquad
\Delta y=720(y_R-y_L),\qquad
\theta=\operatorname{atan2}(\Delta y,\Delta x).
\]

Angles are converted to degrees. Positive slope is clockwise because image y increases downward. Using normalized x and y directly would incorrectly treat the rectangular image as square. Every measurable row has positive delta x, consistent with the annotated corner-slot order.

| Property of the 583 measurable lower edges | Result |
| --- | ---: |
| Median absolute slope | 3.052722 degrees |
| Nearest-rank absolute-slope p95 | 8.035031 degrees |
| Signed range | minus 12.678468 to plus 8.615649 degrees |
| Absolute slope at most 1 degree | 101/583, 17.324% |
| Absolute slope at most 3 degrees | 281/583, 48.199% |
| Absolute slope at most 5 degrees | 500/583, 85.763% |

The sixty one-known-corner and twenty-three zero-known-corner fronts have no measured edge angle. Their 83 entries remain null or blank, not zero. All three empty images are retained in the per-image inventory. The [full census](evidence/descriptive-seed47-r126/orientation/README.md) contains every front and per-image summary.

Thus most measurable lower edges in these development images are close to horizontal, but some real slants are already present. This is not an estimate of operating camera roll or a certificate that every future image lies in this range. Projected slope combines the object's placement and camera/object geometry. That inference follows from the perspective camera model, in which both scene coordinates and camera pose affect image coordinates [3]. The same-video images and repeated fronts are also correlated observations, not 583 independent capture trials.

The two newly lost complete fronts have slopes of minus 7.666804 degrees for `new_000007/R050` and plus 0.332201 degrees for `new_000059/R009`. One is sloped and the other nearly level. These observations do not support assigning a common rotation cause to the pair, and neither angle determines why its detection failed.

This census describes the reviewed development labels. It does not measure the current TRAIN angle distribution, establish the orientation distribution of the 83 unknown-angle fronts, select a new augmentation range or demonstrate a trained gain. Keep the already proposed degrees 5 versus 0 design unchanged rather than choosing a favorable angle after this measurement.

## 4. Next useful work

Retain the current seed-46 model and inference rules. The new descriptive evaluation is complete, so do not request another forty-forward rerun. The two missing pieces that can be obtained cheaply from existing private arrays are a stage explanation for the two newly lost complete fronts and same-endpoint corner summaries. The [bounded handoff](evidence/descriptive-seed47-r126/next-run.md) specifies zero new model calls and no tuning. These are optional clarifications, not prerequisites for another GPU comparison.

If continuing model development, the next meaningful trained experiment remains the [fixed degrees 5 versus 0 design](evidence/training-recovery-return-r125/rotation-ablation-design.json). Both arms use corrected labels, the same initializer, seed and 200-epoch schedule, with only the planned rotation setting changed. Verify realized non-rotation draws, not equal augmented pixels. A same-label continuation gate is relevant on the actual GPU only if restoration will be used. A new runner/notebook still needs implementation and validation before executing this design.

Neither the negative unpaired return nor the angle census proves that reducing rotation will work. A clean label-treatment repetition remains a separate scientific option. Retain the original augmentation mismatch and do not use another loss, sampler, suppression rule or larger architecture to reinterpret this return after the fact.

The useful new curiosity is specific: **why does the same candidate checkpoint return the two complete fronts through one native head but not the primary head?** Inspect the already saved proposals before deciding whether a new scoring or selection treatment has a mechanism. There is no basis here for inventing an automatic rotation decision or treating every miss as a shortage of thin-front data.

## Sources and scope

Project measurements come from the immutable [PR203 return commit](https://github.com/Siuuuers/dl/commit/2551912440984c02cba4e01a3711b517a323af53), the [R126 public audit](evidence/descriptive-seed47-r126/public-audit.md), and the [new annotation-coordinate census](evidence/descriptive-seed47-r126/orientation/README.md). The R100 Word manuscript remains its separately source-bound edition.

[1] Project-pinned Ultralytics augmentation source, commit `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`, [RandomPerspective](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/data/augment.py). The [R125 source review](evidence/training-recovery-return-r125/rotation-source-review.json) checks the exact unconditional angle call. Official [augmentation documentation](https://docs.ultralytics.com/guides/yolo-data-augmentation/) explains the training-setting semantics, while the pinned implementation governs this project.

[2] OpenCV 4.13.0, [Geometric Image Transformations](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html). Interpolation, borders and affine inversion support the stated implementation obligations.

[3] OpenCV 4.13.0, [Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html). The projection model supports distinguishing an observed edge slope from camera roll.

[4] A. Kalra et al., “Towards Rotation Invariance in Object Detection,” ICCV, 2021, pp. 3530–3540. https://arxiv.org/abs/2109.13488v2. Bounding-box rotation ambiguity motivates the earlier controlled augmentation hypothesis. It does not establish cassette-specific gains or an appropriate silhouette model.

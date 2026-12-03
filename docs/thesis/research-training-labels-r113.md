# Two training-ownership corrections and a paired experiment

3 December 2026, Asia/Hong_Kong.

**Completed follow-up:** the [R114 return analysis](research-training-label-return-r114.md) verifies both full trained arms from PR191. The fresh-control error vector 11/3/18 becomes candidate 10/0/15, with two gains, one loss and a corner-distance tradeoff. The preparation and hypotheses below retain their original pre-return scope. See the new analysis for current measured outcomes and remaining errors.

## Decision

Apply the two user-resolved training-ownership corrections in a separately versioned release, then compare the original and amended TRAIN labels under the established training recipe. Keep the architecture, loss formula, ordinary normalization, sampling and output rules fixed. The [annotation manifest](../../data/reviews/training-fronts-2026-12-03-r113/manifest.json) and [evidence index](evidence/training-labels-r113/README.md) distinguish the completed label review from the proposed trained comparison.

These are actual TRAIN amendments. They differ from R110 and R111, whose changes affected the development reference without changing training supervision. No new recognition result follows from exporting this release. The accepted supplied-start result remains **11 misses, 1 duplicate and 22 other extras** on the separate 666-front R111 development reference. The R100 manuscript and Word validation remain bound to their historical edition.

## Physical ownership and visible extent

The user identifies `new_000041/R009` as a separate cassette front and places its right boundary at the right gripper's inner tip region. The user also identifies the orange `new_000114/R007` strip as the blue cassette's cap. These are human ownership adjudications. The original images support locating the corresponding visible boundaries, but a single RGB view is not independent physical proof of hidden object geometry.

Both 1280 by 720 originals were recovered and verified against their actual R104 input hashes. Two reviewers independently inspected enlarged original pixels without model predictions. The supported export is:

| Original identity | Before | Reviewed export |
| --- | --- | --- |
| Image 41, R009 | Right extent approximately 781 pixels | Right extent 720 pixels. Other edges and both unknown corners are preserved. |
| Image 114, R007 | A separate top-edge strip, approximately 4.43 pixels high | Remove its separate-instance row because its material belongs to R008. |
| Image 114, R008 | Left extent approximately 596 pixels | Left extent 595 pixels to include the owned cap. Other edges and both known corners are preserved. |

For image 41, the upper tip of the right jaw is near x705–707, while visible material extends to about x719–720 farther down the opening. The bounding rectangle uses the latter visible extent. The 720-pixel annotation is nominal, with a blurred transition around 718–721. It does not create a visible lower corner or infer the cassette behind the gripper.

For image 114, the old R007 rectangle extends into dark rack dividers at both ends. Taking its numerical union with R008 would retain those unsupported extents. The visible left cap edge is approximately 595 pixels, while R008's existing right edge already includes the right cap. The descriptive left transition is approximately 594.5–596 pixels. Neither range is an estimated annotator distribution or a model-selected optimum.

![Original pixels and before/after training annotations](evidence/training-labels-r113/training-ownership-review.png)

The cap merge reduces the number of object instances, not the amount of physically visible cassette material being represented. It is not an ignore-region policy. A genuine small front still belongs in the labels. Unknown corners remain exactly `0 0 0`.

## Exact training inventory

The base is the label data actually archived by the completed R104 run, not a convenient older folder with similarly named files. All 142 reference-arm labels match the returned staging hashes. The two historical arms consumed identical labels. The independent recovery audit also checks all 142 training images and 20 native-validation images against that staging inventory.

| Quantity | Consumed R104 labels | Reviewed labels |
| --- | ---: | ---: |
| Training photographs | 142 | 142 |
| Empty training photographs | 13 | 13 |
| Front instances | 3999 | 3998 |
| Known corner slots | 7259 | 7259 |
| Unknown corner slots | 739 | 737 |
| Fronts with zero known corners | 137 | 136 |
| Fronts with one known corner | 465 | 465 |
| Fronts with two known corners | 3397 | 3397 |

Only two files change. The 140 other label files are identical, and all unamended rows inside the two changed files retain their bytes. The overlay preserves all retained corner tokens. The manifest maps historical identities to serialized row positions, since deleting old R007 moves old R008 to row 7 in the new text file. This is a row-position change, not a new identity.

The intervention affects 2 of 142 photographs, approximately 1.41% of that image cohort. This describes its size, not its expected effect. Shared model parameters can transmit a local supervision change, while a small correction may also produce no resolved recognition benefit.

## Research hypotheses and their limits

### One physical cassette should supply one instance target

Treating a cap as an independent front adds a positive detection target for an object part. It is plausible that this encourages a separate fragment output or competition between outputs for related material. Removing that duplicate target while retaining the cap in its owner is therefore a concrete supervision correction. It has not been shown to cause any particular current duplicate or other extra.

ObjectLab supports prioritizing suspect detection annotations for human review and improving data without changing model code [1]. Its use of predictions is a review aid. It does not certify object ownership, and its authors explicitly discuss a limitation concerning extra annotations with no corresponding prediction. The present correction is justified by the user's ownership decision and native-pixel review, not by an automated score.

### A box extending into the gripper changes what the model is asked to predict

The pinned native implementation uses target geometry in candidate eligibility, overlap-based assignment and regression [4]. A box extending substantially beyond its visible material can therefore supply different supervision from a tighter visible-front box at identical model parameters. Correcting image 41's right edge is a plausible way to reduce inconsistent extent targets. We have not measured the amended labels' actual historical assignment effects or trained consequences. A missed final detection can still receive a positive training assignment.

The box edit also reaches beyond the box-loss component. For known corners, the pinned pose assigner combines a nonnegative CIoU-based box overlap with an OKS term whose scale depends on target-box area. The pose location loss uses target-box area as well [4]. Preserving image 114's corner coordinates therefore preserves its annotations without guaranteeing unchanged corner-related numerical supervision. The experiment is **labels-only**, not box-loss-only. With no known corners, image 41's R009 does not contribute an OKS term to its pair quality.

The native candidate-eligibility implementation expands very small target sides around their centers to a minimum extent. A 4.43-pixel annotation is therefore not necessarily inert simply because it is thin [4]. This supports correcting its ownership, not deleting other genuine thin fronts.

### Retain real partial fronts while correcting ownership

Missing-annotation research demonstrates that omitting a real object can supply incorrect background supervision in conventional object detectors [2]. That is a reason to retain the confirmed separate R009 and represent R007's cap inside R008. The cited work studies different detectors and does not establish an effect size for this pose model. Its Soft Sampling method is not added to this comparison.

TIDE separates several kinds of detection error rather than treating one aggregate score as a diagnosis [3]. The project already has an evaluator and stage evidence, so no additional analysis package is needed. Continue distinguishing missed fronts, duplicate outputs, other extras, candidate score failures, geometry failures and suppression effects. A score crossing or a better pairwise ordering alone is not a recovered final detection.

## Controlled training comparison

The [new notebook](../../notebooks/baomai_training_labels_r113.ipynb) implements one pair under the [frozen protocol](evidence/training-labels-r113/protocol.json). It starts both arms from the same supplied epoch-173 cassette checkpoint. This is a fresh optimization stage from pretrained weights, not random initialization or an exact resume of the historical optimizer.

| Item | Control | Candidate |
| --- | --- | --- |
| Initialization | Same supplied epoch-173 tensors | Identical |
| Training photographs | Actual 142-image cohort | Identical |
| Training labels | Exact consumed R104 release | Same release plus the two-file overlay |
| Architecture and loss | Existing two-corner Pose26 and beta-two QFL | Identical |
| Normalization | Native training behavior, stored statistics for evaluation | Identical |
| Schedule | 200 epochs, seed 46, batch 4, FP32, image size 1280 | Identical |
| Initial learning rate | 0.001 with the established AdamW recipe | Identical |
| Native validation monitor | Historical supplied664 labels | Identical |
| Final recognition measurement | R111, 20 development photos and 666 fronts | Identical |
| Checkpoint rule | Fixed final epoch native EMA | Identical |

The budget is **7200 batches, 28400 image presentations and 463 optimizer updates per arm**. The preceding supplied-start run took 105.71 minutes on a T4, while the other arm took 113.56 minutes. Budget approximately **105–120 minutes per arm and 3.5–4 hours for the training pair**, plus preparation, evaluation and packaging. These are estimates from recorded completed work, not a runtime guarantee. Disposable CPU and full-resolution GPU prefixes check execution before the measured pair.

Reusing 200 epochs preserves the procedure that produced the current primary detector. It does not assert that these two corrections intrinsically require 200 epochs. A 30-epoch pair from the final R104 model could answer a cheaper new-stage question, but that checkpoint is stripped of optimizer state and the native branch schedule would restart. No such alternative is silently substituted in this protocol.

The original initialization comparison required different initial states and identical combined image-and-label tensors. This labels-only pair instead requires identical initial states and identical consumed image tensors. Every unaffected image's transformed class, box and keypoint tensors must also agree. Differences in transformed labels are allowed only for the two frozen amended images. Both amendments must actually be consumed during the completed run. An unchanged seed alone is not accepted as proof of paired data.

No extra sampling of the amended images, new loss, threshold tuning, normalization experiment or additional augmentation is combined with this treatment. Both corrected files form one annotation treatment. This pair cannot identify the separate causal contribution of each correction.

## Reading the returned result

The preparation checks pass on the exact staged inputs. Both CPU arms make two disposable training updates from identical initial states, for four training batches and updates in total. A separate augmentation-only check includes both edited photographs and verifies identical paired pixels while retaining the intended label differences. Independent review checks the annotation bytes, native parser, runner and notebook contract. The new scoring path reproduces all four archived R111 measurements exactly using saved predictions. The final notebook is pinned to the published, tree-identical execution source. These checks support software readiness, not a completed GPU comparison or recognition gain.

The causal comparison is the two freshly run arms. The older R104 final model supplies historical context and is not a substitute for the fresh control. Evaluate both final checkpoints against exactly the same R111 references and output rules. Report misses, duplicate extras, other extras, total outputs, empty-scene outputs, per-reference gains and losses, and the existing corner availability and error measurements. Retain the 583 complete-pair denominator, including failures to return a usable pair.

A favorable result supports this combined annotation treatment under the tested initializer, recipe, seed and development cohort. A null result does not make the corrected physical ownership false. A mixed result is a trade-off, with no invented numerical exchange rate between misses and extras and no automatic five-pixel corner veto.

The 20 photographs have been reused during development, and hundreds of cassette instances are not hundreds of independent acquisition scenes. One paired seed does not establish deployment reliability or seed stability. If the measured comparison is clearly useful, a confirmatory pair may be worth considering. No new photographs are assumed to be available or required for completing this bounded comparison.

## Remaining blind spots and next decisions

First, corner-related training changes indirectly with target geometry, so inspect corner results even though no corner coordinate was edited. Second, model-assisted label review can reproduce a model's own mistakes. ObjectLab uses out-of-sample predictions to reduce this circularity [1]. The current two decisions need no new cross-validation project, but future automated review should disclose whether the reviewer model trained on the image. Third, detection metrics can change category while outputs remain present. Preserve the full output and matching records instead of treating fewer formal duplicates as sufficient evidence of better recognition.

The earlier fixed-batch normalization comparison remains mixed and does not justify changing stored-statistics inference. The current failure-stage audit remains 8 score-gated misses, 2 later suppression misses and 1 without suitable dense geometry. The annotation intervention may influence some of those outcomes after training, but it does not guarantee a solution to all three mechanisms. Let the paired outcome select the next narrow question.

## Sources

[1] U. Tkachenko, A. Thyagarajan and J. Mueller, “ObjectLab: Automated Diagnosis of Mislabeled Images in Object Detection Data,” 2023. [Primary full text](https://arxiv.org/html/2309.00832v1).

[2] Z. Wu, N. Bodla, B. Singh, M. Najibi, R. Chellappa and L. S. Davis, “Soft Sampling for Robust Object Detection,” BMVC, 2019. [Primary paper](https://arxiv.org/abs/1806.06986v2).

[3] D. Bolya, S. Foley, J. Hays and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” ECCV, 2020. [Primary paper](https://arxiv.org/abs/2008.08115).

[4] Project-pinned Ultralytics source, commit `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`: [assignment implementation](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/tal.py) and [pose loss](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/loss.py). The assignment and loss file SHA-256 values are `7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd` and `f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2`. These code facts do not reconstruct historical training assignments.

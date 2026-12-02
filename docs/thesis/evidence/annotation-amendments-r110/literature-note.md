# R110: annotation correction, tiny fronts and the training decision

2 December 2026, Asia/Hong_Kong. **Correct the supported development reference, then replay the existing predictions. The uploaded amendments do not yet define a new training treatment, so another 200-epoch run is not justified by these corrections alone.** This note records a source and membership audit, literature interpretation and future experiment criteria. It reports no new model forward, backward or optimizer update.

## 1. Which labels could change the model?

The 16 uploaded screenshots concern eight original images: `new_000008`, `new_000009`, `new_000011`, `new_000056`, `new_000058`, `new_000086`, `new_000088` and `new_000089`. They are all in the **actual validation directories of both returned R104 arms**, and none is among the actual 142 training identities. This holds for all 20 R109 atlas originals, not only the eight amended photographs.

The read-only membership audit rehashed all 324 returned label copies (162 per arm) against staging, and all 20 atlas original images against their recorded and staged SHA-256 values. The staged train/validation image-hash intersection is empty in each arm. Paired label bytes are equal. Returned `staging.json` has SHA-256 `0dc05dc79a7b877cbb26925067fd95db5fad00d9ad758a060292fc056565edca`; the membership receipt has SHA-256 `4f7dd160948f40fbe4befd0f51f80bd13ebde7100b3cfe7017d435ad6ab28d6b`.

| Change | Direct effect | Appropriate claim |
| --- | --- | --- |
| Amend the separate recognition reference and replay saved predictions | Changes matching and reported counts | A corrected measurement of the same detector |
| Amend native trainer validation labels | Changes validation measurements; some recipes also use these for stopping or checkpoint selection | A changed validation protocol, not changed TRAIN supervision |
| Review and amend labels actually consumed from TRAIN | Changes supervision and potentially assignments, losses and updates | A new training intervention requiring comparison |
| Move these development photographs into TRAIN | Changes membership and evaluation status | A different development design; the same photographs cannot then provide a held-out evaluation of that fit |

The distinction between native trainer validation and final recognition references matters: R104 used **664 native validation fronts**, while its separately replayed R102 recognition reference has **658 fronts**. These are different label artifacts serving different roles. The completed recipe has `patience=0`, `resume=false` and fixed final epoch-200 EMA checkpoint selection. Altering a final recognition-reference file cannot retroactively alter the completed training trajectory.

This audit establishes current R104 membership and byte identity. It does not establish that the supplied cassette initializer never saw these photographs earlier, nor that different photographs show independent scenes. The 20 repeatedly inspected photographs remain development evidence. See the [completed training audit](../initialization-return-r105/training-audit.md).

## 2. Tiny is a property; incorrect is a judgment

A small visible front is a legitimate target when its existence and ownership are supported by the original pixels under the project rule. Three questions should be recorded separately: whether a distinct front exists, where its visible boundary lies, and whether either lower corner is locatable. An identifiable clipped front can have a box while both corner entries remain `0 0 0`. A short projected height alone establishes none of those answers.

The current rule includes owned frontal rim, lip, cap and shaded material, while excluding a neighbour, rack or gripper. It does not ask the annotator to infer a hidden full cassette rectangle. The [CrowdHuman annotation specification][crowdhuman] illustrates why the contract must be explicit: it stores visible and full boxes separately and has an explicit ignore attribute. Its human-detection conventions do not determine our cassette labels, but demonstrate that visibility, full extent and ignore status are distinct information.

Thin boxes are also unusually sensitive to coordinate uncertainty. As a mathematical illustration, two equal-width boxes of height \(h\), shifted vertically by \(d<h\), have

\[
\operatorname{IoU}=\frac{h-d}{h+d}.
\]

For a one-pixel shift, height 4 gives IoU 0.60, whereas height 40 gives approximately 0.951. This is a geometric derivation for ideal rectangles, not a measured error in a particular screenshot. It explains why raw original pixels, exact stored coordinates and honest boundary uncertainty are needed before diagnosing a thin-front mismatch as failed recognition. Enlarging a displayed crop adds no captured detail.

The two previously held **TRAIN** ownership questions are separate: `new_000041/R009` and `new_000114/R007`. The [R104 bounded training-label review](../initialization-r104/training-label-review.md) did not export a change. It retained the identifiable, approximately 5.2-pixel-high `new_000023/R032`, showing that the established rule was not a minimum-height filter.

Deleting a real but inconvenient TRAIN target is not equivalent to ignoring it. The pinned loader expects `5 + 2*3 = 11` values per pose row, with no instance-ignore field. Native assignment gives zero classification targets to unassigned anchors, and the current QFL wrapper evaluates foreground and background terms. Removing a row can therefore leave its image region supervised as unassigned/background, subject to the remaining assignments. Corner visibility zero only masks unavailable corner coordinates; it does not encode an ignored object.

These implementation observations were read from pinned Ultralytics commit `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`: `data/utils.py` SHA-256 `9109755bc14f8629038351303346e20c35a98fb35d18114fa043c7e7a4a0e237`, `utils/tal.py` `7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd`, and `utils/loss.py` `f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2`, together with the project `scripts/quality_focal_r61.py`. An ignore-region policy would need explicit dataset, assignment/loss and evaluation semantics; it is not obtained by silently omitting rows.

### Preserve the exclusion history when reconsidering tiny fronts

A bounded lineage check identifies three important predecessors. The bottom-edge `new_000008` fragment had an early reviewed box approximately `[996,702,1078,720]` with no known corners; [R26](../../../annotation-boundaries-r26.md) removed it because a distinct cassette front was not established in the blurred patch. The tiny `new_000086` and `new_000088` regions had R37 row-57 boxes `[503,596,511,619]` and `[505,592,514,616]`, each with a recorded left corner. [R38](../../../annotation-boundaries-r38.md) explicitly excluded these two at the user's request and did not claim the patches were proven background. These are different historical reasons, neither an automatic size cutoff.

If the current review supports restoring them, record which previous decision is revised and why. Reinspect any earlier corner rather than automatically inheriting or discarding it. They should not all be described as never-annotated discoveries. Adding six rows to a 658-row reference would coincidentally produce 664 rows, but it would not recreate the supplied 664-front trainer reference: identities, extents and corner availability differ. This note does not adjudicate the final additions.

## 3. Use model disagreement to find questions, not to declare answers

[ObjectLab][objectlab] separates overlooked objects, misplaced boxes and incorrect classes, and uses detector outputs to prioritize human review. Its method uses predictions from models that did not train on the scored image, obtained through five-fold cross-validation. This supports review prioritization. It does not establish that confidence or agreement with the present model determines a physically correct boundary.

For this single-class project, overlooked fronts and visible-extent disagreement are the relevant categories. The user's purple marks provide review evidence, but their intended extent must be checked against the corresponding original. Two screenshots of the same physical front must not create two instances. Unsupported hidden corners should not be manufactured to make a prediction match.

The current validation-only membership is helpful, but historical exposure of the supplied initializer is unresolved. Consequently this audit should not be presented as an unbiased, fully out-of-sample ObjectLab experiment. It is an informed development-label review.

[Ma, Ushiku and Sagara][ma] explicitly compared old/new training annotations against old/new evaluation annotations. Their professionally reviewed datasets produced mixed metric effects across COCO and Open Images. This motivates keeping two effects separate: changing the answer key can change a score immediately; changing TRAIN labels can change the learned model only after training. A higher score is not sufficient evidence of better annotation, and sound corrections need not improve every metric.

## 4. What a worthwhile next training comparison would require

The [earlier project label comparison](../../training-label-comparison.md) already demonstrates both promise and trade-off. It changed 92 of 137 original TRAIN label files while holding the initializer and 30-epoch budget fixed. Against that round's reviewed reference, the reviewed-label arm had 32 fewer misses and 34 fewer extras across two views, but duplicates increased from 6 to 13. Older reference versions favored the supplied-label arm. This is one paired seed under an earlier protocol, not evidence that every further correction improves current R104 performance.

The next useful steps are therefore:

1. Freeze supported R110 development amendments and preserve the old reference. Replay both existing arms with the same saved predictions, thresholds, suppression and matcher. Report every change in misses, duplicates, other unmatched outputs and corner outcomes.
2. Inspect remaining errors under that corrected reference. Keep uncertain ownership and boundary cases explicit; do not remove difficult targets to improve the primary score. A clearly labeled thin-fragment sensitivity table may accompany the full result.
3. Review actual TRAIN photographs under the same written rule. Resolve concrete ownership questions, export a versioned TRAIN release, and enumerate its changed rows before designing another fit.
4. Only if TRAIN supervision changes, run a paired labels-only comparison from the same chosen initializer, with the same images, image order, seed, augmentation, loss, runtime, learning-rate schedule and fixed budget. Keep a common frozen development reference and all protected recognition outcomes. A short paired continuation may screen a change; a later matched 200-epoch comparison can test the chosen final recipe if warranted.

A single candidate fine-tuned on corrected labels and compared with an older uncontinued model confounds label correction with extra optimization. If continuation is selected for speed, both old-label and new-label arms should start from the same checkpoint and receive the same continuation budget. A one-seed screen remains a bounded result; it cannot establish run-to-run robustness.

## 5. “Start again” needs precise terminology

| Starting condition | Weight information | Optimizer history | What it asks |
| --- | --- | --- | --- |
| Fresh run from supplied cassette weights | Prior cassette training retained | Fresh optimizer and scheduler | How this initializer adapts under the fixed new run |
| Fresh run from generic pose weights | Generic pretraining retained; project transfer rules apply | Fresh optimizer and scheduler | Whether generic initialization transfers better |
| Warm start from the current final model | All learning in that model retained | Fresh state unless separately restored | Whether more controlled adaptation helps |
| Random initialization | No pretrained weight information | Fresh state | A separate from-scratch learning question |

R104 already completed the first two conditions for 200 epochs and 463 optimizer updates per arm. Both construction receipts say optimizer and scheduler state were not loaded. Neither arm was random initialization. Completed-arm elapsed times were 105.71 and 113.56 minutes, about 3 hours 39 minutes combined; these exclude setup and failed attempts and are not the entire session wall time.

[He, Girshick and Dollár][he] showed that random initialization can catch up in sufficiently resourced detection settings, but required longer optimization and reported poorer accuracy in their very-small-data regimes. Their findings do not imply that our 142 photographs need random initialization or that a generic pose initializer is equivalent to random weights. The paper's numerical dataset breakpoints do not transfer to this single-class cassette task. The simplest justified action here is the saved-output reference replay; a new GPU notebook becomes useful when a concrete TRAIN intervention is frozen.

## Primary sources and scope

- Ulyana Tkachenko, Aditya Thyagarajan and Jonas Mueller, **ObjectLab: Automated Diagnosis of Mislabeled Images in Object Detection Data** (2023). [Author manuscript][objectlab]; [arXiv record](https://arxiv.org/abs/2309.00832). Supports model-assisted review and the out-of-sample prediction requirement, not automatic label replacement.
- Jiaxin Ma, Yoshitaka Ushiku and Miori Sagara, **The Effect of Improving Annotation Quality on Object Detection Datasets: A Preliminary Study**, CVPR Workshops (2022). [Primary paper][ma]. Supports separate training/evaluation annotation comparisons and mixed downstream effects.
- Kaiming He, Ross Girshick and Piotr Dollár, **Rethinking ImageNet Pre-Training**, ICCV (2019). [Primary manuscript][he]. Supports distinguishing random initialization, pretraining, optimization budget and small-data limitations.
- **CrowdHuman official annotation specification**. [Dataset-owner documentation][crowdhuman]. Defines separate visible/full boxes and explicit ignore fields; used only to clarify annotation contracts.

[objectlab]: https://dmlr.ai/assets/accepted-papers/112/CameraReady/objectlab_icml2023_lowerres.pdf
[ma]: https://openaccess.thecvf.com/content/CVPR2022W/VDU/papers/Ma_The_Effect_of_Improving_Annotation_Quality_on_Object_Detection_Datasets_CVPRW_2022_paper.pdf
[he]: https://arxiv.org/pdf/1811.08883
[crowdhuman]: https://www.crowdhuman.org/download.html

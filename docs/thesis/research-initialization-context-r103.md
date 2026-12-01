# R103: initialization, visible targets and useful image context


**R104 execution addendum, 1 December 2026:** the [subsequent experiment](research-initialization-r104.md) now verifies the exact generic asset and implements the declared paired training budget. Its CPU and notebook preparation checks pass. Full GPU recognition results remain pending. The following R103 investigation is preserved as the historical rationale and completed saved-output probe.

Completed source audit, primary-paper review and frozen-output experiment, 1 December 2026, Asia/Hong_Kong. The recommendation is to keep the visible cassette-front target and investigate a fresh run from generic pretrained weights against the supplied cassette initializer. No new training result or inference default is claimed.

The user withdrew `new_000010/R036` as a mistyped identifier. That request is closed without substituting P036, R032 or another row. R102 remains the current reference, with 658 fronts, 1224 known corners and 583 complete-corner fronts on 20 development photographs. The separate uncertainty about R034 remains recorded.

## 1. What starting again would actually test

“Start again” can mean several different operations. The [lineage audit](evidence/initialization-context-r103/training-lineage.md) checks metadata, actual staging hashes, returned receipts and the pinned native implementation.

| Operation | Learned information retained | Question answered |
| --- | --- | --- |
| Resume a completed run | Model and optimizer/schedule state | Does continuing this particular trajectory help? |
| Fresh fine-tuning from the supplied cassette checkpoint | Cassette-trained weights, fresh optimization state | What does the declared adaptation change from this starting point? |
| Fresh training from generic COCO pose weights | Compatible generic learned tensors, with incompatible target tensors initialized afresh | Does avoiding the earlier cassette adaptation help the current recipe? |
| Random initialization | No learned tensors or normalization statistics | Can this architecture learn the task without inherited weights under the declared budget? |

Recent paired experiments use the second operation. They independently start from the supplied epoch-173 cassette checkpoint. They do not successively resume whichever experimental candidate came before them.

The repository's training metadata declare that the supplied checkpoint itself was trained from official COCO YOLO26s-Pose weights, initially to epoch 200 and then resumed through epoch 300. Epoch 173 was selected by minimum summed validation losses. The original generic initializer has a recorded SHA-256. Its currently hosted bytes were not downloaded or independently verified in this audit, so the ancestry is a documented repository declaration, not a reconstruction of the original training run.

The original supplied-label cohort has 137 photographs and 3772 fronts. The reviewed version has 3784 fronts on the same photographs. The recent 142-photo cohort contains those exact 137 reviewed label hashes plus five supplementary photographs, giving 3999 fronts. Those fronts are not 3999 independent scenes. R101 and R102 changed development annotations only. They did not amend this training cohort.

There is no completed controlled generic-versus-supplied initializer comparison on the current reviewed training cohort. That is the smallest useful new initialization question. A favorable outcome would support that policy under its tested schedule. It would not establish that old labels were the sole cause of the difference. Random initialization is a separate optional arm.

He, Girshick and Dollár [1] show that longer-trained detectors from random weights can match pretrained counterparts in suitable conditions, while their smaller-data experiments favor pretraining. This supports a controlled experiment, not a universal minimum-image threshold or a promise that restarting improves these cassette results. The [initialization literature note](evidence/initialization-context-r103/literature-initialization.md) separates this result from the domain-transfer evidence and our proposed design.

## 2. Why the rack can be input context without becoming the target

The model receives the full camera image, including rack, neighbouring fronts and the gripper. A visible-front bounding box does not crop these pixels out of its input. Deliberately enlarging the target changes the geometry requested from the model. It adds neither captured detail nor input resolution.

This distinction does not claim that the current model uses rack context well. It only identifies the intervention correctly. R-CNN [2] provides an explicit precedent for adding context to a proposal's input crop while keeping object localization as a separate target. FPN [3] addresses useful features at different resolutions. Neither operation is equivalent to enlarging labels.

A tight axis-aligned rectangle may legitimately contain background or an occluder between the extrema of visible front material. A box is not a segmentation mask. The issue here is deliberately extending beyond the front's visible extrema to make a larger positive target. Similarly, an amodal box describes inferred full-object extent, not arbitrary surrounding rack. CityPersons [4] explicitly distinguishes full and visible boxes. Our present target remains visible extent and physically locatable lower corners.

![Identical original image pixels with the visible target and a hypothetical padded target](evidence/initialization-context-r103/target-context-example.png)

**Figure R103.1.** Original pixels around `new_000053/R022`, shown twice for explanation. The approximately 47 by 10 pixel visible box becomes approximately 67 by 20 pixels after 10 pixel padding and clipping at the top image border. A hypothetical prediction equal to the original box then has IoU about 0.351 against the enlarged target. These display crops are not detector inputs or changed annotations.

## 3. Executed padding experiment

The [probe script](../../scripts/probe_label_context_r103.py) first reproduces all eight R102 saved-output measurements. It then pads every reference with fewer than two annotated corners by 0, 5 or 10 original-image pixels, clips at image bounds and rematches all 658 fronts. Selection uses corner availability, not the model's mistakes. This group contains 75 fronts and is not a measured occlusion or tiny-object class.

All predictions, scores and corner coordinates stay fixed. The experiment performs zero model forwards and zero training updates, and exports no padded labels. The [summary](evidence/initialization-context-r103/padding-summary.json) contains all eight output sets, per-identity gains/losses and prediction-category transitions. The [geometry ledger](evidence/initialization-context-r103/padding-geometry.json) contains every changed rectangle.

| Hypothetical partial-front target | Main QFL misses | Duplicates | Other extras | Newly matched / newly missed identities |
| --- | ---: | ---: | ---: | --- |
| Current visible extent | 20 | 1 | 26 | 0 / 0 |
| Add 5 px | 19 | 1 | 25 | 4 / 3 |
| Add 10 px | 48 | 0 | 55 | 1 / 29 |

The one-miss reduction at 5 pixels is a reference effect. Four previously unmatched fronts become matches and three previously matched fronts become misses. No cassette is recognized differently by the model. At 10 pixels the disappearance of the duplicate accompanies 28 more misses. That is not a successful duplicate-removal method.

The geometric effect is substantial even without using a real prediction. At 5 pixels, a perfect original-front box would fail the 0.50 matching threshold for 12 of the 75 partial references. At 10 pixels it would fail for 58 of 75. Among the 11 partial references with shorter side at most 16 pixels, all 11 fail that hypothetical 10-pixel comparison. The 16-pixel slice is descriptive and inherited from earlier analysis, not a minimum inclusion rule.

At 5 and 10 pixels, respectively, 44 and 53 partial boxes overlap more neighbouring reference rectangles. This is a geometric overlap count. It does not measure rack-pixel fraction, prove instance ownership, or simulate changed NMS, which was already applied to the saved predictions. No training benefit or harm of a padded-label model is established by this replay. The experiment demonstrates why changing the target must not be mistaken for making the same recognition task easier.

## 4. The next training comparison

The [prospective protocol](evidence/initialization-context-r103/initialization-comparison-protocol.md) compares the verified supplied checkpoint with the verified original generic initializer. Both arms must end with the same one-class, two-corner, scale-s Pose26 architecture. The generic source's human-keypoint outputs are not cassette corners. The transfer receipt must list compatible tensors and newly initialized tensors rather than assuming only the final layer differs.

Keep the reviewed 142-photo cohort, QFL beta-two policy, augmentation stream, optimization schedule, checkpoint rule and R102 evaluation fixed. Record initial states as different by design, but verify paired consumed image tensors. A new explicit constructor contract is needed because the existing paired-loss runners correctly require the same supplied initial state.

The recent 30-epoch recipe produced only 80 optimizer updates, through gradient accumulation, from 1080 batches and 4260 image presentations. It is a fine-tuning budget. A generic or random start losing within that budget would not prove a worse attainable accuracy. Declare whether the new experiment concerns equal-budget usefulness or performance after a longer, adequately checked schedule before examining its recognition results. The prospective protocol is not a validated training notebook, and no new GPU run was launched.

## 5. What the existing curves and earlier crop studies add

The [recorded-curve audit](evidence/initialization-context-r103/recorded-training-curves.json) verifies both returned CSVs and training receipts. The reference arm's mean training box loss falls from 1.3733 in epochs 1–5 to 1.1446 in epochs 26–30. Its native box mAP50–95 means are 0.479668 and 0.472070. The candidate shows a similar pattern. Lower training loss alone therefore does not justify assuming that simply running longer improves recognition.

These native validation curves use the original 664-front annotations. Every validation-label hash was checked against the original manifest. They are not R102 fixed-threshold recognition measurements, and training/validation criteria and epoch-dependent branch weights differ. The traces establish neither overfitting nor convergence, and no new epoch is selected from them.

The [context review](evidence/initialization-context-r103/context-review.md) also preserves the earlier full-image-versus-crop findings. Under that historical checkpoint and reference, the enlarged-crop variant changed misses/duplicates/other extras from 18/14/36 to 17/44/62. That trade-off does not justify adding a crop-merging pipeline now. It also does not prove that every possible context method fails.

## 6. Consequence for the thesis

Keep the main explanation simple: predict an identifiable embedding-cassette front's visible extent and available corners, using information in the full photograph. Compare learning changes with that target fixed. Initialization and context are useful research questions, but their proposals belong in this companion note until experiments produce interpretable outcomes.

The familiar development photographs selected the supplied model and supported repeated later reviews. A new comparison on them remains a development experiment. A claim about new capture conditions needs scenes excluded from the entire cassette-training and model-selection history, including the initializer's history. No independent-scene claim, new model selection, annotation deletion or Word-manuscript revision follows from this diagnostic.

## Primary references

[1] K. He, R. Girshick and P. Dollár, “Rethinking ImageNet Pre-Training,” ICCV, 2019, pp. 4918–4927, doi: 10.1109/ICCV.2019.00502. [Paper and publication record](https://openaccess.thecvf.com/content_ICCV_2019/html/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.html).

[2] R. Girshick, J. Donahue, T. Darrell and J. Malik, “Rich feature hierarchies for accurate object detection and semantic segmentation,” CVPR, 2014, pp. 580–587. [Author manuscript, Section 2.1 and Appendix A](https://arxiv.org/html/1311.2524v5).

[3] T.-Y. Lin et al., “Feature Pyramid Networks for Object Detection,” CVPR, 2017, pp. 2117–2125. [Author manuscript](https://arxiv.org/html/1612.03144v2).

[4] S. Zhang, R. Benenson and B. Schiele, “CityPersons: A Diverse Dataset for Pedestrian Detection,” CVPR, 2017, pp. 3213–3221. [Author manuscript, Section 3.1](https://arxiv.org/html/1702.05693v1).

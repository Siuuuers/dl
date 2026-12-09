# R128: completed rotation return, remaining failures and next hypotheses

9 December 2026, Asia/Hong_Kong.

## Decision

The returned R127 comparison supports **removing added training rotation as a promising research setting for the primary one-to-one head**. Within the matched seed-47 pair, misses fall from 9 to 7 and total extras from 26 to 19. The corner results and diagnostic head have tradeoffs. This is one paired development result; it does not automatically replace the retained seed-46 baseline or establish performance on a new recording.

The current return is sufficiently complete to analyze without repeating training. The saved predictions reproduce the evaluation exactly. A new all-case PDF records all seven remaining misses, all nineteen extras, all four recovered fronts and the complete-pair corner-availability regression. No new model inference or training was performed for this review.

The best next training hypothesis is **realistic, TRAIN-only gripper occlusion with reviewed visible-front labels**. A local neighboring-size check is a useful smaller diagnostic, provided it is used to assess existing weak proposals and can abstain. Do not force partial visible boxes to an average full-cassette size. These proposed methods have not been tested in this return.

## 1. Evidence and the actual comparison

The source is [PR206](https://github.com/Siuuuers/dl/pull/206), reviewed at head `0bed5248d587ef966288649c1f6b62a6bd02b5c0`. Its [public results archive](evidence/training-rotation-r127/colab-results/README.md) binds a complete return by byte count and SHA-256. That complete return was recovered and authenticated, including its saved dense arrays, native predictions, final matches and raw training traces. The public evaluation summary and recovered full summary are byte-identical.

Both arms use the same supplied epoch-173 initializer, seed 47, the historical R113 TRAIN overlay, scale-s Pose26 model, beta-two QFL, and 200-epoch recipe. Each arm consumes 142 images per epoch: 7,200 batches, 28,400 presentations and 463 recorded optimizer updates. The actual label census is 3,998 TRAIN fronts and 7,259 known corners, including 13 empty images. The latest screenshot feedback is **not** a newly corrected or trained label release in this experiment.

The treatment is added random training rotation: sampled between minus and plus five degrees in the control, versus zero added rotation in the candidate. Natural source-image slants remain in both arms. This is not automatic inference-time rotation or camera straightening.

The independent audit reproduces all 7,200 source-order and non-rotation-control comparisons. All 7,200 batch pixel digests differ, as expected under the intended treatment; 7,198 transformed-label digests differ. Equal augmented pixels would be the wrong pairing requirement for this rotation comparison.

Evaluation uses the same twenty development images and forty original-view FP32 forwards from the returned run. Both output heads and both references reuse those forwards. R116 is primary: 666 fronts, 583 with two known corners and 83 with fewer than two. R111 produces the same aggregate results from the same predictions; it is not a second independent experiment.

## 2. Results: separate the matched comparison from the historical baseline

| Output head | Added rotation | Misses | Duplicate extras | Other extras | Total extras | Complete pairs within 5 px / 583 | Within 10 px / 583 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One-to-one, primary | ±5° | 9 | 1 | 25 | 26 | 570 | 582 |
| One-to-one, primary | 0° | 7 | 1 | 18 | 19 | 570 | 581 |
| One-to-many, diagnostic | ±5° | 8 | 2 | 36 | 38 | 571 | 581 |
| One-to-many, diagnostic | 0° | 8 | 3 | 39 | 42 | 569 | 582 |

For the primary head, detection increases from 657/666 to 659/666. Misses decrease by 22.2% and total extras by 26.9%, relative to the paired control. The result satisfies the prespecified primary miss/total-extra comparison: both improve. There are four recovered fronts and two new losses, rather than two recoveries with every other identity unchanged.

| Transition | Stable R116 identities |
| --- | --- |
| Recovered at 0° | `new_000008/R001`, `new_000008/R007`, `new_000011/R055`, `new_000087/R048` |
| Newly missed at 0° | `new_000008/R033`, `new_000010/R034` |

The retained seed-46 result is **10 misses, zero duplicate extras and 15 other extras**. Comparing the new 0° result with that older result gives three fewer misses but four more extras. That cross-seed comparison is descriptive and is a tradeoff; it cannot be presented as the controlled effect of removing rotation. The application model and inference defaults have not been promoted or changed by this review.

The diagnostic head does not share the primary improvement: misses stay at eight while total extras rise from 38 to 42. It also adds two detections on reference-empty images; the primary head remains at zero on all three empty images. Switching heads is not supported as a simple improvement.

## 3. The seven remaining misses are first limited by score

Every remaining primary-head miss has at least one decoded proposal with intersection-over-union (IoU) of at least 0.50 with the reference. **No IoU-eligible proposal clears the fixed object-score threshold, strictly greater than 0.25.** Each case therefore first fails at the score gate, before a possible downstream suppression effect can matter.

The mapping was checked against all 1,614 native one-to-one prediction rows across the two arms. A separate audit reconstructed all 19,320 dense candidate boxes for each missed reference using the pinned inverse-letterbox mapping and confirmed the seven classifications.

| PDF case | Image / reference | Known corners | Visible box, width × height in px | Highest score among IoU-eligible proposals | That proposal's IoU |
| --- | --- | ---: | ---: | ---: | ---: |
| M01 | 008 / R033 | 1 | 53 × 53 | 0.239028 | 0.685086 |
| M02 | 008 / R036 | 0 | 84 × 17 | 0.170806 | 0.534130 |
| M03 | 010 / R034 | 0 | 142.2 × 8.5 | 0.220426 | 0.681894 |
| M04 | 053 / R022 | 1 | 47 × 10 | 0.003988 | 0.643214 |
| M05 | 058 / R019 | 0 | 37 × 22 | 0.094058 | 0.633937 |
| M06 | 058 / R020 | 0 | 26 × 17 | 0.244225 | 0.568740 |
| M07 | 088 / R057 | 1 | 7 × 17 | 0.231549 | 0.643361 |

Four cases are relatively close to the cutoff, at approximately 0.22–0.244; the other three are substantially lower. The diagnostic proposal is selected with the known reference for analysis, not by a deployable oracle. Adequate overlap alone does not establish that the network has correctly interpreted the physical cassette or explain the cause of its low score.

All 583 complete-corner fronts are detected by both arms. The candidate detects 76/83 fronts with fewer than two known corners: 19/23 zero-known and 57/60 one-known fronts. Corner availability is an annotation state, not a measured percentage of occlusion. The remaining misses are not uniformly tiny: M01 is 53 × 53 pixels. A size-only account would miss this distinction.

These observations motivate improving recognition or ranking of partial-front proposals. They do not prove data insufficiency, prove that a larger model is needed, or show that lowering the global cutoff would improve the miss/extra tradeoff. The [earlier fixed low-cutoff study](research-temporal-support-r118.md) recovered six seed-46 fronts at the cost of 123 additional extras under its unchanged pipeline. Those historical counts do not predict the new checkpoint's threshold curve; no new threshold sweep was performed here.

## 4. The nineteen extras and corner tradeoffs remain part of the result

The candidate has one duplicate and eighteen other unmatched predictions. An unmatched prediction can be a poorly fitted box near a real cassette, a competing extent, an ownership problem or a background response. The fixed scorer's category alone does not establish the physical explanation.

Five other extras have zero overlap with any R116 reference. This is a reference-agreement observation, not proof of physical background. Two other extras have greatest overlap close to the matching threshold: image 86 has IoU 0.4951 and image 87 has IoU 0.4635. In image 87, R048 is also successfully detected by a separate output; recovering that cassette does not remove the wider extra. The PDF retains the full neighboring-reference context for review.

Extra counts improve on seven images, removing eleven extras, and worsen on three images, adding four: net seven fewer. Images 88 and 89 each change from three to four extras and together contain eight of the nineteen remaining extras. Image 90 improves from five to one. These are useful areas to inspect before choosing negative training examples; they are not independent recording-level replications.

The primary 5-pixel pair total remains 570/583 but hides seven gains and seven losses. Complete-pair availability falls from 583 to 582. On image 8, R003 remains box-detected, but both predicted corner confidences fall below 0.50 (0.388327 and 0.464060). It therefore loses its former complete-pair success, including the 10-pixel criterion. This is an unavailable-corner case, not a missed box.

On the same 1,211 endpoint identities usable in both arms, mean error changes from 1.852242 to 1.818969 pixels, median from 1.659489 to 1.669018, p95 from 3.824530 to 3.798954, and maximum from 11.313718 to 13.049751. There are 622 improving and 589 worsening common endpoints. Total usable known endpoints increase from 1,214 to 1,218 of 1,226, with seven candidate-only and three control-only usable endpoints. Preserve the conditional-error and availability results together.

## 5. Supervisor proposal: realistic synthetic occlusion

This is a promising new hypothesis when it creates the appearances and visible extents that matter to this task. The project has already tested generic corner masking: the [earlier controlled occlusion study](../occlusion-results-2026-11-14.md) improved covered-corner success from 54/60 to 58/60 on its synthetic test, but clean-image misses stayed at twenty, unmatched predictions rose from 85 to 86, and an empty image gained a detection. That treatment failed its clean-preservation rule. Its historical reference and metric denominators differ from the current study.

A realistic gripper treatment would be a different intervention. Use segmented gripper material from TRAIN photographs, placed in plausible positions and scales, to create visible partial fronts. Review the resulting target labels before any training. Sárándi et al. motivate real-object occlusion augmentation through human-pose experiments; they do not establish a cassette-specific benefit. Ghiasi et al.'s Copy-Paste method explicitly adjusts masks and boxes after compositing, which supports treating target maintenance as part of the augmentation design [1, 2].

For the current visible-front contract:

- Keep the cap/rim with its owning cassette, and exclude gripper, rack and neighboring cassettes from the target extent.
- Covering an interior region need not change the outer visible box. Covering an outer boundary may change it. A foreground mask, reviewed polygon or manually reviewed composite is needed; subtracting a rectangle from a box does not identify cassette pixels.
- Preserve object identity when an occluder leaves disconnected visible pieces. Do not automatically create two cassettes from two fragments.
- A physical lower corner hidden by the pasted gripper becomes unavailable for this visible-only task. Do not move it to the occluder boundary or preserve a hidden coordinate as if it remained visible. The current project label contract uses unknown `(0,0,0)` and visible token 2; verify the actual loss mask instead of assuming another visibility token disables supervision.
- A pre-existing unknown corner stays unknown. Do not invent geometry from neighboring cassettes.
- Review fully hidden, nearly hidden and still-identifiable thin cases separately. Removing a still-identifiable object's label would train it as background.
- Use only TRAIN-derived cutouts and appearance ranges. Do not turn the reviewed DEV failures into training examples by cropping or copying their pixels.

Start with a small preview set, including both intended partial fronts and collateral effects on neighbors. After its labels are accepted, compare one fixed occlusion policy with a fresh otherwise-matched control. Both arms should preserve the same other training choices; the treatment is allowed to change composite pixels and valid targets. Use a separate logged augmentation generator, record applications and skips, and verify that unaffected randomness remains paired.

The real, unchanged DEV images remain the primary outcome. A synthetic challenge set is secondary. Retain misses, duplicate and other extras, empty-image outputs, complete-pair coverage and individual gains/losses. A synthetic-only gain does not justify retention if clean outcomes worsen.

## 6. Lighting: distinguish a new hypothesis from existing augmentation

The R127 recipe already includes HSV augmentation (`hsv_h=0.01`, `hsv_s=0.2`, `hsv_v=0.2`), scaling, translation and horizontal flipping. Adding generic global brightness variation is therefore not automatically a new treatment. Earlier preprocessing/photometric studies have mixed or adverse outcomes; their inference-time results do not settle a training-time augmentation question.

If reviewed failures reveal an uneven-lighting pattern, a mild local shadow or illumination gradient is a distinct candidate. Test it separately from gripper occlusion, with geometry unchanged and with strengths that preserve the visual evidence needed for the labels. Do not assert that the seven current misses are caused by darkness: the current audit establishes their score stage, not a lighting cause.

## 7. Supervisor proposal: neighboring cassette size

The useful question is whether nearby reliable cassettes provide enough context to rank a weak proposal more accurately. A whole-image average cannot safely determine the width or height of every visible front. Perspective, depth, slant, partial visibility, possible format differences and incorrect neighboring detections can all change that average. A correctly labeled visible fragment can be much smaller than its cassette's complete physical face.

Use the following minimal feasibility test before adding model architecture or a box-correction rule:

1. On TRAIN, check leave-one-out prediction of visible dimensions from nearby comparable fronts. Separate complete and partial fronts. Reference-based donors are an oracle diagnostic and must be labeled as such.
2. For a deployable version, use reliable model detections from a local neighborhood at comparable depth. Exclude the queried proposal and duplicate donors. A median and its dispersion are more robust starting summaries than a whole-frame mean.
3. Assess whether this context separates plausible weak proposals from extras while preserving genuine partial fronts. Choose any settings from TRAIN; using the known seven missed references to choose a recovery rule would tune on DEV.
4. Abstain when donors are scarce or inconsistent. Keep the observed visible box and unavailable corners rather than expanding into hidden material. If the signal is weak, retain the simpler pipeline.

The [earlier model-donor geometry study](../context-model-anchors-2026-11-12.md) did not improve strict corner outcomes and did not test recovery of new detections. It does not rule out this smaller ranking diagnostic, but it argues against assuming geometry is already a validated correction. Hu et al. support investigating relative appearance/geometry relationships in object detection; their relation-network results do not validate a hard average-size rule for this project [3].

Whether all physical cassettes share one format or a rack can mix sizes is an open domain question. Equal physical dimensions would still not imply equal image dimensions or equal visible dimensions. No implementation in this review assumes that equality.

## 8. Bounded continuation evidence and reproducibility limits

The public protocol described fresh arms. The actual returned artifacts also bind a continuation overlay, so the completed run must not be described as proven fresh-only.

The recovered short GPU continuation test retains baseline and two fork witness records. All 62 compared field digests agree: four sets of fifteen state-component hashes and two first-resumed-forward gradient hashes around restores after epochs 1 and 3. This review compared retained digests; it did not load the underlying checkpoint tensors or rerun the GPU test. The proof covers the reference rotation arm.

Both roles' epoch-199 ready records bind the same overlay hashes, runtime, source, staging and recipe, and the candidate names the verified control trace. Three overlay source files remain unavailable: `r127_checkpoints.py`, `r127_resume_runner.py` and `r127_state.py`. The public `resume_augmentation_seed_r124.py` bytes match their recorded hash. The final restore event chronology is also unavailable; checkpoint folders do not prove which checkpoints were restored.

This residual source gap limits full executable reproduction. It does not prevent independent scoring of the retained outputs or verification of the finished pair's recorded non-rotation input controls. The complete native saved-output replay matches every aggregate measurement and per-image detail exactly.

## 9. What to do next

First review the all-case PDF with the supervisor and settle any remaining ownership/visible-boundary questions. Preserve the frozen R113/R116 results, and export later label corrections as a distinct reviewed version. New annotation feedback must not be described as already trained.

Next prepare a small realistic TRAIN-only occlusion preview and perform the bounded local-size feasibility check. These preparation steps do not require a long GPU run. Once the preview labels and one treatment policy are fixed, a new paired notebook can test that one hypothesis. Do not combine a new label release, occlusion policy, lighting transform, geometry rule and architecture change into one uninterpretable treatment.

All twenty DEV images and 106 of the 142 TRAIN images share one video; the remaining 36 TRAIN origins are unresolved. The initializer also used development material for selection. More synthetic variants do not create more independent recordings. The findings support development within this camera/video setting; a new real recording with an appropriate split and initialization remains the stronger generalization test.

The current return does not need another unchanged 200-epoch rerun merely to determine whether its primary comparison improved. The remaining work concerns a new, specific hypothesis and the data/label evidence needed to make that test interpretable. Historical R100 manuscript files remain their separately validated edition.

## Sources and retained outputs

- [PR206 public return and binding manifest](evidence/training-rotation-r127/colab-results/README.md).
- [R127 frozen design and executable preparation](research-training-rotation-r127.md).
- [R128 audit and case evidence](evidence/rotation-return-r128/README.md).
- [R114 retained seed-46 comparison](research-training-label-return-r114.md).
- [Prior occlusion study](../occlusion-results-2026-11-14.md) and [prior local-geometry study](../context-model-anchors-2026-11-12.md).
- [1] Sárándi et al. (2018), [Synthetic Occlusion Augmentation with Volumetric Heatmaps for the 2018 ECCV PoseTrack Challenge on 3D Human Pose Estimation](https://arxiv.org/abs/1809.04987). Human-pose motivation; not cassette validation.
- [2] Ghiasi et al. (CVPR 2021), [Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation](https://arxiv.org/abs/2012.07177), especially section 3 on target updates after compositing.
- [3] Hu et al. (CVPR 2018), [Relation Networks for Object Detection](https://arxiv.org/abs/1711.11575). Relative geometry and appearance motivation; not a hard box-size prescription.

The new PDF uses original, hash-verified PNG pixels and vector overlays. Every case has a common crop across original pixels, all intersecting R116 references, control final outputs and candidate final outputs. Dashed raw proposals are diagnostic and are not presented as delivered detections. All current failures and favorable/adverse transitions are retained; maximum-overlap reference IDs do not establish physical ownership.

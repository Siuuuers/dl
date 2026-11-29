# After the intensity experiment

29 November 2026, Asia/Hong_Kong.

The completed PR161 return supports retaining original image values. A separate cached geometry experiment does not support a general repulsion-loss change. The immediate contribution is a more specific explanation of the remaining errors, with duplicates, other unmatched predictions and missed reference fronts kept separate. No annotation, inference default, training objective or model is promoted by this revision.

## Completed evidence

The [intensity return](evidence/intensity-probe-r78-return/README.md) contains 480 inference calls across four fixed checkpoints, three gains, two views and 20 photographs. Its four identity controls exactly reproduce the earlier native predictions. A standalone replay verifies the complete scoring pipeline across all four reference versions.

| Intervention relative to each unchanged checkpoint | Missed fronts | Duplicate extras | Other extras | Complete-pair outcomes |
| --- | --- | --- | --- | --- |
| Gain 0.8 | Increases by 3, 4, 6 and 4. No primary reference is recovered. | Decreases in all four checkpoints. | Changes by 0, +4, −2 and −3. | Every checkpoint loses a ten-pixel success. |
| Gain 1.2 | Changes by 0, 0, +2 and +1. One threshold-near recovery is exchanged for another loss. | Changes by +3, +4, −4 and +2. | Changes by 0, +4, +2 and +1. | Both seed-47 models lose a complete front. No checkpoint has a joint advantage. |

Checkpoint order is seed 46 native, seed 46 constant, seed 47 native, seed 47 constant. Duplicates are part of total extras. These columns describe different consequences and must not be added as if each were a separate physical mistake. One poorly extended box may count as an extra while also leaving a front unmatched.

The [exact-pixel case panels](evidence/intensity-response-r79/case-review/README.md) explain three material changes. Darkening displaces a known corner of new_000008/R011 beyond ten pixels in every checkpoint. Brightening loses the approximately ten-pixel-high new_000007/R013 in both seed-47 models. Its gain-1.2 clipped-pixel fraction is 22.70% inside the fixed reference rectangle, compared with 2.08% in its photograph. The same pixels are still detected by both seed-46 models, so clipping alone is not established as the cause. The only brightening recovery, new_000011/R059 in seed-46 constant weighting, moves from retained IoU 0.4944037 to 0.5000216 and is accompanied by a different lost front.

Eleven fronts remain missed across all twelve checkpoint/gain conditions. The original-view and averaged outcomes, all known-corner groups, continuous errors and conditional denominators remain in the returned evidence. Retained-output changes do not reconstruct decoded candidates before native filtering or suppression.

## Unavailable corners and thin visible material

The [thin-front research note](research-thin-occluded-r79.md) distinguishes visible-front detection, hidden complete extent and actual lower-corner observation. A zero-known-corner label still supplies a box. The native assignment falls back to box agreement when no reference point is available, and the earlier assignment audit found positive supervision for every training front. This does not guarantee successful learning or identify historical optimization causes.

Bi-box Regression and Occlusion-aware R-CNN provide relevant examples of visible/full targets and part visibility. Their added targets and structure require new supervision. Inferring an unseen corner from a learned shape prior would be a different claim from observing that corner in the photograph. A deterministic filter cannot distinguish two hidden geometries that produce the same visible image.

Short height, short width and small area are different properties. The recent feature audit measured all of them, together with aspect ratio and known-corner groups. Feature-pyramid and SNIP research motivates checking effective scale and transformed training exposure. It does not establish a universal size cutoff, and the current detector already has several feature strides. The completed NWD, larger-input, crop and partial-oversampling experiments remain part of the history rather than being presented as new suggestions.

## A new experiment on the repulsion mechanism

The [predeclared cached intrusion diagnostic](evidence/occlusion-intrusion-r79/README.md) uses the older PR158 checkpoint's R74 records. It checks 44,086 foreground assignments and 81 fixed selector records, keeping training and development separate. It performs zero model forwards, model backward passes and optimizer updates.

Repulsion Loss penalizes movement toward a different target. Its RepBox term excludes pairs assigned to the same target. The present probe differentiates an adapted RepGT-family term, with actual cached owners and a decoded-box choice of nonowner because the original paper's pre-regression proposals are unavailable. It does not test RepBox or a combined native-plus-repulsion training objective.

For training assignments with one known corner and predicted width greater than 1.5 times the owner width, 117 of 455 have corrective signal at the opposite horizontal edge and two have adverse signal at the declared 1e−12 derivative tolerance. Another 335 are exactly zero and one has a tiny positive value below the tolerance. Among 25 assigned one-known-corner other-extra selectors, six have corrective signal and nineteen are exactly zero at that edge. All three assigned one-known-corner geometry-miss selectors are exactly zero there. Two nevertheless receive a vertical gradient, so an improvement in a whole-box directional statistic would not establish correction of the motivating width error.

Across all one-known-corner assignments, the adapted term also gives an adverse opposite-side direction in 1,047 of 4,465 training records and 133 of 545 development records. These are local derivatives, not observed trained accuracy or proof that every combination with the native loss would fail. The results do not justify selecting this general term for training.

Only part of the expanded rectangle intersects another annotated front. The remaining area is unannotated rectangle area. Its physical material cannot be identified as gripper, rack or background from the boxes alone. The actual photographs remain necessary for material interpretation.

## Enhancement methods and their prerequisites

The [enhancement and duplicate research note](research-enhancement-duplicates-r79.md) separates brightness, local contrast, noise, blur and occlusion. IA-YOLO demonstrates task-trained filtering, and its experiments also show that a separately applied enhancement model can hurt another detector. Zero-DCE reports useful enhancement and face-detection results in its own setting. Neither supplies a cassette improvement or a corner-fidelity guarantee.

The current result rejects these two fixed global gains as a joint improvement on the four checkpoints. It does not reject every gamma curve, CLAHE setting, denoiser or learned enhancer. Gamma can preserve highlight differences that a clipped gain removes, but also changes contrast and intervention strength. A gamma comparison would therefore be a new specified treatment, not an isolated proof that clipping caused the observed loss. The earlier fixed CLAHE result already failed a joint quality screen on an older checkpoint.

There is no evidence here that sensor noise or optical blur is the common cause of the remaining misses. Sharpening and denoising should not be selected solely because an image looks unclear. A new architecture for learned enhancement would need enough task-specific evidence to justify its added learning problem.

## Next research decision

The next focused diagnostic should measure how the current 137-photograph training policy transforms partial fronts: instance width, height, short side, clipping, label survival and known-corner availability. The earlier augmentation audit used a different 142-photograph composition. A fixed current-package replay would measure the present policy and could identify a specific transform to compare. It would not recover every historical random draw, establish that augmentation caused a miss or by itself justify disabling augmentation.

If useful partial-front evidence is being reduced by that policy, a paired change to the responsible training setting can retain the deployed full-image architecture. If that mechanism is absent, a finer feature level remains a separate architecture hypothesis requiring matched training. A filter comparison should proceed only with a specified appearance mechanism and the same joint detection/corner measurements.

The completed return and cached geometric experiment require no further notebook run. No new GPU run is prepared by this revision. The existing development photographs support these bounded decisions while new captures remain unavailable.

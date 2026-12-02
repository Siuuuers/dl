# R111: clarified visible-front boxes and current error mechanisms

3 December 2026, Asia/Hong_Kong.

**The eight blue/green screenshots support seven existing-box corrections and three appended fronts. The corrected reference makes the unchanged supplied-start primary result worse: 6 misses / 2 duplicates / 19 other extras becomes 11 / 1 / 22. This is an amended measurement of the same detector, not a training regression or an improvement.**

The [evidence index](evidence/annotation-clarifications-r111/README.md) binds the original upload, native-image recovery, prediction-independent annotation review, frozen replay and every favorable/adverse result. The new [R111 reference](../../data/reviews/fronts-2026-12-03-r111/manifest.json) contains 666 fronts, 1226 known lower corners, 583 complete pairs and 83 partial fronts across the same 20 development photographs. The source-bound R100 Word manuscript remains a separate historical edition.

## 1. What the blue and green boxes clarify

All eight uploaded screenshots were reviewed against six exact original 1280-by-720 PNGs. Their encoded bytes and decoded RGB hashes agree with the published R109 source receipt. Mapping used the user-drawn stroke centres and the crop-coordinate labels in the earlier PDF, followed by native-pixel inspection. Enlarged displays add no captured detail. Manual strokes and blurred pixels do not establish subpixel physical boundary precision.

The independent reviewer and root reviewer inspected every marked panel before new scoring. The [accepted mapping](evidence/annotation-clarifications-r111/mark-mapping.json) was frozen separately from the predictions. It does not choose coordinates to make a model agree.

| Mark | Stable original-image identity | Accepted visible box [xmin, ymin, xmax, ymax], pixels | Action |
| --- | --- | --- | --- |
| V01 | new_000008/R033 | [1227, 400, 1280, 453] | Refine existing box; one target includes the upper material |
| V02 | new_000089/R048 | [777, 439, 844, 474] | Narrow existing left extent and refine top |
| V03 | new_000089/R041 | [579, 439, 664.14, 457] | Refine existing vertical extent |
| V04 | new_000008/R037 | [938, 635, 968, 669] | Tighten the finger-adjacent triangular front |
| V05 blue | new_000009/R054 | [684, 466, 721, 493] | Refine existing upper front |
| V05 green | new_000009/R057 | [705, 494, 715, 508] | Append separate lower strip |
| V06 green | new_000058/R019 | [682, 439, 719, 461] | Append upper front |
| V06 blue | new_000058/R020 | [684, 461, 710, 478] | Append middle front |
| V07 | new_000086/R057 | [504, 600, 513, 619] | Narrow existing strip |
| V08 | new_000088/R057 | [508, 598, 515, 615] | Narrow existing strip |

The table shows reviewed pixel coordinates. Near-equal unchanged boundaries retain their old serialized values; the manifest records exact parsed values and negligible decimal serialization differences. In particular, R041 xmax stays 664.14 and the frame-edge R033 xmax stays 1280. All unamended rows and all existing corner tokens are preserved. No instance is deleted.

The previous U03, U09 and U12 holds are now resolved by these user instructions. V05 explicitly identifies the blue upper front and the green lower strip as separate targets. V06 identifies the green upper and blue middle regions as two targets; its lower dark triangle is not a third requested front. **These object-count decisions are user-supplied ownership adjudications. A single gray-value pattern does not independently prove the number of objects or the orientation of their surfaces.** The native review verifies where the marked regions lie and their consistency with the photographs.

All three additions keep both lower corners unknown (`0 0 0`). A rectangle around visible material does not locate a hidden semantic corner. The five already known points within the seven edited rows remain within their revised boxes. The earlier [R110 review](research-annotation-amendments-r110.md) retains the R26/R38 exclusion history; R111 refines that current reference rather than erasing the preceding decisions.

## 2. What changed when the exact same predictions were scored again

The [replay protocol](evidence/annotation-clarifications-r111/protocol.json) was frozen before revised outcome scoring. The execution first reproduces all 80 R110 per-image scores, 2652 reference cases, duplicate-owner sets, extra records and four aggregate measurements exactly. Only after that gate passes does it score the R111 reference. All 2737 saved prediction records and native anchor identities remain identical; no new score cutoff, suppression rule or invalid-output filter is introduced.

Each cell below lists **misses / duplicates / other unmatched outputs**.

| R104 final output set | R110, 663 fronts | R111, 666 fronts | R111 detected fronts |
| --- | --- | --- | --- |
| Supplied cassette initialization, one-to-one primary | 6 / 2 / 19 | **11 / 1 / 22** | **655 / 666** |
| Supplied cassette initialization, one-to-many | 4 / 4 / 29 | **8 / 4 / 30** | 658 / 666 |
| Generic pose initialization, one-to-one | 18 / 0 / 30 | **20 / 1 / 28** | 646 / 666 |
| Generic pose initialization, one-to-many | 15 / 2 / 42 | **18 / 3 / 41** | 648 / 666 |

These are two already trained initializers and their two heads, not four newly trained candidates. All four are measured on the same R111 answer key. The separate generic one-to-one result includes two retained zero-area outputs under the established accounting; R111 does not silently discard them.

### Explain the primary changes without hiding a category shift

The supplied primary retains all six previous misses. The three new fronts are also missed. The tighter new_000086/R057 and new_000088/R057 boxes lose their previous matches. No existing target gains a primary match. Therefore the missed count rises by five, while the target count rises by three.

The image-89 A9195 output previously classified as a duplicate of R041 becomes an other unmatched output under the revised R041 extent. The box remains present. The only current formal primary duplicate is image-89 A9861, owned by R049; its retained matched representative is A9863.

Consequently total primary extras rise from 21 to 23. The duplicate count falling from two to one is not duplicate removal. The output count stays 678: 655 matched outputs plus 23 extras. This exact accounting is more informative than reporting only the favorable-looking duplicate number.

The secondary and generic effects are retained too. Supplied one-to-many loses the image-86 strip and misses all three additions. Generic one-to-one detects the new image-58 R020 but misses the other two additions. Its image-89 R048 representative changes from A17090 to A9543, leaving A17090 as a duplicate. Generic one-to-many misses all three additions and changes that same reference's representative from A9378 to A9543, leaving A9378 as a duplicate. These changes are all in the [complete case record](evidence/annotation-clarifications-r111/replay-details.json.gz).

### Preserve the corner outcomes and denominators

All 583 complete-corner fronts remain detected in every output set. All complete-pair outcomes are identical to R110.

| Output set | Both corners within 5 px | Both corners within 10 px | Denominator |
| --- | --- | --- | --- |
| Supplied one-to-one | 573 | 582 | 583 |
| Supplied one-to-many | 569 | 582 | 583 |
| Generic one-to-one | 560 | 583 | 583 |
| Generic one-to-many | 569 | 582 | 583 |

The two lost supplied-primary strip matches reduce returned known endpoints from 1216 to 1214 out of 1226. Complete-pair stability must not be misreported as unchanged coverage of every known endpoint. Primary partial-front detection is now 72/83. Here partial means fewer than two annotated lower corners; it is not a measured occlusion percentage.

## 3. Why this changes the next research question

R110 had already warned that these very narrow restored fronts were sensitive to boundary changes. The user's subsequent narrower boxes convert that sensitivity into accepted-reference mismatches. The prediction has not vanished, and the object has not necessarily become unrecognizable; its returned visible extent no longer satisfies the declared reference-overlap rule. A failure-stage audit must distinguish that event from an eligible low-scoring candidate and from a suitable candidate removed later.

The classifier follow-up is therefore tied to the **current R111 failure identities**, with separate saved-array stage evidence. The old R108 augmented training probes cannot stand in for these original-photo cases. The current sole duplicate requires inspecting both its extra and matched anchor, because their local classifier directions can differ.

The [focused literature note](evidence/annotation-clarifications-r111/literature-note.md) explains the relevant distinctions using ObjectLab, YOLOv10, Generalized Focal Loss and versioned PyTorch BatchNorm documentation. It keeps model-assisted review separate from label authority, prediction-pair overlap separate from reference overlap, individual scalar requests separate from shared classifier directions, and inference statistics separate from training-batch statistics.

### Saved dense candidates distinguish three failure stages

The full saved one-to-one output has 19320 dense anchors per image before selection. The [fixed current-case cohort](evidence/annotation-clarifications-r111/mechanism/mechanism-cohort.json) retains all 11 current misses: eight are score-gated, two lose eligible scored geometry to later suppression, and one has no dense box meeting IoU at least 0.50. This is a read-only saved-array analysis, not new model inference.

| Current missed front | Maximum dense IoU | Highest score among eligible boxes | Fate |
| --- | --- | --- | --- |
| new_000008/R001 | 0.902602 | 0.216269 | Score gate |
| new_000008/R007 | 0.962923 | 0.037443 | Score gate |
| new_000008/R033 | 0.926494 | 0.132410 | Score gate |
| new_000009/R057 | 0.591225 | 0.267135 | Later box suppression |
| new_000011/R055 | 0.743381 | 0.204949 | Score gate |
| new_000053/R022 | 0.759695 | 0.000354 | Score gate; selected eligible anchor also outside top 300 |
| new_000058/R019 | 0.841218 | 0.114895 | Score gate |
| new_000058/R020 | 0.510228 | 0.182423 | Score gate |
| new_000086/R057 | 0.541166 | 0.259714 | Later box suppression |
| new_000087/R048 | 0.884868 | 0.238186 | Score gate |
| new_000088/R057 | 0.358516 | No eligible box | No eligible dense box |

Maximum IoU and maximum eligible score need not come from the same anchor. The selected anchor is the highest-scoring eligible box, with exact-score ties broken by anchor ID. The score gate is strictly greater than 0.25. Image-53 R022 has both low scores and candidate-pool exclusion; the stage ordering must not hide that additional restriction.

The revised image-88 strip is only 7 pixels wide. Its best dense box reaches IoU 0.358516, so a pure score change with those boxes held fixed cannot recover it under the declared matcher. Image-86 and image-9 already contain eligible above-cutoff geometry before later suppression. Those cases instead require investigating candidate extent and ordering against the actual suppressor. These statements concern the stored box geometry and pipeline; they do not prove an optical cause or establish that a trained score or geometry treatment will help.

## 4. Completed classifier experiment at the current failures

The [fixed protocol](evidence/annotation-clarifications-r111/mechanism/mechanism-protocol.json) and [complete findings](evidence/annotation-clarifications-r111/mechanism/mechanism-findings.md) record the next bounded experiment. It uses the existing supplied-start final checkpoint, exact original images and current R111 targets. All eleven misses remain in the cohort. The geometry-limited image-88 case has no substituted classifier anchor. The remaining subjects include both boxes in the sole duplicate pair, both suppressors for the newly localized suppression misses, eight detected-partial controls and nine complete controls.

The two suppressor probes were added prospectively after the saved-stage audit and before any model call. Both earlier preparations and their reasons remain in the history. The final plan was independently reviewed, hashed and executed once. It contains 32 cohort rows and 31 measured anchors across nine photographs.

### What was actually measured

Only the one-to-one classifier parameters receive derivative calculations; weights, features and inference BatchNorm statistics stay at the fixed state. The current native assigner supplies detached targets. The beta-2 QFL objective keeps its unweighted normalization, class gain 0.5 and declared final one-to-one coefficient 0.9. This is a single-image hypothetical classification objective on development images. It does not replay historical training batches or AdamW updates.

For a selected logit z and classification component L_k, the reported first-order direction is

\[
D_k=-\nabla_\theta z^T\nabla_\theta L_k.
\]

Positive D means an infinitesimal ordinary-gradient descent step on that component raises the logit. The five components are selected-reference foreground, other foreground, and native-background anchors geometrically owned by the same reference, another reference, or no reference at IoU at least 0.50. Those geometric groups do not certify physical background. Every partition reconstructs the native objective and gradient within the predeclared bounds. The detailed values are scale-dependent derivatives, not observed probability changes or proposed learning rates.

### Missed candidates: eight upward directions and two downward

Of the ten selected eligible miss anchors, eight have upward combined classifier directions and two have downward directions: new_000008/R007 and new_000086/R057. Five selected miss anchors are native foreground, each below its quality target; four agree with their own score-raising term, while image-86 does not. The other five selected miss anchors are native background alternatives. Their individual zero-target terms request decreases, even though four receive an upward combined direction through shared parameters.

An evaluation-matching box is therefore not automatically a native foreground positive. For new_000008/R007, the selected highest-score eligible anchor A14877 belongs to classifier level 1. Its actual native foreground anchor A474 belongs to level 0 and has score 0.020686 against quality target 0.895744. The classifier parameters of those levels are separate, so that reference's foreground gradient has exactly zero projection onto the selected level-1 logit. The target still has a foreground term; it belongs to another candidate.

For new_000086/R057, foreground contributions are +26.916263 from its own reference and +6.079980 from other references. Opposing background contributions are -21.573780 from geometrically other-reference boxes and -11.527102 from boxes without qualifying reference overlap. The net is -0.104641. No same-reference native-background anchor exists in that partition. This identifies the local cancellation; it does not establish that weakening all background supervision would improve recognition.

### Relative ordering changes the interpretation

For the two suppression pairs, define the margin as the eligible candidate's logit minus its surviving suppressor's logit. A positive change in this margin favors the eligible candidate. The saved scores, boxes and final outputs stay unchanged throughout the calculation.

| Current missed front | Eligible / suppressor | Current logit margin | First-order margin direction |
| --- | --- | --- | --- |
| new_000009/R057 | A10328 / A10168 | -0.156992 | **+0.689064** |
| new_000086/R057 | A12383 / A12384 | -0.064358 | **+2.238871** |

Both local margins improve. Image-86 is especially informative: the eligible logit direction is -0.104641, but the suppressor's is -2.343512. The eligible candidate loses less, so its relative ordering improves. Neither result establishes a finite ranking reversal, unchanged geometry during training or a recovered detection.

The sole duplicate gives a different trade-off. Both surviving image-89 R049 outputs are native background alternatives; its current foreground assignment is a third anchor, A9862, absent from the final outputs. Shared foreground contributions outweigh the background terms at the two survivors. The extra A9861 has direction +1.785758, while the matched A9863 has +0.204473. Thus a general score increase is not a sufficient acceptance criterion. The summed background contribution is downward at all 31 selected logits, including duplicates and suppressors; reducing it could raise unwanted outputs as well as missed candidates.

### Controls limit the conclusion

All nine complete controls use classifier level 1, whereas nine of the ten measured misses use level 0. Every selected Jacobian is exactly zero outside its own classifier level. All eight complete controls with a defined subject level are cross-level; the image-88 subject has no eligible level. Image-58's partial control is cross-level too, and image-53 has no detected partial control. These were retained under the fixed selection rule. Their aggregate directions cannot isolate visibility as a causal variable. Several detected complete controls are already above their own quality targets, so a downward direction is not automatically adverse.

### Execution and independent verification

The study executes **one checkpoint load, nine full forwards, 140 component-gradient calls, nine native-gradient calls, nine direct-logit-gradient calls and 31 selected Jacobians**. There are zero optimizer/EMA updates, finite parameter steps, new recognition evaluations or BatchNorm-mode sweeps. Summed per-image compute is 17.731 seconds after environment and asset recovery, excluding import and artifact compression.

Before any derivative for each image, the full dense outputs pass the fixed correspondence gate. The maximum coordinate difference is 0.000580 pixels and maximum probability/visibility difference is 0.00002122. Input hashes, strict score-gate identities and selected probe eligibility agree; full top-300 membership and order also agree in all nine images. All state is restored. The [independent arithmetic review](evidence/annotation-clarifications-r111/mechanism/independent-arithmetic-review.md) recomputes 173880 direct derivatives, all 140 component vectors, all 31 Jacobian projections and both margins from retained arrays. Its maximum projection discrepancy is approximately 2.84e-14. The raw arrays and every adverse case remain available.

The next proposed mechanism test is a [separately frozen normalization-statistics comparison](evidence/annotation-clarifications-r111/next-diagnostic.md). That document is a design, not an additional executed experiment. It follows from the remaining gap between favorable current classifier directions and the historical trained outcome; it does not assert that normalization caused the misses.

## 5. Training decision

These six photographs belong to the actual R104 validation set, as established by the [R110 membership audit](evidence/annotation-amendments-r110/training-membership-audit.json). None of the 20 atlas photographs belongs to its 142-image TRAIN set. R111 changes a separately versioned recognition reference and does not alter the 3999 consumed training instances, checkpoint weights, final prediction tensors or application defaults.

There is therefore no labels-only 200-epoch treatment to run from these amendments alone. If a future native TRAIN review changes supervision, freeze that release and compare it with an equally trained old-label control using the same initialization and update budget. A warm-started candidate compared with an uncontinued old model would mix label effects with extra optimization. Generic pretraining and random initialization remain separate questions.

The present work can justify a narrower experiment, but an upward logit by itself would not establish a recovered detection. A candidate must still improve the declared recognition objective with the complete miss, duplicate, other-output and corner accounting retained. Reused development photographs do not become an independent test through further analysis.

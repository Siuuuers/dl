# R116: marked box corrections and a bounded TRAIN assignment test

3 December 2026, Asia/Hong_Kong. This companion follows the [R115 diagnostics](research-model-diagnostics-r115.md) and preserves the separately validated R100 Word manuscript.

## Decision and deliverables

Keep the current detector, beta-two QFL and inference settings. Correct three existing development-reference boxes and improve the visual review so neighboring labels remain visible. The fixed-output replay leaves every detection and corner outcome unchanged. The actual-TRAIN assignment experiment changes only one of nineteen one-known-corner positives per checkpoint, with no newly eligible positive and a lower average quality target. This sample provides insufficient evidence to select a new training rule.

The next useful comparison should cover the thin training fronts that this sample did not include. There are ten source TRAIN fronts with one known corner and a shorter box side at most 12 pixels; none was among the nineteen one-corner targets forwarded in the present test. This is a concrete coverage limitation, not a reason to discard the existing results or claim the hypothesis has been disproved.

- [Two-page marked-reference review](evidence/annotation-assignment-r116/marked-review/marked-front-amendments-r116.pdf): original user marks, original pixels, all neighboring reference IDs, accepted boxes and unchanged candidate outputs.
- [R116 reference manifest](../../data/reviews/fronts-2026-12-03-r116/manifest.json): exact before/after coordinates, stable identities and source hashes.
- [Reference replay and sensitivity](evidence/annotation-assignment-r116/reference/replay/README.md): all four output sets, eight fixed edge variants and retained failure identities.
- [Actual-TRAIN experiment](evidence/training-assignment-r116/README.md): frozen inputs, native execution, full results, independent arithmetic review and lossless evidence capsule.

## 1. What the colored marks establish

The green image-53 region already has identity **R022**. The purple lower-right image-88 region already has identity **R051**. The R115 extra panels showed only the maximum-IoU comparison reference, concealing neighboring labels. Their absence from those panels was a presentation omission, not absence from the annotation files.

Independent registration maps the marked screenshots back to the original 1280-by-720 images. Colored strokes have roughly 0.6-1.3 original-pixel half-width, and some visible boundaries are blurred. Registration supports identifying the intended region; it does not turn a marker centerline into an exact physical edge. The [independent review](evidence/annotation-assignment-r116/reference/independent-review/independent-review.json) and [root mapping](evidence/annotation-assignment-r116/reference/mapping.json) retain both estimates and conservative decisions before rescoring.

| Existing front | Adopted amendment in original pixels | What remains fixed |
| --- | --- | --- |
| Image 53 / R001, purple large front | Right edge 749.13 to 752 | Left 640, top 0, bottom 40; both known corners |
| Image 53 / R022, green wedge | No coordinate change | Existing approximately [639, 0, 686, 10]; known left corner and unknown right slot |
| Image 88 / R050, cyan upper front | Bottom 461.37 to 455.5 | Other sides; known right corner at approximately (832.77, 455.20) |
| Image 88 / R051, purple lower-right front | Left 802 to 808; top 451.99 to 455.5 | Right 830.5, bottom 475; known right corner at approximately (829.27, 474.11) |

Image 53's large front appears to continue into the clipped top edge at the upper right, so its top remains zero. The green wedge's side extrema remain too blurred to justify replacing both sides by the drawn centerlines. Distinct visible-front envelopes can overlap; forcing neighboring rectangles apart is not an annotation rule.

The release changes four box edges in three existing rows across two photographs. It adds and removes no instance, preserves every corner token, and preserves every unamended row byte. Counts remain **666 fronts, 1226 known corners and 583 complete pairs**, with 23 zero-known and 60 one-known fronts. All twenty development image names are outside the actual 142-image TRAIN cohort. These edits therefore change the evaluation reference, not consumed training supervision. Filename disjointness does not prove capture-session independence.

## 2. Unchanged predictions against the corrected reference

The R116 manifest and the four-edge sensitivity plan were frozen before new-reference scoring. The original R111 measurement and detailed outputs first pass an exact production-scoring gate; independent scalar matching and corner calculations then verify the baseline. All saved predictions, scores, native/final anchor IDs and suppression decisions remain fixed.

| Returned checkpoint and head | Misses | Duplicate extras | Other extras | Complete pairs within 5 px | Within 10 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corrected-label candidate, one2one | 10 | 0 | 15 | 570/583 | 583/583 |
| Fresh original-label control, one2one | 11 | 3 | 18 | 567/583 | 582/583 |
| Candidate, one2many | 7 | 1 | 24 | 571/583 | 583/583 |
| Control, one2many | 8 | 3 | 28 | 570/583 | 582/583 |

All four rows remain identical to R111. There are no gained/lost reference identities, representative-anchor changes, extra-category/owner changes, endpoint-availability changes or endpoint-error changes. Some numerical box IoUs change without crossing the matching boundary. Corrected annotations are not themselves an improvement in learned recognition.

The two marked extra predictions remain unmatched under the fixed IoU requirement:

| Candidate extra | Compared R116 front | IoU | That front's current result |
| --- | --- | ---: | --- |
| Image 53 / A246 | R001 large front | 0.375824 | Matched by A14842 |
| Image 53 / A246 | R022 green wedge | 0.251831 | Missed |
| Image 88 / A17089 | R050 upper front | 0.170808 | Matched by A17009 |
| Image 88 / A17089 | R051 lower-right front | 0.179711 | Matched by A9541 |

These geometric comparisons do not certify physical ownership or background. They explain why the current extra boxes are not accepted as the marked fronts: they do not overlap either corresponding reference sufficiently. In image 88, both outlined fronts already have their own accepted detections.

### Boundary sensitivity

Each of the four amended edges is separately moved by minus and plus one original pixel, yielding eight fixed variants. Each variant rescores both full affected images, with all competing references and all four output sets; the other eighteen image results are unchanged. All outcomes above remain fixed. The experiment retains all signed variants and never chooses annotation coordinates by a better score.

The R050 bottom-minus-one variant would put the boundary at 454.5 while its retained known corner is at 455.20. This is explicitly flagged as a numerical stress test, ineligible as an accepted annotation. Its corner is neither moved nor masked. The sensitivity band is not a statistical confidence interval.

The current ten missed rows and all relevant predictions/anchors are byte-identical to their R111 counterparts. Verified carry-forward therefore preserves the existing stage decomposition: **eight score-gated misses, one suppression miss and one without eligible dense geometry**. No extra detector or dense-stage replay is needed to infer this identity. The replay evidence contains all missed IDs and the hash-bound carry-forward check.

This carry-forward does not extend to the R115 development-reference assignment targets. Assignment involves all competing references, including the amended detected boxes. No native assignment replay against R116 development labels was executed; R115's q/owner results remain R111-conditioned. The actual-TRAIN experiment below is separate evidence using its own verified training labels.

## 3. Testing the assignment hypothesis on actual TRAIN inputs

### Question and scope

The R115 development study suggested that a box-focused quality definition might select better visible extents for fronts with exactly one known corner. The present study tests that same narrow intervention on actual corrected TRAIN supervision, preserving the existing corner objective and every competing target. It changes only the one2one assigner's quality for exactly-one-known post-augmentation targets from the native mean of nonnegative CIoU and known-corner OKS to nonnegative CIoU alone.

Zero- and two-known pair formulas remain native. The entire one2many branch remains native. Selection, conflict resolution and quality normalization are recomputed, so the experiment does not simply replace the score of a chosen positive.

Both returned final EMA checkpoints use the same corrected TRAIN dataset: **142 photographs, 3998 fronts, 7259 known corners, 3397 two-known, 465 one-known and 136 zero-known fronts**. This is a current-state diagnostic, not another original-versus-corrected-label training comparison.

### Prediction-independent selection

One newly seeded native augmentation pass uses the established seed-46, batch-four, 1280-pixel rectangular recipe. Mosaic and close-mosaic are zero throughout that recipe. Before any detector execution, select the first all-nonempty batch and first batch including an empty image that each contain all three post-augmentation corner-availability groups. Preserve every target in each batch. This fixes eight images and **201 targets: 11 zero-known, 19 one-known and 171 two-known**.

The original-pixel and corrected-label hashes, selected augmented tensors, affine transforms, retained source rows and corner-availability changes are retained. This newly seeded pass does not reconstruct historical epoch-199 input tensors or optimizer state. Selection is based on labels, not predicted success or failure.

### Native execution

Run the unfused FP32 model in TRAIN mode with current-batch BatchNorm. Use native end-of-run E2ELoss weights, 0.9 one2one and 0.1 one2many, with the existing beta-two QFL wrapper on both heads. Each selected batch starts from the original checkpoint state. Restore parameters, all buffers, modes, caches and RNG afterward; do not accumulate BatchNorm adaptation.

Execution completes **two checkpoint loads, four detector forwards, eight native E2ELoss calls, sixteen PoseLoss26 branch calls and sixteen native assignments**. There are no backwards, optimizer/EMA updates or recognition evaluations. The loop takes approximately **19.71 seconds**, with measured peak process RSS **1,274,896,384 bytes**. These CPU timings include this diagnostic's runtime work, not a training-time or camera-FPS claim.

Before execution, a preparation-only correction replaced a NumPy aggregation of native branch losses with the actual native E2ELoss call. Both preparation versions remain retained; inputs, conditions, selection and execution budget did not change. All four completed model states restore exactly. Temporary changes in 378 BatchNorm buffers per forward do not persist.

The [independent saved-array review](evidence/training-assignment-r116/review/README.md) checks source inputs, target packing, decoded geometry, quality arithmetic, source-row mappings, the first five native loss components and FP32 branch aggregation without loading a model. Maximum reconstructed q error is 2.98e-7 and maximum loss discrepancy 2.39e-6, within the declared combined absolute/relative bounds. It does not re-observe the original forwards, prove restoration independently of the execution receipt, or reconstruct uncaptured pre-clamp RLE values. The lossless capsule separately reconstructs all ten original input/result NPZ files with exact hashes.

## 4. TRAIN results: little reassignment in the selected larger fronts

Every one of the 201 targets in each checkpoint receives one positive in both conditions. All nineteen one-known positives already meet ordinary box IoU 0.50 before the intervention.

| One-known group, 19 targets per checkpoint | Candidate native | Candidate CIoU-only | Control native | Control CIoU-only |
| --- | ---: | ---: | ---: | ---: |
| Positives with box IoU at least 0.50 | 19 | 19 | 19 | 19 |
| Mean assigned box IoU | 0.868171 | 0.870594 | 0.862105 | 0.866438 |
| Mean class-quality target q | 0.931931 | 0.869974 | 0.928954 | 0.865955 |
| Selected proposals with existing p > 0.25 | 18 | 18 | 19 | 19 |
| Selected proposals with p < q | 18 | 15 | 18 | 16 |

Only one positive identity changes per checkpoint. For the candidate, image 18's source TRAIN line 26 (retained local target row 25) changes from A17813 to A17733, improving IoU **0.839116 to 0.885155** while selecting an existing score **0.480688 to 0.352018**. For the control, image 101's source TRAIN line 52 (retained local row 51) changes from A11608 to A11767, improving IoU **0.860966 to 0.943288** while selecting scores **0.436509 to 0.251355**. Local rows are zero-based post-augmentation identities; the evidence provides their original TRAIN-line mapping. These are different already-existing predictions, not scores updated by learning.

Candidate q falls for all nineteen one-known targets, even though eighteen retain the same positive anchor. In the control, q falls for eighteen and rises for the one switched target. This intervention mostly changes score-supervision scale in the selected sample. A smaller scalar loss under a changed target does not demonstrate improved detection.

All eleven zero-known and 171 two-known targets retain exactly the same positive identities and q values. Their normalized classification and box contributions can still change because the shared batch target-sum denominator falls. Candidate denominators change **89.565338 to 88.674286** in the mixed batch and **99.462814 to 99.176674** in the nonempty batch. All one2many losses, owners and targets remain exactly identical.

The candidate one2one classification scalar changes slightly upward in the mixed batch, **0.149081 to 0.149387**, and downward in the nonempty batch, **0.113219 to 0.110644**. The changed assignment also changes which corner samples are used. All native loss components, including adverse differences, remain in the evidence. RLE's reported scalar is zero in these calls; sigma tensors are present, and the native implementation clamps its RLE result at zero. Unclamped values were not captured, so zero is not interpreted as skipped computation or perfect localization.

## 5. The consequential coverage blind spot

A post-outcome descriptive check finds that the nineteen selected one-known targets have transformed shorter sides of **25.86-75.19 pixels**, with median **46.29 pixels**. None is at most 12 pixels. Their corresponding unaugmented source boxes also have minimum side at least 24 pixels. The missed development wedge R022 is approximately ten pixels high.

The actual source TRAIN one-known cohort contains **ten fronts at most 12 pixels on the shorter side, across nine photographs**. Eight survive the already traced seed-46 augmentation pass as one-known targets; two are dropped by native augmentation. None was in the two model-forwarded batches. Their exact source identities, dimensions and retention status are preserved in the geometry-coverage evidence. The threshold and coverage analysis are explicitly post-outcome, not retroactively preregistered.

This limits the conclusion to the observed larger fronts. It does not establish that the proposed rule fails for thin fragments, that augmentation causes the current misses, or that these ten TRAIN examples are sufficient. The next comparison should freeze this small-source cohort, native augmentation/retention rules and suitable complete-front/empty controls before new predictions. Count dropped cases and newly unknown corners explicitly. Its purpose is to decide whether the proposed assignment rule reaches the intended regime before a costly paired training run.

R115 and R116 also differ in dataset, augmentation and normalization context. Their different assignment effects cannot be attributed solely to moving from development data to TRAIN data.

## 6. What research contributes and what should happen next

TOOD's task-aligned learning couples classification score and localization quality in assignment and target weighting [1]. That motivates inspecting both the selected anchor and the target q. It does not establish the optimum quality formula for a two-corner cassette annotation. The pinned native pose implementation, rather than the paper's name, defines the tested behavior.

Generalized Focal Loss supports continuous quality supervision [2]. Here q is a normalized assignment target, not simply ordinary evaluation IoU or a calibrated probability that a physical cassette exists. Lowering q for eighteen unchanged positive anchors is a substantive treatment even when their geometry does not change.

TIDE motivates separating error mechanisms and evaluating saved outputs with a fixed reference [3]. The project's miss/duplicate/other-extra and pipeline-stage accounting is not presented as a TIDE implementation or TIDE dAP measurement. In particular, an unmatched box near a real cassette is not automatically a physically empty-background example.

The practical sequence is now:

1. Use the corrected R116 reference and show neighboring IDs in further visual review.
2. Keep current architecture, QFL and inference settings while checking the same assignment contrast on the thin-source TRAIN cohort, with all cases retained in the accounting.
3. Only if that comparison exposes a useful assignment change, separate positive selection from reduced class-target scale and inspect the combined model update before declaring a full training treatment.
4. Test any selected training treatment with its own equal-budget control, fixed reference and complete miss/extra/corner outcomes. A second paired seed of the already completed label correction remains a separate thesis-confirmation question.

No new GPU notebook is needed for the completed R116 work. The thin-source comparison and any later training are prospective, not secretly executed or counted as improvement. These repeatedly used development photographs and reused TRAIN inputs establish neither independent-scene generalization nor capture-session independence. No new photography or robot-control design is required to complete this review.

## Primary references

1. C. Feng, Y. Zhong, Y. Gao, M. R. Scott and W. Huang, "TOOD: Task-Aligned One-Stage Object Detection," ICCV, 2021, pp. 3510-3519. [Primary paper](https://arxiv.org/abs/2108.07755). Section 3.2 defines task-aligned assignment and normalized targets.
2. X. Li et al., "Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection," NeurIPS, vol. 33, 2020, pp. 21002-21012. [Primary paper](https://arxiv.org/abs/2006.04388). Continuous class-quality targets and QFL; the local beta-two wrapper and native source hashes are retained separately.
3. D. Bolya, S. Foley, J. Hays and J. Hoffman, "TIDE: A General Toolbox for Identifying Object Detection Errors," ECCV, 2020, pp. 558-573. [Primary paper](https://arxiv.org/abs/2008.08115). Error decomposition motivates analysis, without substituting its metric for this project's fixed accounting.

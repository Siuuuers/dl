# Context belongs in the input; the target still needs a physical meaning

1 December 2026. This note reviews rack context for tiny visible embedding-cassette fronts and the completed frozen-output padding diagnostic. It makes no official annotation change and runs no new inference or training. The machine-readable source register, historical comparison records and diagnostic record are in [context-review.json](context-review.json). The [independent audit](probe-audit.md) reproduces all geometry records, model count vectors and transition ledgers.

## Recommendation

Keep the visible-front target and allow the detector to use the surrounding photograph. Do not expand a front's annotation merely to include a helpful rack feature. The current full-image procedure already supplies those surrounding pixels. A larger annotation changes the extent that the model is asked to predict; by itself it supplies no additional input pixels, magnification or optical detail. The existing [annotation definition](../../../annotation-definition.md) and [R73 boundary review](../../research-boundary-context-r73.md) already make this distinction.

The useful part of the proposal is the hypothesis that a rack edge, stack pattern or adjacent cassette can help identify an ambiguous visible fragment. That is plausible, but neither the presence of those pixels nor the network's receptive field proves useful reliance on them. Our current evidence does not measure which context the checkpoint uses. It also does not establish that a very small visible box must fail, or that every remaining miss lacks training data.

| Change | What changes | What it can establish |
|---|---|---|
| Enlarge an evaluation box while keeping predictions fixed | The reference geometry and matching relation | Sensitivity to a different target definition; no learned improvement |
| Enlarge a training box | Supervision for extent and potentially assignment | A different learning problem; its benefit would need a controlled training comparison |
| Supply an input window with surrounding pixels | The model input and possibly object scale/padding | The effect of that complete input procedure, while retaining the physical output target |
| Obtain a clearer or closer real photograph | Captured visual evidence | Potentially more observed detail; a separately controlled acquisition comparison is required |

A tight enclosing rectangle can legitimately contain rack or gripper pixels between visible parts of the front. The rule is about the rectangle's extrema: each outer side follows visible material belonging to that front. It does not require every interior pixel to belong to the cassette. Conversely, padding beyond those extrema simply to include rack material creates a different box target. Unknown physical corners remain unknown in either case.

## Three primary precedents and their limits

**R-CNN separates input padding from the original proposal.** Girshick et al. explicitly add context when preparing a proposal's CNN input. Their padding is expressed in the transformed input coordinate system. This provides a concrete precedent for giving a model surrounding pixels without calling that surrounding material part of the object. It does not prescribe a cassette margin or justify reopening the completed crop pipeline. [R-CNN, §2.1 and Appendix A](https://arxiv.org/html/1311.2524v5)

**FPN addresses feature representation at different scales.** Lin et al. combine coarse semantic information with finer spatial features and show the importance of high-resolution maps for small objects. Enlarging an annotation rectangle does not perform that operation: it neither increases the source fragment's pixel count nor changes feature-map resolution. This is a distinction between mechanisms, not evidence that our already trained detector needs an additional pyramid or that an FPN modification would solve its partial-front failures. [FPN, §1, §3 and §5.1.1](https://arxiv.org/html/1612.03144v2)

**CityPersons defines visible and full-body targets separately.** Its visible box encloses the visible instance segment; the full-body box is a distinct amodal annotation. The useful lesson is to state which physical quantity a box represents. Their pedestrian convention does not determine cassette boundaries. Uniform padding into a rack is not an estimate of a cassette's hidden full extent and supplies no observed hidden-corner coordinate. [CityPersons, §3.1 and Figure 2](https://arxiv.org/html/1702.05693v1)

The Faster R-CNN shared-feature paper and the effective-receptive-field study were also checked as background; the JSON preserves their primary-source links. They do not establish how this particular checkpoint uses rack context. No external paper's accuracy improvement is transferred to the cassette task.

## The project has already tested added crop context

The historical comparisons below concern the PR158 reviewed-label checkpoint and their named reference versions. They are not R102 rescoring results and are not results for the historical main QFL checkpoint. Counts are **misses / duplicates / other extras**; the total extra count is the sum of the last two columns.

| Completed comparison | Full-image control | Treatment | Additional observation |
|---|---:|---:|---|
| R71 additional crops at original scale, R73 reference | 18 / 14 / 36 | 17 / 11 / 40 | One box recovery; 10-pixel complete-pair successes fall from 583 to 581 |
| R71 enlarged additional crops, R73 reference | 18 / 14 / 36 | 17 / 44 / 62 | Two gains and one loss; 5-pixel complete-pair successes fall from 572 to 566 |
| R72 wider targeted crop confirmation, reproduced in the R73 matrix | 18 / 14 / 36 | 18 / 13 / 36 | Six local views confirm one duplicate removal; this deletion-only rule cannot recover misses |
| R73 tighter targeted crop confirmation, R73 reference | 18 / 14 / 36 | 18 / 14 / 36 | Zero removals; returned arrays equal the full-image baseline |

Sources: [R71 completed crop comparison](../../research-crop-context-r71.md), [R72 targeted confirmation](../../research-targeted-crop-r72.md), and [R73 smaller-window comparison](../../research-boundary-context-r73.md). Each complete-corner denominator is 583. The original R72 note names R67; the later R73 matrix explicitly reproduces the same outcomes under the corrected R73 reference.

R71's original-scale arm changes both context and the number of candidates available to merging. Its enlarged arm also changes resizing, interpolation, tensor shape and candidate count. These are not isolated measurements of context. R73's tighter windows hit a 256-pixel minimum, so six windows were unchanged and only three changed; that result does not identify a universal optimal margin.

The earlier [R68 review](../../research-partial-detection-r68.md) had already recorded adverse larger-whole-image trials and the difference between a small box, an eligible box below the score gate, and no eligible geometry. Its reflected-output union gained eight partial fronts under R67 but added five duplicates and five other extras; all three tiny focus targets remained missed. [R69](../../research-detection-decisions-r69.md) then distinguished candidate availability, score ordering and suppression. None of these findings supports treating rack-inclusive annotation as an untried input-context intervention.

The current [requirements](../../requirements.md) retain simple full-image inference. Another crop-size sweep would repeat a completed direction without resolving the proposed target-definition question.

## Completed geometry diagnostic

The completed check keeps all **658 R102 fronts** and all stored model outputs. It pads the boxes of the **75 fronts with fewer than two known corners**, using fixed margins of 0, 5 and 10 source-image pixels. All other reference boxes, instance IDs, point coordinates and availability flags stay fixed. This subgroup describes annotation availability, not a measured occlusion percentage. The descriptive slice with a short side of at most 16 pixels contains **11 fronts**; none is removed from evaluation. [Full summary](padding-summary.json)

For a box \(B=(x_1,y_1,x_2,y_2)\), define the hypothetical padded rectangle by

\[
B_p=(\max(0,x_1-p),\max(0,y_1-p),\min(W,x_2+p),\min(H,y_2+p)),
\]

where \(W=1280\), \(H=720\), and \(p\in\{0,5,10\}\). The zero arm retains the official reference exactly, including its recorded serialization. The padded arms are diagnostic alternatives and are not exported as labels.

The check records area expansion, overlap with neighbouring reference rectangles, and the overlap of the original target with its padded alternative. It first reproduces all eight nominal R102 measurements, then rematches every frozen output set against the two padded alternatives. Its ledgers retain gained, lost and reassigned stable identities, selected prediction IDs, and five-/ten-pixel complete-pair transitions. All complete-front rows remain in matching because changed overlap could redirect a prediction away from a neighbouring front. The independent audit found no complete-front state changes in these particular runs. [Geometry records](padding-geometry.json), [audit receipt](probe-audit.json)

The reported neighbour comparisons use each neighbour's **original** box. They do not compare two simultaneously expanded partial boxes. Neither rectangle intersection proves physical ownership. The added rectangle area must not be called a rack-pixel or background-pixel fraction: we have no material segmentation mask establishing that composition.

| Padding | Original-box oracle below IoU 0.50, all partial fronts | Same failure in the 11 shortest partial fronts | Partial fronts intersecting more original neighbours | Historical main QFL misses / duplicates / other extras |
|---|---:|---:|---:|---:|
| 0 px | 0/75 | 0/11 | 0/75 | 20 / 1 / 26 |
| 5 px | 12/75 | 5/11 | 44/75 | 19 / 1 / 25 |
| 10 px | 58/75 | 11/11 | 53/75 | 48 / 0 / 55 |

The original-box oracle asks how a hypothetical exact prediction of the original visible rectangle would score against the altered reference. It is not a network prediction. Median oracle IoU across the 75 partial fronts falls from 1.000 to 0.610 at 5 pixels and 0.414 at 10 pixels. The exact zero-margin evaluation preserves the original labels; tiny pre-existing serialization excursions beyond the image boundary are clipped only for the geometric area descriptors.

The 5-pixel main-QFL result combines **4 new matches and 3 lost matches**, leaving one fewer miss overall. At 10 pixels, **1 front gains a match and 29 lose their match**. These are changes in the reference-matching relation, with all 665 main-QFL output records held fixed. The lower 5-pixel miss count and the zero-duplicate 10-pixel count are therefore not detector improvements. All eight output-set comparisons and their identities remain in the summary, including the supplied and fresh paired arms.

### A simple exact-target illustration

Using rounded nominal coordinates, `new_000053/R022` spans \([639,0,686,10]\): a 47 by 10 pixel top-clipped front. Suppose a hypothetical detector returns that original visible box perfectly. The following calculation changes only the reference:

| Source-pixel padding | Hypothetical reference size | Original perfect box's IoU against that reference |
|---|---:|---:|
| 0 | 47 × 10 | 1.000 |
| 5 | 57 × 15 | 0.550 |
| 10 | 67 × 20 | 0.351 |

The top side cannot expand above the photograph, so the padded height grows on only one side. Since the original rectangle is inside the expanded one, the IoU is their area ratio: \(470/855\) or \(470/1340\). At the project's 0.50 overlap criterion, the exact original target would fail the 10-pixel alternative. This is a geometric illustration, not a measured model prediction or proposed annotation correction.

The converse occurs in the fixed-output diagnostic: some outputs become eligible or matched when the reference is expanded. That changes the scoring target; it does not show that the unchanged output now follows visible cassette material more accurately. The [source-image illustration](target-context-example.png) uses identical photograph pixels in both panels and exact coordinate overlays, with no generative modification.

## What the diagnostic cannot settle

It cannot tell us whether a separately trained model would benefit from additional contextual features. No input, weight or stored prediction changes, so it cannot measure learning, increased information or improved NMS. NMS operates on predictions; changing only reference boxes does not alter the already saved NMS decision. A future trained model might output larger boxes and change competition, but that is a separate hypothesis.

It also cannot decide whether an ambiguous strip belongs to a cassette, the rack or a neighbouring instance. The R034 ownership question remains open. Padded-box arithmetic must not resolve that ambiguity or manufacture a lower corner.

Starting weights are another experimental axis. A fresh run from pretrained weights can learn amended training targets, while a randomly initialized run has to learn the representation as well. Neither start resolves an inconsistent target definition by itself. R101/R102 amended evaluation references; those changes have not edited the training labels or updated any model. The initialization audit and any later controlled training plan should state exactly which training labels the model consumes.

The separately checked [recorded training curves](recorded-training-curves.json) contain 30 epochs for each PR175 arm: 80 optimizer steps, 1,080 batches and 4,260 image presentations per arm. Their native validation labels and image hashes match the original **supplied664** set, not R102. Comparing the first five with the last five epochs, training box and classification losses decrease in both arms, while native validation classification loss increases; box mAP over IoU 0.50:0.95 is slightly lower in the later window. These mixed monitor trends do not establish convergence, overfitting, or that longer training will improve the fixed-threshold R102 recognition result. Training and validation use different data/criterion contexts, and the learning rate and native branch weighting vary during training. No epoch is selected from these curves.

For the present minimal system, retain one visible-front box and independently available physical corners, keep the surrounding scene in the full input, and use the geometry probe to explain target sensitivity. Better counts obtained by padding an evaluation box would be evidence about the metric's dependence on the target, not evidence that rack-inclusive labels should become the default.

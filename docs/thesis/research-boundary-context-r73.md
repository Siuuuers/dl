# Visible-front boundaries and automatic crop requests

## Decision for the marked front

Use the green boundary for `new_000090/R039`, nominally x = 615 in the original 1280 by 720 photograph. The upper frontal rim reaches farther right than the main face beside the sloping gripper. The blue alternative near x = 611 would remove that visible target material to exclude gripper pixels lower in the rectangle. The previous x = 620 boundary extends beyond the visible front.

The [corrected reference](../../data/reviews/fronts-2026-11-29-r73/README.md) changes only this box side. Its left physical lower corner remains observed. Its right physical lower corner remains hidden and retains `0 0 0`. A visible intersection with a gripper is not that physical corner.

The [independent image review](evidence/boundary-context-r73/independent-physical-review.json) records the original image and uploaded-mark hashes. The mapped green and blue positions are approximately 614.99 and 611.27 pixels. The adopted 615 is a nominal annotation, with a visually soft transition spanning roughly 613–617. Decimal mapping precision does not make the physical boundary subpixel-accurate.

The separately delivered one-page amendment PDF shows the original photograph, previous box and corrected box, with the blue alternative for comparison. Its [validation](evidence/boundary-context-r73/pdf-validation.json) binds the source image, reference, builder and visually inspected final page.

## Why a correct box can contain gripper pixels

The target is the visible cassette front, including its own frontal rim. A box encloses the leftmost, topmost, rightmost and bottommost visible target material. It is a rectangle, so it cannot follow a sloping occlusion boundary exactly. Background or an occluder can lie inside the envelope without defining its outer extent.

This interpretation already appears in the project's [annotation definition](../annotation-definition.md) and [boundary guidance](../annotation-boundaries-r32.md). It separates three different quantities:

| Quantity | Purpose in this project |
|---|---|
| Visible-front box | Enclose all identifiable visible material of this front |
| Actual lower corner | Mark the physical lower-edge junction when locatable |
| Context crop | Supply surrounding image information to an inference call |

Shrinking the target to an occluder-free inner rectangle would omit some visible front material. Expanding the target to include helpful surroundings would change the annotation. Context belongs in the model's input window.

The upstream [Baomai data guidance](https://github.com/an94-doll/embedding_vision/blob/351eb3cf960ccc34829e2bc72e1fa4645acc6295/data/README.md) defines the two points as actual lower-front corners and keeps an unlocatable point missing. It does not authorize substituting a gripper edge for a hidden corner. [CrowdHuman's official format](https://www.crowdhuman.org/download.html) separately names visible and full boxes, illustrating why the intended extent must be explicit. Its pedestrian annotations do not determine this cassette's boundary.

## The correction changes the diagnosis, not the detections

The saved-prediction replay compares the old x = 620 boundary, adopted x = 615 boundary and blue x = 611 alternative. Across 30 saved method, arm and view configurations, both narrower alternatives preserve every aggregate result and target association. The current reviewed-label full-image control still has 18 misses, 50 unmatched outputs, 14 duplicates, 572/583 five-pixel pairs and 583/583 ten-pixel pairs.

The explanation of `R039` changes:

| Candidate | Score | IoU with old 620 edge | IoU with adopted 615 edge |
|---|---:|---:|---:|
| A09354, previously highlighted suppressed candidate | 0.679829 | 0.537459 | 0.484767 |
| A09355 / final P048, retained competitor | 0.773166 | 0.489707 | 0.441697 |
| A09353, highest-scoring eligible candidate after correction | 0.246242 | 0.657790 | 0.593301 |

After correction, eight original-view decoded candidates overlap the reference by at least 0.50, but none scores strictly above 0.25. The case therefore becomes a confidence-filter failure. Its retained reflected-view candidate remains eligible, with IoU 0.566509.

The [independent full-pool replay](evidence/boundary-context-r73/independent-reference-stage.json) gives 13 confidence failures, five geometry failures and zero native-suppression losses across all 658 corrected reference fronts. Above-threshold candidates support at most 640 one-to-one matches, equal to the final match count. Changing only suppression within that pool has zero additional-match capacity. This replaces the earlier bound of one under the broader box.

This is why a physical correction must precede the model decision. The old suppression example is valid for its recorded reference, while the corrected visible boundary makes confidence learning the more relevant question. Selecting the blue alternative would give the same aggregate counts, so improved scores do not determine the choice between the two marks.

## How the system requests a crop automatically

The detector predicts boxes, scores and two corner estimates. A deterministic output procedure then identifies competition. No human selects the crop during inference, and no reference annotations enter the trigger.

The existing corner rule examines outputs in descending score order. It proposes deleting a lower-scoring record only when both records have the same class, box IoU strictly above 0.60, two accepted corners each, and corresponding corner distances no greater than five pixels. An accepted corner is finite, inside the image and scored at least 0.50.

The broader box-overlap graph supplies context. It connects same-class outputs at IoU above 0.60 and takes connected components. Only a component containing at least one proposed removal requests a crop. The crop is centred on the component's enclosing box.

The local pass can approve a proposed deletion when exactly one retained same-class local detection overlaps either original record by IoU at least 0.50, overlaps both by that amount, and agrees with both pairs of corners within five pixels. Otherwise the existing outputs remain. Surviving records retain their full-image coordinates.

This is an automatic candidate-and-confirmation procedure. Neither overlap nor one local output proves physical object identity. The measured gains and losses determine whether it is useful for the checkpoint.

## What a ten-percent margin means

Let the component's enclosing box have width w and height h. The completed R72 experiment requests a square side

`ceil(max(256, 3 × w, 3 × h))`.

The window is centred on the group, capped by the photograph and translated inside its bounds. Thus the larger dimension receives one group dimension of context on each side before the minimum and image limits apply. It is substantially more context than ten percent.

For the bounded comparison, ten percent means ten percent on each side of the group's larger dimension, with the existing square and minimum retained:

`ceil(max(256, 1.2 × max(w, h)))`.

For example, the reviewed-model `new_000009/P053–P055` group spans approximately 102.878 by 13.547 source pixels. The existing rule requests 309 by 309. The new rule reaches its 256-pixel floor, so it requests 256 by 256. All nine requested groups hit that floor. Six windows are identical to their R72 windows. Only three change, from 309, 271 and 330 pixels per side to 256.

This is a comparison of presented windows under a minimum-size rule. At fixed network input size 768, a tighter source window changes both surrounding context and object magnification. It does not isolate context alone or establish a universally best percentage.

## Completed smaller-window comparison

All four actual cells of the [CPU notebook](../../notebooks/baomai_crop_margin_r73.ipynb) completed unchanged from source `f6c5728afa2ee13ed07e123fce87b0263ba71e14`. Two repeats of the original windows first reproduced their saved native rows, input tensors and unclipped points exactly. Only the three changed windows then required fresh inference. Six unchanged windows reuse their verified outputs. Two zero-image model setup calls are recorded separately.

The [result matrix](evidence/boundary-context-r73/crop-margin/matrix.csv) contains both checkpoints, four arms and both the earlier and corrected references. Those references give identical results for all arms. The table below uses the corrected reference. Each corner column has denominator 583, and duplicates are included in extras.

| Frozen model and output rule | Misses | Extras | Duplicates | Both corners within 5 pixels | Both within 10 pixels |
|---|---:|---:|---:|---:|---:|
| Reviewed labels, full-image baseline | 18 | 50 | 14 | 572 | 583 |
| Reviewed labels, corner rule | 18 | 44 | 12 | 572 | 583 |
| Reviewed labels, wider crop confirmation | 18 | 49 | 13 | 572 | 583 |
| Reviewed labels, smaller crop confirmation | 18 | 50 | 14 | 572 | 583 |
| Supplied labels, full-image baseline | 50 | 84 | 6 | 542 | 566 |
| Supplied labels, corner rule | 51 | 81 | 6 | 542 | 566 |
| Supplied labels, wider crop confirmation | 50 | 84 | 6 | 542 | 566 |
| Supplied labels, smaller crop confirmation | 50 | 84 | 6 | 542 | 566 |

The smaller windows confirm zero removals for either checkpoint. Both returned output arrays equal their full-image baselines. For the reviewed `new_000009/P053–P055` proposal, the wider crop supplies one overlapping local detection that passes the corner checks. The smaller crop supplies two overlapping detections. One passes the corner checks and the other fails, so the fixed exactly-one condition preserves both original outputs. The condition was retained after observing this result.

The supplied-label partial front `new_000009/R012` remains detected. Its removal by the simpler corner rule is still the adverse control that motivates requiring evidence before deleting a competing output.

The [execution receipt](evidence/boundary-context-r73/crop-margin/notebook-execution.json) binds the source, notebook cells, local runtime, verified inputs and complete 2,183,510-byte archive. The [independent replay](evidence/boundary-context-r73/crop-margin/independent-verification.json) reconstructs the mappings, confirmation decisions, retained arrays and all sixteen evaluation rows. No training, output addition, coordinate replacement or threshold search is part of this comparison. The result supports retaining full-image inference and the measured simpler rule for the reviewed-label checkpoint.

## Research supporting the distinction

[R-CNN, Section 2.1](https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Girshick_Rich_Feature_Hierarchies_2014_CVPR_paper.pdf), expands each proposal before resizing so the final 227 by 227 input contains 16 pixels of surrounding context per side. Its useful principle here is to define input padding separately from the target and state which coordinate system measures it. The published padding is not an optimum for cassette crops.

[MRU-YOLO, Section 2.2](https://www.mdpi.com/2072-4292/18/16/2680), uses ten-percent expansion per side of a regular grid cell. The percentage applies to the cell's original width and height, not to an individual predicted object. On a 1280 by 720 image, its three-by-three grid gives approximately 42.7 horizontal and 24 vertical pixels of padding per side. This source cannot make ten percent of a tiny cassette fragment an equivalent window.

## Next model priority

The corrected raw-candidate evidence puts partial-front confidence and box extent ahead of another suppression ranker. The current archive already contains four-side box errors, known-corner errors and proposal-stage scores. The next analysis should connect those measurements for the 13 confidence failures and five geometry failures rather than repeat the collection of raw predictions.

For a confidence failure, distinguish a well-placed candidate scored too low from a high-scoring candidate whose box reaches into neighbouring material. Then compare the current checkpoint's supervision and error patterns before choosing a loss change. The earlier complete assignment replay concerns the classification-loss checkpoints, so it should not be treated as a direct assignment measurement of the later reviewed-label checkpoint.

The existing collection supports these controlled development comparisons. New capture groups can extend evaluation when available. The crop-confirmation procedure deletes outputs only, so its margin comparison assesses duplicate handling and cannot recover missed fronts by construction.

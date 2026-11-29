# What the current training transformations can explain

29 November 2026, Asia/Hong_Kong.

## Decision

Keep the current full-image recognition method. The completed intensity probe does not support either tested brightness gain, and the cached repulsion calculation does not address enough of the overextended horizontal edges to select that term. The next useful question concerns how thin front rectangles are represented after training transformations. A completed cached cohort analysis now answers the geometric part without another GPU run.

This analysis measures supervision exposure. It does not demonstrate a detection improvement, identify a historical optimization cause, or select a new augmentation policy. The existing annotation definition remains visible cassette-front material and identifiable actual lower corners.

## Reusing exact evidence

The current training set contains 137 photographs, 3,784 fronts and 13 empty photographs. Every image hash and label hash matches an entry in the earlier 142-photograph augmentation audit. The full seed-46 recipe is also identical. Label provenance paths differ between the historical package and reviewed package, so byte identity is checked without equating those paths.

The three saved diagnostic passes therefore contain an exact current-cohort subset: 411 image presentations and 11,352 front presentations. The original seeds retain the earlier 142-image traversal. These are neither new random draws nor a reconstruction of the trainer's historical batches. Repeated appearances do not increase the number of independent photographs.

The [fixed protocol](evidence/current-augmentation-r80/protocol.json), [complete results](evidence/current-augmentation-r80/results.md), [raw geometry](evidence/current-augmentation-r80/details.json.gz) and [independent verification](evidence/current-augmentation-r80/independent-validation.json) retain the identities and calculations. The [four-cell notebook](../../notebooks/baomai_current_augmentation_r80.ipynb) reproduces the cached analysis using Python's standard library, with no model weights or original photographs.

## Label survival

| Source known corners | Source presentations | Retained with 0 known | Retained with 1 known | Retained with 2 known | Removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 411 | 397 | 0 | 0 | 14 |
| 1 | 1,371 | 13 | 1,337 | 0 | 21 |
| 2 | 9,570 | 21 | 78 | 9,394 | 77 |
| Total | 11,352 | 431 | 1,415 | 9,394 | 112 |

The pipeline retains 11,240 front presentations and clips 363 of their rectangles. Of the 112 removals, 103 have zero clipped rectangle area. The remaining nine are thin edge slivers, whose largest short side is 4.047 pixels. No unavailable source corner becomes known. All 39 empty-image presentations remain empty.

Ninety-nine retained source-complete fronts become incomplete after clipping, and thirteen one-corner fronts lose their remaining known point. These changes are supported by the native recorded geometry. The counts alone do not establish whether every transformed physical boundary is correct or whether recognizable useful material was removed. In particular, native rectangle area ratios are not visible-material fractions.

## Rotation and thin enclosing rectangles

Kalra et al. examine label ambiguity when rotation augmentation has boxes but no object silhouettes [1]. Rotating a source box and taking its axis-aligned enclosure can give a loose approximation to an irregular object's actual extent. A truly rectangular target also requires a larger axis-aligned enclosure when it rotates. Therefore enclosure growth cannot, by itself, establish an annotation mistake.

For a source rectangle with width w, height h, uniform scale s and rotation theta, its unclipped enclosing dimensions are:

\[
w'=s(w|\cos\theta|+h|\sin\theta|),\qquad
h'=s(h|\cos\theta|+w|\sin\theta|).
\]

The enclosing area divided by the transformed source rectangle area is:

\[
\rho=\frac{w'h'}{s^2wh}
=1+\left(\frac{w}{h}+\frac{h}{w}\right)|\sin\theta\cos\theta|.
\]

These equations concern rectangle geometry. For an illustrative 10:1 rectangle rotated by five degrees, rho is approximately 1.877. This is not a measured detector effect.

The audit reconstructs every cached affine box from its source rectangle and actual recorded matrix. It checks uniform scale and rotation, polygon area, canvas clipping and final horizontal flipping. Growth is calculated before clipping, and scale is removed from the size factors.

| Source known corners | Median enclosing-area ratio | Maximum ratio | Median short-side factor after removing scale |
| --- | ---: | ---: | ---: |
| 0 | 1.143 | 3.807 | 1.094 |
| 1 | 1.135 | 3.070 | 1.111 |
| 2 | 1.165 | 3.216 | 1.149 |

The maxima also occur in retained, unclipped presentations. The fixed review selectors are `new_000114/pass01` row 7, `new_000027/pass02` row 14 and `new_000001/pass02` row 4. They span all three known-corner groups. Their source widths and heights are approximately 177.76 by 4.43, 216 by 8 and 162 by 6 pixels, with rotations of approximately 4.02, 4.40 and minus 4.72 degrees.

This gives a specific reason to inspect transformed visible extent. It does not establish that rotation caused duplicates or unmatched boxes. We have no segmentation masks defining every cassette silhouette, and the paper's elliptical prior is not assumed for cassette fronts. Differences between an enclosure and its underlying rectangle are not automatically rack pixels, gripper pixels or label noise.

The short-side bands are descriptive. Ninety-four distinct source rows lie within 0.0001 pixel of an 8-, 16- or 32-pixel boundary, including exact equality. Continuous values are retained, and no physical threshold is inferred from those bands.

## What this means for the remaining errors

The [corrected candidate-stage replay](evidence/boundary-context-r73/independent-reference-stage.json) gives 13 confidence failures, five geometry failures and zero additional native-suppression losses for the earlier reviewed-label checkpoint. Its above-threshold candidate pool already reaches its maximum 640 reference matches. Stronger suppression cannot create a missing eligible box in that fixed pool.

For duplicates, the completed corresponding-corner rule is more task-specific than box overlap alone, but its loss of a valid partial front in another checkpoint prevents treating it as a general solution. For other unmatched outputs, the repeated overwide geometry motivates studying how box extent is learned. A single poorly localized prediction can count as an extra while leaving the intended reference missed. These counts must remain separate and must not be added as independent physical mistakes.

The [intensity result](evidence/intensity-probe-r78-return/README.md) shows that fewer duplicates can accompany worse detection and corner accuracy. The [repulsion mechanism result](evidence/occlusion-intrusion-r79/README.md) shows why a plausible published method may not act on the edge causing the project's error. Together with the current cohort audit, these findings favour one controlled training change only when its mechanism and application assumptions are clear.

## The next decision

The relevant remaining application question is the camera orientation relative to the rack. If operation uses a stable, nearly level view, comparing the existing five-degree rotation range with zero rotation is a small, testable training hypothesis. If orientation varies materially, removing that training variation can undermine the required coverage. Either answer leaves the current inference architecture unchanged.

A later paired comparison should change only rotation, use the same initialization, images, labels, optimizer-update budget and evaluation references, and preserve the same draws for every other transformation. Equal seeds alone do not prove identical consumed transformations. Report missed fronts, duplicate extras, other extras, individual known-corner errors, complete-pair success and empty-scene outputs together. A promising result needs repetition because the previous branch-weight pairs reversed direction on misses and five-pixel outcomes.

No rotation setting is selected from the current calculation. A finer prediction feature level, a hidden-shape target, a learned enhancer or temporal aggregation would introduce separate hypotheses and additional requirements. They are not prerequisites for this bounded investigation.

## Primary sources

[1] A. Kalra, G. Stoppi, B. Brown, R. Agarwal, and A. Kadambi, “Towards Rotation Invariance in Object Detection,” ICCV, 2021, pp. 3530–3540. [Primary paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Kalra_Towards_Rotation_Invariance_in_Object_Detection_ICCV_2021_paper.pdf), [official proceedings metadata](https://openaccess.thecvf.com/ICCV2021?day=all).

[2] D. Bolya, S. Foley, J. Hays, and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” ECCV, 2020. [Primary paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf). This motivates separate error analysis. Project fixed-threshold counts are not claimed to be a complete TIDE oracle-AP experiment.

[3] X. Wang et al., “Repulsion Loss: Detecting Pedestrians in a Crowd,” CVPR, 2018. [Primary text](https://arxiv.org/html/1711.07752v2). RepGT concerns a different target and RepBox excludes same-owner prediction pairs. The project's cached adaptation and local-coordinate limits remain explicit.

[4] J. Wang et al., “A Normalized Gaussian Wasserstein Distance for Tiny Object Detection,” arXiv:2110.13389v2, 2022. [Author paper](https://arxiv.org/abs/2110.13389). IoU sensitivity motivates continuous geometry checks, but the previously tested fixed NWD mixture is not reintroduced as a new experiment.

[5] W. Liu et al., “Image-Adaptive YOLO for Object Detection in Adverse Weather Conditions,” AAAI, 2022. [Author paper](https://arxiv.org/abs/2112.08088). Jointly learned enhancement motivates task-based assessment, not automatic selection of a cassette filter.

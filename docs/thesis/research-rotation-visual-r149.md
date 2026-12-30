# R149 — Visual qualification of approximate rotation targets

30 December 2026, Asia/Hong_Kong.

## Decision

The fixed eight-photograph review is complete. It supports one exploratory
all-F113 training comparison using the existing source-box enclosures on
the centered 1472-square canvas. It does **not** certify tight rotated boxes
for every fitting photograph, release corrected annotations, or establish
a detector improvement.

The review found no definite missing front, duplicate identity or competing
physical owner that required a whole photograph/view to be held. The two
empty photographs remain supported empty-front examples. Some original
boxes already contain substantial rack or neighboring-front context;
rotation adds further enclosure approximation. These are reasons to retain
the approximation in the experiment's interpretation, rather than to
describe every loose rectangle as a wrong-owner label.

The separate [R150 protocol](evidence/orientation-training-r150/protocol.json)
turns this qualification into a bounded paired warm-start screen. The
application continues to return its accepted detections from one original
image. This work adds no human-facing uncertain-output group.

## Why pixels were needed after R148

[R148](research-rotation-targets-r148.md) established that a centered
1472 × 1472 canvas preserves all 3,131 fitting targets and 5,676 known
endpoints at the declared angles. It also showed why rotating on the
ordinary training rectangle changes target counts and corner availability.
Those numerical checks cannot determine whether a box still refers to the
same physical front, whether a source row includes the gripper as a front,
or whether an unannotated visible front remains in the scene.

R149 therefore examines original pixels and the exact prospective
transformed views. It reuses the R146 fitting panel; it does not select
photographs because a new model responds favorably to them. The
[protocol](evidence/rotation-visual-r149/protocol.json), renderer and focused
fixtures were sealed before new camera-pixel inspection. The protocol
already allowed an explicitly approximate enclosure when identity and
coarse visible support were defensible. No five-pixel, IoU or area-ratio
threshold was introduced after seeing the images.

## Fixed scope and execution

| Quantity | Reviewed scope |
|---|---:|
| Fitting photographs | 8 |
| Occupied / empty photographs | 6 / 2 |
| Original front identities | 146 |
| Complete / incomplete corner pairs | 136 / 10 |
| Known source endpoints | 278 |
| Original target/view cells | 146 |
| Transformed target/view cells | 438 |
| Total target/view cells | 584 |
| Full raster views | 32 |

Each photograph has an original 1280 × 720 view and three centered,
original-scale 1472-square views: −20°, 0° and +20°, with positive angles
clockwise. Rendering uses the same R146 matrix and OpenCV linear
interpolation, with RGB 114 outside original support. There is no random
translation, scaling, source replacement or image-specific angle choice.

Encoded-image and decoded-RGB hashes are checked before rendering. Each
unmarked original is inspected before its overlays; the complete raw and
marked canvas rasters and all row crops are then reviewed. The renderer
produces 38 contact sheets, 146 detail sheets and 16 navigation overviews.
Reduced overviews serve navigation; the judgment also uses full rasters
and integer-enlarged crops. For the empty photographs, raw and nominally
marked rasters are pixel-identical, which is checked explicitly.

Three assistant reviewers divide the panel, with a targeted cross-review
of the most ambiguous small gripper-aperture fragment. This is not
independent human adjudication. The private records retain each judgment,
input/output identities, actually inspected files and coordinate readings.
The public [results](evidence/rotation-visual-r149/results.json) retain
anonymous coverage, categories, measured summaries and artifact hashes.

No detector, weight, prediction, optimizer or C/DEV label is used in this
review. Later R150 input preparation and software execution are separate
activities and must not be attributed to the zero-model R149 work count.

## What the visual review establishes

The same front identities remain recognizable across the prescribed
transforms. Known endpoint markers remain associated with the same front;
unknown endpoints remain unavailable. This checks correspondence, not
independent accuracy of the original corner annotation.

There are useful distinctions among the difficult cases:

- A partly hidden front can have a supported identity while its tight
  boundary remains uncertain at a soft hand, gripper or shadow transition.
- A source-edge front remains clipped by the original camera support. A
  larger canvas does not recover its hidden extent or physical corner.
- A rotated axis-aligned enclosure can contain neighboring material in its
  interior while still belonging to the intended front. Interior context
  is not, by itself, competing instance ownership.
- Source boxes may already be loose. A nominal overlap measurement need
  not become monotonically worse at every rotation, because both the
  visible shape and the enclosing source rectangle change orientation.

One small gray front fragment inside the gripper aperture is recognizable
in full-scene context, but none of its four tight-boundary coordinates can
be supported at a useful precision. Its quantitative fields remain null,
and both corners stay unknown. The targeted cross-review found no positive
whole-photo hold trigger: uncertain tight geometry did not establish an
unsupported instance, duplicate or competing owner. This does not turn the
fragment into a precisely certified box.

## Fixed boundary-reading subset

Before inspection, the protocol selects each occupied photograph's first,
middle and last source row, together with every row having fewer than two
known corners. This gives **25 source fronts and 75 transformed records**.
The selections are systematic and include difficult incomplete examples;
they are not a random sample for estimating a corpus error rate.

| Measurement coverage | Count |
|---|---:|
| Records with all four approximate boundaries supported | 48 |
| Records with at least one unsupported boundary | 27 |
| Supported coordinate fields | 248 / 300 |
| Unsupported coordinate fields retained as null | 52 / 300 |
| Complete-box records at each angle | 16 |

The complete-box subset supplies descriptive nominal IoU and relative-size
summaries. Partial records still contribute their supported boundary
displacements; they receive no invented full-box IoU. Consequently, an IoU
summary conditions on measurable examples and cannot certify precise
geometry for all ten incomplete fronts.

Readings use integer nominal coordinates and plausible intervals at each
boundary. These intervals describe the reviewer's visual uncertainty;
they are not statistical confidence intervals or measured inter-annotator
agreement. The readers had already inspected proxy overlays, so the
measurements are **not blind independent annotations** and may be anchored
by the displayed rectangles. They are never serialized into new training
labels or used as an acceptance cutoff.

The public numerical summaries are recomputed from the recorded readings,
with their exact complete/partial denominators. R148's purely geometric
enclosure-area ratio and R149's image-based nominal overlap answer
different questions and must not be equated.

| Canvas angle | Complete boxes used | Median nominal IoU | Median proxy / nominal area |
|---|---:|---:|---:|
| −20° clockwise | 16 | 0.797 | 1.254 |
| Zero | 16 | 0.822 | 1.122 |
| +20° clockwise | 16 | 0.824 | 1.213 |

The small nonmonotonic IoU pattern reinforces the limits of a blanket
claim that every rotated proxy becomes less tight. These conditional,
subjective measurements describe the reviewed examples; they neither
establish equivalence between the views nor predict detector performance.

## Qualification and limits

The decision combines two different forms of support:

1. R148 checks target arithmetic and availability across all F113 sources
   under fixed conditions.
2. R149 checks physical identity and approximate visible support on the
   eight-photo fitting panel, including all its source rows and empties.

Applying the finite treatment to all F113 is therefore an **exploratory
extrapolation from sampled visual review**, not universal semantic
certification. No extra footage is created by synthetic rotation, and the
panel is reused fitting data. Existing source uncertainty, related-video
dependence and the limited number of scene contexts remain.

Kalra et al. analyze label ambiguity caused by rotating axis-aligned boxes
and show that common enlarged-box targets can harm detection in their
experiments. Their result motivates retaining target approximation here;
R149 does not reproduce their ellipse-based labeling or Rotation
Uncertainty loss, and the paper does not establish that either would help
these cassettes.[1]

The next experiment uses a common large-canvas control and one declared
finite-angle treatment. It will measure missed visible fronts and total
extras together, with corner availability and continuous errors reported
secondarily. Five pixels remains an accuracy checkpoint without an
operational meaning. Training an orientation treatment is now testable;
its benefit remains unmeasured.

## Reproduction and evidence

See the [evidence README](evidence/rotation-visual-r149/README.md) for the
sealed rendering command, private-input requirements, strict aggregate
reproduction and privacy boundary. The full visual judgments cannot be
regenerated by arithmetic: another reviewer must inspect the images.
The analyzer verifies that the recorded coverage and numerical summaries
are internally complete; it does not manufacture the underlying judgments.

## Reference

[1] Kalra, A., Stoppi, G., Brown, B., Agarwal, R., and Kadambi, A. (2021).
[Towards Rotation Invariance in Object Detection](https://arxiv.org/abs/2109.13488).
ICCV 2021.

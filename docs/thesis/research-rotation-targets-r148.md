# R148 — Rotation changes the training targets as well as the image

30 December 2026, Asia/Hong_Kong.

## Decision and user clarification

The numerical target audit is complete. The native affine implementation
preserves unknown-corner flags and agrees exactly with the staged native
calculation. Wider rotations on the ordinary training rectangle nevertheless
crop known corners and discard some target rows. A large centered canvas
prevents those losses in the fixed conditions tested here, while retaining
the separate problem of how tightly a rotated box describes the visible
front. These findings qualify the next experiment; they are not a measured
recognition improvement or a reason to switch on a new rotation range.

The user clarified that **five pixels is only an accuracy checkpoint**, with
no operational meaning or required tolerance. Keep the earlier five- and
ten-pixel results for comparison and report continuous corner errors. Missed
visible fronts and total extras remain the primary recognition outcomes.
Transform arithmetic has its own 0.001-pixel verification bound; it does not
use the five-pixel diagnostic as permission for coordinate mistakes.

Keep the current accepted-detection interface. A separate "needs review"
group would expose uncertain proposals for a person to inspect. That would
add a human-review workflow; it would not improve the detector itself. It is
not required for the current research and is not introduced. Reviewing
training annotations is a different activity from adding such an application
output group.

## Why this audit follows R147

[R147](research-orientation-failure-r147.md) found that both confidence and
corner geometry constrain the rotated fitting-panel results. Its full
320-source census also found no extension of the existing photograph-median
orientation range in the unused pool. Those results motivate a training
coverage hypothesis, but do not establish that wider augmentation helps.

R146 used a 1472-square canvas that preserved the original image support.
The actual R144 training path uses a rectangular output and random scale and
translation. Therefore, simply increasing `degrees` would change more than
orientation: some front extents, corner-availability flags and retained
target identities would change too. The [fixed protocol](evidence/rotation-targets-r148/protocol.json)
was reviewed before the first F-coordinate analysis, and the implementation
and focused fixtures were sealed before execution.

## Scope and exact native mechanics

The authenticated fitting partition contains **113 photographs**, including
ten empty scenes, **3,131 fronts** and **5,676 known endpoints**. There are
2,658 two-known, 360 one-known and 113 zero-known fronts. All source images
have recorded dimensions 1280 by 720. Only the 113 F label members were
parsed. The complete source capsule and role metadata were authenticated;
no C/DEV label was parsed or scored in this audit.

No camera image, detector weight, model, trainer, dataset or loss object was
loaded. A blank array supplied image dimensions to the native parameter
generator. The study executes target transforms, not image warps or the full
historical training augmentation pipeline.

Pinned Ultralytics 8.4.182 source is inspected and authenticated. The
[native source contract](evidence/rotation-targets-r148/native-source-contract.json)
records the implementation hashes and the following distinctions:

- The training affine stage receives the resized image without a prior
  LetterBox operation in this pinned implementation. For these sources,
  centered unit-scale zero rotation maps `(x,y)` to `(x,y+8)` on a 1280 by 736
  rectangle. Actual zero-added-rotation training still samples scale and
  translation.
- Native positive angles are counterclockwise in the image display. This
  report retains R146's **positive-clockwise** convention and negates the
  native angle.
- A box is transformed by rotating its four corners, taking their new
  axis-aligned enclosure, clipping it, and applying the native target filter.
- A known corner outside the canvas becomes unavailable. Native support
  includes coordinates exactly equal to canvas width or height; the original
  annotation/evaluation point domain is half-open. This audit reproduces
  native behaviour rather than silently equating those conventions.
- Unknown slots can acquire nonzero coordinates while their flags remain
  zero. The flags, not whether coordinates are zero, determine availability.
- Horizontal flip reflects coordinates and swaps the full endpoint records
  with `flip_idx=[1,0]`. Rotation alone does not swap slots.

For the pose targets without segmentation polygons, a row is retained only
when all native predicates hold:

\[
w'>2,\quad h'>2,\quad
\frac{w'h'}{s^2wh+10^{-16}}>0.10,\quad
\max\left(\frac{w'}{h'+10^{-16}},\frac{h'}{w'+10^{-16}}\right)<100.
\]

Here the primed dimensions are from the clipped enclosure, and `s` is the
sampled scale. The implementation's float32 operation order is retained.
Failed predicates overlap; their counts must not be added as disjoint causes.
The filter has no requirement for a surviving known corner.

## Fixed conditions

Both suites use clockwise angles **−20, −10, −5, 0, +5, +10 and +20 degrees**.
They are audit conditions, not an adopted training distribution.

| Suite | Canvas | Other fixed parameters | Conditions |
|---|---|---|---:|
| Centered comparison | 1280 × 736 and 1472 × 1472 | Scale 1; canvas-center fractions 0.5, 0.5 | 14 |
| Rectangular stress grid | 1280 × 736 | Scale 0.85/1/1.15; X and Y center fractions each 0.45/0.5/0.55 | 189 |

Seven centered rectangular conditions belong to both suites, leaving **196
unique executions**. The native generator receives exactly eight recorded
uniform draws per condition. Fresh target copies prevent its in-place
visibility changes from contaminating subsequent conditions.

The numerical batch combines rows with identical source dimensions solely
to evaluate geometry efficiently. It does not create a composite training
image. Source rows and per-photograph identities are retained privately.
Published photograph records use anonymous identifiers.

## Centered rectangle: measurable crop and target losses

Every row below starts from the same 3,131 fronts and 5,676 known endpoints.
No surviving known endpoint is additionally lost to the whole-target filter
in these seven centered rectangular conditions; all endpoint losses shown
are caused by the canvas-support test.

| Clockwise angle | Retained fronts | Dropped fronts | Known endpoints lost to canvas | Retained known endpoints |
|---|---:|---:|---:|---:|
| −20° | 3,072 | 59 | 196 | 5,480 |
| −10° | 3,107 | 24 | 85 | 5,591 |
| −5° | 3,126 | 5 | 30 | 5,646 |
| 0° | 3,131 | 0 | 0 | 5,676 |
| +5° | 3,123 | 8 | 23 | 5,653 |
| +10° | 3,111 | 20 | 53 | 5,623 |
| +20° | 3,098 | 33 | 105 | 5,571 |

The losses are not confined to one photograph: at −20°, 51 photographs lose
known endpoints and 30 lose target rows; at +20°, those counts are 37 and 18.

Target presence and corner availability remain distinct. At −20°, 16
originally two-known fronts remain as zero-known targets and 71 remain with
one known corner; 31 originally two-known fronts are dropped. At +20°, the
corresponding counts are 3, 46 and 19. These are changes to supervision, not
evidence that the original labels were wrong.

**The centered 1472-square canvas retains all 3,131 rows and all 5,676 known
endpoints at all seven tested angles.** This establishes a useful no-crop
control for these centered unit-scale conditions. It does not certify the
same canvas under every random scale/translation draw or make its enclosing
boxes semantically exact. It also changes input shape, padding and context,
so any future comparison must give its control arm the same canvas.

## Scale and translation already matter when rotation is zero

Each angle's stress grid repeats every source target across 27 fixed nuisance
draws: 84,537 target occurrences and 153,252 known-endpoint occurrences. These
are deterministic stress totals, **not estimated probabilities of events in
training**, and do not represent new independent examples.

| Angle | Dropped target occurrences | Endpoint occurrences lost to canvas | Surviving endpoint occurrences lost with filtered target |
|---|---:|---:|---:|
| −20° | 2,316 | 6,978 | 6 |
| −10° | 1,847 | 5,120 | 10 |
| −5° | 1,652 | 4,229 | 12 |
| 0° | 1,630 | 3,540 | 34 |
| +5° | 1,283 | 3,294 | 7 |
| +10° | 1,198 | 3,420 | 12 |
| +20° | 1,215 | 4,096 | 0 |

The zero-angle baseline prevents attributing every lost target to rotation.
Nor is the relationship monotone: +20° yields fewer dropped rows than zero
across this grid, but more canvas-lost endpoints. Rotated enclosures may pass
the row filter even when useful corners leave the image. Minimizing the
number of discarded rows alone would be an inadequate training objective.

## Enclosing-box geometry changes even without cropping

For a source rectangle, the axis-aligned enclosure after rotation has
dimensions

\[
w_\theta=|w\cos\theta|+|h\sin\theta|,\qquad
h_\theta=|w\sin\theta|+|h\cos\theta|.
\]

At either twenty-degree angle, the median unclipped enclosure area is
approximately **2.183 times** the scaled source-box area. The middle half is
approximately 2.043 to 2.350 times. The median of the 103 occupied photographs'
within-photo medians is approximately 2.251. Long, thin source boxes can
have substantially larger ratios; the maximum here is approximately 9.690.
This is enclosure expansion, not a measured annotation-error fraction.

The large centered canvas isolates another consequence from cropping. The
number of within-photograph unordered target-box pairs with IoU above 0.50
changes from **1 at zero to 187 at −20° and 188 at +20°**. These are overlaps
between transformed annotation enclosures, not detector outputs or extra
detections. Distinct visible fronts can legitimately have overlapping
axis-aligned boxes. This calculation therefore cannot justify deleting
targets, changing NMS or describing the additional pairs as false positives.

### A box and two lower corners do not determine the rotated visible extent

![Exact synthetic counterexample for rotated visible-front bounds](evidence/rotation-targets-r148/rotation-label-ambiguity.png)

The rectangle and trapezoid in this deliberately synthetic example share
source box `(0,0)–(100,20)` and lower corners `(0,20)` and `(100,20)`. After
20° clockwise rotation, the trapezoid's true tight top and right boundaries
differ from the rectangle's by approximately 6.8404 pixels. The supplied
source labels alone cannot determine which rotated tight box is correct.
The figure is not a measurement of actual cassette annotation error.

The rectangle control is equally important: its source-box enclosure is
exactly the true rotated tight box. Additional area is therefore not
automatically wrong. Kalra et al. analyze rotation-induced box-label
ambiguity and report that the usual enclosing-box construction can impair
detection on their tasks [1]. Their elliptical prior and loss are not
validated replacements for this project's visible-front definition.

This distinction prevents two mistakes: certifying every enclosing box as a
reviewed visible-front target, and rejecting all ordinary rotated-box
augmentation merely because exact silhouettes were not annotated.

## Why unavailable corners can also affect detection supervision

The pinned project criterion preserves two native `PoseLoss26` branches and
changes their classification BCE wrapper to QFL2. A flag-zero corner has no
coordinate or RLE location target; its finite placeholder coordinates are
not interpreted as a known endpoint. Its availability target is still zero.

The native `PoseTaskAlignedAssigner` uses known-point OKS in its quality
measure. When at least one point is known, overlap quality is the average
of box IoU and the visible-point OKS. When neither is known, it falls back to
box IoU. This source-verified mechanism means cropping a known point can
change location, availability, assignment and soft classification
supervision. R148 does not execute a loss or demonstrate that this mechanism
caused the historical missed fronts. It makes the possible interaction
explicit before a training treatment is designed.

## Verification and limits

Nine focused native fixtures passed before F-target execution. They check
the zero-angle offset, sign/formulas, unknown flags, native inclusive canvas
boundary, strict candidate predicates, horizontal slot swapping and the
synthetic silhouette counterexample. Every full-source condition then
reproduced the complete native `apply_instances` retained row identities and
availability flags exactly; staged native box and point differences were
zero. Across the 196 conditions there were zero unknown-to-known promotions,
zero invalid retained boxes and zero raw two-known X-order reversals.

The [independent numerical audit](evidence/rotation-targets-r148/independent-audit.json)
passes all 196 conditions, 613,676 target-condition records, 22,148 per-photo
summaries, 1,582 centered overlap summaries and all seven stress totals. It
uses a fresh F-only parser and analytic float64 equations, then a separate
float32 arithmetic replay for strict native decisions. It imports no primary
analysis helper, native transform method, OpenCV or Torch. Every native keep
decision, filter predicate and visibility/order flag is reproduced exactly;
the maximum analytic coordinate discrepancy is approximately 0.000245 px,
within the fixed 0.001-pixel bound. Its supplementary checks find zero raw
or surviving-known X ties.

Ideal float64 geometry differs from native float32 at **nine strict-filter
predicate boundaries**. Six area-threshold differences produce six more
retained target occurrences in native precision; three aspect-threshold
differences concern rows already rejected by the height test. All occur at
zero rotation. The receipt preserves these cases and their anonymous row
identities; no Boolean tolerance is used to conceal them and no sealed native
result is changed. These repeated arithmetic cases are not nine independent
annotation errors.

Both implementations use the same source annotations and declared native
contract. This checks arithmetic and accounting, not independent-camera
generalization or semantic annotation correctness. The [evidence index](evidence/rotation-targets-r148/README.md)
gives reproduction commands and private-ledger receipts.

An initial invocation stopped at the native import-path guard before any
source label was read. The installed runtime copy had the expected content
hashes; using its actual path resolved the preflight without changing sealed
code, tests or protocol. The 196-condition accounting excludes that
preflight and the focused synthetic fixtures.

No detector forward, optimizer update, C/DEV scoring, threshold search,
annotation admission or application change belongs to R148. The audit does
not replay the full stochastic training pipeline, estimate exposure
frequencies, validate every rotated visible silhouette, or show fewer
misses/extras. It also does not explain away R146: that earlier frozen study
used the no-crop canvas and still found substantial orientation sensitivity.
The historical R127 zero-versus-±5° training result remains unchanged.

## Bounded continuation

The next useful step is a separately declared **F-only visual target audit**
using the existing R146 panel and its already studied zero/±20° stress views.
Inspect all selected fronts, including partial examples, against actual
transformed image pixels. Record visible extrema, neighboring-front
ownership, clipping and known-corner masks. Keep image review separate from
the completed source-label-only R148 scope.

Mechanical mismatches, invented corners or wrong ownership must be fixed.
Additional background in a conservative enclosing rectangle is an
approximation to measure, not an automatic rejection. If ordinary enclosures
remain too loose for the intended task, a finite set of precomputed rotated
F views with reviewed tight boxes and exactly transformed known corners is
a bounded fallback; no full segmentation model or inference helper is
required. A small review qualifies an exploratory treatment, not every
possible future random draw. The ±20° audit views do not by themselves
select a training range.

After that qualification, prepare **one matched training comparison** from
the same initializer and source membership. Match canvas, source exposure,
nonrotation transformations, optimizer work, checkpoint rule and original
inference settings. If a fresh optimizer starts from the R144 checkpoint,
describe it as warm-start fine-tuning rather than recovered continuation.
Select the budget before execution and retain the contemporaneous control.
Keep original-view misses and total extras primary: at least one must fall
and neither may rise under the existing joint criterion. Also report gained
and lost identities, empty scenes, available corners and continuous error.
A rotated fitting-panel improvement alone cannot promote a model.

All preparation above can use existing files and CPU resources. A runnable
notebook is needed only when the qualified paired training actually needs
a GPU. There is no new architecture or output-policy decision for the user
at the completed R148 stage. A failed paired treatment should be recorded
and closed, rather than followed by repeated settings searches on the same
evaluation photographs.

The thesis already supports a bounded account of target definition,
annotation review, training comparisons, adverse alternatives and diagnosed
failure mechanisms. R148 adds a verified supervision confound and a finite
way to test it. Further correction experiments are optional research
extensions; zero remaining errors is not a condition for explaining the
completed work. This is a research judgment, not a guarantee of academic
assessment. The historical rendered R100 manuscript remains unchanged.

## Reference

[1] A. Kalra, G. Stoppi, B. Brown, R. Agarwal and A. Kadambi,
    *Towards Rotation Invariance in Object Detection*, ICCV 2021.
    [Primary paper](https://arxiv.org/abs/2109.13488).

# R146: frozen orientation sensitivity with original-coordinate corner checks

30 December 2026, Asia/Hong_Kong.

## Completed result and decision

R146 completed **49 frozen CPU forwards: one original-view parity check and
48 study views**, with one checkpoint load and no parameter/buffer change,
optimizer update, helper fit, threshold search or DEV scoring. The declared
views and measurements were sealed before execution. No new notebook was
needed.

The primary head's final five-pixel complete-pair coverage is **127/136 at
canvas zero, 50/136 at −20 degrees and 24/136 at +20 degrees**. Every occupied
photograph loses primary coverage at each of the two twenty-degree views,
at both fixed radii. The response occurs in all three source families and is
visible in exact inverse-mapped endpoints, not only in rotated box proxies.

This supports orientation robustness as a focused research direction. It does
not establish the cause of every original miss or measure a successful
training remedy. Keep the existing detector architecture and original-view
application interface. The next useful analysis is a separately declared,
zero-forward decomposition of the retained dense proposals into score,
corner-confidence, corner-localization and output-selection limitations,
followed by a transformed-target audit before one paired orientation-training
comparison. R146 does not select a training angle distribution or launch that
long comparison.

The measured evidence is in [results.json](evidence/orientation-sensitivity-r146/results.json),
the [execution receipt](evidence/orientation-sensitivity-r146/execution.json),
and the [independent audit](evidence/orientation-sensitivity-r146/independent-audit.json).

![Complete fixed-angle corner-pair results](evidence/orientation-sensitivity-r146/r146-orientation-response.png)

## All fixed-view results

Every entry below is a count of complete reference pairs whose **two ordered
corners both meet the stated distance**, out of the same 136 pairs. These are
not the historical box-miss/extra counts from the 666-front DEV or 910-front C
collections.

| View | Primary, 5 px | Primary, 10 px | Alternate, 5 px | Alternate, 10 px |
|---|---:|---:|---:|---:|
| Original native input | 129 | 135 | 130 | 135 |
| Canvas −20° | 50 | 85 | 45 | 96 |
| Canvas −10° | 106 | 124 | 109 | 127 |
| Canvas 0° | 127 | 135 | 128 | 135 |
| Canvas +10° | 101 | 125 | 110 | 127 |
| Canvas +20° | 24 | 37 | 45 | 65 |

The original-to-zero difference is two pairs per head at five pixels, with no
net ten-pixel change. Rotation losses are much larger in this panel. That
comparison supports using the canvas control; it does not separate every
interpolation, position and context effect caused by nonzero rotation.

### The result is distributed across photographs

| Anonymous photograph | Source family | Complete references | Primary at −20°, 5 px | Primary at 0°, 5 px | Primary at +20°, 5 px |
|---|---|---:|---:|---:|---:|
| P01 | frame | 43 | 24 | 42 | 8 |
| P02 | frame | 43 | 18 | 43 | 16 |
| P03 | new | 11 | 2 | 8 | 0 |
| P04 | new | 19 | 6 | 18 | 0 |
| P07 | old | 10 | 0 | 7 | 0 |
| P08 | old | 10 | 0 | 9 | 0 |

The primary pooled five-pixel fractions at zero, −20 and +20 degrees are
93.38%, 36.76% and 17.65%. Giving each occupied photograph equal weight yields
87.52%, 24.57% and 9.30%, respectively. Both summaries show a substantial
decline; pooled counts alone give greater weight to the two densely annotated
frame photographs.

The alternate head also deteriorates. It is not uniformly better at the
stricter radius: at −20 degrees primary retains 50 five-pixel pairs and
alternate 45. Under the predeclared symmetric contrast—mean coverage at ±20
minus zero, primary change minus alternate change—the five-pixel photograph
directions are three worse for primary, two better and one tied. The pooled
difference is −5.15 percentage points, versus −0.83 points with equal-photo
weighting. At ten pixels, primary is worse on five photographs and tied on one;
the differences are −14.34 pooled and −10.79 equal-photo percentage points.
Thus broad rotation sensitivity is better supported than a universal claim
that one head alone is responsible.

### Final suppression accounts for only part of the decline

| Canvas view | Primary 5 px before postclip suppression | Primary 5 px final | Primary 10 px before postclip suppression | Primary 10 px final |
|---|---:|---:|---:|---:|
| 0° | 128 | 127 | 135 | 135 |
| −20° | 60 | 50 | 104 | 85 |
| +20° | 26 | 24 | 39 | 37 |

Even retaining every currently accepted native proposal could supply only
26 five-pixel pairs at +20 degrees, compared with 128 in the zero native
control. Altering the final suppression rule alone cannot recover the missing
native coverage under the fixed point and score conditions. At −20 degrees,
postclip suppression also removes appreciable pair coverage. The experiment
does not yet separate the earlier effects of object scores, point scores,
raw localization, primary top-300 selection or alternate native NMS.

### Secondary enclosure and empty-scene results

The table below is explicitly an **enclosure-proxy box diagnostic**, using all
146 source annotation rectangles. It is not reviewed rotated visible-front
ground truth.

| View | Primary proxy matches / misses / unmatched outputs | Alternate proxy matches / misses / unmatched outputs |
|---|---|---|
| Original native input | 144 / 2 / 12 | 144 / 2 / 15 |
| Canvas −20° | 101 / 45 / 9 | 104 / 42 / 22 |
| Canvas −10° | 138 / 8 / 19 | 140 / 6 / 33 |
| Canvas 0° | 142 / 4 / 15 | 143 / 3 / 19 |
| Canvas +10° | 135 / 11 / 11 | 138 / 8 / 10 |
| Canvas +20° | 42 / 104 / 0 | 72 / 74 / 1 |

At +20 degrees, primary's zero unmatched boxes accompanies 104 unmatched
reference proxies and only 24 successful five-pixel pairs. Fewer extras can
result from a detector becoming less responsive; they must be assessed with
coverage. No malformed or nonpositive-area box occurs in any measured
native/final snapshot.

Primary returns no outputs on either empty photograph in all six views.
Alternate empty-photo output counts are zero on native originals, one on
canvas zero, two at −20 degrees, one at −10 degrees and zero at +10/+20 degrees.
These are repeated views of two source photographs, not additional independent
empty-scene trials.

Final primary five-pixel matching has no ambiguous graph edges. At ten pixels,
one −20-degree prediction can connect to more than one reference. The complete
maximum-cardinality counts remain valid; gained/lost reference identities in
such cases belong to the declared deterministic assignment, not a separately
verified physical tracking relation. All detailed assignments are retained
privately.

## Question and scope

The [R145 return analysis](research-holdout-return-r145.md) found 46 of 52
unambiguous alternate-head recovery opportunities in one photograph. Its median
known lower-edge angle was +22.07 degrees, outside the detector-fit photograph
median range of −10.82 to +9.18 degrees. This was a post hoc observation, not a
causal diagnosis. R146 asks whether the same frozen detector also responds to
fixed rotations across several other existing source photographs.

The [protocol](evidence/orientation-sensitivity-r146/protocol.json) fixes the
panel, views, input handling, output rules and measurements before any R146
model load or forward. It is a detector-in-sample sensitivity experiment. It
does not measure a trained improvement, establish unseen-recording performance
or introduce a deployment rule. The historical R100 manuscript remains bound
to its earlier source edition.

## Source panel and fixed views

The [source-only panel](evidence/orientation-sensitivity-r146/panel.json) contains
eight photographs from the R144 detector-fit group F: two occupied photographs
from each of the `new`, `old` and `frame` source families, plus two empty `new`
photographs. Occupied candidates need at least ten fronts with both corners
known. Within each stratum, the fixed SHA-256 rank selects two photographs;
no detector output or recognition outcome selects or replaces a source.

The panel contains 146 annotated fronts: 136 with both corners known, six with
one known corner and four with neither corner known. There are 278 known
endpoints. The two `frame` photographs contribute 86 of the 136 complete pairs,
so pooled counts are accompanied by the six occupied photographs' separate
changes and an unweighted mean of their coverage fractions. Source families
are not verified independent recordings.

Every photograph has six views: the original native input, and rotations of
−20, −10, 0, +10 and +20 degrees on a common 1472-by-1472 RGB canvas. Positive
angles are clockwise in image coordinates. The original 1280-by-720 source
rectangle fits entirely inside every declared canvas; there is no resizing or
source crop. Constant padding is RGB (114, 114, 114). Nonzero angles use OpenCV
bilinear interpolation; the zero canvas copies the original pixels exactly.

For source point \(p\), the forward transformation is

\[
T_\theta(p)=
\begin{bmatrix}736\\736\end{bmatrix}
+
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{bmatrix}
\left(p-\begin{bmatrix}640\\360\end{bmatrix}\right).
\]

Known reference endpoints receive this exact transformation; unknown slots
remain unknown. Predictions are mapped back using \(T_\theta^{-1}\), without
clamping points to the photograph or swapping left/right slots. Anchor numbers
are qualified by view and head; they do not represent persistent object
identities across different views.

The native original input pads eight rows above and below the source, producing
a 736-by-1280 tensor. The zero canvas instead translates content by (96, 376).
The vertical displacement relative to native content is 368 pixels, or 16
modulo 32. Thus native-versus-zero measures a combined padding, context,
input-shape and feature-grid-position effect. Rotation comparisons use the
same-canvas zero view. Even those comparisons include interpolation and changed
spatial positions; they are not pure camera-roll interventions. Translation
sensitivity in common CNN downsampling is a relevant precedent [3].

## Primary measurement: ordered corner-pair coverage

The primary measurement avoids assigning a rotated cassette through an
automatically enlarged rectangle. It uses the same 136 two-known-corner
references in every view. For reference \(j\) and inverse-mapped prediction
\(i\), define

\[
d_{ij}=\max\left(
\|\hat p_{i,L}-p_{j,L}\|_2,
\|\hat p_{i,R}-p_{j,R}\|_2
\right).
\]

A possible association requires \(d_{ij}\leq r\), separately at the fixed
original-pixel radii \(r=5\) and \(r=10\). Prediction object confidence must be
strictly above 0.25, both point confidences at least 0.50, and both raw
inverse-mapped endpoints finite and inside the original source bounds.
Deterministic maximum-cardinality one-to-one matching then gives

\[
C_r(\theta)=\frac{|M_r(\theta)|}{136}.
\]

The primary stage uses final outputs after the unchanged suppression rules.
The same metric is repeated on native outputs before postclip suppression to
locate output-stage losses. Native one-to-many outputs have already undergone
their ordinary NMS; this is not dense pre-NMS coverage.

The private ledger retains matched reference identities, view/head/anchor
ownership, gained and lost references versus zero, and endpoint errors. Public
results use anonymous photograph labels. An unpaired prediction is not called
a detection false positive: the pair denominator deliberately excludes ten
fronts with incomplete corner annotations. Error distributions among pairs
matched at five or ten pixels are conditional and truncated by that radius.
They are not unconditional measures of corner quality.

## Secondary box measurement and geometry limits

All 146 fronts remain in the secondary box diagnostic. Each source annotation
rectangle has its four corners transformed, followed by an axis-aligned
enclosure. The existing confidence-ordered greedy scorer uses IoU at least
0.50, with duplicate and other unmatched outputs kept separate. Invalid boxes
are counted explicitly rather than silently removed. Corner availability for
these box associations is recomputed from inverse-mapped raw predictions in
the original source support.

These are **transformed rectangle enclosure proxies**, not newly reviewed
visible-front annotations. For a rectangle of width \(w\) and height \(h\),
the enclosure dimensions are

\[
w_\theta=|w\cos\theta|+|h\sin\theta|,\qquad
h_\theta=|w\sin\theta|+|h\cos\theta|.
\]

The enclosing box can therefore grow while visible cassette material is
unchanged. Kalra et al. document this ambiguity and test alternative targets
and a rotation-uncertainty loss [1]. R146 implements neither their ellipse
approximation nor their loss. Endpoint and enclosure results must be reported
together; enclosure counts alone do not establish improved physical box
localization. Outputs on the two empty reference photographs are reported
separately, where the incomplete-pair-denominator issue does not apply.

## Relationship to training and earlier results

R144 used zero added training rotation, while preserving natural source-image
slants and horizontal reflection. R146 tests its final frozen checkpoint. It
does not reopen the completed R127 comparison: there, zero added rotation
outperformed ±5-degree training rotation on the reused development collection
for the measured primary miss/extra counts, with corner and alternate-head
tradeoffs retained in [R128](research-rotation-return-r128.md).

These questions are compatible. A detector can be sensitive to a perturbation
without an arbitrary augmentation recipe improving the original recognition
objective. Chen, Dobriban and Lee analyze a variance–bias tradeoff when
transformed and original distributions are only approximately invariant [2].
Their theory motivates a controlled comparison; it supplies neither an optimal
cassette rotation range nor a guarantee for this detector.

Any later training treatment must be separately declared. It should retain
the same initializer, source order, non-rotation draws, optimizer budget,
architecture, loss and original-view inference while auditing intended
changes to pixels and targets. A source-image sensitivity panel is not a new
test set, and synthetic views do not create independent recordings.

## Execution and verification

The exact final R144 checkpoint bytes were authenticated before loading;
the loaded FP32 state hash is identical before and after all 49 forwards.
The isolated CPU runtime uses Python 3.13.5, Torch 2.14.1+cpu and Ultralytics
8.4.182. Its twelve recorded native implementation files match the R144
export. The run took 154.29 seconds including recorded execution work; this is
an experiment receipt, not a deployment timing benchmark.

The [parity check](evidence/orientation-sensitivity-r146/numerical-parity.json)
uses the previously inspected dominant C photograph in its original view.
Input-tensor identity, the primary top-300 anchor order and accepted/final
suppression identities are exact. Across retained numerical records, the
largest coordinate difference is 0.0001221 pixels and the largest probability
difference 8.047e-7, within the prospective 0.05-pixel and 0.0001 bounds.
Full dense-array hashes differ between runtimes; full-array numerical parity
is not asserted because the original return did not retain those numerical
arrays. All new R146 dense arrays are preserved privately.

Eleven focused test cases cover rotation sign, coordinate inversion, full
source support, zero-view pixel preservation, unknown slots, maximum matching,
score/point gates, invalid-box handling and parity identities/tolerances. A
separate preflight checks the pair matcher against exact subset dynamic
programming on 250 synthetic graphs and verifies the source panel and images.

The independent cached audit reconstructs all 49 tensors from source RGB,
authenticates 98 dense arrays, reconstructs accepted anchor records, replays
postclip suppression and independently recomputes 192 view/head/stage
measurement snapshots. All 9,702 assertions pass. It independently parses the
eight panel labels, checks original-support points and verifies pooled and
equal-photo summaries. The audit performs no new model forward. Its numerical
replay does not rerun alternate native NMS, and the frozen-state/forward totals
remain authenticated execution receipts rather than a second detector run.
Assertion counts are software checks, not independent scientific observations.

The earlier geometric preflight inspected all 143 source labels for boundary
conditions; the cached scoring and final audit each read eight F labels.
There are no transformed C forwards and no DEV forwards or scoring. The
single C original-view parity call is accounted for separately. C had already
informed research design in R145, and no new recording has been obtained.

## Next bounded study and thesis contribution

**Follow-up completed:** [R147](research-orientation-failure-r147.md) now supplies the separately declared cached decomposition below. It finds both raw corner-geometry and confidence constraints with no new forward. The following paragraphs retain the R146 transition and scope.

The original R145 angle observation concerned one dominant C photograph.
R146 adds a fixed, source-selected response across six occupied F photographs,
with a common-canvas control and a box-independent corner measurement. It
therefore narrows the next question from a general request for more data or a
different model to **which part of the frozen prediction pipeline fails under
these declared image rotations**.

Use the existing full arrays for that next diagnosis before another GPU run.
Separate candidate availability, object-score acceptance, point confidence,
localization, top-300/native NMS and postclip suppression. Keep any ungated
candidate coverage explicitly diagnostic: it is not an admissible inference
policy or a measured low-threshold solution. Declare the analysis before
computing its new decomposition and retain every planned view.

A later orientation-training treatment should be one paired change with
audited target geometry and the same original-view misses/extras objective,
complete/partial corner coverage and empty-scene checks. The previous ±5-degree
result and current source dependence remain part of the evidence. The present
diagnostic justifies investigating that treatment; it does not prove an
augmentation benefit, solve the historical misses or establish data sufficiency.

## References

1. Kalra, A., Stoppi, G., Brown, B., Agarwal, R., and Kadambi, A. (2021).
   [Towards Rotation Invariance in Object Detection](https://arxiv.org/abs/2109.13488).
   ICCV 2021. Rotation-induced box-label ambiguity; no reproduction of its
   proposed target or loss is claimed here.
2. Chen, S., Dobriban, E., and Lee, J. H. (2020).
   [A Group-Theoretic Framework for Data Augmentation](https://jmlr.org/papers/v21/20-163.html).
   JMLR 21(245), 1–71. See the approximate-invariance discussion and Section 6.
3. Zhang, R. (2019).
   [Making Convolutional Networks Shift-Invariant Again](https://proceedings.mlr.press/v97/zhang19a.html).
   ICML, PMLR 97, 7324–7334. Translation sensitivity motivates the canvas
   control; no antialiasing architecture change is tested.

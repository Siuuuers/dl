# R147 — Rotation failure includes corner geometry and score acceptance

30 December 2026, Asia/Hong_Kong.

## Decision

Keep the current inference policy. The completed cached study shows that
confidence adjustment alone, with decoded coordinates fixed, cannot restore
the zero-canvas five- or ten-pixel complete-pair coverage. At +20 degrees,
only **67 of 136** reference pairs have any
adequate primary ordered-corner prediction in the full stored dense output,
even before object or point confidence is required. At zero on the same canvas,
that diagnostic capacity is 131. The accepted final counts are 24 and 127.

The next justified correction hypothesis concerns training coverage and
localization, with score quality retained as a separate constraint. A further
source-only census below finds that the existing 320-photo pool does not
extend the observed scene-median angle range. Before a training comparison,
audit transformed targets and qualify one specific coverage treatment.
No new architecture, global threshold, head union or angle-fusion policy is
selected. The primary application objective remains **missed fronts and total
extras**; this study diagnoses complete-corner output and does not replace that
objective with a five-pixel acceptance requirement.

The [R146 study](research-orientation-sensitivity-r146.md) was completed and
staged in the preceding session. Its recovered tree exactly matches the saved
publication manifest. R147 extends that evidence using cached arrays, with no
new detector forward, model load, image read, training update or C/DEV scoring.
The [fixed protocol](evidence/orientation-failure-r147/protocol.json) was declared
after seeing R146 but before the first R147 dense numerical analysis. It is a
post hoc follow-up, not a prospectively independent validation study.

## What was measured

The same eight fitting photographs, six views and two heads are retained.
Six photographs are occupied and two are empty. The source labels contain 146
fronts, including 136 with both lower corners known. All 146 remain in R146's
separate enclosure-proxy box analysis. No unknown corner is invented here.

For a reference pair j and a decoded anchor a, the geometric association is

\[
d_{aj}=\max\left(\|\hat p_{a,L}-p_{j,L}\|_2,
                    \|\hat p_{a,R}-p_{j,R}\|_2\right)\leq r,
\qquad r\in\{5,10\}\text{ original pixels}.
\]

Both endpoints must come from the **same anchor**, keep their left/right slots,
and be finite and inside the original image. Canvas coordinates are mapped
back with the exact inverse transform; points are never clamped. Maximum
one-to-one matching prevents one prediction from covering several references.

Six candidate restrictions are measured independently:

| Symbol | Candidate restriction |
|---|---|
| G | Adequate ordered geometry, with neither confidence gate |
| O | G and object score strictly greater than 0.25 |
| K | G and both point scores at least 0.50 |
| J | G and both the object and point conditions |
| Native | J restricted to the saved native accepted anchor identities |
| Final | J restricted to the saved final output identities |

O and K are overlapping conditions, not disjoint causes. Computing both avoids
assigning their interaction to whichever gate happens to be applied first.
Candidate availability per reference is also recorded separately from maximum
matching capacity. Four availability-minus-capacity gaps occur across the
complete collection of mask snapshots; those observations are not silently
treated as simultaneously recoverable references.

G is a reference-aware diagnostic ceiling over the stored anchors. It can
include accidental matches among very low-scoring predictions. It is neither
a usable inference selector nor an attainable recall claim. The native and
canvas arrays also contain different numbers of anchors: 19,320 and 44,436.
Rotation comparisons therefore use the common-canvas zero view; native input
is a separate control.

## Primary head: geometry and scores both matter

Every count below uses the fixed denominator of **136 complete pairs** and
requires both endpoint errors to be at most five original pixels. The full
per-photo and ten-pixel records are in
[results.json](evidence/orientation-failure-r147/results.json).

| View | G | O | K | J | Native | Final |
|---|---:|---:|---:|---:|---:|---:|
| Original native input | 130 | 129 | 130 | 129 | 129 | 129 |
| Canvas −20° | 76 | 61 | 76 | 60 | 60 | 50 |
| Canvas −10° | 116 | 108 | 116 | 108 | 108 | 106 |
| Canvas 0° | 131 | 128 | 131 | 128 | 128 | 127 |
| Canvas +10° | 118 | 102 | 118 | 102 | 102 | 101 |
| Canvas +20° | 67 | 27 | 48 | 26 | 26 | 24 |

At +20 degrees, 69 references have no adequate ordered pair anywhere in the
saved primary dense output under the five-pixel and original-support
conditions. Relaxing scores cannot create those missing coordinates. At ten
pixels, 44 references still lack adequate geometry. This does not say that
their boxes are absent or their fronts physically invisible.

The exact +20-degree five-pixel candidate-availability partition is:

| Reference condition | Count |
|---|---:|
| No adequate ordered pair | 69 |
| Geometry exists, but neither individual confidence gate has an adequate candidate | 19 |
| An adequate point-confident candidate exists, but no adequate object-confident candidate | 21 |
| Each confidence gate has an adequate candidate, but on different anchors | 1 |
| At least one candidate satisfies both gates | 26 |
| An adequate object-confident candidate exists, but no adequate point-confident candidate | 0 |
| Total | 136 |

The different-anchor case matters: combining the best object score from one
anchor with the points of another would construct a prediction the detector
did not produce. These categories describe constraints on the saved outputs;
they are not a causal decomposition of the training process.

At ten pixels the same distinction remains:

| Canvas view | G | O | K | J | Native | Final |
|---|---:|---:|---:|---:|---:|---:|
| −20° | 110 | 105 | 110 | 104 | 104 | 85 |
| 0° | 135 | 135 | 135 | 135 | 135 | 135 |
| +20° | 92 | 44 | 83 | 39 | 39 | 37 |

### The pooled result hides a further concentration

Primary G at five pixels decreases at both twenty-degree views in every
occupied photograph. At +20 degrees all 67 references with an adequate primary
raw prediction belong to the two dense frame photographs:

| Anonymous photograph | Complete pairs | G at 0° | G at +20° | Final at +20° |
|---|---:|---:|---:|---:|
| P01 | 43 | 43 | 35 | 8 |
| P02 | 43 | 43 | 32 | 16 |
| P03 | 11 | 9 | 0 | 0 |
| P04 | 19 | 19 | 0 | 0 |
| P07 | 10 | 7 | 0 | 0 |
| P08 | 10 | 10 | 0 | 0 |

The equal-photo mean and pooled fraction are both retained. None of these
photographs is a new independent recording. P05 and P06 are empty and retain
null pair fractions; zero reference pairs cannot establish detection precision.
Their actual output counts remain in R146's separate analysis.

## Candidate selection differs between heads

Primary J and Native have identical matching capacity at every fixed view
and radius. Under these gates and this panel, primary top-300/native selection
does not account for additional pair-capacity loss. Final suppression does:
at −20 degrees it changes 60 to 50 pairs at five pixels and 104 to 85 at ten.
At +20 degrees it changes 26 to 24 and 39 to 37. This is a bounded statement
about complete-pair capacity, not a claim that suppression is universally
irrelevant to detection.

The alternate head has a different pattern:

| Alternate, 5 px | G | O | K | J | Native | Final |
|---|---:|---:|---:|---:|---:|---:|
| Canvas −20° | 89 | 84 | 89 | 84 | 56 | 45 |
| Canvas 0° | 133 | 133 | 133 | 133 | 128 | 128 |
| Canvas +20° | 86 | 64 | 86 | 64 | 52 | 45 |

Its native selection, which includes its ordinary NMS, removes more available
pair capacity. Removing that stage would also admit other outputs; this study
does not measure an acceptable miss/extra tradeoff for such a rule. R145's
fixed alternate and union controls already show why extra growth must remain
visible. Choosing a head or angle per reference using these labels would be
an oracle result.

## What the literature changes about the next experiment

**A low score is not necessarily poor object-presence calibration.** Generalized
Focal Loss combines classification and localization quality in its score
representation [1]. The project already implements a QFL adaptation, and
[R120](research-thin-training-r120.md) documents assignment quality incorporating
box and known-corner agreement. A reasonable box with poor points can coexist
with a low quality-bearing score. R147 measures geometry, object acceptance
and point confidence separately; it does not infer the historical cause of
the low score. Introducing QFL again would not be a new treatment.

**Strong augmentation requires valid targets.** Kalra et al. show how rotating
axis-aligned boxes introduces label ambiguity, and how the usual largest-box
construction can impair detection [2]. Their elliptical prior and proposed
loss are not established models of visible cassette fragments. A rectangle
and two lower points do not determine the full visible silhouette. Inspect
the actual transformed supervision before selecting a training rotation
distribution.

**Transformation sensitivity does not guarantee an augmentation benefit.**
Chen, Dobriban and Lee relate augmentation to approximate invariance and
variance reduction under their stated assumptions [3]. This does not provide
an optimal cassette angle range. The completed [R128 return](research-rotation-return-r128.md)
from the R127 ±5° versus zero comparison retains its original finding: zero
added rotation improved primary misses/extras from 9/26 to 7/19. R146/R147
address a different detector, split and larger perturbations; neither reverses
that earlier result.

**Controls and evaluation scope matter.** Zhang's shift-sensitivity results
motivate keeping the native/zero-canvas control [4]. Nonzero canvas rotations
still change interpolation and spatial phase; this is not an isolated physical
camera-roll intervention. TIDE motivates analysis of saved errors [5], but
R147 does not reproduce its AP error decomposition. Cawley and Talbot show
that repeated selection can overfit a finite evaluation criterion [6]. C and
DEV remain developmental evidence after their use in research design. Official
grouped-validation guidance reinforces that photograph or filename separation
is not the same as verified recording separation [7].

## Existing real-source coverage: the full pool was checked

After the dense-output result, a [separate source-only protocol](evidence/orientation-failure-r147/source-coverage-protocol.json)
was frozen before retrieving the unseen source-label coordinates. It covers
the complete, previously known 320-photo white-box source pool, plus the four
already complete unused candidates under their latest reviewed labels. All
320 original TXT files were recovered from the pinned upstream commit and
authenticated against the retained intake. No image, prediction, model or
training loader was used in this phase.

For two known corners, the descriptor uses original-pixel aspect ratio:

\[
\theta=\operatorname{atan2}\!\left(720(y_R-y_L),\;1280(x_R-x_L)\right)
\frac{180}{\pi}.
\]

Unknown corners produce no angle. Malformed coordinates, nonpositive horizontal
ordering and out-of-support known points are reported rather than repaired.
The census found zero such invalid rows, which does not establish semantic
annotation correctness.

| Label population | Photographs | Front rows | Measurable angles | Unknown angles |
|---|---:|---:|---:|---:|
| Complete original pool | 320 | 12,987 | 12,200 | 787 |
| Outside current R144 F/C source union | 314 | 12,729 | 11,960 | 769 |
| Fixed four unused candidates, latest reviewed labels | 4 | 161 | 156 | 5 |

The last row is a separate label edition of four included identities, not
additional independent photographs to add to the first two denominators.
Six pool identities already occur in R144: five in F and one in C. This
source-reading scope is separate from the eight-F-label dense analysis; no
new C recognition scoring was performed.

| Source-angle summary | Measured range |
|---|---|
| Existing R145 F photograph medians | −10.82° to +9.18° |
| All 320 raw-source photograph medians | −6.35° to +6.27° |
| The 314 unused raw-source photograph medians | −6.35° to +6.27° |
| Four complete unused candidates, reviewed photograph medians | −2.68° to +5.43° |
| Individual measurable edges in the unused raw pool | −14.44° to +14.45° |

No raw-source or reviewed-candidate photograph median extends the exact,
unrounded F interval imported from R145. This pool therefore does not fill
the previously observed +22.07-degree scene-median gap under this descriptor.
Individual edges still reach approximately fourteen degrees, and the pool
may offer useful appearance or partial-front examples. A median is not a
complete orientation distribution, and projected edge slope is not camera roll.

Review readiness stays separate: the 314 outside F/C comprise four complete
unused candidates, fourteen whole-photo holds and 296 not previously reviewed
in the bound ledgers. The angle census clears no hold or training admission.
Raw source labels are proposals; the four complete candidates are
assistant-reviewed, not independently human-adjudicated. No capture-session
identity or independent-recording claim follows from these files.

The [full source results](evidence/orientation-failure-r147/source-coverage.json)
retain every anonymous photo, within-photo spread, review status, role and
unknown count. A separate numerical check of all 324 raw/reviewed label
versions agrees to 1.09e-13 degrees. The protocol's local preparation commit
records provenance; replay uses exact input-file hashes and does not require
that local commit to exist on the remote repository.

## Minimal continuation and stopping rule

**Subsequent status:** [R148](research-rotation-targets-r148.md) completes the
numerical/native part of the target audit below. The no-crop centered canvas
preserves all F targets and known endpoints, while ordinary rectangular
conditions can change both. Exact visible-front tightness remains a separate
pixel-review question. The user has explicitly confirmed that five pixels
is diagnostic only; no operational tolerance or review-output interface is
required.

The diagnosis supports the following bounded sequence:

1. **Use the completed coverage result to focus the next question.** The
   existing unused white-box pool does not extend the scene-median angle range.
   Do not review hundreds of those frames solely to seek this missing tilt.
   Preserve their possible value for separately motivated appearance or
   partial-front questions, all review holds and current F/C/DEV roles.
2. **Audit synthetic rotation targets before choosing its training recipe.** Retain
   actual visible extents, ordered corners, unknown slots and target retention.
   Do not silently treat enlarged rectangles as reviewed rotated fronts or
   enlarge an occluded fragment to a full physical cassette.
3. **Permit one controlled training-only treatment once its supervision is
   valid.** Keep the same initializer, architecture, loss, source-slot/order
   contract, non-treatment randomness, optimizer budget, checkpoint rule and
   original-view inference. Vary the chosen coverage treatment alone. Report
   consumed exposure and target retention, since equal epoch labels need not
   mean equal optimization work.
4. **Judge original-view recognition first.** Keep misses and total extras
   together; report gained/lost fronts, empty scenes and corner availability
   and accuracy. A better rotated stress-panel score alone is insufficient.
   Five-pixel corners are secondary unless an operational requirement is
   subsequently established.
5. **Stop a failed branch.** Preserve a tradeoff or adverse result instead of
   launching successive threshold/helper searches on the same photographs.
   A promising paired result deserves a second matched seed before broader
   architectural changes. Genuine recording-separated validation remains a
   future option when the source provenance permits it.

This is a recommendation about the next research decision, not an unexecuted
training result. No exact augmentation amplitude or new notebook is selected
by R147. Threshold remapping cannot create missing point geometry. A strictly
monotone score remapping also preserves ranking, so it does not by itself
establish separation between useful proposals and confusers.

## Thesis sufficiency and blind spots

The completed project supports a substantial FYP I argument: a visible-front
target, reviewed annotations, an implemented detector/loss method, controlled
improvements and tradeoffs, unsuccessful simple alternatives, and a reproducible
orientation diagnosis. Zero remaining errors is not required to explain those
contributions. This is a research judgment, not a guarantee of academic grading.

Three claims should remain separate: scarce **coverage** of a condition,
uncertain **supervision** for that condition, and limited **independence** of
evaluation recordings. R145 establishes a source-orientation gap and R146/R147
measure perturbation response. They do not establish that data shortage causes
every miss or extra, or that a proposed data treatment will fix it.

The concise manuscript should lead with the target and measurements, explain
the implemented method, present a few decisive controlled comparisons and
then use this diagnosis to motivate bounded future work. Keep detailed ledgers
in companion evidence. The rendered R100 report remains tied to its historical
reference edition; updating the research synthesis is not an updated Word/PDF
manuscript. A later manuscript revision needs coherent source mapping and
rendered-page validation under the existing editorial requirements.

The current visible-front interface remains in place. A separate uncertain
output group is an unresolved optional product choice. No robot-control
assumption or physical tolerance is imposed by these image-space diagnostics.

## Execution and verification

The analyzer authenticates the original R146 run and its source bindings, then
numerically checks 96 study arrays for FP32 type, shape, finiteness and recorded
content digests. Retained native/final points and scores reconstruct exactly
from their dense anchors. All 384 earlier photo/view/head/stage/radius counts
and their eligible-pair denominators reproduce. Four focused fixtures cover
same-anchor pairing, strict/inclusive confidence boundaries, disjoint-gate
candidates, crowded matching, unknown corners, support and empty references.

The separate [independent audit](evidence/orientation-failure-r147/independent-audit.json)
records its own implementation and scope. Source identities, coordinates and
anchor assignments remain outside public Git. The result is a diagnosis of
one frozen detector on reused fitting photographs, not a newly improved model.

See the [evidence index](evidence/orientation-failure-r147/README.md) for exact
reproduction commands, all fixed views and the published files.

## References

1. X. Li et al., [Generalized Focal Loss: Learning Qualified and Distributed
   Bounding Boxes for Dense Object Detection](https://proceedings.neurips.cc/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html),
   NeurIPS 2020. Joint class/quality representation; this project does not claim
   to reproduce the complete GFL system.
2. A. Kalra et al., [Towards Rotation Invariance in Object Detection](https://arxiv.org/abs/2109.13488),
   ICCV 2021. Rotated-box ambiguity and their proposed uncertainty treatment.
3. S. Chen, E. Dobriban and J. H. Lee, [A Group-Theoretic Framework for Data
   Augmentation](https://jmlr.org/papers/v21/20-163.html), JMLR 21(245), 1–71, 2020.
4. R. Zhang, [Making Convolutional Networks Shift-Invariant Again](https://proceedings.mlr.press/v97/zhang19a.html),
   ICML, PMLR 97, 7324–7334, 2019.
5. D. Bolya et al., [TIDE: A General Toolbox for Identifying Object Detection
   Errors](https://arxiv.org/abs/2008.08115), ECCV 2020.
6. G. C. Cawley and N. L. C. Talbot, [On Over-fitting in Model Selection and
   Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html),
   JMLR 11(70), 2079–2107, 2010.
7. scikit-learn developers, [Cross-validation: evaluating estimator
   performance](https://scikit-learn.org/stable/modules/cross_validation.html),
   sections on grouped and time-dependent observations, accessed 30 December 2026.

# R150 — A bounded paired orientation warm-start screen

30 December 2026, Asia/Hong_Kong.

## Completed return, 31 December 2026

The full-resolution L4 pair has returned in [PR227](https://github.com/Siuuuers/dl/pull/227).
The [Colab receipt](evidence/orientation-training-r150/colab-result-receipt.json)
records both 35-pass arms, 1,995 batches and 76 optimizer updates per arm,
the paired-consumption checks, same-runtime continuation proofs and both
original-view C30 exports. The [R151 return analysis](research-orientation-return-r151.md)
records the subsequent archive audit and saved-output diagnosis.

Primary misses / total extras change from **93 / 66** in the contemporary
zero-canvas reference to **47 / 117** in the rotation candidate. The dominant
photograph changes from 58 / 2 to 3 / 4, while the other 29 change from
35 / 64 to 44 / 113. The candidate gains 65 reference identities and loses
19. It fails the predeclared joint-improvement criterion and is not promoted.
Historical R144 remains a separate 79 / 49 comparison, without a new
historical forward or cross-runtime parity claim.

Available complete corner pairs increase from 718 to 762 of 772. The
five-pixel diagnostic count falls from 646 to 635, while the ten-pixel count
increases from 708 to 736. Of 1,501 commonly available primary endpoints,
611 improve and 890 worsen. Availability gains therefore do not establish
better localization on the shared population. Five pixels remains a
descriptive accuracy bin, with no operational tolerance implied.

The protocol, source seals and pre-execution evidence below remain intact.
This result closes the planned training contrast. It does not authorize a
third arm, an extended horizon or an outcome-selected inference rule.

## Original pre-execution decision, 30 December 2026

Prepare one paired training comparison: a fixed −20°/0°/+20° orientation
treatment against matching zero-canvas fine-tuning. Both arms start from
the same completed R144 detector and receive 35 complete passes over the
same 113 fitting photographs. Evaluate their fixed final weights once on
the original C30 images. The full-resolution comparison was pending when
this protocol was sealed. Its completed return is summarized above.
Local software validation is recorded
separately in the [evidence directory](evidence/orientation-training-r150/README.md).

This is the next bounded test of the measured failure pattern. It adds no
inference-time model, orientation search, proposal helper or review queue.
The current accepted-detection interface remains in place. A training
result, if favorable, would still require interpretation before model
promotion.

The [protocol](evidence/orientation-training-r150/protocol.json) fixes the
scientific contrast before native staging or model execution. Its
[pre-execution seal](evidence/orientation-training-r150/pre-execution-seal.json)
binds the qualified target review, all runtime source dependencies and the
four focused synthetic contract tests. Implementation failures must retain
their original records and receive an explicit new source seal; they do
not authorize changing the treatment after looking at recognition results.

The first local attempt exposed an overly strict architecture assertion
before a training batch ran. The saved inference-head toggle is false,
while the authenticated model contains both complete training branches.
The pinned native code returns both branches in training mode before using
that inference toggle. The [implementation amendment](evidence/orientation-training-r150/implementation-amendment-02.json)
preserves the failed attempt, checkpoint and scientific protocol; its
[second source seal](evidence/orientation-training-r150/pre-execution-seal-02.json)
binds the corrected capability check and observational dual-branch checks.
Five focused synthetic tests and a zero-forward checkpoint regression pass.
These checks do not establish recognition improvement.

The [local execution receipt](evidence/orientation-training-r150/software-validation.json)
also records successful paired CPU320 pilots and the candidate's
fresh-process 1 → 2 and 3 → 4 continuation checks. All 14 saved state
components and the consumed traces match the uninterrupted baseline at
the declared comparison boundaries. The successful local work comprises
eight physical pass equivalents, 456 training forwards, 904 source
presentations and 51 updates, with zero C/DEV or EMA-validation forwards.
The lower-resolution CPU result does not replace either arm's mandatory
full-resolution GPU gates or establish a recognition gain.

## Why this experiment is worth one bounded run

The evidence now supports a more specific question than a general search
for another detection algorithm:

- R145 finds adequate primary box geometry below the score cutoff for
  56 of the dominant scene's 57 misses. Its approximately +22° projected
  front-edge median lies outside the fitting-photo median range.
- R146 measures substantial frozen-model sensitivity across all six
  occupied fitting scenes at the two twenty-degree views.
- R147 shows that score adjustment alone cannot restore accurate corners:
  at +20°, 69 of 136 reference pairs lack adequate raw five-pixel geometry,
  and 44 still lack ten-pixel geometry.
- R148 exposes crop-induced target and visibility changes on the ordinary
  training rectangle, while the centered large canvas preserves targets.
- R149 supports approximate transformed identities on the eight-photo
  pixel-review panel, with its uncertainty and sampled scope explicit.

These findings motivate a training intervention. They do not establish
that orientation is the sole cause, that data are generally insufficient,
or that wider rotation is guaranteed to help. The earlier R127 ±5° versus
zero experiment remains a separate completed comparison. R150 uses a
different starting model, fitting membership, canvas, budget and declared
finite treatment; it does not rewrite that earlier result.

## The paired contrast

| Property | Reference | Candidate |
|---|---|---|
| Starting model | Same authenticated R144 final EMA | Same |
| Fitting sources | Same F113, including ten empty photographs | Same |
| Canvas | Centered 1472 × 1472, original pixel scale | Same |
| View angle | Always 0° | Fixed finite cycle −20°, 0°, +20° |
| Passes / image presentations | 35 / 3,955 | Same |
| Batches / optimizer updates | 1,995 / 76 | Same |
| Batch / nominal accumulation size | 2 / 64 | Same |
| Photometric and horizontal-flip draws | Observed and paired | Same draws |
| Optimizer / criterion state | Fresh | Fresh |
| Final evaluation | Original-view C30, fixed rules | Same |

The canvas does not enlarge the cassette pixels. Each 1280 × 720 original
is centered at its original scale, using the exact R146 raster and target
transform. This avoids confusing an increased input-size setting with
additional object resolution. Both arms share the increased background and
feature-grid context of the larger canvas.

The size has a direct geometric rationale: the original image diagonal is
about 1468.6 pixels, and 1472 is the next multiple of the detector's
32-pixel stride. A centered square at least as wide as that diagonal can
contain the rotated original image. This canvas argument addresses image
support; the separate native target checks still establish whether the
actual label filtering and known-corner slots survive.

The preparer renders 339 private views, but the native training dataset has
only 113 source entries. A deterministic prefix selects the appropriate
view without consuming an additional random draw or mutating the native
source list, cache or sampler. With source indices sorted by their fixed
identities, the candidate angle is

\[
a_{e,i}=(-20,0,20)_{(e-1+i\bmod3)\bmod3}.
\]

Here the pass index starts at one. Each source appears once per pass and
receives eleven or twelve presentations of each angle. Across the full
candidate, the −20°/0°/+20° image counts are **1,318 / 1,319 / 1,318**.
They are repeated presentations of 113 sources, not newly independent
photographs. These counts describe finite-view selection before the shared
horizontal flip. A flip reverses signed orientation; the actual flip draws
are retained so the post-flip exposure can be summarized from the traces.

Native random rotation, scaling, translation, shear and perspective are
disabled. Existing photometric transforms and horizontal flipping remain
shared. The trace checks their actual draws and state progression; equal
seeds alone are not accepted as proof of pairing. Horizontal flipping swaps
the complete endpoint records. Unknown corners are never filled in.

## Warm-start meaning, optimizer budget and target checks

Both arms load the exact R144 final native EMA checkpoint, whose encoded
SHA256 and loaded FP32 state digest are fixed. The optimizer, learning-rate
schedule and criterion are then newly constructed. This is **fine-tuning
from shared model weights**, not exact continuation of R144's optimizer.
The native EMA tracker and scaler are also fresh. The R144 EMA supplies
the initial model weights; its historical averaging and optimizer
trajectories are not continued.

The common AdamW recipe declares `lr0=0.0001`, `lrf=0.1` and three warm-up
passes. These are schedule parameters; realized rates can differ across
parameter groups during warm-up and depend on the pinned scheduler's
discrete update timing. The pinned end-to-end loss also
restarts its head-weight schedule, from one-to-many/one-to-one weights
0.8/0.2 toward 0.1/0.9 over the new horizon. These shared changes must be
reported when comparing either final arm with R144. They are not a
hidden orientation-only continuation.

With 113 sources and batch two, each pass has 57 batches. The 35-pass
horizon gives 1,995 batches and 76 actual optimizer updates under the
pinned accumulation schedule. The last update occurs at zero-based batch
1,994, the final batch, leaving no pending accumulated gradient after the
measured run. The horizon was selected before training or recognition
inspection. No early stop or best-epoch selection is allowed.

R148's arithmetic result and R149's sampled visual review are not the final
native execution check. R150 authenticates all staged finite labels and
checks the targets **actually consumed after the native pipeline**,
including row counts, known-endpoint counts and visibility-slot hashes
after horizontal permutation. At full resolution, every source target and
known slot must survive. The smaller CPU software pilot is explicitly a
different input resolution and does not certify full-resolution retention.

The box target remains the conservative axis-aligned enclosure of the
transformed source box. The treatment therefore changes image orientation,
interpolation, spatial positions and approximate box geometry together.
It is not a pure camera-roll intervention. It does not implement an
ellipse-based target or a new uncertainty-aware loss.

## Evaluation and interpretation are fixed

Both full arms must complete before evaluation. Each final model receives
30 original-view CPU FP32 forwards, retaining both heads from each same
forward. The input is the established unresized RGB image with eight
padding rows above and below, not the large training canvas. Existing
confidence, point-confidence, matching, clipping and conflict rules remain
fixed. C30 receives no optimization or structural-validation exposure.

The primary outcome is the vector **missed visible fronts / total extras**
for the primary head. The orientation treatment meets the paired criterion
only if neither count increases and at least one decreases relative to the
contemporary reference. A second explicit comparison uses the historical
R144 result on these same 30 photographs: **79 misses / 49 extras**. An
improvement over a weakened fine-tuning reference is not enough to claim
that the candidate beats R144. The historical flag uses the authenticated
saved aggregate; R144 is not rerun in the new runtime. The contemporary
pair must share the same recorded CPU export runtime, while new numerical
parity with the historical runtime is not established by this screen.

All 30 photographs and 910 fronts remain in the main result. The previously
identified dominant photograph and the remaining 29 receive separate
predeclared summaries, with subgroup membership bound by the original
image hash. This makes concentration visible without excluding the hard
case or hiding degradation elsewhere.

Secondary results include alternate-head output, gained and lost reference
identities, available endpoints and complete pairs, continuous endpoint
errors, common-reference changes, and historical five-/ten-pixel bins.
Five pixels is only a diagnostic accuracy checkpoint. Reference identities
can be compared across models; a model-specific anchor identifier is not
treated as the same physical prediction owner across different weights.

Every completed export retains both full numeric FP32 decoder arrays,
including low-score proposals, in compressed private files. This removes
the earlier top-300 storage limitation for subsequent R150 diagnosis and
allows saved-array analyses without a new detector run. Failed export
attempts retain their attempted-forward counts separately; sixty forwards
describes the two completed exports, not necessarily all physical work
after interruptions.

## Execution and recovery

The source-pinned Colab notebook has six code cells. A100 is preferred;
L4 is accepted only if the actual fixed-batch gate passes. There is no
silent substitution of T4, a smaller batch or a lower-resolution measured
run. The notebook preserves the supplied Colab Torch/Torchvision framework
and installs the remaining pinned runtime dependencies.

Before measured training, each arm receives a disposable full-resolution
GPU pass and independent-process continuation checks. Each proof compares
an uninterrupted four-pass prefix with forks from the saved boundaries
after passes one and three, using the same 35-pass horizon. Local CPU
software evidence cannot replace this same-runtime GPU proof.

Every completed measured pass saves the full FP32 model, EMA, optimizer,
scheduler, scaler, gradients, accumulation cursor, loader state, criterion
schedule and global/private RNG state. Files are read back and hashed
before a ready marker is committed. Retention preserves the latest two
**distinct** verified epochs, so repeated final-pass saves cannot evict the
preceding resumable boundary. Completed models and their required pilot
and proof bundles are restored and authenticated after a disconnect.

The native half-precision `last.pt` is an inference export, not a substitute
for exact optimizer state. Changed code, data, packages or hardware fail
the continuation contract. Failed or partial evaluation exports are saved
durably before retrying only the affected arm; inconsistent completed
evidence is not silently replaced.

A fresh notebook run requires 70 measured full-resolution passes plus 14
GPU gate-pass equivalents, two CPU320 pilots and the two completed 30-image
CPU exports. Independent-process forks, failed attempts and interrupted
work are separately accounted for. The notebook prints measured pilot
times, a coarse remaining-training estimate and actual recovery storage.
Several GB may be needed for optimizer, gradient, EMA and proof records;
no elapsed-hour guarantee is made.

## What a result would and would not mean

A favorable result would support this bounded training recipe on reused
C30. It would preserve the simple inference architecture. It would not
establish an optimal angle range, an independent-video gain, a universal
augmentation benefit or a cause for every miss and extra.

A tradeoff or null result is also informative. It would constrain this
specific 35-pass warm-start treatment and its approximate targets. It would
not prove that more data are the only solution or that every orientation
method fails. Analyze the saved score/geometry arrays before proposing
another training run; do not add a third arm or extend the budget after
seeing the outcome.

C30 already influenced the research direction and comes from related
footage. Cawley and Talbot's model-selection analysis supports preserving
this developmental qualification; careful individual experiments do not
make repeatedly consulted data independent.[2] The existing thesis already
has substantial measured results. This single prospective contrast answers
a remaining question; perfection on every reused photograph is not a
condition for completing the thesis.

## References

[1] Kalra et al. (2021). [Towards Rotation Invariance in Object Detection](https://arxiv.org/abs/2109.13488).
Motivates target-ambiguity accounting, not a claim that its proposed loss
has been implemented or validated here.

[2] Cawley and Talbot (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html).
JMLR 11:2079–2107.

# R93 independent audit of the PR166 frozen training-batch return

**Status: passed. This is a derivative diagnostic, not a new training result.**
The return contains four frozen TRAIN-mode graphs, 32 parameter-component
gradient calls, 16 direct-logit gradient calls and zero optimizer updates.
The independent audit uses NumPy and makes no model forward or backward calls.
It supports a focused, paired **QFL control versus one2one-only background
mixture** as the next training hypothesis. It does not support promoting a model
or claiming fewer missed, duplicate or other-extra detections.

## Reproduction and exact inputs

Audit executable: [`scripts/audit_training_batch_return_r93.py`](../../../../scripts/audit_training_batch_return_r93.py).
Full numerical results: [`audit.json`](audit.json).
The script is independent of the R92 driver's numerical helpers: it parses the
embedded code as text, reconstructs the import closure, checks Git objects and
recalculates the formulas from returned arrays.

The five input files are committed under
`results/l4/baomai-training-batch-r92-l4-001/` in
[PR166](https://github.com/Siuuuers/dl/pull/166), exact head
`490c29a9d42ca915126baa658d0a6ad9d31ce625`. They are the README, two wrapped ZIP
parts, return manifest and verification receipt. Download those exact files to
one directory, retain the two pinned Git objects, then run from the repository:

```bash
git fetch origin pull/166/head
python scripts/audit_training_batch_return_r93.py \
  --return-dir /path/to/pr166-files \
  --output docs/thesis/evidence/training-batch-r93
```

The source commit is `346e989b2be7971fc8e46c3bfb33bfdf8bd436f6`; the audit
requires this object and the return object to be available locally. It accepts
the files directory or a parent directory containing `committed/`. It reads
safe ZIP members in memory, so no archive extraction is required.

| Binding | Independently checked value |
|---|---|
| Reassembled archive SHA256 | `66a6d9221b2bfcf96e0f46c4a8ee1267c175c2b00847c703e57bd60c57e13e5a` |
| Archive size | 23,519,956 bytes |
| Archive members | 261: inventory plus 260 inventoried files |
| R92 executable SHA256 | `623d0b0bdfed14848d9aace1cae75ac7a552a6d52bd32a26d46f7396ae61bd1f` |
| Prepared protocol SHA256 | `47edaa2b61c60ef8dba08e09aafb725775a6757951e202e031aa26da5e57d8ff` |
| Embedded source closure | 100 Python files, each checked against its pinned Git object |
| Source-label census | 142 images; 3,999 fronts; 7,259 known and 739 missing corners; 13 originally empty images |

All five committed files match PR166's exact Git object. Both wrapper hashes,
member hashes, part order, archive hash, CRCs and all 260 inventory entries pass.
No missing, duplicate, unexpected or unsafe archive member was found. The
original protocol's `prepared_not_executed` status is retained as immutable plan
content; the separate completion receipt records the actual four graphs.

## What was independently verified, and what remains a receipt

| Evidence level | What this audit establishes |
|---|---|
| Returned bytes | Complete package identity, label hashes, exact consumed batch tensors, RNG records, recorded logits/quality/foreground/owner arrays and per-parameter Gram matrices |
| Independent calculation | Selection predicates on recorded traversal; target counts; scalar losses; direct-logit derivatives; every saved full/group norm, dot product, cosine, connected/disconnected count and prospective clip factor |
| Algebraic consistency | Gram matrices are finite, symmetric and positive semidefinite within rounding; disconnected components have zero Gram rows; scalar loss decomposition matches |
| Producer receipts | Four native forwards; 32 parameter backward calls; native feature detachment; frozen parameters; complete state restoration; installed package/source identities |
| Not independently repeated | Native loader execution, native assignment from predicted geometry, parameter backward, checkpoint loading, or before/after model-state comparison |

The full parameter-gradient tensors, checkpoints, original source images and
before/after model states are not in this return. A Gram matrix preserves the
norms and cross-products needed for these objective comparisons, but cannot
prove that its entries came from the claimed native backward. Positive
semidefiniteness is a consistency check, not that proof. State hashes match
before/after in every record and across both batches at each snapshot. The
pinned producer checks parameters, all registered buffers, modes, requires-grad
flags and RNG restoration, after collecting every gradient. These code checks
and consistent receipts strengthen traceability; they are not a second native
execution. Each graph reports 378 temporarily changed BatchNorm buffers.

The runtime receipt reports an NVIDIA L4, `cuda:0`, FP32, Ultralytics 8.4.182 and
Torch 2.14.1+cu130. The nested augmentation contract's `device: cpu` is separate
metadata; it does not identify the main graph device. Installed native module
bytes are not returned, so their hash declarations are checked against the
prepared source pins, not independently inspected in that runtime.

## Selected batches

Both snapshots consume the same two saved augmented batches. Their images are
float32 tensors of shape **4 × 3 × 736 × 1280**, with values in [0,1]. The recipe's
`imgsz=1280` therefore does not mean a 1280-square consumed tensor.

| Kind | Loader index | Image IDs | Original fronts | Augmented fronts | One-known-corner targets |
|---|---:|---|---|---|---:|
| Nonempty | 0 | `new_000030`, `old_000010`, `new_000069`, `new_000129` | 30, 9, 16, 50 | 29, 9, 15, 50 | 10 |
| Mixed | 1 | `new_000018`, `old_000065`, `new_000101`, `new_000144` | 36, 8, 53, 0 | 34, 8, 53, 0 | 14 |

The recorded traversal chooses the first qualifying batch of each kind and
stops after these two batches; selection uses no predictions. Actual loader
order was not replayed. There are 198 retained targets across eight selected
training images. All 198 targets receive a one2one foreground anchor at both
snapshots. The initializer's mixed one2many graph has one target with nine
assigned anchors and all other targets have ten; every target is represented.
The other one2many graphs have ten anchors per target. These are assignment
censuses, not detection-recall measurements.

## Gradient findings

Let the QFL complete objective gradient be `g` and the one2one-only intervention
be `g + d`. The intervention adds half of BCE-minus-QFL on actual native
background assignments in that head, retaining native targets, normalizer,
class gain, batch multiplier and geometry terms. Initializer branch weights
are 0.8/0.2; returned-QFL weights are 0.1/0.9. Each row below uses the native
context for its snapshot.

| Snapshot | Batch | Complete QFL norm | One2one-only mixture norm | Cosine with QFL | Delta norm / QFL norm |
|---|---|---:|---:|---:|---:|
| Initializer | Mixed | 53.87577 | 53.88851 | 0.9999143 | 1.3099% |
| Initializer | Nonempty | 56.86970 | 56.88373 | 0.9999303 | 1.1814% |
| Returned QFL | Mixed | 28.08314 | 30.98143 | 0.9353685 | 39.1477% |
| Returned QFL | Nonempty | 28.40317 | 29.08288 | 0.9747821 | 22.8507% |

The returned-QFL delta norms are **10.99391** and **6.49032**. A fairly high
complete-gradient cosine does not mean a small classification intervention:
geometry contributes substantially to the complete gradient. Inspecting only
the unweighted one2one classification component gives:

| Snapshot | Batch | QFL class norm | Mixture class norm | Mixture / QFL norm | Class-gradient cosine |
|---|---|---:|---:|---:|---:|
| Initializer | Mixed | 9.86731 | 11.47543 | 1.16298 | 0.956438 |
| Initializer | Nonempty | 10.16754 | 11.97023 | 1.17730 | 0.966989 |
| Returned QFL | Mixed | 6.93037 | 16.10501 | 2.32383 | 0.708623 |
| Returned QFL | Nonempty | 2.85688 | 7.51005 | 2.62876 | 0.292639 |

The late one2one classification delta is 1.76260 and 2.52424 times its QFL
classification norm. On the nonempty batch its cosine with that QFL class
gradient is **−0.09140**. This is a material directional change, not evidence
that a trained model will improve. Changes between initializer and return also
change checkpoint and native branch weights together; the complete-gradient
table does not isolate those two causes.

### Why the focused one2one-only training comparison comes first

The saved connectivity identifies 498 parameter tensors: 234 shared features,
96 per prediction head, and 72 in pose flow. Both one2one classification and its
background delta connect to **42 one2one class parameters and zero shared
parameters**. The saved Gram rows for their shared-feature contributions are
exactly zero. Consequently the one2one-only intervention preserves the shared
gradient algebraically at each frozen graph, before clipping.

The one2many background delta connects to 276 parameters, including all 234
shared-feature tensors. Applying the intervention to both heads adds a shared
delta of 0.22666 / 0.18213 at the return snapshot, or **8.9454% / 9.7228%** of
the baseline shared-gradient norm. Meanwhile the complete both-head and
one2one-only directions are very close (cosines **0.9999205 / 0.9999459**).
Thus changing both heads adds a shared-feature intervention while barely
changing the late complete-gradient direction beyond the focused variant.
This favors an interpretable first training ablation, not a claim that the
one2many intervention is useless. At initialization its branch weight is much
larger, so the two variants should not be treated as globally equivalent.

Connected zero derivatives are retained separately from disconnections.
In particular, the returned pose-flow block is connected to geometry components
but has zero numerical gradients in these graphs. A zero number alone is not
proof of a detached computation path.

### Global clipping limits the shared-gradient interpretation

The return records a maximum norm of 10 and denominator epsilon 1e-6. The
prospective factor is `min(1, 10 / (norm + 1e-6))`; no clipping was applied.

| Returned-QFL batch | QFL factor | One2one-only factor | Factor ratio |
|---|---:|---:|---:|
| Mixed | 0.35608553 | 0.32277395 | 0.90645062 |
| Nonempty | 0.35207338 | 0.34384495 | 0.97662865 |

These are calculations for the **single graph's complete gradient**. They show
how a global clip operation could scale even an unchanged shared gradient.
Actual training accumulates gradients and uses AdamW state: its norm at the
optimizer step, clipping activation and parameter update cannot be recovered
from this return. Do not describe these ratios as actual backbone update
reductions, and do not infer complete training isolation from the absent
direct one2one shared-feature route. Updated head parameters can also change
future assignments and gradients.

## Direct-logit check and interpretation

With probability `p = sigmoid(z)`, detached target `q`, BCE term `B`, and native
scale `s = class_gain × batch_size / max(sum(q), 1)`, the beta-two QFL derivative
recomputed here is:

\[
\frac{\partial L_Q}{\partial z}
=s\left[(p-q)^3+2(p-q)p(1-p)B\right].
\]

On native background the mixture derivative is half this value plus half
`s(p-q)`; on native foreground it is unchanged. All eight head observations
match the returned derivatives with a maximum absolute error of
**2.737 × 10⁻⁹**. Every saved foreground derivative is bitwise unchanged.
There are no foreground-zero-quality anchors in these four observations;
that edge is covered by a separately identified mathematical fixture, not
claimed as an observed checkpoint case. Its finite-difference error is below
2 × 10⁻⁹.

At the returned snapshot the one2one background downward derivative sum grows
by **3.8379×** in the mixed batch and **9.6176×** in the nonempty batch.
Approximately **49.50% / 71.34%** of the mixture's background downward sum comes
from scores below 0.1. The mixed batch's empty image contributes only **1.68%**
of that background sum. The selected evidence therefore points strongly to
background assignments on images containing cassettes; it does not make
empty-image oversampling the main next intervention. These sums describe
independent logit derivatives, not parameter-gradient norms or observed
detection counts.

Native background assignment does not mean a proposal is an actual false
detection: unselected proposals can still describe useful cassettes. Keeping
foreground direct derivatives unchanged does not protect their future scores
after shared class parameters change. The mixture also does not increase the
background gradient at every score: for sufficiently confident background,
QFL's derivative can already exceed BCE's. The cached score-bin evidence is
retained in `audit.json` to preserve that distinction.

The scalar audit additionally exposes a small numerical detail. A stable
float64 BCE calculation exceeds the native float32 background-delta scalar by
up to **4.161 × 10⁻⁵**. Recomputing the float32 expression
`(1-q)z - log_sigmoid(z)` reproduces the stored delta to **7.451 × 10⁻⁹**.
Cancellation of tiny negative-logit background terms explains the discrepancy;
the audit records both values rather than silently equating the mathematical
float64 scalar with native finite-precision execution. This does not change
the direct-derivative or Gram findings.

## Next decision and limits

Keep the existing recognition recipe while testing the focused loss change
against a matched QFL control. Retain the same initialization, training cohort,
batch schedule, augmentation, geometry losses and evaluation definitions, and
prespecify misses, duplicate extras and other extras as the principal outcomes.
The 0.5 mixture coefficient is the diagnosed candidate, not an optimized or
proven-safe setting. A lower coefficient is a possible later isolated question;
these four graphs cannot select an optimal coefficient or schedule.

This result does not show that a new filter, suppression setting, fused output
or trained model improves recognition. It contains no new validation/test
predictions, no optimizer state, no trajectories and only one selected empty
image. It uses training data and two frozen checkpoints, not repeated training
seeds. The assignment census also cannot explain recognition misses by itself:
one-to-one assignment is training bookkeeping, whereas missed/duplicate/other
extras are evaluation outcomes after candidate generation and postprocessing.

The resulting recommendation is a research priority. Promotion requires a
trained, paired recognition comparison with the unchanged deployment contract.

# R153 — Scalar-cutoff feasibility and the remaining scene regression

The candidate has scalar-cutoff states that jointly improve the **aggregate**
C30 miss/extra counts against both named fixed comparators. No scalar cutoff
can also remove its regression on the other 29 photographs against the
contemporary reference's **35 misses / 64 extras**. This is an empirical
feasibility result from reused references, not a calibrated cutoff or a
newly accepted model.

R153 is a separately declared post hoc diagnostic. Its
[protocol](protocol.json) was frozen before the new threshold outcomes,
after the R150/R151 fixed-cutoff outcomes were known. R150/R151 remain
unchanged fixed-cutoff studies. R153 really enumerates a scalar frontier;
it must not be described as another analysis with no threshold enumeration.

## Fixed controls and complete denominators

Every state retains all 30 photographs and all 910 supplied fronts. The
previously declared dominant photograph has 60 fronts; the other 29 have
850. Each model has one common cutoff across all photographs. The models'
frontiers are enumerated separately; no photograph receives its own cutoff.

| Primary one-to-one arm at 0.25 | All 30: misses / extras | Dominant: misses / extras | Other 29: misses / extras |
|---|---:|---:|---:|
| Contemporary reference | 93 / 66 | 58 / 2 | 35 / 64 |
| Orientation candidate | 47 / 117 | 3 / 4 | 44 / 113 |

Extras include duplicates and other unmatched outputs. Nonpositive mapped
boxes are retained as other extras. The existing match boundary is
IoU ≥ 0.50, and the existing suppression boundary is IoU > 0.50.

## Aggregate feasibility

Joint improvement means that neither misses nor total extras increases
against the named comparator and at least one decreases strictly. The
historical R144 comparator is a separately authenticated **79 / 49**
aggregate; it is not the contemporary paired control and is not rerun here.

| Arm | Fixed comparator | Jointly improving aggregate states | Effective-cutoff interval |
|---|---|---:|---|
| Reference | Contemporary 93 / 66 | 0 | None |
| Reference | Historical R144 79 / 49 | 0 | None |
| Candidate | Contemporary 93 / 66 | 60 | `[0.3081683814525604, 0.36866652965545654)` |
| Candidate | Historical R144 79 / 49 | 12 | `[0.3302449584007263, 0.3436691164970398)` |

The first candidate interval contains all-30 outcomes ranging from 67 to
93 misses and 33 to 66 extras. Its other-29 outcomes have **61–80 misses**
and **32–62 extras**. The second interval contains all-30 outcomes ranging
from 74 to 79 misses and 43 to 49 extras; its other-29 outcomes have
**66–71 misses** and **42–47 extras**. These are ranges along an attained
frontier, not freely interchangeable combinations of minima and maxima.

The exact boundary states in [results.json](results.json) retain all three
subgroups. The dominant photograph remains in the main comparison. The
aggregate improvement therefore does not establish that the orientation
treatment preserves performance across the other scene contexts.

The full public [frontier](full-frontier.json.gz) contains **4,435 reference
states and 4,328 candidate states**, including the empty-output endpoints.
It preserves every distinct aggregate output state over the effective
cutoff domain, rather than a selected grid of convenient cutoffs.
[results.json](results.json) also lists all Pareto miss/extra count states
for all-30, dominant and other-29 groups. A Pareto count state is an attained
pair for which no other attained pair has no more of either error and less
of at least one; this definition does not choose an operating point.

![R153 attained aggregate states and other-29 regression](score-frontier-r153.png)

The figure shows a zoom of attained count states, with the unchanged 0.25
controls marked. Shaded rectangles show the contemporary count bounds;
the dotted all-30 rectangle shows the historical bounds. It does not mark
or recommend a new operating cutoff. Complete states remain in the JSON.

## Why one scalar cutoff cannot fix the other-29 regression

This obstruction was stated in the frozen protocol, before inspecting the
new frontier. At cutoff 0.25 the candidate already has **44 misses / 113
extras**, versus the reference's **35 / 64** on those photographs.

For the verified score-prefix policy family:

\[
t\ge0.25\implies\mathrm{FN}_{29}(t)\ge44>35,
\]

\[
t\le0.25\implies\mathrm{FP}_{29}(t)\ge113>64.
\]

Raising the cutoff cannot restore a missed reference, and lowering it
cannot remove an already unmatched output. The exhaustive frontier agrees:
there are **zero** candidate states satisfying both other-29 bounds. This
is a separately declared robustness diagnostic, not a retroactive change
to the original all-30 promotion criterion.

The reference itself has nine all-30 score states whose other-29 outcomes
improve from 35 / 64 to 35 misses with 56–63 extras. Their common-cutoff
interval is `[0.2523770034313202, 0.2658184766769409)`. Each also loses one
dominant-photo reference, leaving 94 all-30 misses, so none jointly improves
the reference's all-30 result. The complete subgroup table also records
candidate improvement of the dominant subgroup against 58 / 2 over
`[0.32433924078941345, 0.8156887888908386)`; that fact alone says nothing
about the other photographs' adequacy.

## Verified policy family and prefix proof

The source-bound native primary stage in Ultralytics 8.4.182 applies
strict score filtering, an optional class filter, and `max_det` truncation.
Here class filtering is disabled, the saved pool has 300 rows, and
`max_det=300`, so truncation cannot remove an admitted row. The actual
`utils/nms.py` bytes were extracted from the pinned wheel without installing
or importing it. Their SHA-256 matches both original export receipts:
`386cd0e3e38fddef5d434fbcfd58264bedfa37295534e9a2b7174a3436d4db62`.

The analysis preserves each original top-300 membership and the saved valid
rows' relative order. It reconstructs their values from authenticated saved
primary decoder arrays, with the existing FP32 y-offset and original-image
clipping. It does not expand the family to all 19,320 decoded anchors.

After native filtering, the existing suppression function processes records
in descending score order, preserving the input order for ties. A lower
score cannot change an earlier record's suppression decision. The existing
greedy reference matcher has the same prefix property: later records cannot
change an earlier record's reference ownership. Whole equal-score groups
are admitted or removed together. Therefore the higher-cutoff final output
is a prefix of the lower-cutoff output, with unchanged earlier ownership;
lowering the cutoff cannot decrease matched references or total extras.

The export stores valid and invalid pool rows separately. Their complete
interleaving is not recoverable. All **92** invalid pool records are finite,
clipped, nonpositive-area boxes, and the actual scorer's IoU is verified to
be zero against every pool box and reference. Their interleaving cannot
change valid suppression or reference ownership. They remain counted as
extras. Direct order checks below use a representative reconstruction that
preserves valid order; no missing invalid tie order is invented. At 0.25,
the entire recorded final order is reproduced exactly.

### Strict cutoff and floating-point boundaries

Intervals apply to the **effective FP32 cutoff** used in native comparison.
The lower endpoint is included, while the upper endpoint is excluded unless
explicitly marked closed. A score equal to the cutoff is rejected. A user
decimal must first be rounded to FP32 before its interval is interpreted.
No operating point may admit only part of an equal-score group, including
ties across photographs. The candidate has one two-output global tie; the
reference has no repeated retained positive score across the complete panel.

## Validation and limits

The completed first attempt authenticates the original diagnostic archive,
all thirty source-label files and sixty primary dense arrays. It verifies
**21,993 mapped rows** exactly. All **60 fixed-0.25 snapshots** reproduce
the recorded score, reference owners, final anchor order and ordered corner
errors, preserving the original fixed comparison.

The incremental prefix calculation is checked against the actual existing
suppression function and scorer at every distinct per-photo retained-score
boundary, its immediately lower FP32 value, and cutoffs 0, 0.25 and 1.
All **17,704 direct checks** agree on ordered accepted anchors, ownership,
misses, duplicate extras, other extras, invalid outputs and total extras.
Three focused synthetic tests additionally exercise global ties, invalid
interleaving, the exact 0.50 suppression/matching boundary, and ambiguous
greedy ownership. No outcome or method failure occurred in the first run.

There are zero new detector forwards, checkpoint loads, training updates,
or camera-image decodes. These checks establish saved-array policy replay;
they do not rerun GPU training or reproduce omitted optimization tensors.
The native package source is inspected as bytes, never imported.

These are reused C30 references from related footage. Enumerated states
and individual fronts are not independent experimental samples. Feasible
intervals are reference-aware exploratory evidence, not probability
calibration, an independently tested improvement, or an internal causal
explanation for training. Failure of this family does not rule out all
possible methods. No corner curve is added; R151's fixed-cutoff secondary
corner evidence remains the applicable measured comparison. No cutoff,
model, architecture, review-output group or application setting is adopted.

## Independent reconstruction

The [independent audit](independent-audit.md) and its
[machine receipt](independent-audit.json) reproduce every aggregate interval,
all eight feasibility comparisons, all Pareto count sets and all sixty
original full scoring snapshots without importing the production analyzer
or project scorer. A separate ascending-removal implementation agrees with
the descending-addition frontier. Its 720 direct photo/cutoff checks cover
the concrete endpoint and tie risks. The audit-only floating-point equality
fixture failure and correction are preserved; no production result changed.

The [semantic integration review](integration-review.md) also checks the new
research notes, thesis summary and guidance against these frozen results.

## Reproduction

Use the authorized R150 diagnostic archive, its verified extraction, and
the source-label capsule used for R151. Keep all private inputs and the
identity ledger outside Git. Obtain the exact `ultralytics/utils/nms.py`
from the Ultralytics 8.4.182 wheel without importing the package. The wheel
SHA-256 is
`11b90b26fa30f878807b0b8c4ed1870eb3c54e7e876a17a936bd92065a7e743b`;
the script checks the extracted source against the recorded runtime hash.

```bash
python -B scripts/analyze_score_frontier_r153.py \
  --archive "$R153_ARCHIVE" \
  --return-dir "$R153_EXTRACTED" \
  --labels-root "$R153_LABEL_CAPSULE" \
  --native-nms-source "$R153_NATIVE_NMS_SOURCE" \
  --output "$R153_PRIVATE/replay" \
  --private "$R153_PRIVATE/private-ledger.json.gz"

python -B -m unittest discover -s tests \
  -p test_analyze_score_frontier_r153.py -v

python -B scripts/plot_score_frontier_r153.py \
  --evidence docs/thesis/evidence/score-frontier-r153 \
  --output "$R153_PRIVATE/score-frontier-r153.png"
```

The recorded environment is Python 3.12.16 with NumPy 2.3.5. Outputs are
immutable: an existing different file is preserved and the run stops.
The private ledger records per-photo retained outputs, prefix ownership,
the fixed-cutoff snapshots and validation receipts. Public files contain
aggregate counts and cutoff intervals, without image/reference/anchor IDs
or box/point coordinates. No notebook or user decision is needed for this
completed diagnostic.

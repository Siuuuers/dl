# R153 independent numerical and method audit

31 December 2026, Asia/Hong_Kong.

**Status: passed.** A separate implementation reproduced the saved-output
accounting, all 8,763 aggregate interval states, all eight feasibility
comparisons and every reported Pareto count set. It found no discrepancy in
the R153 numerical outputs. The audit selects no confidence cutoff and changes
no model, label or inference setting.

The machine receipt is [independent-audit.json](independent-audit.json). The
reusable implementation is
[audit_score_frontier_r153.py](../../../../scripts/audit_score_frontier_r153.py).
It imports only the standard library and NumPy; it does not import the R153
analyzer, the earlier analysis implementation, the scorer, a model framework
or an image decoder. The frozen protocol, production script and numerical
artifacts retain their original hashes, recorded in the receipt.

## What was checked independently

The audit authenticates each returned file it reads against the recorded
inventory and checks the 30 original label files against the heldout role
manifest. It reconstructs the saved top-300 primary rows directly from the
60 dense FP32 arrays, including the original eight-row vertical unpadding and
clipping. An independently broadcast FP64 IoU implementation supplies its own
stable suppression and greedy matching implementation.

| Check | Completed scope |
|---|---:|
| Authenticated returned members read | 66 |
| Authenticated original label files | 30 |
| Primary dense arrays | 60 |
| Mapped saved records reproduced exactly | 21,993 |
| Zero-cutoff final output/classification sequences reproduced exactly | 60 |
| Original 0.25 full snapshots reproduced exactly | 60 |
| Invalid top-300 records checked for zero overlap | 92 |
| Aggregate interval states reconstructed | 8,763 |
| Named comparator/subgroup feasibility comparisons | 8 |
| Direct global cutoff checks | 24 |
| Corresponding direct photograph/cutoff checks | 720 |

The fixed-0.25 comparison includes exact final anchors, saved prediction
records, reference ownership, match order, duplicate/other/invalid accounting,
known-corner groups, endpoint availability, ordered errors and the existing
pair diagnostics. No new corner frontier is calculated.

For the complete aggregate frontier, the independent implementation starts
with every positive-score retained output and **removes equal-score groups in
ascending score order**. The production implementation instead adds groups in
descending order. Both produce exactly the same interval boundaries and all
count fields. The reference has 4,435 interval states; the candidate has 4,328.

The production evidence contains 17,704 per-photograph boundary checks. This
audit does not repeat all of them. Its 720 direct checks cover zero, 0.25, one,
each feasible-interval endpoint, each endpoint's immediately preceding FP32
value, and the observed candidate score tie. This resolves the concrete
endpoint and tie risks while the separate full-state reconstruction verifies
the entire aggregate enumeration.

## Why the prefix argument applies to this family

The authenticated native `end2end` branch applies the strict score comparison
before returning at most 300 rows. The input family already fixes each
photograph's original 300-row membership, so that limit is nonbinding. This
branch performs no additional native geometric suppression. Its source hash
matches both original export receipts. The subsequent project suppression
still uses stable descending scores and strict IoU greater than 0.50.

Raising the effective cutoff removes lower-score suffixes. Lowering it appends
lower-score records after the higher-score records already processed. With
fixed geometry and tie order, a later record cannot change an earlier
suppression decision. It also cannot change the reference already assigned
to an earlier prediction by the declared greedy matcher. Equal scores enter
or leave together, so no inadmissible ordering inside a score tie is used.

Every appended retained prediction either matches a still-unmatched reference
or adds an extra. Therefore lowering the cutoff cannot decrease matched
references or total extras, and raising it cannot decrease misses. This
argument applies to the frozen primary top-300 family and its declared
suppression/matching rules. It does not extend to changing geometry,
recomputing candidate membership, switching heads or replacing the matcher.

The separately listed invalid rows have zero-area mapped boxes. The audit
checks zero overlap with every pool box and every reference, including both
directions of prediction-to-prediction overlap. Their missing original
interleaving therefore cannot affect valid suppression or ownership. Their
scores and extra counts remain present. The original within-tie placement of
those invalid rows is still an unrecorded detail; the audit does not invent it.

## Strict FP32 interval semantics

The cutoff variable is the **effective FP32 value** used by the score
comparison. Ordinary interval notation is interpreted on that discrete
domain. At a retained score `s`, strict `score > cutoff` excludes the `s`
group when the cutoff equals `s`, and includes it at the immediately preceding
FP32 value. This produces lower-closed, upper-open intervals. Only the final
empty-output interval includes the domain's upper endpoint, one.

The audit verifies the interval partition, uniqueness of membership and exact
FP32 representation of every output score. It also reproduces the only
multiple-output score group: two candidate outputs share one score. They are
never split into separate operating states. The reference contains no
multiple-output score group.

The following unions reproduce the reported feasibility results. The criterion
requires neither misses nor total extras to increase against the named fixed
comparator, with at least one strictly decreasing. Equal outcomes alone do not
qualify.

| Model and comparator | Subgroup | Effective FP32 cutoff union |
|---|---|---|
| Candidate versus contemporary primary at 0.25 | All 30 | `[0.3081683814525604, 0.36866652965545654)` |
| Candidate versus contemporary primary at 0.25 | Dominant photograph | `[0.32433924078941345, 0.8156887888908386)` |
| Candidate versus contemporary primary at 0.25 | Other 29 | Empty |
| Candidate versus historical R144 primary at 0.25 | All 30 | `[0.3302449584007263, 0.3436691164970398)` |
| Reference versus its own contemporary 0.25 result | All 30 | Empty |
| Reference versus its own contemporary 0.25 result | Dominant photograph | Empty |
| Reference versus its own contemporary 0.25 result | Other 29 | `[0.2523770034313202, 0.2658184766769409)` |
| Reference versus historical R144 primary at 0.25 | All 30 | Empty |

These are reference-aware feasibility intervals, not calibrated, selected or
independently evaluated operating cutoffs. A decimal supplied to a runtime
must first be converted to FP32 before these boundary statements are applied.
The historical comparison uses its authenticated aggregate bounds; no
historical detector rerun or identity join is claimed.

## The other-29 obstruction is decisive within this family

The independently reproduced fixed-cutoff counts are:

| Subgroup | Reference misses / total extras | Candidate misses / total extras |
|---|---:|---:|
| All 30 | 93 / 66 | 47 / 117 |
| Dominant photograph | 58 / 2 | 3 / 4 |
| Other 29 | 35 / 64 | 44 / 113 |

For the candidate on the other 29 photographs, any cutoff at or above 0.25 has
at least 44 misses, already exceeding the comparator's 35. Any cutoff at or
below 0.25 has at least 113 extras, already exceeding the comparator's 64.
These two regions cover the entire allowed cutoff domain. Thus no scalar
cutoff in this family can satisfy both other-29 bounds. The complete numerical
frontier agrees with this predeclared argument.

Attainable all-30 improvements and this subgroup obstruction are compatible.
The dominant photograph contributes a large gain, while the other subgroup
cannot be repaired to its comparator by the same scalar-filter family. The
audit does not turn that subgroup observation into a new retrospective model
promotion criterion.

## Audit development and limits

The first independent audit invocation completed the saved-array and aggregate
comparisons, then stopped at its final synthetic fixture: the chosen
intersection/area construction evaluated just below 0.50 under the scaled
FP64 IoU arithmetic and therefore did not exercise exact equality. Its source
and failure record are preserved privately. Only that synthetic geometry was
replaced with exactly representable half-area rectangles. The unchanged data
comparisons and corrected fixtures then passed. No production protocol,
analyzer, numerical output or scientific conclusion changed.

The passing fixtures cover strict score equality, atomic tied scores, exact
suppression-IoU equality, invalid geometry and ambiguous greedy ownership.
They supplement the returned-data checks; they do not establish behavior for
an altered inference family.

This is an assistant numerical and implementation audit. It is not independent
human annotation, independent-session evaluation, training replication or a
deployment test. The original archive-wide and training-trajectory
authentication is inherited; this pass authenticates the returned members it
actually reads. It loads no checkpoint, decodes no source image, executes no
detector forward, changes no label and adopts no cutoff.

## Reproduction

Run from the repository root with the authenticated private inputs:

```bash
python3 -B scripts/audit_score_frontier_r153.py \
  --return-dir <authenticated-return-directory> \
  --labels <authenticated-source-capsule> \
  --ledger <private-r153-ledger.json.gz> \
  --native <authenticated-native-utils-nms.py> \
  --private <outside-repository-private-audit.json>
```

The program preserves any different existing output instead of replacing it.
Camera identities, coordinates and per-photograph audit details are written
only to the private destination. Public artifacts contain aggregates and
cryptographic bindings.

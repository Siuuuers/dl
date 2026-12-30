# R152 — Original-pixel review of the remaining errors

The completed review supports a concrete diagnosis: most selected zero-overlap
extras fall on visible non-front material, while every one of the 19 reference
identities lost by the orientation candidate remains visually supported.
Two selected candidate regions remain unresolved. No labels or evaluation
counts change.

## Measured review result

The frozen cohort contains **140 review records from 26 photographs**:
39 reference-arm zero-overlap extras, 82 candidate-arm zero-overlap extras,
and 19 lost reference identities. A record is a selected output or reference
identity. It is not necessarily a unique physical region, cassette or
independent observation.

| Zero-overlap extra cohort | Reviewed records | Judged non-front material | Unresolved selected regions | Definite visible-front omission candidates |
|---|---:|---:|---:|---:|
| Contemporary reference | 39 | 39 | 0 | 0 |
| Orientation candidate | 82 | 80 | 2 | 0 |
| Total | 121 | 119 | 2 | 0 |

These are recorded assistant judgments from original pixels, not corrected
ground truth. The two uncertain regions remain in the original evaluation
with its unchanged labels and scorer. Even setting aside both uncertain
candidate records leaves 80 candidate regions judged non-front versus 39
reference regions. This is arithmetic on the selected review records, not
a counterfactual rescoring or an independent performance estimate.

| Lost reference identity support | Records |
|---|---:|
| Supported identifiable front | 12 |
| Supported front, with uncertain visible reference boundaries | 7 |
| Unsupported identity | 0 |
| Unresolved identity | 0 |
| Total supported identities | **19** |

Partial visibility, shadow or an unavailable lower corner does not remove an
identifiable front from the target definition. The seven boundary-uncertain
judgments preserve that distinction; they do not authorize deleting a front,
inventing a corner or replacing its box. See the
[semantic review](semantic-review.md) for the two unresolved situations,
reviewer differences and historical annotation authority.

## What was reviewed

The [protocol](protocol.json) was frozen before this new pixel inspection,
after the R150/R151 numerical outcomes were known. It selects every primary
zero-overlap extra and every reference identity lost by the candidate.
It does not select the complete collection of extras, misses or labels.

The original image bytes and decoded RGB pixels were authenticated for all
26 photographs. Reviewers inspected full source context, then raw-only
case crops, then the paired overlays. The initial package contains 13
context sheets, 18 raw sheets and 18 paired sheets. Twenty additional
single-case displays support ten cross-reviewed cases without adding cases
or changing crop geometry. The selected region, supplied reference,
accepted comparator and diagnostic raw proposal are visually distinguished.
A raw proposal is not an accepted detector output.

Two assistant reviewers completed disjoint primary assignments of 72 and
68 records. Ten cases received a second assistant inspection. All initial
primary categories remain the reported disposition. Cross-review differences
remain in the private ledger, including one unresolved-versus-non-front
difference and two supported-versus-boundary-uncertain differences. No
agreement statistic or independent human certification is claimed.

For one clipped-rim case, the second reviewer saw the root reviewer's
uncertainty message after the raw observation and first paired inspection
but before the final full-image revisit and category save. That timing is
recorded. Anonymous display labels do not make this outcome-selected review
blind, and paired overlays can still influence interpretation.

## The proximity-category limitation

The reviewers used the two non-front subcategories differently. One used
“nearby” when a separate front appeared anywhere in the crop; the other
reserved it for direct adjacency. Therefore the substantive arm comparison
combines both categories as **judged non-front material**. The exact original
subcategories remain descriptive evidence:

| Original extra category | Reference | Candidate | Total |
|---|---:|---:|---:|
| Clear non-front material in selected region | 26 | 65 | 91 |
| Nearby front, selected box on other material | 13 | 15 | 28 |
| Unresolved | 0 | 2 | 2 |

The first two rows must not be interpreted as a reliable between-arm
comparison of proximity mechanisms. The combined result does not depend
on that wording difference.

## Authentication and reproduction

The preparation receipt is an immutable record of the earlier input stage;
its `review-pending` status describes that stage only. The completed review
is recorded by [results.json](results.json). The final aggregation rechecks:

- Complete, unique primary coverage of all 140 frozen records and the
  39/82/19 cohort split.
- All 26 encoded-image, decoded-RGB and source-label hashes.
- All 49 initial render hashes and 20 additional detail-render hashes.
- The four primary/cross-review files, two saved raw-observation receipts,
  and the final historical-policy index.
- Exact preservation of the selected cases, source labels, geometry and
  initial judgments, including uncertainty.
- Public-output exclusion of source, case and context identifiers.

The [independent aggregation audit](independent-audit.md) passes. Its separate
implementation reconstructs the counts, joins and retained disagreements,
rechecks the source and render hashes, and verifies public-output privacy.
It audits provenance and accounting; it makes no new semantic judgments.

The [preparation script](../../../../scripts/prepare_residual_visual_r152.py)
builds the initial authenticated context and case sheets from the R150
return, R151 private ledger and source-label capsule. The
[aggregation script](../../../../scripts/aggregate_residual_visual_r152.py)
joins the saved reviews and verifies the evidence. It reproduces their
accounting; it does not independently reproduce the semantic judgments.

```bash
python -B scripts/prepare_residual_visual_r152.py \
  --return-dir "$R150_EXTRACTED" \
  --r151-private "$R151_PRIVATE_LEDGER" \
  --labels-root "$R151_LABEL_CAPSULE" \
  --work "$R152_PRIVATE" \
  --public "$R152_PRIVATE/input-receipt.json" \
  --offline

python -B scripts/aggregate_residual_visual_r152.py \
  --private-root "$R152_PRIVATE" \
  --labels-root "$R151_LABEL_CAPSULE" \
  --output "$R152_PRIVATE/aggregate-public" \
  --private "$R152_PRIVATE/combined-review.json"
```

The offline preparation requires the authenticated original image files to
be present in the private work directory. The aggregation also requires the
saved review files, detail-render receipts and historical-policy index.
It is intentionally not possible to recreate assistant observations from
public aggregates alone. Both scripts preserve an existing different output
and stop instead of silently replacing it. The recorded environment is
Python 3.12.16 and Pillow 13.0.0; the preparation receipt additionally binds
the plotting environment.

## Scientific and operational limits

The 140 records are distributed across 26 photographs, with 1–15 records
per photograph. Multiple records can revisit the same source material;
the photographs also come from related, reused developmental footage.
No annotation-error prevalence, complete-label certification or independent
recording-level success rate follows from this selected review.

The result makes missing annotations an insufficient explanation for the
large selected non-front-extra increase and preserves the candidate's
lost-front regression as a substantive concern. It does not identify the
training mechanism that caused those errors. R153 separately examines
whether a scalar confidence cutoff can repair the measured trade-off.

R152 makes zero detector forwards, model loads or training updates, and
changes zero labels, corners, thresholds or deployed outputs. The uncertainty
ledger remains internal research evidence. No negative-supervision release,
additional application output group, notebook or user decision is needed
to complete this analysis.

## Publication checks

The [publication manifest](publication-manifest.json) binds the public R152
and R153 deliverables, excluding the manifest itself. The
[integration validation](publication-validation.json) checks parsing,
command interfaces from an external working directory, new links and
private-data exclusion. The separate
[semantic integration review](../score-frontier-r153/integration-review.md)
checks the new research notes and thesis guidance against the frozen
scientific evidence. These checks add no detector or training result.

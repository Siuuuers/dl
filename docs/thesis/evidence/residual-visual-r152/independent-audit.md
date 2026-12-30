# R152 independent aggregation audit

**Result: passed.** A separate implementation reconstructed the reported
counts from the four saved primary and cross-review files. It verified
each record's association with the frozen case manifest, preserved all
initial categories and cross-review differences, and authenticated the
26 source images and labels. This is an audit of provenance and accounting;
it is not a new semantic review or independent human certification.

The machine receipt is [independent-audit.json](independent-audit.json).
The standalone [audit script](../../../../scripts/audit_residual_visual_r152.py)
uses the standard library and Pillow. It does not import the preparation
script, aggregation script, detector, or scorer.

## Independently reconstructed results

| Check | Result |
|---|---:|
| Unique primary records with exact source/case association | 140 |
| Reference-arm zero-overlap extra records | 39 |
| Candidate-arm zero-overlap extra records | 82 |
| Lost reference identity records | 19 |
| Source photographs bound to the selected records | 26 |
| Cross-review records, from the other primary reviewer | 10 |
| Category differences retained in the combined ledger | 3 |
| Primary unresolved extra judgments retained | 2 |

The two primary assignments contain 72 and 68 records, without overlap
or omission. Every joined primary record exactly matches its saved input,
including the observation and material descriptors. Every case object
exactly matches the frozen manifest, including the selected geometry and
available reference state. Every final disposition equals its initial
primary category.

The reconstructed extra accounting is 119 judgments of non-front material
and two unresolved regions among 121 records. Both unresolved records
belong to the candidate cohort. The reference and candidate arm totals
are respectively 39 and 80 non-front judgments. The two non-front
subcategories remain preserved separately in the evidence; their combined
counts do not depend on the reviewers using proximity language identically.

All 19 lost identities have supported-front categories: 12 supported
identifiable fronts and seven fronts with uncertain reference boundaries.
The audit reproduced these counts without substituting a cross-review
category. The three retained category differences comprise two
boundary-uncertain versus supported-front differences and one unresolved
versus non-front difference. None is converted into a vote or label release.

The audit also independently reconstructed the distribution of records
across photographs, the per-arm photograph counts, all primary-reviewer
category counts, and the historical lookup's authority-basis counts.
The record total is not treated as a count of unique physical objects or
independent observations.

## Authentication and privacy

The frozen protocol, original input receipt, and private manifest hashes
are explicit audit constants. The audited public result binds the
aggregation script, combined private ledger, four review files, saved raw
observation receipts, detail-render receipts, and final historical lookup.
All those file hashes match. The selected cases and source inventory
match the selection saved before the new pixel inspection.

For all 26 photographs, the independent script rechecks original encoded
image bytes, dimensions, decoded RGB hashes and source-label hashes.
Image decoding serves only this authentication check; no additional visual
classification is performed. All 49 initial scientific renders and 20
additional detail renders retain their recorded hashes.

The public JSON passes a scan against the complete private case, context,
source and filename inventory. A recursive structural check finds no
private identity fields, geometry fields, numeric coordinate arrays or
floating coordinate values. The two public narrative notes were also
read and scanned separately for private identities and coordinates; that
check's file hashes are recorded in the private audit directory. Later
text edits require a fresh text scan.

## Reproduction

```bash
python -B scripts/audit_residual_visual_r152.py \
  --private-root "$R152_PRIVATE" \
  --labels-root "$R151_LABEL_CAPSULE" \
  --results "$R152_RESULTS" \
  --private-output "$R152_PRIVATE/aggregation-audit/private-results.json" \
  --output "$R152_PRIVATE/aggregation-audit/independent-audit.json"
```

`R152_RESULTS` identifies the byte-identical public `results.json` being
audited. The private work directory must contain the authenticated images,
saved judgments, case manifest, render receipts and historical lookup.
An existing different audit output is preserved and causes the script to
stop. The audit's private result contains the case-level cross-review and
uncertainty inventory; only aggregate checks and hashes are public.

## Limits

Correct aggregation does not establish that every semantic judgment is
true. Hash equality also does not independently establish review
chronology, blindness or user annotation authority. The report retains
the recorded exception to one cross-review's independence and does not
estimate inter-annotator agreement. Its historical-authority accounting
does not extend any user decision beyond the specific recorded field.

No detector forward, training update, new corner, source-label edit,
threshold adoption or negative-supervision release occurs in this audit.
The outcome-selected review cannot estimate annotation-error prevalence
or certify completeness of the full evaluation collection.

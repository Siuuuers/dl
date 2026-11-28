# Completed targeted crop confirmation

The frozen PR158 reviewed-label and supplied-label checkpoints were tested with local crops requested by competing full-image outputs. This bounded comparison tests whether a local view can confirm a duplicate-removal decision while retaining the full-image coordinates. It adds no detections, runs no optimizer and changes no labels.

## Primary result

| Model and rule on r67 | Misses | Extras | Duplicate subset | Both corners within 5 px | Both within 10 px |
|---|---:|---:|---:|---:|---:|
| Reviewed-label full-image control | 18 | 50 | 14 | 572/583 | 583/583 |
| Reviewed-label corner rule | 18 | 44 | 12 | 572/583 | 583/583 |
| Reviewed-label crop confirmation | 18 | 49 | 13 | 572/583 | 583/583 |
| Supplied-label full-image control | 50 | 84 | 6 | 542/583 | 566/583 |
| Supplied-label corner rule | 51 | 81 | 6 | 542/583 | 566/583 |
| Supplied-label crop confirmation | 50 | 84 | 6 | 542/583 | 566/583 |

The 658-front reference contains 583 complete pairs. Duplicates are included in extras. The supplied-label model is the trained PR158 arm, not the untouched supplied benchmark. The [24-row matrix](matrix.csv) retains all four evaluation references. The [research note](../../research-targeted-crop-r72.md) explains the applied sources and the decision to retain full-image inference.

Six crops confirm one of six proposed removals for the reviewed-label model. Three crops confirm none of four proposals for the supplied-label model, preserving the partial front lost by the simple rule. Every reviewed-model match and known-corner outcome remains unchanged in both deletion arms. All three empty photographs remain empty.

## Source and notebook execution

The [protocol](protocol.json) and implementation were published at `1d159b65728bf28d2eb1a86f6da5cb63e014d603` before crop inference. The final [four-cell notebook](../../../../notebooks/baomai_targeted_crop_r72.ipynb) pins `4727cc4da8b131bcb9277ca1fa334c395b4a4c4b`, which changes a runtime guard and logging without changing the protocol or prediction rules.

All four actual cells completed unchanged in one local IPython session. The [execution receipt](notebook-execution.json) binds the notebook, clean source checkout, verified inputs, cell logs and output ZIP. The [executed notebook](executed-notebook.ipynb) retains the captured outputs. Source and inputs were preseeded and reverified, so hosted Colab and live acquisition have separate status in the receipt. Reproduction is optional and needs CPU inference only.

The [first attempt](failed-attempt-1/notebook-execution.json) stopped before crop inference because native CPU setup changed the requested two intra-op threads to eight. The corrected run records eight effective intra-op and one inter-op thread after setup and inference for both models. Earlier static `cpu_threads` fields record requested settings. The archive retains both model controls in the actual runtime.

The supplied-label fresh CPU control has one more five-pixel pair success than its archived L4 result, with the same 50 misses, 84 extras and six duplicates under r67. The archive's `control-gates.json.gz` records `new_000008/R026`, whose maximum error crosses from 5.007742 to 4.998507 pixels. This is a control difference, not a crop gain.

## Prediction-only coverage

The broad diagnostic forms connected groups at box IoU above 0.60. Its 16 windows on ten photographs fully contain nine of the current 18 misses. Adding the existing two-corner agreement condition produces six groups on five photographs and covers eight misses. [Coverage records](coverage-summary.json), [group ledgers](coverage-groups.json.gz) and [target ledgers](coverage-targets.json.gz) preserve the calculation. The [independent check](coverage-independent-verification.json) verifies the baseline identity, components, window geometry and all target outcomes.

Coverage counts full windows with inclusive containment. They do not apply the inference boundary margin or count recovered targets. The executed requests use broad-group windows containing at least one existing corner-rule deletion proposal. They are a subset of the broad diagnostic, rather than the narrower diagnostic window set.

## Independent numerical reconstruction

The [standalone verifier](verify_results.py) imports no repository functions. Its [receipt](independent-verification.json) checks:

- Both native original/reflected controls, suppression and corner averaging.
- Every prediction-only component, requested window and deletion proposal.
- All nine crop calls, 121 native post-NMS crop outputs, 31 boundary rejections and 14 invalidated native points.
- All ten deletion decisions, survivor records and output order.
- All 24 method/reference rows, 480 per-image scores, 10,568 paired target records and 16,540 output classifications.
- The complete archive, pinned sources, input inventory and four executed cells.

To replay without model inference, extract the ZIP into an empty directory and run:

```bash
python verify_results.py \
  --results /absolute/path/to/extracted/results \
  --receipt /absolute/path/to/new-verification.json \
  --archive /absolute/path/to/baomai-targeted-crop-r72-results.zip \
  --execution-receipt /absolute/path/to/notebook-execution.json
```

Keep the four cell logs beside the execution receipt. The archive and execution arguments are optional. This archive retains native post-filter crop records and pre-clipping corner coordinates, not every low-score decoded crop candidate.

## Case PDF and complete case manifest

The separately delivered 16-page PDF contains eleven illustrated cases, all 18 misses and an index of all 50 unmatched outputs. It uses the current reviewed-label full-image control and original photographs. [Current cases](current-cases.json.gz), [case summary](case-summary.json), [independent manifest check](case-manifest-validation.json) and [PDF validation](pdf-validation.json) bind its identities, numbers and presentation.

The PDF shows a miss as a reference front without an eligible final match. An unmatched output has no assigned reference front. A duplicate is an unmatched output eligible to match a front already assigned another output. These definitions keep image evidence, overlap rules and physical interpretation separate. The PDF does not amend the annotations.

## Complete result archive

[baomai-targeted-crop-r72-results.zip](baomai-targeted-crop-r72-results.zip) has 26 members. Its [inventory](archive-inventory.json) records every member and the pinned source manifest.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Complete result ZIP | 3,847,775 | `f3f3bf227d186f78277808a19cc0249113824d2728021dcb51c3d516d106d2a1` |
| Four-cell notebook | 19,864 | `c842d019c4227db2ed993742976fdd8776a9f6626b46d2a8085b969981bbcaac` |
| Fixed protocol | See inventory | `7e85bc4c0e0dd96629e629f48ea0ce8e884ee2dc829b9e44db0f59ae47a5cb3b` |

The existing photographs support this controlled development comparison. Later independent capture groups can test generalization when they become available.

# Carry forward the unchanged Image 8 and Image 58 assignment evidence

**Passed, with zero new assignment or model calls.** The [byte-identity audit](assignment-carryforward.json) establishes that the previously reviewed R115 per-image q and ownership records remain applicable to the full R116 reference files and the R119 saved predictions for these two images. This resolves an evidence-version question without rerunning the assignment diagnostic.

The audit was written and run after the successful [R120 producer receipt](receipt.json). It is a separate postexecution inspection and does not modify the frozen R120 runner, inputs or outputs. [Executable audit](../../../../scripts/audit_assignment_carryforward_r120.py).

## What was verified

Original R115 artifacts were read from Git commit `628e8958cac06aecdba9029a102fa96dfc43eb4e`, with Git blob IDs and SHA256 values retained in the audit. The protocol, cohort, completion result, native arrays, reference records and original independent-review receipt match their recorded bindings. The same raw dense prediction archive has SHA256 `4a29fb16fabdf33aac58dcd81368863da7055b6f42a81158407fed5b7517daeb` in both the R115 protocol and R119 input freeze; the available 90,496,881-byte archive matches it exactly.

| Image | Full competing reference rows | Identical R111-return / R111-repository / R116 label SHA256 |
|---|---:|---|
| `new_000008` | 37 | `40222935892215790f6c02dfd02c03042cf79dc1fae2fb6ab123b8549ecc62c4` |
| `new_000058` | 20 | `736f863bb8ceaee7d522556a558ae4692b23206864d9d8410eab0f1674fdaee3` |

The complete competing label files are byte-identical, not just the two named target rows. Both source image hashes match the R115 source records, current reference manifest and R119 protocol. The audit checks all 228 reference/role/condition records for these 57 references, both historical checkpoints and both historical conditions against the retained foreground, owner, q and raw score arrays. All assigned IoUs meet the inherited arithmetic check; the maximum difference is `3.3306690738754696e-16`, below the existing `1e-12` bound. All five named R119 proposals have exactly matching recorded scores, clipped boxes and keypoints in the original dense arrays. [Complete audit](assignment-carryforward.json).

The current R116 amendments concern Images 53 and 88. This audit does **not** carry forward aggregate all-20-image assignment results under that amended reference, or imply that assignments within amended images are unchanged. [R116 changed-reference inventory](../annotation-assignment-r116/reference/replay/label-changes.json).

## The existing targets already distinguish the Image 58 competitors

The following numbers describe the candidate checkpoint's unchanged saved inference outputs and its existing native diagnostic assignment. They are not TRAIN targets from R120, historical optimizer observations or updated predictions.

| Reference / proposal | Existing score p | Reference IoU | Native pair quality | Native q | Native role |
|---|---:|---:|---:|---:|---|
| Image 8 R001 / A238 | 0.168233 | 0.764116 | 0.831095 | 0.831095 | Own-reference positive |
| Image 8 R001 / A239 | 0.355513 | 0.545346 | 0.715078 | 0 | Background assignment |
| Image 8 R001 / A14759 | 0.413813 | 0.468026 | 0.671332 | 0 | Background assignment |
| Image 58 R020 / A9687 | 0.168612 | 0.512783 | 0.505247 | 0.505247 | Own-reference positive |
| Image 58 R020 / A9527 | 0.238139 | 0.455617 | 0.446358 | 0 | Background assignment |

Source: [retained-array carry-forward](assignment-carryforward.json). Image 8's lower-score, better-fitting A238 receives the native positive. Both the useful higher-score A239 and the surviving incorrect competitor A14759 receive q=0. The alternative selects A237 instead, with IoU 0.784352, p=0.091795 and q=0.710292; A239 and A14759 remain assignment background. The native pair quality already favors A239 over A14759. The observed confidence ordering favors A14759.

Image 58 R020 has **zero known corners**. Useful A9687 is already the native positive and its q exceeds its existing p. A9527 receives q=0 despite its higher score. Both proposals' pair qualities, final q and ownership are unchanged by the one-known-corner intervention. Thus a missing positive target or direct inclusion in that intervention does not explain this named ranking case. This is a current diagnostic statement; it does not establish what historical augmented TRAIN examples asked the model to learn.

The per-image one2one target-sum normalizer nevertheless changes because other references in the image have one known corner: Image 58's recorded value is 17.3384494781 under native pose quality and 17.2714328766 under the alternative. Image 8's corresponding values are 32.3791961670 and 31.5864372253. These are the original R115 batch-one normalizers, distinct from R120's full TRAIN-batch normalization. An unchanged q/owner does not imply an unchanged normalized contribution; the common positive rescaling alone cannot reverse an unchanged isolated-logit derivative sign. [Original normalization records](assignment-carryforward.json), [R115 assignment scope](../model-diagnostics-r115/assignment/README.md).

Native assignment background remains a training-objective role, not verified physical background and not an available inference rejection rule. The mismatch between current p and hypothetical current targets cannot identify the combined model update or a historical cause. The prior shared-gradient and optimizer studies already establish why those questions require different evidence. [R108](../prior-methods-r108/classifier-note.md), [R111](../annotation-clarifications-r111/mechanism/mechanism-findings.md), [R100](../../research-r98-return-r100.md).

## Reproduce this audit

Use the original repository commit objects, recovered R113 return and hash-matching original images. The command reads the published R115 and R119 artifacts directly from Git and writes one new JSON file. Torch and Ultralytics imports are blocked; the code uses standard-library tools and NumPy array inspection.

```bash
python scripts/audit_assignment_carryforward_r120.py \
  --repo /absolute/path/to/dl \
  --return-dir /absolute/path/to/recovered-r113/extracted \
  --images /absolute/path/to/original/val \
  --output /absolute/path/to/new-assignment-carryforward.json
```

The repository must contain the successful R120 producer receipt. Existing audit output is preserved. No model, criterion, native assigner, NumPy assigner, gradient or optimizer call is made.

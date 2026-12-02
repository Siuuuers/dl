# R104 initialization experiment: preparation evidence

**Completion update, 2 December 2026:** both GPU arms and recognition have returned in [PR181](https://github.com/Siuuuers/dl/pull/181). The [R105 evidence](../initialization-return-r105/README.md) verifies the return and subsequent saved-output diagnostics. This page retains the dated preparation checks below; no rerun is needed.

Prepared 1 December 2026, Asia/Hong_Kong. **The four-cell notebook is runnable. Paired full GPU training and recognition results remain pending.**

Use the [notebook](../../../../notebooks/baomai_initialization_r104.ipynb), [experiment guide](../../experiments.md#current-training-experiment-supplied-versus-generic-initialization) and [research note](../../research-initialization-r104.md). The immutable executable source is `007cecb6e3918b1a1299c31a647648915aa2f0e0`, with driver SHA-256 `86132486c11682b0ccab22765c5e83bd00bb708fd6a7ba81f527266bb69beb34`.

## Fixed comparison

Reference: verified supplied cassette epoch-173 checkpoint. Candidate: verified original generic COCO pose checkpoint. Both rebuild the same one-class, two-corner architecture and use the same reviewed 142-photo, 3999-front training cohort. The [protocol](protocol.json) freezes 200 epochs, 7200 batches, 463 expected optimizer updates and 28400 image presentations per arm, with beta-two QFL, seed 46 and a fixed final EMA checkpoint. This compares initialization policies under an equal new training budget. It is not random initialization or a convergence claim.

Evaluation uses all 658 R102 fronts and all 583 complete pairs on the familiar 20 development photographs. Native training validation still uses supplied664 labels. Those two references have different roles. Recognition results are pending, and no live model or output setting is changed.

## Completed checks

| Evidence | What was actually checked |
| --- | --- |
| [Constructor validation](initialization-validation.md), [complete tensor record](initialization-validation.json) | Both verified starting files, repeated target construction, exact transfer inventory and one disposable finite CPU update per arm. |
| [Published native CPU prefixes](cpu-prefix-validation.json) | Two actual batches, four image presentations and two updates per arm. Complete loader inventories pass. Initial states differ and consumed input tensors agree exactly. |
| [Reference receipt](cpu-prefix-reference/receipt.json), [candidate receipt](cpu-prefix-candidate/receipt.json) | Full native runtime, settings, initialization inventory, loss/update checks, loader checks and consumed-trace identities. Each folder also preserves the trace, progress record and native arguments. |
| [Backup helper rehearsal](runner-recovery-validation.json) | Completed prefix directories moved aside and restored, with exact bytes and unchanged shared gate identities. |
| [Strict CLI recovery rehearsal](runner-recovery-validation.json) | The `published_cli_recovery` record verifies that the actual published `cpu-prefix --backup-dir` commands restore and reuse both completed prefixes, with zero additional model forwards or updates. |
| [Notebook delivery](notebook-delivery-validation.json) | Four cells compile. The exact first cell passes real fresh/reused GitHub checkout and source checks. An existing changed source is preserved and refused. Only the Colab Drive mount is stubbed. |
| [Saved-output scorer check](runner-scorer-validation.json) | Four prior PR175/R102 measurements are reproduced with no new inference or training. |
| [Packaging fixture](runner-packaging-validation.json) | Bounded wrappers reconstruct exact bytes and reject missing, reordered or wrong-hash parts. Synthetic fixture bytes are not trained models. |

The two recovery Python files archive the exact local rehearsal drivers and their original workspace paths. The reusable runtime entry point is the published training CLI. Recovery checks cover completed CPU-prefix artifacts. They do not simulate a full Colab termination, an interrupted-arm resume or recovery of a completed 200-epoch model. Full-resolution GPU prefixes and both measured training arms still have to pass in the actual run.

Local CPU checks used the runtime recorded in their receipts, including Pillow 11.3.0 and Torch 2.14.1+cpu. The notebook installs Pillow 13.0.0 and preserves its installed compatible Torch/Torchvision pair. It reruns both CPU prefixes and both GPU prefixes in that runtime. Native EMA files are serialized in FP16, then loaded and converted to FP32 for evaluation. FP32 describes training and inference arithmetic, not checkpoint storage precision.

## Training-label review

The [review note](training-label-review.md), [selection record](training-review-selection.json) and [case record](training-label-review.json) describe ten visually inspected rows in six original photographs. All 142 training-label files were hash-verified for selection, but the visual review is not exhaustive.

Inspect [original pixels](training-review-originals.png), [current-label overlays](training-review-labels.png) and [the two ownership questions](training-label-review-priorities.png). Eight inspected rows have no supported amendment. `new_000041/R009` and `new_000114/R007` need object-ownership adjudication. **Zero label fields, additions or deletions are adopted.** Both training arms retain identical supervision. The tiny, bottom-clipped `new_000023/R032` is retained because its visible structure supports a separate front.

## Running and returning the experiment

Select one Colab GPU runtime, run all four code cells and allow the Drive backup mount. The notebook downloads the verified assets, checks both initializers, runs two full-resolution prefixes, trains both arms, evaluates and downloads `baomai-initialization-r104-upload.zip`. Extract only the outer upload ZIP and return every enclosed manifest, verification file and wrapped part ZIP. The complete two final checkpoints are included.

Keep compatible completed backups. Partial interrupted runs are preserved and are not silently resumed. There is no measured GPU runtime estimate in this preparation record and no automatic promotion of the candidate. Assess misses, duplicates and other extras together, with gained/lost front identities and corner results as supporting evidence.

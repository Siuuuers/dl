# R104 initialization validation

**Completed: both byte-verified starting models construct the same cassette architecture, and each passes one disposable finite QFL/AdamW update.** This is a CPU software preflight, not a recognition result or the planned 200-epoch experiment.

The implementation is [initialization_r104.py](../../../../scripts/initialization_r104.py). The [machine-readable receipt](initialization-validation.json) binds the executed source files, native implementation, fixture, complete transfer inventory and parameter/buffer states. The environment used Torch 2.14.1+cpu and Ultralytics 8.4.182, with two CPU threads and no CUDA device. No dependency or native package file was modified.

## Verified initialization policies

| Property | Supplied control | Original generic candidate |
| --- | --- | --- |
| Starting checkpoint | `cassette_lower_epoch173.pt` | `yolo26s-pose.pt` |
| Source file bytes | 106838542 | 24151790 |
| Source SHA-256 | `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e` | `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646` |
| Source keypoints | 2 cassette corners | 17 human keypoints |
| Target state tensors transferred | 879 | 795 |
| Target state tensors newly initialized | 0 | 84 |

Both final models contain 10576562 parameter elements, 498 parameter tensors and 381 buffer tensors. Their module structures, tensor shapes, scale-s backbone, one-class output and two-corner Pose26 target are identical. The generic candidate initializes 60 parameter tensors and 24 buffer tensors afresh. Its keypoint branch differs in hidden width as well as final output dimensions, so this transfer must not be described as changing only the last layer.

Every compatible transferred tensor was checked against its source value. Every remaining tensor was checked against the seeded target initialization. The supplied model transfers the entire target state. Compatible one-class classification tensors also transfer from the generic model, despite the source class being `person` and the destination class being `cassette_front`. This is an initialization-policy comparison, not a backbone-only comparison or semantic equivalence of those logits.

Each arm was independently constructed twice with seed 46. Repeated states and transfer inventories agree exactly, while the two arms' states intentionally differ. Construction restores the caller's Python, NumPy and Torch CPU random-generator states. The full runner still verifies consumed augmented batches, because constructor isolation alone does not prove end-to-end input pairing.

The pinned implementation distinguishes training structure from inference selection. Its YAML configures both branches with `end2end: true`, and both one-to-many and one-to-one branches are present. The `head.end2end` property defaults to false because it selects which branch is decoded at inference. The native criterion still uses `E2ELoss` when the one-to-one head exists. The receipt records these properties separately rather than treating that inference flag as a missing training branch.

## Disposable update check

The existing R51/R61 guard supplies original training photographs `new_000001` and `new_000094`, resized to 320 by 192 pixels, plus one synthetic blank. The mixed batch contains 89 reference fronts. Both image hashes and the PR137 archive hash were verified. The two reviewed label hashes also agree with the actual R98 reviewed-142 staging record. These fixed guard identities predate the current initialization comparison and were not selected by model outcomes.

Both arms consumed identical fixture tensors. Each used beta-two QFL, native `E2ELoss` and native AdamW parameter grouping, with learning rate 0.001, beta1 0.937, decay 0.0005 and gradient clipping at norm 10. All 498 parameter tensors received finite gradients, the parameter state changed after one update, and the final complete state remained finite. Original checkpoint files remained unchanged. No checkpoint was saved from the disposable updates.

The completed validation therefore contains four model constructions, two real-batch training forwards, two backward calls and two optimizer updates. Native constructor stride-calibration forwards are separate from the real-batch-forward count. The guard uses a small resized fixture, without the production loader, accumulation, warmup or complete training schedule. It establishes executable constructor/loss/update compatibility and cannot establish convergence, GPU memory adequacy, or better cassette recognition.

An initial preparation attempt stopped before backward or optimizer update because the validation adapter expected a loss-item tensor. The pinned native criterion returns a dictionary of named one-to-one loss items. The adapter was corrected to validate that dictionary, and the final complete run above succeeded. The final receipt's counters describe the completed run, not that stopped attempt or earlier source-inspection loads.

## Reproduction

Use the pinned environment and verified original assets. The output path must be new so an existing receipt is preserved.

```bash
python scripts/initialization_r104.py \
  --root . \
  --reference /path/to/cassette_lower_epoch173.pt \
  --candidate /path/to/yolo26s-pose.pt \
  --inputs /path/to/original-inputs \
  --archive /path/to/baomai-additional-front-pilot-r47-results.zip \
  --output /path/to/new-initialization-validation.json
```

The input directory contains `data/images/train`, and the verified archive supplies the two reviewed label files. Full training and common-reference evaluation remain the separate runner's responsibility.

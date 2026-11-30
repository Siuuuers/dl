# Prepared one-to-one background training comparison

This experiment compares existing beta-two Quality Focal Loss with the same objective plus an equal BCE/QFL mixture on the candidate's **actual native one-to-one background assignments**. Both arms retain QFL in the one-to-many branch and on every one-to-one foreground term, including foreground with a zero soft target. Native assignment result element three supplies the mask before classification BCE runs. A target equal to zero is not used as a foreground/background classifier.

The implemented comparison is deliberately narrow. It changes no training photographs, physical labels, assignment algorithm, geometry-loss algorithm, normalization, classification gain or native branch schedule. Native accumulation, global gradient clipping and EMA behavior remain active. Assignment values can diverge after the models learn different parameters. The directly edited branch uses detached shared features, but a change in its gradients can still alter the global clipping factor and therefore effective updates elsewhere.

## Fixed experiment

| Item | Prespecified choice |
| --- | --- |
| Baseline | Existing QFL beta 2 in both branches |
| Candidate | Same QFL, except actual one-to-one background uses `0.5 * (BCE + QFL)` |
| Training inventory | Original 142 photographs, 3,999 fronts, thirteen empty photographs |
| Initialization | Same verified epoch173 checkpoint, freshly loaded for each complete arm |
| Randomization | Seed 46, identical sample order and every consumed augmented image/target tensor |
| Schedule | Thirty epochs, batch four, input size 1280, native FP32 AdamW |
| Budget per arm | Expected 1,080 batches, eighty optimizer updates, 4,260 presentations; actual traces must agree |
| Checkpoint selection | Final epoch 30 `last.pt`, using the native saved EMA checkpoint |
| Primary output | Unfused one-to-one native top300, strict confidence above 0.25, postclip suppression above IoU 0.50 |
| Separate comparator | One-to-many native IoU 0.70 NMS, established postclip IoU 0.70 then 0.50 |
| Evaluation | The same twenty development images, original view, R73 primary and R50 sensitivity |
| Decision | Report misses, duplicates and other extras together, with gained/lost identities; no automatic promotion |

No reflection fusion or additional threshold sweep is included. This keeps the causal contrast focused on the training loss. Five-pixel corner results remain secondary and are not an automatic rejection rule.

The [protocol](protocol.json) is machine checked by the runner. The [protection identities](protection-identities.json) retain all eighteen useful background matches, twenty-one current misses and six original QFL recoveries from the previous fixed-case audit. They also identify the previous duplicate's front. New models are freshly matched. Historical prediction categories and native assignments are not carried forward as if they were new model outputs.

## Implementation and notebook

- [Objective and controller](../../../../scripts/one2one_background_r94.py): actual assigner-mask routing, single-use mask checks, differentiated QFL, loss partitions, branch schedule and consumed-tensor receipts.
- [Explicit paired runner](../../../../scripts/run_one2one_background_r94.py): source/data gates, disposable resource trial, two fresh training arms, completed-arm backups, dual-head inference, saved-output replay and checkpoint packaging.
- [Four-cell notebook builder](../../../../scripts/build_one2one_background_r94_notebook.py): source, preparation, training, evaluation/package.
- [Notebook](../../../../notebooks/baomai_one2one_background_r94.ipynb): pinned to published implementation commit `e480f316ce85b950a07a073444db7b5cbf93d01d`.

The runner reuses the existing R61/R51 cohort, budget and data utilities. It does **not** invoke the historical BCE-versus-QFL training entry point. The folder role `reference` means the new QFL baseline, and `candidate` means the one-to-one background mixture. Both have exponent two.

Completed compatible arms and their logs can be backed up and restored only after source, protocol, runtime, artifact and completed-budget checks. Incomplete training is preserved. A partially trained arm is not silently resumed with a different experiment or presented as a fresh paired arm.

The final upload ZIP contains only a manifest and bounded evidence/modelpart wrappers, each at most 20 MiB. Both full checkpoints are retained in verified modelpart wrappers, training and optimizer receipts, exact labels and source, raw decoded tensors, native-stage inputs and selected anchor identities. Replaying native selection, coordinates, suppression and fresh matching must reproduce every reported count, front identity and duplicate-owner relationship before the upload ZIP is produced.

## Validation scope

Local CPU validation used Ultralytics 8.4.182 with the pinned native source bytes, Torch 2.9.0+cpu and TorchVision 0.24.0+cpu. It executed the numerical guard, full data staging, real native loaders, a small controller fixture, one original-image shared-forward check of both native heads, and a six-part synthetic packaging roundtrip. Missing, reordered and corrupt parts and an incorrect complete model hash were rejected. The [preparation record](preparation.json) identifies the exact files and checks. The [immutable notebook delivery check](notebook-delivery-validation.json) subsequently executed the exact published cells 1 and 2 in one persistent Python namespace, using a fresh source download from GitHub at `e480f316ce85b950a07a073444db7b5cbf93d01d`. Compatible source reuse passed. Dirty and wrong-revision checkouts were refused while preserving their contents. The published source remained clean after cell 2. All four code cells compile; GPU cells 3 and 4 were not executed.

The native guard used two real training photographs resized to 320 by 192 and a synthetic blank. It checked mixed and empty batches, class weights, missing-corner invariance, actual loss values and independent classification derivatives. The new baseline's complete network gradients matched established QFL for 498 parameter tensors. The explicit foreground-zero-target fixture tested the wrapper's native-mask route. The reduced-size guard is a correctness check, not production-size recognition evidence.

Exact published cell 2 verified NumPy 2.4.6, OpenCV 5.0.0.93 and Pillow 13.0.0, reconstructed the full original training/development inputs, constructed both native loaders, and passed the native differentiation guard with zero optimizer updates. Its [staging](published-staging.json), [loader receipt](published-cpu-loader-preflight.json), [native guard](published-native-cpu-guard.json) and [execution log](notebook-delivery-execution.log) are retained. The notebook file remains a clean runnable deliverable with no saved training outputs.

**GPU resource trial, paired training, eighty-update budget verification on a GPU and final-candidate recognition comparison remain unexecuted.** Their gates are implemented in the notebook and must succeed in the actual run. No accuracy benefit is claimed from the CPU guards.

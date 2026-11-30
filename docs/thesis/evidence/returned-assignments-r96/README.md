# Current native assignments on the PR168 return

## Finding

All nine newly lost fronts have a native one-to-one positive under the current R73-conditioned CPU diagnostic, at the same positive anchor in both returned checkpoints. Every candidate positive has ordinary IoU at least 0.50 and score below its quality target. Seven candidate highest-score eligible boxes are foreground; two are background alternatives. The R056 superior box is foreground and its inferior suppressor is background. R057 separately demonstrates that high known-corner quality can produce a relatively high target for a box below the ordinary-IoU matching threshold.

See the [research interpretation and compact case table](../../research-returned-assignments-r96.md). These are current frozen-checkpoint observations, not historical training replay, new training results, or a deployable label-dependent rule.

## Reproduce

Requirements are the pinned native libraries recorded in `summary.json`, the verified PR168 extraction, original photograph assets, and both reconstructed complete PR168 checkpoints. The [model reconstruction receipt](model-reconstruction.json) records every wrapper, member and complete-model hash. Read the four modelpart ZIPs from PR168 commit `42a109b87e1d0f1c45855a00b17a714227ea35f2`, concatenate their members in the return manifest's order, and verify complete hashes before loading. The model directory must contain `reference-last.pt` and `candidate-last.pt`.

From the repository root:

```bash
python -B scripts/probe_returned_assignments_r96.py \
  --evidence /path/to/verified/pr168-extraction \
  --assets /path/to/original-photo-assets \
  --models /path/to/reconstructed-models \
  --work /tmp/r96-assignment-inputs \
  --output /tmp/r96-assignment-result
```

The output directory must be new. The script verifies all 506 inventoried PR168 files, both complete checkpoints, the eight photograph hashes, R73 labels, native evaluation source hashes and the exact input tensor hashes. Its import closure is recorded. Each frozen model makes eight shared forwards; only the one-to-one branch's native assignment is observed. Both model state and named parameters/buffers remain unchanged. Native loss-call arguments and returned assignment tensors, the CIoU/known-only-OKS decomposition and normalized target reconstruction are checked by the existing R74 observer.

The observer works on raw predictions before score filtering. A separate native top-300 / score > 0.25 / suppression pass reconstructs the output selection and fresh reference matching. Assignment and evaluation ownership are kept separate.

## Numerical limits and preliminary execution

The predeclared correspondence bounds are 0.01 pixels for coordinates and0.00001 for probabilities. The initial attempt stopped on its first CPU forward when the whole-array probability bound was exceeded. The completed script retains those bounds, reports whole-array exceedance, and separately checks selected diagnostic anchors.

- Completed diagnostic: 16 image forwards on eight photographs and two models.
- Initial stopped check: 1 image forward.
- Total: 17 image forwards, zero optimizer updates, zero model backward passes.
- Whole-array maximum difference: 0.0010604858 pixels and0.00002902746 probability.
- Seven of sixteen image/model records exceed the whole-array probability bound.
- All 36 selected diagnostic anchors meet the original bounds. Their maxima are 0.0001220703 pixels and0.000001788139 probability.
- All sixteen final selected-anchor sets and matched-reference identity sets equal the saved return.

The results are not bitwise T4 replay. The return does not contain historical training-assignment masks, and the current CPU diagnostic cannot establish those masks or guarantee the same mask under every numerical runtime. Evaluation labels are required for this analysis and never proposed as runtime inputs.

## Evidence

- `summary.json`: source/input/model bindings, runtime, frozen-state checks, numerical correspondence, and the nine-front comparison.
- `cases.json.gz`: all 36 diagnostic anchor records with actual foreground/owner/target, descriptive box and corner components, fixed selection roles, and current conditional logit derivatives.
- `images.json`: sixteen native assignment summaries and fresh output/matching checks.
- `assignment-arrays.npz`: all 19320 original-coordinate predictions, quality targets, foreground flags and owner indices for each image/model record.
- `validation.json`: saved-record consistency checks, original-bound exceedances and complete versus preliminary forward counts.
- `model-reconstruction.json`: verified PR168 wrapper/member/checkpoint lineage.
- `execution.txt` and `preliminary-correspondence-check.txt`: completed-run and stopped-check logs.

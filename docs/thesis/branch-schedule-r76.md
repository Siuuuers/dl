# Paired branch-weight training comparison

29 November 2026, Asia/Hong_Kong.

**Status: completed. The PR159 T4 return passed independent execution-contract and numerical checks. [Full results and case interpretation](branch-schedule-results-r76.md) report two fewer misses, five fewer extras and three fewer five-pixel complete-pair successes. All complete pairs remain within ten pixels. No model is promoted.**

This page preserves the completed experiment's question, protocol and original run instructions. The [notebook guide](experiments.md) identifies the separate second-seed replication as the next run. The [current assignment diagnostic](current-assignment-results-r74.md) and [prediction-head comparison](evidence/current-heads-r75/results.md) are already complete. Cropped inference is not part of this protocol.

## Question and decision

Does retaining the initial training weight of the one-to-many branch improve its missed-front, extra-output and corner results relative to a fresh matched native control?

The current checkpoint's one-to-one path returns 33 fewer extras, including twelve fewer duplicates, but has four more missed partial fronts. With the established two-view averaging it also has two fewer five-pixel and one fewer ten-pixel complete-pair successes. This is a measured trade-off. The present experiment keeps inference on the established one-to-many branch and changes training allocation instead.

The pinned native loss already constructs quality targets for every reviewed training front. For twelve of thirteen confidence misses, the selected eligible candidate has a target above its score. Neither a missing assignment for all partial fronts nor an absence of any upward score-learning signal explains the current snapshot. These diagnostics do not establish a historical optimization cause.

## One intervention

| Arm | Initial one-to-many / one-to-one weights | Final weights | Native scalar |
| --- | --- | --- | --- |
| Native control | 0.8 / 0.2 | 0.1 / 0.9 | `final_o2m = 0.1` |
| Constant candidate | 0.8 / 0.2 | 0.8 / 0.2 | `final_o2m = 0.8` |

The model's native criterion constructor, epoch update, assignments, target construction and loss bodies are retained. The intervention changes only `final_o2m`. It introduces no extra inference network, crop stage, threshold search or custom suppression rule.

The one-to-one head receives detached shared features in this implementation. The candidate therefore changes the supervision reaching the shared feature extractor as well as the one-to-many branch. Shared residual-likelihood flow parameters may receive gradients from both heads. This is a branch-allocation intervention, not a pure score-calibration change.

At fixed final-epoch predictions, one-to-many output gradients are eight times the native control and one-to-one output gradients are approximately two ninths. Native gradient clipping at norm 10 and AdamW remain active. Those local derivative ratios do not imply eight times the parameter update, and equal scalar weight sums do not preserve total gradient magnitude.

## Matched controls

Both arms use the exact reviewed label files returned by the completed training-label experiment, with 137 training photographs, 3,784 fronts, 6,837 known corners and thirteen empty photographs. The common initializer is the supplied epoch-173 checkpoint, SHA-256 `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e`. The current reviewed-label checkpoint is the diagnostic subject, not this experiment's initializer.

Training retains seed 46, 30 epochs, 1280-pixel input, batch four, FP32 AdamW and the established augmentation recipe. Each arm has 4,110 image presentations, 1,050 batches and 78 expected optimizer updates. Both use the final epoch. Trainer validation retains the same supplied 664-front labels as the earlier paired run, so the treatment does not silently change validation or checkpoint selection.

The driver checks initial model state, photograph order, actual consumed augmented input and target tensor hashes, optimizer step indices, and the branch weights consumed by every training batch. The treatment criterion is installed after the separate EMA model is created, leaving native validation behavior intact.

Final recognition evaluation uses the corrected 658-front reference as primary and preserves supplied664, frozen666 and r50 as distinct sensitivity references on the same twenty photographs. Both arms use identical one-to-many inference, confidence strictly above 0.25, native and postclip suppression, and original-view and averaged-corner outputs. The returned evidence includes misses, extras, duplicates, each known-corner group, available endpoints, complete-pair errors, invalid outputs, empty-image outputs and the exact identities gained or lost.

## How to run and return

1. Open [the four-cell notebook](../../notebooks/baomai_branch_schedule_r76.ipynb) in Google Colab and select a GPU runtime.
2. Run all four cells in order. The notebook verifies the immutable source, dependencies and inputs, performs implementation checks, and runs a short discarded GPU resource trial before starting two fresh training arms.
3. Let the final cell evaluate both checkpoints, verify the paired receipts and prepare the download.
4. Return `baomai-branch-schedule-r76-upload.zip`, or attach it to a results PR as in the previous runs. Keep the wrapped checkpoint parts together. They need no manual editing or unwrapping.

The notebook executes source commit `0d1987eabac059ae740fa4bb0ccc3dd0a0cdbbed`. Its driver SHA-256 is `42d069c48407fe42d46fd65e8d6f95c0a04f334bc23b871fc42bcb397fa0eef8`.

## What has been verified

The [CPU guard](evidence/branch-schedule-r76/cpu-guard.json) uses two real training photographs and one blank at a reduced size solely to check the implementation. Three small forwards and zero optimizer updates verify identical initial losses and prediction/RLE gradients, the prescribed thirty-epoch schedules, unchanged assignments at fixed predictions, expected final leaf-gradient ratios, finite full-network gradients and restored model state.

The [independent contract review](evidence/branch-schedule-r76/independent-contract-review.json) verifies native criterion routing and EMA timing, independently reconstructs all sixty arm/epoch weights, and checks all 314 staged training/validation label files against the immutable earlier archive. A cached identical-arm scoring check produces no false gains or losses across all four references. [Prepublication validation](evidence/branch-schedule-r76/prepublication-validation.json) and the [frozen protocol](evidence/branch-schedule-r76/protocol.json) preserve the exact implementation scope.

These pre-execution checks establish code behavior and input control. The later [return evidence](evidence/branch-schedule-r76-return/README.md) independently verifies the completed resource trial, both training arms and all saved recognition outcomes.

## Prespecified result interpretation

The fresh native arm is the comparator. We will retain all paired gains and losses, including partial fronts, rather than accept an aggregate improvement that hides a lost category. Lower extras and duplicates with preserved or improved recall and corner performance would support the candidate. Mixed outcomes will be reported as a trade-off, with no automatic promotion. Older-reference outcomes remain visible.

One paired seed can reveal a concrete candidate effect under this recipe. It cannot establish seed stability or generalization to new captures. The same twenty photographs have informed development repeatedly, so they remain a development set. Any successful result would justify a limited next decision, with a new capture group needed for an independent generalization claim when available.

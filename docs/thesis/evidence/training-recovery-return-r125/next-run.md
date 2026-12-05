# Next execution: inspect completed models before another long pair

6 December 2026, Asia/Hong_Kong.

## Immediate recommendation: evaluation only

The R124 CPU continuation test reports input and full observed training-state agreement. Do not repeat that CPU test or automatically retrain the two 200-epoch seed-47 arms. The missing measurement is recognition by their already completed final checkpoints.

Use the environment that holds the recovered R121 artifacts. Keep raw recovery files private. Create a separate output named `descriptive-unpaired-seed47-r125` and follow [descriptive-evaluation-protocol.json](descriptive-evaluation-protocol.json).

1. Locate each exact final epoch-200 native EMA checkpoint from the original seed-47 run. Verify its bytes against its recovered final training receipt and preserve that provenance. If either file is unavailable or does not verify, stop and report the missing artifact. Do not choose a different epoch or start training automatically.
2. Keep the original R121 status as failed augmented-input pairing: 1,050 of 7,200 batch image hashes differ. The new seed-marker repair does not change those old tensors or final models.
3. Evaluate both checkpoints in the same recorded runtime on the same twenty verified development images. Use the established unfused FP32 original-view preprocessing and output rules. Decode both heads from each model forward. Budget exactly forty image forwards, zero warmups where supported by the existing offline path, zero backward calls and zero updates. Record any necessary setup work separately.
4. Retain dense/native arrays, anchor identities, mapped predictions and input/model hashes. Score the same outputs against R116 as primary and R111 as the frozen replication reference. Keep the native664 training monitor separate.
5. Report misses, duplicate extras, other extras, total extras, outputs, empty-image and invalid outputs, every gained/lost reference, known-corner availability, all 583 complete-pair opportunities and common-endpoint distances. Separate within-return model differences from comparison with the historical seed-46 result. Do not select a favorable head, reference, seed or threshold afterward.
6. Return a compact receipt and the numerical evidence necessary to replay scoring. State `training_pairing_status=failed`, `comparison_claim=descriptive_only`, `optimizer_updates=0` and `automatic_promotion=false`. Keep new results outside the original return archive.

### Implementation boundary

The published `run_training_labels_r113.py:evaluate()` and `verify_evaluation()` both require `verify_pair()`. Preserve those checks. Implement a separately named frozen-checkpoint descriptive entry point in the recovered environment, reusing the authenticated preprocessing and scorer while verifying each final artifact independently. This evaluation is not a repaired R121 causal return. Do not edit the old trace, pairing receipt, source pin or result status to make it pass.

There is no requirement to publish full private helpers, images or raw training recovery files. Preserve their hashes and return the compact evaluation receipt plus replayable output evidence.

## When a full label rerun is justified

A clean second seed is required only if the project wants to complete the predeclared second controlled label-treatment comparison. Use the original versus corrected labels and all original recipe controls. Keep seed 47 and fixed final epoch 200. An old completed model with a history of unequal augmentations cannot be repaired by continuing from its final weights.

If GPU checkpoint restoration will be used, first repeat the short same-label continuation comparison on the actual GPU runtime. Compare uninterrupted GPU with restored GPU, not GPU with the CPU receipt. Keep configured epochs 200 and stop at epoch 2. A shared first epoch plus two second-epoch paths requires 108 comparison batches. Verify first-call behavior, all labels, exact update indices and relevant CUDA state alongside the already enumerated training components. Stop on a divergence and identify its first component before spending the long-run budget.

A passed short gate is a prerequisite for trusting that continuation path, not a guarantee about every future restart. Retain incremental pairing checks and checkpoint records during the long pair. If training is guaranteed uninterrupted, the resume-specific GPU gate is not necessary for that execution path. Record any change of GPU type or software between runtimes instead of assuming cross-platform exactness.

## Preferred new improvement experiment

The optional [rotation design](rotation-ablation-design.json) tests corrected labels in both arms with `degrees=5.0` versus `degrees=0.0`. It uses the same existing model, loss, initializer and 200-epoch schedule. The earlier user clarification says the rack stays nearly level. If the required roll coverage is broader, resolve that requirement before selecting zero added rotation.

This is a new treatment and must have its own validated runner/notebook before execution. Preserve source-image order and verify non-rotation transformation draws. Pixels, transformed target geometry, visibility and target retention are intentionally allowed to change as consequences of rotation. Do not reuse or weaken the label-only image-equality gate for this different experiment.

Judge the fresh candidate against its fresh matched control. Report the complete error vector and corner tradeoffs. If it does not improve that declared comparison, retain the result and stop this fixed treatment. No automatic angle sweep, new loss, sampling policy, architecture change or threshold adjustment follows.

## Message to the execution environment

> Please evaluate the two already completed seed-47 final checkpoints, if their bytes still match the recovered final receipts. Use a separate descriptive-only output because their original training input pairing failed. Preserve the existing R121 pairing gates. Run the same twenty images per model with the frozen original-view FP32 pipeline, decode both heads from the forty total forwards, and score the same predictions against R116 primary and R111 replication references. Return all misses, duplicate and other extras, reference gains/losses, corner outcomes, input/model/runtime hashes and replayable prediction evidence. No training, threshold tuning or model promotion is requested. If either exact final checkpoint is unavailable, report that missing input rather than retraining. We can then choose explicitly between a clean label replication and the separately designed rotation-only experiment.

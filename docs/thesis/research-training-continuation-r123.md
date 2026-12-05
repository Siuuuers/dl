# R123: testing continuation after the corrected seed-47 chronology

5 December 2026, Asia/Hong_Kong.

**R124 follow-up:** [PR202 now reports private recovery](evidence/training-continuation-r123/recovered-run-audit.md), exact optimizer-index agreement and a first-call seed-marker reset mechanism. The [new study](research-training-recovery-r124.md) updates that status and prepares the specific repair integration. The earlier source-derived counterexample remains valid generally but is excluded in the newly reported historical ledger; the original R123 fixtures retain their bounded scopes.

**Decision:** recover the executed checkpoint/restore code and test one unchanged label arm across the epoch-1 boundary. Keep the configured 200-epoch schedule, but stop the diagnostic after two complete epochs. Separate equality of training inputs from continuity of live model and optimizer state. The current development result remains **10 misses / 0 duplicate extras / 15 other extras**; this investigation adds no recognition measurements.

## 1. The chronology correction changes the diagnosis

The user relayed Dot's execution account: the original notebook pinned `f53abf01aa9e5576f658cd9d859f674e9fa54455`, while the resumable Colab execution used `5b321bace510f3602e038eaf0d0717edac125ded` with checkpoint and restore code. A manifest validator rejected the epoch-1 backup, was repaired, and the reference arm restored that checkpoint on the same T4. Dot states that the intended seed, data, model and 200-epoch recipe were unchanged.

[PR200's correction commit](https://github.com/Siuuuers/dl/commit/32fb37f8281ef50cdb99a69416664ddc28a60f2e) now places the first image mismatch, reported at epoch 2/global batch 52, **after the same-T4 epoch-1 restore and before the later replacement-runtime restore**. It changes the repository README and retains the diagnostic ZIP byte-for-byte. The [chronology receipt](evidence/training-continuation-r123/chronology.json) records the corrected public source and the attributed user account.

R122's conditional statement that restoration could not be the sole initiating cause relied on the original archive's ambiguous “before the first resume” wording. That exclusion is withdrawn. Restoration is now temporally eligible as an initiating event, but chronology does not prove causation. The exact helper, validator patch, runtime segment records and original traces remain unavailable. A different source revision is now explained by an attributed code-change account; the actual changed bytes still need inspection.

The unchanged aggregate still has 1050 unequal image hashes among 7200 comparisons, including 1001 batches with neither amended image. Its fifty-epoch fully matching interval remains a post-hoc clue. Neither the correction nor these arithmetic properties identify the responsible transform or quantify pixel differences.

## 2. Two independent continuity questions

| Question | Required comparison | What a pass would establish |
|---|---|---|
| Are the next inputs unchanged? | Same ordered image IDs, image tensors and **all** supervision | Agreement of the inspected consumed-input records |
| Does training continue from the same state? | Live parameters/buffers, optimizer, pending gradients, update position, scheduler, EMA, relevant RNG and pipeline state | Continuity of the inspected training state and trajectory |

Input equality alone cannot certify training continuity. A resumed model can consume equal pixels after loading different weights, losing pending gradients or updating on different batches. Conversely, preserving weights and optimizer state does not establish restoration of every transform-local random stream. The general PyTorch checkpoint guidance includes model and optimizer state [S1]; exact continuation requires identifying the additional state used by this specific loop.

The existing R122 comparison permits supervision changes on the two accepted TRAIN images because it compares different label treatments. That exception is inappropriate for a same-arm interruption test. The new [same-arm input auditor](../../scripts/audit_input_continuation_r123.py) requires equality for every label, including `new_000041` and `new_000114`. It explicitly reports that matching descriptors do not certify the rest of the training state.

## 3. Completed source-derived schedule experiment

The [boundary audit](evidence/training-continuation-r123/boundary-audit/README.md) reconstructs the prepared recipe's optimizer schedule and checks it against an independent recurrence. It uses the published recipe and exact pinned native source, without importing Torch, loading a model or computing a gradient.

For 142 photographs, batch 4 gives 36 batches per epoch; batch 35 contains the final two photographs. At the end of epoch 1, the last optimizer update occurred at global batch 34, and batch 35 contributes a pending gradient accumulation. The native uninterrupted loop carries that accumulation across the epoch boundary. Its next update occurs at batch 41.

The pinned native restart path initializes its local `last_opt_step` to -1 and clears gradients. A hypothetical reset of that counter at the epoch-1 boundary produces this contrast:

| Schedule property | Uninterrupted recurrence | Hypothetical counter reset after epoch 1 |
|---|---:|---:|
| First update in epoch 2 | 41 | 36 |
| Update batches in epoch 2 | 41, 49, 58, 68 | 36, 43, 51, 60, 71 |
| Total updates over 7200 batches | **463** | **463** |
| Final update batch | 7198 | 7187 |

All batch indices in this table are zero-based. The equality of the total count is a concrete counterexample: **463 updates does not prove that the same updates occurred on the same accumulated batches**. The audit records both full schedules. It does not establish that Dot's helper reset the counter or lost gradients; custom code may preserve them correctly. Numerical gradient values are not measured. A changed update schedule is a training-continuity concern; by itself it does not explain different input pixels.

The pinned native save path writes FP16 EMA instead of a live FP32 model snapshot. Its optimizer conversion helper preserves the ordinary AdamW step and moment fields in FP32; the helper's name alone is not evidence that those moments were half-rounded. Inspect what the custom helper actually saves before applying either observation to this run. The prepared recipe has AMP disabled; a generic missing-AMP-scaler diagnosis is therefore not selected. Relevant source facts and hashes are retained in the boundary audit [S2].

The active QFL criterion also carries a schedule: a fresh native E2ELoss has zero updates and one-to-many gain 0.8, while after epoch 1 its update count is one and gain is approximately 0.7964824 under the configured 200-epoch recipe. Native resume reconstructs that position, but replacing the criterion with a fresh wrapper afterward could reset it. Inspect the actual helper's order and active criterion counters rather than assuming the model state dictionary covers them. This is another source-derived requirement, not an observed defect in the returned run.

## 4. Controlled generator-state probe

The [RNG probe](evidence/training-continuation-r123/rng-probe/README.md) executes only the seed/state methods extracted from authenticated official Albumentations 2.0.8 source in a small fixed transform tree. It uses Python and NumPy. It does not install the image library, run an image transform or reproduce the historical Colab environment.

This version's seed method gives the composition and its children separate generator objects. Its top-level state setter propagates the supplied generator objects to the children. Consequently, restoring only the composition's state through that setter can change which nodes share a generator. Merely resetting the original seed also restarts a stream rather than continuing it. A recursive restoration must preserve each generator's state and the original sharing relationships [S3].

The fixture compares uninterrupted draws, reconstruction with the original seed, top-level state restoration, and recursive restoration preserving aliases. It includes a deliberately shared-generator tree so a routine that silently makes every generator independent cannot pass. Its scope is the tested generator mechanics, not arbitrary augmentation objects or an explanation of PR200's 1050 batch differences. The historical Albumentations/albucore versions remain unknown.

| Fixture condition | Different continuation records |
|---|---:|
| Fresh objects with the same seed | 32/32 |
| Restore only the root via the composition state setter | 31/32 |
| Restore every independent generator | 0/32 |
| Restore every generator while preserving deliberate leaf aliases | 0/32 |

These are 32 synthetic generator records per condition, not images or batches. JSON-serialized state roundtrips reproduce the positive controls. An incompatible graph is rejected before mutation, and an independent review reproduced the retained snapshots and draw trajectories.

Current Albumentations guidance distinguishes reconstructing a sequence, replaying a sampled transform and saving a declared policy [S4]. Newer APIs in that guidance are not assumed present in the returned runtime. The native wrapper already has a supported-version seed guard; repeated seeding is not a sufficient continuity repair.

## 5. The smallest discriminating model experiment

The [prepared protocol](evidence/training-continuation-r123/protocol.json) first uses the **reference/original-label arm**, where the corrected chronology places the restore. It keeps the seed, initializer, data, model, QFL, augmentation, batch size and intended schedule fixed.

Use the recovered executing code and preserve `epochs=200`. Stop after two completed epochs, giving 72 consumed batches and 284 image presentations per trajectory. Setting the training configuration to two epochs would change the schedule being tested. The epoch-1 boundary is after batch 35 and before consuming batch 36; its precise validation/callback location must match the historical helper.

1. **A: save and continue.** Save the checkpoint at the declared boundary and continue without restoring. This control includes the save operation, so its side effects are not confused with restoration.
2. **B: restore and continue.** From the identical checkpoint, recreate and restore through the actual helper, then continue under the same hardware/runtime configuration. Retain the identical pre-boundary records.
3. **C: one justified repair, if B fails.** Record the original failure, identify the first differing state or operation, then repeat with that one repair. Do not choose several changes together from the final miss/extra counts.

Compare live state immediately before the next batch as well as consumed inputs and update states throughout the second epoch. Record original dtypes; distinguish `None` gradients from zero tensors; retain the last optimizer-step index, accumulation/warmup position and EMA update counter. Capture Python/NumPy/Torch CPU/CUDA state, loader/sampler state and transform-local state with its graph structure. Check construction and restoration order because reconstructing iterators and objects can itself consume randomness.

When inputs first differ, capture per-image hashes and actual arrays/parameters before and after geometric transforms, optional image-only transforms, HSV, flips, formatting and normalization. A difference in hashes does not supply a pixel magnitude. If a data-only replay agrees, include the actual training/validation interleaving before excluding an RNG-coupling explanation.

After same-arm continuation passes, check the original-versus-corrected two-epoch pair separately. The same-arm test isolates interruption; the cross-arm test checks treatment pairing. Any future full pair should compare candidate consumed records with its retained reference as it runs and stop at the first unauthorized difference.

## 6. Recovery and implementation boundary

The [explicit-file collector](../../scripts/collect_training_recovery_r123.py) packages selected source/helper files, source diffs, original traces and receipts/manifests with byte counts and SHA-256 hashes. It preserves the selected original bytes, requires explicit logical names, refuses output overwrite and does not discover files, upload anything, load weights or execute recovered code. [Usage](evidence/training-continuation-r123/recovery-collector/README.md).

Recover both pre-repair and post-repair validator logic if available, the original rejection message, and the manifest it rejected. Inspect which condition changed and whether the manifest refers to the exact restored payload. A repaired validator is not by itself evidence of corrupted training, nor does passing a relaxed or changed check independently prove complete checkpoint state. Current installed versions cannot retrospectively establish the historical runtime.

The implemented tools support evidence recovery and diagnosis. The model interruption experiment remains prepared because its actual source and records have not been supplied. The source-derived schedule experiment and RNG-only fixture are completed within their stated scopes. Neither creates a new cassette model, alters inference, or establishes a recognition improvement. The independently validated R100 Word edition remains historical; current thesis guides carry this clarification.

## Primary sources

- **S1.** PyTorch, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), accessed 5 December 2026. General checkpoint guidance; not a certificate of exact custom-loop continuation.
- **S2.** Ultralytics, exact revision `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`: [trainer](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/engine/trainer.py), [optimizer-state conversion](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/torch_utils.py), and [loss state](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/loss.py). The reference implementation is authenticated independently of the unavailable custom execution source.
- **S3.** Albumentations 2.0.8, [composition.py](https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/core/composition.py) and [transforms_interface.py](https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/core/transforms_interface.py). Exact seed/state methods used in the bounded RNG probe; no claim that this was the historical installed version.
- **S4.** Albumentations, [Reproducibility](https://albumentations.ai/docs/4-advanced-guides/reproducibility/), and PyTorch, [Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html), accessed 5 December 2026. Distinguish initial seeds, library-specific generators and reproducibility across execution conditions.

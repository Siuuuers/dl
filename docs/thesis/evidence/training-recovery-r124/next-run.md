# Next run: verify the seed-marker repair on actual cassette training

## Execution environment and scope

Use the actual recovered helper and data in the private execution environment where they are already available. The public update reports recovery of those files; this workspace has the audit note, not the private helper or assets. No new public upload of raw images, weights or notebooks is required for this test.

The public [repair adapter](../../../../scripts/resume_augmentation_seed_r124.py) is an integration component, not a launch command for the private driver. Preserve the original helper and record the exact integration diff. Its callback must use the existing complete transform-RNG restorer, preserving every saved generator position and sharing relationship. Global Torch RNG must already have been restored. Pass the CPU process initial seed captured at checkpoint creation and `torch.initial_seed` as the live reader; do not substitute the trainer's nominal seed without checking their identity.

The adapter calls `set_random_seed` before the existing RNG-state callback and checks seed identity afterward. Calling the setter after restoring positions destroys the restored sequence. Reconstruct the final pipeline before applying the adapter, and do not reconstruct or reseed it afterward. Compare full RNG state digests separately; equal initial-seed values do not prove equal current positions.

## Bounded model comparison

Keep the R121 recipe, original reference labels, initialization, seed, batch 4, `workers=0`, `amp=False` and **configured `epochs=200`**. Stop after the complete second epoch through a diagnostic boundary. Setting `epochs=2` would change the warmup and scheduler.

1. Create one common epoch-1 checkpoint at the actual helper's documented callback phase, including the same validation and save actions. Record the phase and global RNG state; the next batch is zero-based index 36.
2. Continue the live model through epoch 2 as the uninterrupted control.
3. Restore the same checkpoint with the repaired helper and complete epoch 2. Include the common first 36 records in each comparison trace. These successful control/repaired paths require 108 processed training batches including their shared prefix, excluding setup and validation.
4. Retain a bounded original-helper negative control if needed to demonstrate the reported first-call reset on actual inputs. Stop it at its first declared divergence. Report its actual extra work separately; it is not included in the 108-batch budget.

Use one label release throughout this diagnostic. It tests continuation, not the original-versus-corrected-label treatment. Unknown historical package versions do not prevent a current-runtime test, but record the exact current versions and do not call it a reconstruction of every historical runtime.

## Acceptance observations

| Component | Required observation |
|---|---|
| Source and boundary | Same checkpoint, label release, helper/source identities and callback phase |
| Seed identity | Captured process seed, restored `torch.initial_seed()` and Compose `.seed` agree |
| First native call | No unexpected reseeding; private RNG states and aliases follow the uninterrupted control |
| Complete inputs | All 72 input records agree in order, shape, dtype, image bytes and every supervision descriptor |
| Live state | Original-dtype model parameters/buffers and pending gradients agree at the boundary and declared update checkpoints |
| Training state | Optimizer, criterion update/gains, scheduler, EMA tensors/count and relevant global/private RNG state agree |
| Cadence | Epoch-2 updates remain at zero-based batches 41, 49, 58 and 68 |

The existing input checker can compare the two complete traces:

```bash
python scripts/audit_input_continuation_r123.py \
  --continuous-trace /path/continuous/consumed-batches.jsonl \
  --resumed-trace /path/repaired/consumed-batches.jsonl \
  --batches-per-epoch 36 --expected-epochs 2 --restart-after-epoch 1 \
  --output /path/fresh-repaired-input-report.json
```

This command certifies only agreement of supplied descriptors. It does not perform the model-state checks. Hash tensor contents with stable names, dtype and shape; comparing serialized checkpoint-file bytes alone is not a numerical-state comparison. Preserve `None` versus zero gradients.

If inputs match but live training state does not, record the input repair as passing its scoped check and investigate the first differing state. Keep the failed comparison and its original limits. No hash tolerance change, new loss, altered augmentation policy or full 200-epoch pair is selected by this test plan.

## Small reviewable return

Publish or return a compact receipt containing observed results, with raw artifacts retained privately:

- Exact helper/adapter/source hashes and the repair diff.
- Current Python, Torch/CUDA, Ultralytics, Albumentations, albucore, NumPy/OpenCV versions and GPU model.
- Recipe/protocol and label-release identity, checkpoint hash, capture phase and actual processed-work counts.
- Captured process seed, before/after Compose markers, first-call reseeding count, and RNG-state/alias comparisons.
- Both trace payload hashes, compared record count, mismatch counts and first difference.
- Component-by-component training-state comparisons, actual update indices and first differing component.
- Separate conclusions for input continuity and training continuity. No recognition gain is inferred from either.

For the reported historical simulation, a redacted simulator or algorithm description plus the provenance of reset-event boundaries would permit stronger independent assessment. This is separate from validating the repair on current cassette inputs.

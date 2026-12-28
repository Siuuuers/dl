# R139 Colab pilot return

28 December 2026. This is a pilot-only return from the source-pinned notebook published in PR #216. Source commit `ecac5cb40ffa6524807f665dabad4ed68c555c91`; notebook revision `da345b2b379b11a208340dc2cbf1949cfc833825`.

## Executed scope

Both CPU and full-resolution GPU pilot pairs completed on the Colab runtime with Drive mounted. The native 200-pass recipe remained configured; each pilot stopped after one complete pass with validation and an epoch-one save. The optional full comparison was not enabled.

| Per arm | CPU reference | CPU candidate | GPU reference | GPU candidate |
| --- | ---: | ---: | ---: | ---: |
| Consumed images | 142 | 142 | 142 | 142 |
| Training batches | 36 | 36 | 36 | 36 |
| Optimizer updates | 13 | 13 | 13 | 13 |
| EMA validation forwards | 3 | 3 | 3 | 3 |
| Elapsed seconds | 42.42 | 40.30 | 56.87 | 56.08 |

The delivery receipt reports verified staging and both paired modes without errors. Independent comparison of the archived consumed traces confirms that, for each mode, all 141 common image and label tensor records match and exactly one declared slot changes from `old_000038` to `frame_0127`. The latter retains all 43 source rows and 76 marked corners in both modes, with ten unknown corner slots unchanged in count. All thirteen empty image slots remain represented. The GPU runtime is Tesla T4, Python 3.13.18, Torch 2.14.1+cu130, CUDA 13.0 and cuDNN 92400; peak CUDA allocated memory in each GPU pilot was 5,325,292,544 bytes.

The first-pass time extrapolation is 6.275 hours (about 6 h 17 min) for two 200-pass arms. It includes first-pass setup, validation and backups, so it is a planning estimate, not a guarantee.

## Evidence

- [Exact Colab diagnostics ZIP](baomai-training-real-r139-diagnostics.zip), 2,468,313 bytes, SHA-256 `158ac09f978e5dd7c512821fc85c9454d8af2ca457e48c76e6b7b114dc448076`.
- [Original delivery receipt](delivery.json). Independently downloaded from Drive, SHA-256 matches the receipt, and every ZIP member passes its CRC check. Includes four pilot receipts, traces, native logs, source hashes, staged labels, runtime estimate and epoch-backup receipts. No model weights, original photographs, full model bundle or recognition evaluation are included.

## Remaining decision

The Drive backup mechanism preserved epoch-one evidence; the released runner explicitly does not restore partial optimizer state or a completed arm lost with its VM. No 200-pass run, recognition comparison, or model promotion is claimed. Before a long resumable experiment, validate an exact fresh-process restart across an epoch boundary under the original recipe. Epoch one ends at global batch 35 with the last update at 34 and the next due at 41; preserve pending gradients and the optimizer cursor rather than flushing or resuming from native EMA weights alone. Compare transformed inputs and the subsequent slot substitution, live FP32 weights and gradients, full optimizer, scheduler, EMA, RNG and augmentation states, and committed trace positions against the uninterrupted pilot. Any new continuation implementation requires its own verified test and source identity.

The inference thresholds and references remain frozen. One seed and one repeated reviewed photograph on reused development material cannot establish generalization or an accuracy gain from pilot completion alone.

## Independent follow-up

The [independent audit](INDEPENDENT_AUDIT.md) verifies all four complete pilot traces, source/target identities and full-resolution retention. The [continuation review](continuation-review.md) reproduces the planned update budget and explains why exact partial-state resume is optional engineering, rather than a new gate for the already supported fresh full comparison. Original return files above are preserved. Neither audit is a new recognition result.

## Run the full comparison next

Use the [same pinned notebook](https://colab.research.google.com/github/Siuuuers/dl/blob/da345b2b379b11a208340dc2cbf1949cfc833825/notebooks/baomai_training_real_r139.ipynb). In section **4. Optional: run the complete fixed comparison**, enable `RUN_FULL_TRAINING`, then run that cell and section 5. If the original runtime is gone, enable the setting and run all cells in a fresh compatible GPU session so the existing gates repeat first. The full arms start fresh; pilot weights are not their initializers.

The complete successful delivery includes `baomai-training-real-r139-upload.zip` and a delivery record with recognition evaluation completed. Return the diagnostics too, including on failure. A pilot-only ZIP with `recognition_result: false` still does not answer the data-treatment hypothesis. No new notebook or additional approval round is required for this already authorized workflow.

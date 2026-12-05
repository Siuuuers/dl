# R124: recovered-run report and a seed-marker repair

**Completed follow-up, 6 December 2026:** the [R125 return review](research-recovery-return-next-methods-r125.md) records PR203's actual CPU continuation pass and independently audits its public aggregate receipt. The earlier preparation below is preserved. GPU continuity and recognition remain separate questions. The recommended next recognition work is descriptive scoring of existing final checkpoints, not another automatic long pair.

5 December 2026, Asia/Hong_Kong.

**Decision:** test the specific seed-marker restoration order on the actual cassette pipeline. The new PR202 report substantially narrows the hypothesis. A public integration adapter and guard-aware regression make the mechanism reviewable without publishing the private recovery export. The actual model continuation test and seed-47 recognition evaluation remain unexecuted here; the working development baseline remains **10 misses / 0 duplicates / 15 other extras**.

## 1. What changed in PR202

Commit [`ea46be0`](https://github.com/Siuuuers/dl/commit/ea46be0b8032034d705fa94b5edf0e8883d1a968) adds the [recovered-run audit note](evidence/training-continuation-r123/recovered-run-audit.md). It reports checks on private notebook/source/helper files, the original manifest, both traces, final receipts, a reset simulation and a synthetic test using the recovered R121 serializer. Those source files, raw receipts and simulation outputs are not included in the public delta. R124 independently reviews the note and public implementation; it does not claim to have repeated the private audit.

| Newly reported finding | Consequence for the investigation |
|---|---|
| The original manifest was 222,535 bytes; its five listed files passed their hashes | It exceeds the former strictly-below-128-KiB size limit and fits the repaired positive/at-most-8-MiB bound. The note reports a size-predicate-only repair; its actual diff remains private. |
| Both receipts contain exactly the frozen 463 update indices | The counter-reset hypothesis is excluded in the reported ledger. Numerical gradients, model, optimizer and EMA continuity still need their own comparison. |
| A reset simulation matches all 7,200 binary batch mismatch flags | This is detailed consistency with the reset hypothesis, beyond matching 1,050 aggregate differences. It is not original-pixel replay or 7,200 independent statistical trials. |
| The recovered serializer restores generator positions but omits the Compose seed marker | The native first-call guard can overwrite those restored positions by reseeding the transform tree. |
| Initializing the marker before restoring positions passed the author's synthetic test | There is a specific repair to validate on actual cassette inputs. The historical run does not retroactively become a valid paired comparison. |

The [public review receipt](evidence/training-recovery-r124/public-recovery-review.json) records the note's exact hash and separates its reported findings from independently reproducible arithmetic. Historical Albumentations/albucore versions, the original Colab traceback and a complete temporary-edit history remain unrecovered according to the note.

## 2. Why the marker can erase correctly restored random positions

The exact pinned Ultralytics wrapper checks whether the composition's stored `.seed` equals the current process's `torch.initial_seed()`. If they differ, it calls `set_random_seed` before invoking the transform [S1]. In the authenticated Albumentations 2.0.8 methods used by the public probe, that setter assigns the marker and creates new Python and NumPy generators recursively [S2].

Consequently, the following sequence can fail even though the serializer restores generator positions correctly: create a new composition with an unset marker, restore its saved generator positions, then call the native wrapper. The guard sees the marker mismatch and starts those streams again. The required order is to initialize the marker/tree first and restore saved positions afterward.

This is a different case from R123's positive RNG-only fixture. R123 initialized both trees with the same marker and required matching seed metadata in its graph schema. It did not test an unset marker passing through the native wrapper. The new [guard-aware regression](evidence/training-recovery-r124/seed-marker-probe/README.md) covers that boundary using the exact extracted native guard, authenticated seed/state methods and disclosed synthetic process-seed reader. It does not execute the private R121 serializer, image transforms or a model.

The regression retains negative controls for a missing marker and wrong restore order, and positive controls for a matching marker and marker-first restoration, including repeated calls and shared generators. Its output distinguishes source-confirmed mechanism behavior from historical attribution and from actual cassette-image continuity.

## 3. The repair adapter and its limits

The small [adapter](../../scripts/resume_augmentation_seed_r124.py) requires the CPU process initial seed captured with the checkpoint. Global Torch RNG restoration happens first. The adapter checks the live seed against the saved value, initializes Compose through its supported seed setter, calls the existing complete private-RNG restoration callback, and checks that process and marker identities still agree.

The seed reader is called before and after restoration; a callback that changes the process seed or overwrites the marker is rejected before another native wrapper invocation. The adapter does not guess that the process initial seed equals the trainer's nominal seed. `torch.initial_seed()` identifies the default CPU generator's initial seed, not its complete current state [S3]. Full generator-state and alias comparisons remain separate requirements.

The callback must restore every relevant generator and its original sharing relationships into the final reconstructed graph. No later callback may replace that graph or reseed it. The adapter is implemented and tested as a public integration component; it has not been wired into the unavailable private driver or certified on cassette pixels. Any restoration exception stops the continuation rather than allowing partly restored state into training.

## 4. The reported reset schedule explains a useful pattern

The note reports reference resets after epochs 1, 60, 110, 160 and 190, and candidate resets after 50, 80 and 110. Joining those reported boundaries to the unchanged public CSV gives the following [interval ledger](evidence/training-recovery-r124/reset-intervals.csv):

| Epoch interval | Latest reported reset: reference / candidate | Public unequal-batch count |
|---|---|---:|
| 1 | Initial / initial | 0 |
| 2–50 | 1 / initial | 352 |
| 51–60 | 1 / 50 | 57 |
| 61–80 | 60 / 50 | 129 |
| 81–110 | 60 / 80 | 227 |
| **111–160** | **110 / 110** | **0** |
| 161–190 | 160 / 110 | 218 |
| 191–200 | 190 / 110 | 67 |

Both arms reportedly reset after epoch 110; their reset ages then coincide until the reference's next reset after epoch 160. That is consistent with the entire fifty-epoch matching block identified in R122. Under the configured 142 presentations per epoch, presentation age before epoch `e` is `142 * (e - 1 - last_reset_epoch)`.

These are derived presentation ages, not measured generator states. Matching streams additionally require matching implementation, initialization and invocation/draw behavior. Unequal ages do not imply unequal pixels on every batch; epochs 19 and 55 have zero public mismatches despite unequal ages. The public note does not show whether the simulator's boundaries were extracted independently from event logs or refined against the flags. Preserve that uncertainty rather than treating the post-hoc fit as an independent prediction.

## 5. Next experiment and completion boundary

The [execution handoff](evidence/training-recovery-r124/next-run.md) uses the actual recovered code and assets where they are already held privately. Keep the configured 200-epoch recipe, original labels and a common epoch-1 checkpoint. Compare uninterrupted continuation with repaired restoration through epoch 2. A shared first epoch and these two second-epoch branches require 108 processed training batches, excluding setup/validation. A bounded original-helper negative control, if used, adds separately reported work.

The repaired path must avoid first-call reseeding and match all 72 consumed input records, including the common prefix and all supervision. Separately compare original-dtype live model/buffer state, pending gradients, optimizer, criterion counters/gains, scheduler and EMA. Epoch-2 update positions remain 41, 49, 58 and 68. Input equality alone does not establish those numerical-state properties.

A successful current-runtime test need not reconstruct unknown historical package versions; record its exact environment and bound its claim accordingly. If inputs match but another training component differs, retain the successful input result and investigate that component. No new architecture, augmentation removal, loss change, hash tolerance or long paired run is selected from this report.

The outcome of R124 is a narrower diagnosis, a tested integration component, a reproducible public guard-level experiment and a concrete private-runtime handoff. Recognition stays at its existing seed-46 result. The source-bound R100 Word manuscript remains historical; current thesis guides record the recovery and repair status.

## Primary sources

- **S1.** Ultralytics, [augmentation source at `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/data/augment.py), SHA-256 `802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3`. Exact wrapper guard used in the regression.
- **S2.** Albumentations 2.0.8, [composition.py](https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/core/composition.py) and [transforms_interface.py](https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/core/transforms_interface.py). Authenticated methods already retained in R123; this version is not asserted to be the historical Colab version.
- **S3.** PyTorch, [`torch.initial_seed`](https://docs.pytorch.org/docs/2.15/generated/torch.initial_seed.html), accessed 5 December 2026. Initial-seed identity is distinct from the current generator position.
- **S4.** Albumentations, [Reproducibility](https://albumentations.ai/docs/4-advanced-guides/reproducibility/), accessed 5 December 2026. Retain pipeline structure, invocation sequence and library-specific generator state; current APIs are not assumed available historically.

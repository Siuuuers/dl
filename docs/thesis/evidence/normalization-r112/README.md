# R112 evidence: stored versus fixed-batch normalization statistics

3 December 2026, Asia/Hong_Kong. **Completed.** The fixed six-forward experiment finds substantial but mixed normalization sensitivity. It does not establish a better detector, a historical training cause or a deployable batch-statistics policy. The accepted supplied-primary result remains **11 misses, 1 duplicate and 22 other unmatched outputs** under the R111 reference.

## Controlled contrast

The checkpoint, all learned parameters, source pixels and 32 R111 cohort rows remain fixed. The nine original images are grouped in stable order as four, four and one. Each batch receives one stored-statistics forward and one batch-statistics forward. All modules stay in evaluation mode. Only the 126 unfused BatchNorm layers' normalization operation changes, using the same affine parameters and epsilon. The batch-statistics implementation passes no running buffers to the functional operation and updates none.

The original no-eligible-geometry case remains in the cohort with no replacement anchor. The other 31 fixed anchors include all 10 eligible missed candidates, both suppression competitors, both duplicate survivors, 8 detected-partial controls and 9 complete controls. No new favorable candidate or image grouping is selected after seeing the response.

The [protocol](protocol.json) and [freeze](freeze.json) bind 46 source/input identities, the exact batch tensors, gate tolerances and budget. Preparation executes no model load or forward. An independent scientific review and root review precede the sole execution. The [runner](../../../../scripts/probe_normalization_r112.py) implements both preparation and execution. Its historical R111 helper is also hash-bound in the protocol.

## All eligible missed candidates

These are **the same fixed anchor IDs** before and after the normalization contrast. They are not rematched final detections. The score gate is strictly greater than 0.25, and reference-overlap eligibility requires IoU at least 0.50.

| Reference | Fixed anchor | Stored → batch score | Stored → batch reference IoU |
| --- | ---: | ---: | ---: |
| new_000008/R001 | 240 | 0.216269 → 0.208963 | 0.639764 → 0.648757 |
| new_000008/R007 | 14877 | 0.037443 → 0.006545 | 0.741742 → 0.751592 |
| new_000008/R033 | 8957 | 0.132410 → 0.128016 | 0.690998 → 0.736568 |
| new_000009/R057 | 10328 | 0.267134 → 0.293158 | 0.539398 → 0.614521 |
| new_000011/R055 | 9038 | 0.204949 → 0.173803 | 0.552112 → 0.560947 |
| new_000053/R022 | 242 | 0.000354 → 0.000384 | 0.697240 → 0.717922 |
| new_000058/R019 | 9207 | 0.114894 → 0.095650 | 0.841217 → 0.824627 |
| new_000058/R020 | 9687 | 0.182423 → 0.144270 | 0.510228 → 0.464750 |
| new_000086/R057 | 12383 | 0.259713 → 0.342581 | 0.541166 → 0.472489 |
| new_000087/R048 | 9209 | 0.238186 → 0.359839 | 0.884868 → 0.869501 |

Four selected scores rise and six fall. Of the eight previously score-gated probes, only image-87 R048 crosses upward through the cutoff. The image-58 R020 and image-86 R057 selected boxes lose geometric eligibility. Image-8 R007 also leaves the top-300 candidate pool. These interactions prevent interpreting score increases alone as recovered fronts.

The no-eligible-geometry image-88 R057 retains zero dense boxes with IoU at least 0.50. Its maximum dense overlap changes from **0.358516 to 0.341229**. No classifier anchor is substituted for it.

## Suppression and duplicate competitors

| Fixed pair | Stored logit margin | Batch logit margin | Interpretation limited to the measured pair |
| --- | ---: | ---: | --- |
| Image-9 R057, eligible A10328 minus suppressor A10168 | -0.156992 | -0.182429 | The eligible candidate remains lower scored |
| Image-86 R057, eligible A12383 minus suppressor A12384 | -0.064358 | 0.173289 | Ordering reverses, but A12383 loses reference-overlap eligibility |
| Image-89 R049, matched A9863 minus extra A9861 | 0.556142 | 0.909418 | The matched candidate's relative margin grows |

For the duplicate pair, the matched candidate's score falls from 0.461036 to 0.441454. The extra's score falls from 0.329088 to 0.241462, while its reference IoU falls from 0.510923 to 0.478299. These are two changes in the same fixed candidate, not proof that the complete output pipeline removes a duplicate without another loss.

No suppression, assignment, final matching or recognition-rate calculation is executed. Geometry changes along with scores. A favorable logit ordering cannot establish suppression survival or a correct final match.

## Controls and retained adverse outcomes

The already detected partial control **image-8 R036 drops from 0.281282 to 0.236479**, crossing below the cutoff while its fixed box remains geometrically eligible. This directly opposes the favorable cutoff crossing at the selected missed image-87 front.

The other seven partial controls remain above the cutoff and geometrically eligible. Five of eight partial-control scores fall. All nine complete-control anchors remain above the cutoff and geometrically eligible, although six of their scores fall. These are fixed-anchor descriptors. They do not establish preservation of every full-image detection or corner result. Full box coordinates, both corner positions and their confidences are retained for every measured probe.

Complete controls occupy classifier level 1, whereas most selected misses use level 0. Their aggregate contrast cannot isolate visibility. The batch-statistics contrast changes all BN layers together. Later-layer input moments therefore reflect earlier-layer changes and do not independently identify one causal layer.

## Execution and verification

The [execution record](execution.json), [runtime inventory](runtime.json) and [results](results.json) preserve the one completed run:

- One checkpoint load and exactly six model forwards, with three stored and three batch-statistics passes. Zero backwards, optimizer updates, EMA updates or new recognition evaluations.
- All 126 BN modules execute exactly once in every forward, with identical module-call mappings between modes.
- The complete forward/output loop takes 25.443 seconds, excluding preparation, imports and checkpoint loading. Peak process RSS is 1,123,954,688 bytes.
- Stored-statistics correspondence passes in all nine images. Maximum coordinate discrepancy is 0.000580 pixels and maximum probability discrepancy is 0.00002122, below the prospective bounds of 0.05 pixels and 0.0001. Score-gate masks, fixed-probe geometric eligibility and pool membership agree exactly. All nine complete top-300 orders also agree.
- Parameters and all persistent/nonpersistent buffers remain equal before restoration. Modes, parameter flags, head caches, RNG and temporary forward-method overrides are restored after every forward. No gradients are created. Checkpoint bytes remain unchanged.
- The six compressed array files total 16,859,329 bytes. Both modes' full 19,320-anchor decoded arrays, classifier logits and top-300 IDs remain available, along with every executed layer's running moments and separately reduced batch-input moments.

The observed moments use separate FP32 `torch.var_mean` reductions with biased variance. Their arithmetic need not be bit-identical to internal BatchNorm kernels. The fixed singleton image batch still has multiple spatial samples per channel. Neither fact makes these batches historical augmented training minibatches.

Each completed forward is retained before its next parity check. The run passes without a failed gate, a retry, a changed tolerance or a second grouping. The scientific decision remains to **avoid adopting this batch-statistics mode as an inference improvement**. Any future calibration candidate must use a separately defined TRAIN-only cohort and retain a complete paired recognition/corner evaluation.

The [independent saved-array review](independent-review.md) verifies all six raw hashes, all 32 cohort rows, 31 measured anchors, three fixed margins, every image's anchor-level descriptors and stored parity maxima without importing the production arithmetic helpers or loading a model. Independently computed IoUs and unpadded corners agree exactly. The largest score-versus-sigmoid difference is 8.074e-8. State-restoration conclusions are checked against consistent retained receipts, not claimed as a second observation of the original runtime. The [review script](../../../../scripts/review_normalization_r112.py) and [machine-readable review](independent-review.json) preserve this calculation.

## File map

| Files | Content |
| --- | --- |
| [protocol.json](protocol.json), [freeze.json](freeze.json) | Prospective fixed design, input identities and source binding |
| [execution.json](execution.json), [runtime.json](runtime.json), [results.json](results.json) | Actual work counters, environment, BN inventory and all selected results |
| [independent-review.md](independent-review.md), [independent-review.json](independent-review.json) | Separately implemented retained-array verification with no model call |
| `batch-1.json`, `batch-2.json`, `batch-3.json` | Full per-batch records, retained-array hashes, probes and pair margins |
| `batch-N-parity.json` | Stored-statistics gate results for each original image |
| `batch-N-stored-execution.json`, `batch-N-batch-execution.json` | Per-forward duration, state restoration, BN calls and array receipts |
| `batch-N-stored-arrays.npz`, `batch-N-batch-arrays.npz` | Full decoded/logit/pool arrays and BN moment arrays for that fixed mode |

## Optional reproduction

No new notebook is required for this completed CPU result. Use a separate empty output directory and the exact R111 assets and pinned runtime described in the [R111 reproduction record](../annotation-clarifications-r111/mechanism/reproduce.md). First copy this study's immutable `protocol.json` and `freeze.json` to the new output directory, then run the same hash-bound runner. Do not copy `execution.json` or overwrite this completed evidence.

```bash
python scripts/probe_normalization_r112.py run \
  --repo REPOSITORY_ROOT \
  --images ORIGINAL_PNG_DIRECTORY \
  --r104-work R104_WORK \
  --native-root PINNED_NATIVE_CHECKOUT \
  --output NEW_OUTPUT_DIRECTORY_WITH_PROTOCOL_AND_FREEZE
```

The input file hashes are path-independent. The runner verifies all frozen sources, batch tensor hashes and runtime versions before executing the declared plan.

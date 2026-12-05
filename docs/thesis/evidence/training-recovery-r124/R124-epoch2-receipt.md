# R124 bounded same-label continuation receipt

- **Input continuity: PASS.** 0 mismatches in 72 records, including 36 records from the shared prefix and 36 independently processed epoch-2 records. First mismatch: None. The JSON reports image identity/order, image tensors, labels per image, and complete consumed tensor mismatch counts.
- **Live training-state continuity: PASS.** **CPU RNG continuity: PASS.** Comparisons are exact original-dtype digests, not file-byte comparisons or numerical tolerances. First differing observed phase/component(s): None.
- **First epoch-2 native Albumentations call:** 0 reseeds uninterrupted and 0 repaired. Marker, process seed, private positions and alias digests matched before=True and after=True. Recovered process initial seed: 47.
- **Optimizer cadence:** {'continuous': [41, 49, 58, 68], 'repaired': [41, 49, 58, 68]}. At the epoch-1 boundary the pending-gradient tensor counts were {'continuous': 498, 'repaired': 498}.
- **Scope:** Actual R121 cassette model and original reference labels, pinned epoch-173 initializer, seed 47, resolution 1280, batch 4, workers 0, FP32, configured 200 epochs; stopped at epoch 2. 108 training batches for the comparison (excluding setup and validation). An initial instrumentation attempt processed 36 separate epoch-1 batches and stopped before capturing the fork; that attempt does not count toward the comparison. A new common checkpoint was captured in `on_fit_epoch_end` after epoch-1 validation and native saving. The repaired branch restored it in a fresh process. Same-label test only; no recognition comparison or historical T4 parity claim.
- **Runtime:** CPU (AMD EPYC 9V74), no CUDA/GPU/cuDNN; Python 3.12.16; Torch 2.10.0+cpu; Ultralytics 8.4.182; Albumentations 2.0.8; albucore 0.0.24; NumPy 2.4.6; OpenCV 5.0.0 (5.0.0.93). Historical augmentation package versions remain unknown.

**Supplemental native-wrapper control (one cassette image, no model):** The legacy helper caused the first call to reseed once and moved the private RNG to a different position. The repaired helper did not reseed and matched the uninterrupted RNG position. All three produced the same pixels on this first call. See `native-wrapper-compat.json`.

## State checks

11 checks: epoch-1 boundary; first epoch-2 pre-forward; before/after each epoch-2 update; epoch-2 boundary after validation/save.

| Component | Exact comparison |
|---|---|
| Accumulation size | 11/11 equal |
| Compose seed marker | 11/11 equal |
| Criterion updates, gains and settings | 11/11 equal |
| EMA update count | 11/11 equal |
| EMA tensors | 11/11 equal |
| Count of non-None gradients | 11/11 equal |
| Pending gradients (including None vs zero) | 11/11 equal |
| Model buffers | 11/11 equal |
| Model parameters | 11/11 equal |
| Optimizer | 11/11 equal |
| Optimizer update cursor | 11/11 equal |
| Torch process initial seed | 11/11 equal |
| Generator sharing relationships | 11/11 equal |
| Transform-local RNG positions | 11/11 equal |
| CUDA RNG (not exercised on CPU) | N/A (CPU) |
| Train/validation loader RNG | 11/11 equal |
| Global NumPy RNG | 11/11 equal |
| Global Python RNG | 11/11 equal |
| Global Torch CPU RNG | 11/11 equal |
| Grad scaler | 11/11 equal |
| Scheduler | 11/11 equal |

## Provenance

- Baseline source: `5b321bace510f3602e038eaf0d0717edac125ded`. Adapter: [PR #203](https://github.com/Siuuuers/dl/pull/203) at `865c528906efda08d80e20de482e9beb5e39a793`. Original helper and older run artifacts were not edited.
- The repaired helper restores process RNGs, reads the checkpoint's CPU initial seed from its saved Torch state without drawing from the process stream, initializes Compose, reacquires generator objects, and then restores their saved positions. The separate historical manifest-size repair is reused. The attached diff is only the new seed-marker change.
- Common epoch-1 checkpoint SHA-256: `33a7880277cbb880b5bb1defa451b46f7244e60cfb04cbe25b1c08b3ce48141f`.
- Frozen staging and label inventory SHA-256: `cd5818a95c026df25c04cee202dcff16e242baa1468d9d30233079fde295792c`, `4b203054b5fd089195a14919e10e7fd1e6ba55a3f34e8eadd7dad3ecb8e38573`.
- Consumed-batches trace SHA-256: uninterrupted `ad80c30646b71c4dd68efef0543b17ce411659a58656cf2e28637d1538d0ad0a`, repaired `ad80c30646b71c4dd68efef0543b17ce411659a58656cf2e28637d1538d0ad0a`.

- adapter_PR203: `71a03c1936c30ffea6bed59ce2cfb3312156da3b650de005c08da283becc064d`
- harness: `2ae5a8c0a1812796e98fde04b5aa2d70eb1305e22940012bbbf3a34aabf362f5`
- historical_manifest_repair: `27a2377bc7084d8dce0691791ba1cb3dfef37248757d217dbc7c3857e6335e35`
- instrumented_driver: `fe41285bb89a7e1fb12c28b9ddc54bfcef03f9e65eb6a47a6fa8be47bfa72c9e`
- native_wrapper_control: `0a867a21ed5960361aea91f07d23b592a446a8b583ffcfd1fe5320c1d942bfaf`
- original_recovery_helper: `540daca9caa6e76dc90a7accc8024eb19a09b92c0ffca0309e3bec28678078cf`
- original_training_driver: `e45a79fc61717bd5ca7dcd3998f3b78d702b782fbd52ff44fde6925a450a914c`
- repair_diff: `159a5b83489947cba3e63b8e90b506abf686464c535acc2b6ed9478985db6d75`
- repaired_helper: `35bfbad05b080c0880d84a6394b0bee95e72e2192444a5bb84a94685e617493e`

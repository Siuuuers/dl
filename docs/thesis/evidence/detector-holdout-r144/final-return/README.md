# R144 final detector-heldout proposal census
Verified completed run, 30 December 2026. Source `6c516f8d670c0a94d3bbb103df895c6bdfe50e10`; notebook `9aa50bbfd8d6424b44f20776a2a9c485268c4755`. This is a privacy-reviewed aggregate derivative of the exact native archives, not the full raw replay bundle.

## Execution
- NVIDIA L4 High-RAM, both CPU/GPU pilots and exact FP32 continuation proof passed (1→2 and 3→4). Original fixed seed-47 recipe, no source changes.
- 200/200 passes, 22,600 image presentations (2,000 empty), 5,800 training forwards, 373 optimizer updates, zero native validation forwards; independent 1,194-check audit passed. Final fixed pass-200 EMA checkpoint SHA256 `0cfddbd2ea6b75388875894ca74c28163521929c0fe773ed1a94d95f41ca74df`.
- After repeated disconnects, exact pass 56 was recovered after a fail-closed pass-57 backup validation; original training then finished without changing the code or recipe. Final receipt identifies the restore.
- CPU original-view FP32 unfused export completed 30 forwards for both heads; no annotation reads, zero updates, model state unchanged.

## C30 descriptive results
| Measure | Count |
| --- | ---: |
| Photographs / annotated fronts | 30 / 910 |
| Primary matched / missed (FN) | 831 / 79 |
| Primary total extras (FP) | 49 (4 duplicates, 45 other) |
| Accepted alternate proposals | 945 |
| Primary conflicts / eligible residuals | 857 / 88 |
| Unambiguous useful proposals / distinct recoverable references | 52 / 52 |
| Photographs with useful proposals | 6 |
| Unambiguous negatives / negative photographs | 33 / 14 |
| Ambiguous owner proposals | 3 |
| Lost previously matched references (isolated additions) | 0 |
| Complete corner pairs within 5 px / eligible | 646 / 772 |

Each useful addition is an isolated counterfactual, not an implemented combined policy. The gate is `minimal_photo_support_only`. Six positive photographs support further feasibility investigation, not statistical adequacy, nor automatic helper fitting or cross-fit. F113 and C30 share recordings; no independent-recording generalization, causal exposure inference, DEV score, threshold tuning, or model promotion is claimed. Report FN and total FP together.

## Evidence
The full private archive and native diagnostics remain in Drive. The exact diagnostic ZIP was downloaded and all 89 inventory-entry byte counts and SHA-256 hashes independently verified; the full ZIP's native readback verified all member hashes and its whole-file SHA-256 and inventory sizes were rechecked on mounted Drive. This compact ZIP contains a derived receipt, source hashes, and hashes of the private original files; no weights, raw arrays, per-photo identities, labels, predictions, consumed-batch records or private Drive URLs. It does not itself contain replayable per-photo evidence; that remains in the private native archives.

Compact ZIP SHA256: `379bbc868bc307860ac6f75b5cc2264a7baaafaa3fb8e95609f9992701827d30`.

# R139 exact-continuation final return

Both seed-47 arms completed 200 epochs (7,200 batches, 28,400 image slots, 463 optimizer updates each). The candidate replaced one of 142 slots per epoch with the same reviewed additional photo; the reference used the existing 142-image set and both shared a fixed order. The native CPU, GPU and train pairing checks and frozen evaluation all passed. Separate exact-continuation proof on Tesla T4 shows zero same-role input mismatches at boundaries 1 and 3. The native deliverer's partial optimizer resume flag remains false; the overlay is separately verified.

## Frozen development evaluation (20 images per model, 40 total FP32 forwards, 666 fronts)

| Head | Misses reference → candidate | Extras (duplicates included) | Duplicates | Both corners ≤5 px / 583 |
|---|---:|---:|---:|---:|
| One-to-one (primary) | 10 → 12 | 19 → 14 | 1 → 0 | 564 → 569 |
| One-to-many | 5 → 5 | 26 → 27 | 0 → 1 | 563 → 570 |

R116 primary and R111 alternate annotations have identical aggregates on the same predictions; not independent replication. The primary head trades two net additional misses for five fewer extras and five additional complete-pair successes; it is not an unqualified improvement. One-to-many misses are unchanged, extras increase by one. No model promotion, threshold tuning or generalization claim. Data remain reused development material. The candidate photo has 33 two-known-corner and ten one-known-corner fronts, zero zero-known fronts.

The verified native diagnostics and weight-return bundles remain private in Drive. This compact public derivative preserves measurements, training curves, integrity receipts and exact continuation proof without publishing original images, staged labels, raw prediction arrays, full batch traces or weights. See `verification-receipt.json` for provenance and verification scope.

Public derivative ZIP SHA-256: `b5d50cb9cf71276a7313c23fe61803c9e224c1dbc6b2f30b6928dc4f6cc0704a`.

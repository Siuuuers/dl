# Recovered R121 Colab run: offline audit

This follow-up to #200 and #201 records checks on the private R121 recovery evidence. It does not change the prepared same-arm experiment, certify the seed-47 comparison, or report new recognition results.

## What the export verified

- The saved Colab notebook, executed source revision `5b321bace510f3602e038eaf0d0717edac125ded`, full diff from `f53abf0`, training/checkpoint modules, and the separately supplied continuation helpers are preserved. Both core module hashes match the epoch-1 repair receipt. The three continuation files match their SHA-256 pins in the exported notebook.
- The original rejected reference archive matched the repair receipt's SHA-256. Its unmodified manifest is **222,535 bytes**, and the five files listed in that manifest passed their SHA-256 checks. The exact original validator re-emitted `RuntimeError: Checkpoint manifest too large` in an offline replay. The repaired validator accepted the same archive. The repair changes only the size predicate, from strictly below 128 KiB to positive and at most 8 MiB; the patched function matches the repair receipt's hash. The original Colab traceback was not recovered.
- Both original traces and final receipts matched their backup manifest hashes. Both receipts list **exactly the same 463 zero-based optimizer-update indices as the frozen protocol**, not just the same total. This rules out the hypothesized index reset in the recorded ledger. It does not verify numerical equality of the pending gradients or model/optimizer/EMA tensors.
- The original trace comparison and a reset simulation agreed on the mismatch flag of **each of the 7,200 batches**, including all 1,050 mismatches and the first at index 52. The simulation resets the reference augmentation streams after epochs 1, 60, 110, 160 and 190, and the candidate streams after 50, 80 and 110. This is a match to binary flags, not a replay of the original pixels. The first difference occurs after the epoch-1 same-T4 restore, before replacement-runtime recovery.

## Failure mechanism and the remaining test

In the recovered implementation, the RNG serializer restores transform generator positions but not the Compose seed marker. The native wrapper can reseed the transform tree on its first invocation if the marker differs from the process seed. A synthetic Compose test using the actual R121 RNG serializer reproduced that reset. Initializing the marker **before** restoring the generator states made the next Python and NumPy draws match the uninterrupted control. This supports a specific failure mechanism; the fix has not been validated on the actual cassette inputs.

Keep the short same-arm test in the [protocol](protocol.json): retain the 200-epoch schedule, compare uninterrupted and restored paths through epoch 2, and check the pre-forward image tensors and the pending gradient, live model, optimizer, criterion and EMA states separately. Epoch 110 is an optional additional boundary if steady-state coverage is needed. Do not treat the historical seed-47 runs as a valid label-only comparison.

The original Colab traceback, a complete history of temporary Colab edits, and historical Albumentations/albucore versions were not recovered. The export stays private. No raw traces, weights, private links or notebook files are published by this update. The public diagnostic ZIP in #200 remains unchanged.

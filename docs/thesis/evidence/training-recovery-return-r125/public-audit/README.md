# R125 public CPU receipt audit

The exact 7,472-byte PR203 archive passes its pinned SHA-256, four-member
inventory, member hashes and CRC checks. Its Markdown copy matches the separate
repository receipt. The published adapter and included repair diff match the
receipt's hashes, and the reported recipe/initializer match frozen R121.

This is a public-receipt consistency audit. It does not independently repeat the
private training experiment. The archive contains aggregate JSON, Markdown, a
repair diff and a one-image native-wrapper control. It contains no original
input traces, per-phase numerical state-digest records, complete harness/helper
or checkpoint.

The producer reports 72 matching input records: 36 shared prefix records and
36 independently processed epoch-2 pairs. The comparison used 108 training
batches. A separate unsuccessful instrumentation attempt used another 36,
making 144 known training batches overall; setup and validation are excluded.
The 11-phase equality matrix and update indices 41, 49, 58 and 68 are internally
consistent. They remain reported execution results, rather than raw comparisons
reproduced by this auditor.

The runtime is CPU-only. CUDA fields marked true in the JSON represent equal
unexercised CPU placeholders; the Markdown correctly marks CUDA N/A. AMP is
disabled. No GPU, historical T4 or full-training parity follows from this receipt.

The separate native-wrapper control uses process seed 530102781, while training
uses seed 47. It reports one legacy first-call reseed and divergent private RNG
positions. All three first-call pixel hashes are identical. The repaired path
matches the uninterrupted private RNG; this is not a legacy training comparison.

The included diff reacquires generator objects inside the restoration callback
after initializing Compose. The public adapter calls its setter before that
callback. The private base helper is absent, so the patch is inspected without
applying it or authenticating the repaired full helper.

Reproduce the public audit using only Python's standard library:

    python scripts/audit_training_recovery_return_r125.py

Check all retained outputs without changing files:

    python scripts/audit_training_recovery_return_r125.py --check

The report includes bounded malformed-input checks. These are software fixtures,
not new image, model, CUDA or training experiments. The original handoff is read
without modification.

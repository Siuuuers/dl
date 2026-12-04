# Actual paired CPU prefix evidence

Both reduced-resolution CPU prefixes completed at source commit `f53abf01aa9e5576f658cd9d859f674e9fa54455`, using profile `r121-seed47`. The source was clean when each gated command and final pair verification ran.

- [validation-summary.json](validation-summary.json): complete runtime, census, execution counters, initial-state equality and pairing result.
- [manifest.json](manifest.json): SHA-256 and size for every producer-delivered receipt, trace and log. This explanatory README is added separately and is not a producer-manifest member.
- [Control receipt](reference/receipt.json) and [candidate receipt](candidate/receipt.json): full source/runtime/loader and actual update checks.
- [Control consumed batches](reference/consumed-batches.jsonl) and [candidate consumed batches](candidate/consumed-batches.jsonl): two complete input descriptions per arm. Their file hashes agree exactly.
- [Control settings](reference/fit/args.yaml) and [candidate settings](candidate/fit/args.yaml): actual native resolved configurations.
- [Successful source gate](logs/source-check-success.log), [preparation](logs/prepare.log), [control execution](logs/reference.log), [candidate execution](logs/candidate.log) and [paired verification](logs/pair-verification.log): full command output.
- [Initial source-gate failure](logs/source-check-initial-failure.log): omitted tracked files in the recovered sparse checkout, before preparation or model work. Materializing the existing prescribed paths resolved this without changing source or checks.

Each arm completes **two minibatches, four image presentations and two optimizer updates** at input size 320 and batch 2. Both begin at the same state hash and consume the same four photographs with identical augmented pixels and unaffected labels. Neither amended TRAIN image occurs in this prefix. Native loader verification covers all 142 TRAIN and 20 validation images per arm, with 3999/3998 TRAIN fronts and the unchanged 664-front monitor. Offline R111/R116 references each remain 666 fronts; they are distinct from that native monitor.

The CPU runtime and notebook runtime are not asserted identical. The local check uses Pillow 11.3.0; notebook setup pins Pillow 13.0.0 and repeats its checks. The full 1280-input, batch-4 GPU prefix and 200-epoch pair remain pending. These disposable CPU updates provide no recognition result or evidence that the label treatment improves learning.

The exact prefix checkpoints and staged images are retained in the execution workspace but are not duplicated here. No prefix weights initialize the measured arms. The [parent validation note](../validation.md) describes the notebook pin, saved-output replays and full interpretation.

# R122 public return audit

The exact 2,282-byte PR200 ZIP passes its pinned SHA-256, three-member inventory,
CRC and public JSON/CSV consistency checks. This is an audit of a diagnostic
summary. The underlying training and raw trace checks remain unverified here.

The 200 CSV rows contain 36 batches each: 7,200 batches, 1,050 reported image
tensor hash mismatches (14.5833%), and 1,001 mismatches with neither edited image.
There are 147 epochs with a mismatch. All contiguous zero and positive intervals
are retained in epoch-runs.csv.

The blocks 1–110, 111–160 and 161–200 contain 765, 0 and 285 mismatches. These
blocks were chosen after observing the data. They do not identify a transform,
restart, runtime or label mechanism. Hash inequality does not measure the size
of the pixel change.

The reported first difference is epoch 2, global batch 52 (zero-based), which
corresponds to epoch-local index 16. Only the epoch can be cross-checked against
the public CSV. The exact batch and the README's before-first-resume chronology
need the original trace records and resume boundaries.

The reported execution source is 5b321bace510f3602e038eaf0d0717edac125ded.
The planned notebook pins f53abf01aa9e5576f658cd9d859f674e9fa54455.
This offline script does not authenticate either execution or query GitHub.
Any supplied lookup observations are separately attributed in summary.json.
Do not assume the source was unchanged or assign the pixel divergence to this
provenance discrepancy.

The archive omits original consumed traces, backup manifests, per-arm receipts,
recovery source and chronology, weights and recognition predictions. The claims
of 200 completed epochs, 463 updates, identical order and tensor shape/dtype,
and backup-manifest hash agreement are recorded as reported claims. The script
does not independently reproduce them. No R111/R116 recognition counts are
supplied, and this return is not a verified label-only comparison.

Reproduce from the repository root with Python's standard library:

    python scripts/audit_training_pair_return_r122.py --self-test

Use --source-observations PATH to include externally supplied lookup metadata.
The optional fixture checks use malformed software inputs, not model experiments.
No model loads, forward calls, optimizer updates or network calls are performed.
The original PR200 handoff is read without modification.

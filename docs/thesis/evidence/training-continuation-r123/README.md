# R123 evidence: continuation diagnosis and corrected chronology

5 December 2026, Asia/Hong_Kong.

The first seed-47 image mismatch is now reported **after the reference's same-T4 epoch-1 restore**, before the later replacement-runtime restore. PR200 corrected its README and preserved the original ZIP. The actual executed checkpoint/restore source and original traces are still needed. R123 adds no model training or recognition evaluation.

## Completed investigations and tools

- [Chronology receipt](chronology.json): attributed user report and exact public README correction; no independent original event log.
- [Schedule boundary audit](boundary-audit/README.md): prepared 200-epoch update schedule, pending epoch-1 accumulation, and the counterexample where a reset changes update indices while preserving the total 463. Source-derived, no numerical model or gradient execution.
- [Generator-state probe](rng-probe/README.md): authenticated official seed/state methods in a fixed synthetic tree. Tests stream continuation and generator sharing; no image pipeline or historical-runtime execution.
- [Recovery collector](recovery-collector/README.md): package explicit source/helper files, traces and receipts without weights, discovery or uploading.
- [Same-arm input checker validation](input-checker-validation.json): eight synthetic cases. Unlike the R122 treatment comparator, this checker permits no supervision changes, even on the two amended images.
- [Prepared interruption protocol](protocol.json): one unchanged reference arm, original configured 200-epoch schedule, stop after two complete epochs. This model experiment has not run.
- [Research and primary references](../../research-training-continuation-r123.md).

## Compare same-arm input traces

Use complete traces including the matching epoch-1 prefix. Paths below are explicit examples; use the recovered or newly measured records.

```bash
python scripts/audit_input_continuation_r123.py \
  --continuous-trace /path/continuous/consumed-batches.jsonl \
  --resumed-trace /path/resumed/consumed-batches.jsonl \
  --expected-epochs 2 --batches-per-epoch 36 --restart-after-epoch 1 \
  --output /path/fresh-input-continuation.json
```

The checker also accepts `.jsonl.gz`. It requires all 72 rows per trace, rejects truncated length comparisons and reports any differences before or after the caller-declared restore boundary. It compares logged descriptors, not image arrays. Matching input descriptors do not certify model, optimizer, accumulated-gradient, criterion, EMA or RNG state. The protocol requires those separately.

## Next required records

Recover both original consumed traces, their receipts/progress and backup manifests; the executed training script and continuation helpers; the source diff from `f53abf0` to `5b321ba` plus later working-tree edits; the validator's rejection and before/after repair; and the segment chronology. Retain historical package versions and effective transform representations where recorded. A current package inventory cannot establish an earlier environment.

The collector preserves only explicitly supplied file bytes. Its generated manifest hashes identify that export; they do not authenticate historical execution. No originals are altered or automatically published. The public diagnostic archive remains SHA-256 `598cf72a739e3cdd3fbe46638b82f0cb67d9d47ea4699a2cdb84b625f92e62eb`.

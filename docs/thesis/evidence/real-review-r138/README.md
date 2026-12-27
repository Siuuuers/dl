# R138 real-front review evidence

27 December 2026, Asia/Hong_Kong.

The six frozen R137 photographs now have a complete first review of all 251 source rows. Working files retain 247 rows, including unresolved proposals; 126 retained rows change and 4 source rows are removed. Known corner assertions change 437→432. These are assistant-reviewed proposals with independent spot checks, not human-adjudicated ground truth or recognition measurements.

**One complete candidate:** `frame_0127`, 43 fronts: 33 two-known and 10 one-known. **Five whole-photo holds:** `frame_0005`, `frame_0179`, `frame_0226`, `frame_0263`, `frame_0363`. No photograph is TRAIN admitted. A held file must not be admitted by dropping its unresolved occupied rows.

- `authenticated-inputs.json`: actual original JPEG/TXT byte hashes, byte counts and source commits.
- `decisions.json`: frozen original-pixel review operations and reasons for every source row.
- `review-ledger.json`: exact before/after label text, source/output row mapping, per-photo status and holds.
- `summary.json`: working-copy counts and complete-candidate yield.
- `source-labels/`: six byte-identical upstream source proposals.
- `candidate-labels/`: six unassigned working files, including provisional fields in held photographs.
- `adjudications.json`: material second-review decisions, including the resolved0127 mapping and reinstated0179 hold.
- `independent-audit.json`: independent source/operation replay, geometry and count checks.
- `docs-review.json`: separate narrative/count and prospective-budget review.
- `training-feasibility.json`: source-only native-runner audit and implementation boundary; no native execution.
- `delivery.json`: standalone HTML/ZIP hashes and structural verification scope.

The [thesis note](../../research-reviewed-fronts-r138.md) explains the corrections, actual yield, remaining ownership questions and proposed controlled data comparison. Current TRAIN/DEV labels, detector, helper and application defaults remain unchanged.

Rebuild from the exact upstream JPEG/TXT originals bound in the R137 queue:

```sh
python scripts/prepare_real_review_r138.py --originals /path/to/originals
python scripts/audit_real_review_r138.py --originals /path/to/originals --output-dir /path/to/audit
python scripts/render_real_review_r138.py --images /path/to/originals --output /path/to/cassette-review-r138.html --zip /path/to/cassette-review-r138-editable.zip
```

The report embeds original JPEG bytes once and draws exact coordinate overlays. Its ZIP includes the existing desktop editor and unassigned `images/review` / `labels/review` working folders. Saving an edit does not resolve a hold, update the frozen manifest, or assign a training split. No new annotation framework is introduced.

The software audit is distinct from semantic qualification. The review is not blinded human repeatability, and numerical boundary uncertainty is nominal. Browser rendering and native training-loader execution are not included in the completed checks.

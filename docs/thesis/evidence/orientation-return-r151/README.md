# R151 evidence — completed orientation return and saved-output diagnosis

The R150 L4 pair is complete. The fixed candidate gives **47 misses /
117 total extras**, versus **93 / 66** for its contemporary reference.
It fails joint improvement and is not promoted. Read the
[research note](../../research-orientation-return-r151.md) for the complete
interpretation and separate historical R144 comparison.

## Evidence index

| File | Purpose |
|---|---|
| [protocol.json](protocol.json) | Post hoc diagnostic frozen before private-array inspection, after public aggregate results were known |
| [results.json](results.json) | All fixed arm/head/subgroup results, support stages, extras, identity transitions and paired corner summaries |
| [return-audit.json](return-audit.json) | Independent archive, source, training/proof trace and numeric-decoder authentication |
| [independent-audit.md](independent-audit.md) | Scope and limits of that audit, including omitted raw optimization tensors |
| [semantic-review.md](semantic-review.md) | Independent source review and exhaustive 4,096-graph maximum-matching check |
| [software-validation.json](software-validation.json) | Four focused tests, exact replay checks and preserved JSON-comparison correction |
| [r151-results.png](r151-results.png) | Primary miss-stage and extra-class comparison from public results |

The returned [R150 receipt](../orientation-training-r150/colab-result-receipt.json),
[original protocol](../orientation-training-r150/protocol.json) and
[source-pinned notebook release](../orientation-training-r150/notebook-release.json)
are retained separately. This completed analysis requires no new notebook.

## Main findings

The dominant photograph changes from 58 misses / 2 extras to 3 / 4. The
other 29 change from 35 / 64 to 44 / 113. Primary identity turnover is
65 gained fronts and 19 lost, not a loss-free recovery of 46 fronts.

| Primary missed-reference support stage | Reference | Candidate |
|---|---:|---:|
| No adequate raw box | 0 | 2 |
| Confidence gate | 90 | 41 |
| Top-300 / native selection | 0 | 0 |
| Postclip suppression | 3 | 4 |
| Final ownership | 0 | 0 |
| Total | 93 | 47 |

Primary zero-overlap extras increase from 39 to 82, positive-overlap extras
below matching IoU from 25 to 34, and duplicates decrease from two to one.
Invalid geometry is zero in both primary arms. Counts in every image, arm,
head and subgroup reconcile with the unchanged scorer. Zero overlap is
relative to the annotations and does not establish physical background.

On the same 1,501 commonly available primary endpoints, mean error changes
2.342→2.758 px and p95 5.395→6.804 px. The mean paired change is +0.416 px,
with 611 endpoints improving and 890 worsening. Availability and coordinate
accuracy remain separate. Five pixels is diagnostic only.

## Reproduction with private inputs

Keep the returned archive, extraction and private identity ledger outside
Git. The exact diagnostic ZIP is 102,406,090 bytes with SHA256
`100f2ffad7b3dbe6b2b4828e534c12157db9cb0ce226bf487ecc044fa8d11142`.
It contains 144 members, of which 143 are covered by its bound inventory.
It deliberately omits original images, labels and raw optimization/model
tensors. The original label capsule is
`docs/thesis/evidence/detector-holdout-r144/inputs.zip`, with SHA256
`2eaa60c5cab5b1718381fc95e7fd59eaac08545c55fc73a9a0ddb3c6f3ef3693`.
Extract it into a private directory containing its `labels/` subdirectory.

From the repository root, using existing local paths:

```bash
python -B scripts/audit_orientation_return_r151.py \
  --archive "$R151_ARCHIVE" \
  --repo "$R151_REPO" \
  --output "$R151_PRIVATE/return-audit.json"

python -B scripts/analyze_orientation_return_r151.py \
  --archive "$R151_ARCHIVE" \
  --return-dir "$R151_EXTRACTED" \
  --labels-root "$R151_LABEL_CAPSULE" \
  --public "$R151_PRIVATE/results.json" \
  --private "$R151_PRIVATE/private-results.json.gz"

python -B -m unittest discover -s tests -p 'test_orientation_return_r151.py'
python -B scripts/plot_orientation_return_r151.py
```

The auditor safely extracts into a temporary directory by default and
removes it when the audit exits. `R151_EXTRACTED` must therefore name a
separately prepared extraction of the authenticated archive.
`--extracted` can point to an existing extraction for independent byte
comparison. The numerical analyzer accepts the original ZIP and its
separate extraction, verifies every member, authenticates the thirty C30
label files and reproduces the existing scores before emitting diagnostics.
The example writes aggregate results to a fresh private output for review.
Existing artifacts are immutable and are preserved on a byte mismatch.
Another Python/NumPy version may reproduce the numerical results while
changing recorded runtime metadata. Do not overwrite the committed result
to hide that difference. Use `--help` for all output arguments.

The analysis uses NumPy and standard Python, without importing a model or
image runtime. Its recorded environment is Python 3.12.16 and NumPy 2.3.5.
The optional figure uses Matplotlib. The recorded Colab export environment
is separately retained in the audit and is not replaced by this CPU
analysis environment.

## Verification boundaries

The numerical analysis exactly replays 120 photograph/arm/head snapshots,
including reference ownership and ordered endpoint errors. It verifies
26,164 mapped rows from the full arrays against saved records and checks
182,429 retained scalar IoUs against the original scorer. The two head box
formats, FP32 unpadding and clipping remain explicit. There are zero model
loads, detector forwards, training updates or image decodes in this phase.

The independent return audit verifies the recorded 35-pass training
trajectories, actual nuisance/source pairings, full-resolution consumed
target retention and restart component digests/traces. It does not load
the omitted optimization state tensors or rerun GPU training. Its
`full_scorer_replay_performed_by_this_audit` remains false because the
separate numerical analyzer supplies that replay.

A maximum reference–anchor matching is a reference-aware capacity bound.
It is not a selected inference output. Known reference identities can be
joined across models, while model-specific prediction anchors cannot be
assumed to have shared physical ownership. Per-photo private ledgers,
source identities, boxes and points remain outside the public repository.

All C30 photographs are retained and remain reused, related-footage
development evidence. No independent-recording confirmation, new
threshold, review-output group, label release or model promotion follows.

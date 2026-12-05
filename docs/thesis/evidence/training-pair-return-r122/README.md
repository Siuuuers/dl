# R122 evidence: audit of the seed-47 diagnostic return

5 December 2026, Asia/Hong_Kong.

**Later chronology correction:** [R123](../../research-training-continuation-r123.md) records the same-T4 epoch-1 restore before the first mismatch. The later replacement-runtime restore occurred afterward. The original ZIP and generated public-audit files retain the original supplied wording as historical evidence; their chronology fields are superseded by this correction.

**Public archive and aggregate arithmetic verified; original traces and executed source still needed.** PR200 reports completed training in both arms, but its image-pairing check failed and recognition evaluation did not run. This package does not claim a second verified label-only comparison or new detection results.

## Completed work

- [Public archive audit](public-audit/README.md): exact ZIP/hash/membership checks, all 200 CSV rows, aggregate consistency, all matching and differing epoch runs, sixteen malformed-input checks, and a manifest. The original PR200 files are unchanged.
- [Source lookup](source-lookup.json): observed public GitHub API results for the reported and planned execution revisions. These observations are separate from the offline auditor.
- [Figure](figures/epoch-input-mismatches-r122.png) and [SVG](figures/epoch-input-mismatches-r122.svg): all 200 reported per-epoch counts. The fifty-epoch matching block is descriptive and selected after review. [Figure hashes](figures/manifest.json).
- [Original-trace auditor validation](trace-auditor-validation.json): seven synthetic checks and compatibility with the existing R121 two-batch CPU-prefix traces. No full PR200 trace replay occurred.
- [Research interpretation and primary sources](../../research-training-pair-return-r122.md).

The public CSV reproduces **1050/7200 unequal batch image hashes**, including 1001 without either edited TRAIN image. Epochs 111–160 contain zero differences across 1800 batches, between 765 earlier and 285 later differences. It provides no per-image pixel arrays, transform states, numerical difference sizes or recognition outcomes.

## Reproduce the public audit and figure

From the repository root:

```bash
python scripts/audit_training_pair_return_r122.py --self-test \
  --source-observations docs/thesis/evidence/training-pair-return-r122/source-lookup.json
python scripts/plot_training_pair_return_r122.py
```

The first command uses only the standard library. The plot uses Matplotlib. Neither loads a model, trains, evaluates recognition or contacts a service. Lookup observations are attributed to the separately documented API checks, not to the offline script.

## Audit the original traces when recovered

```bash
python scripts/audit_training_trace_pair_r122.py \
  --reference-trace /path/to/reference/consumed-batches.jsonl \
  --candidate-trace /path/to/candidate/consumed-batches.jsonl \
  --reported-zip docs/thesis/evidence/training-seed-r121/colab-diagnostic/r121-seed47-colab-diagnostic.zip \
  --output /path/to/fresh-trace-review.json
```

Gzip-compressed JSONL is accepted with a `.gz` suffix. The auditor records both carrier and uncompressed payload hashes. With `--reported-zip`, both payload hashes must equal the originally published trace hashes. Default length is 200 epochs times 36 batches. Unequal lengths and malformed indices are rejected; `zip()` cannot silently discard unmatched rows. Every unauthorized difference is retained. Allowed changes to the two corrected labels never excuse different image pixels.

The output compares producer-recorded descriptors. It does not independently establish what a GPU consumed, authenticate source, validate a backup manifest, inspect weights or produce accuracy results. Receipts, backup manifests and actual execution/continuation source remain separate required evidence. A result for a short prefix must use explicit audit-budget options and does not certify the full training protocol.

## Useful missing files

The first diagnostic needs both original traces; per-arm receipts/progress and backup manifests; actual execution scripts or source diff for `5b321bace510f3602e038eaf0d0717edac125ded`; and runtime/continuation chronology. Recorded Albumentations/albucore versions and effective transform descriptions would narrow the first inspection. Weights and original images are not needed for this descriptor audit. Saved images/arrays become useful for the later transform replay, and final weights are needed for any separately labeled recognition evaluation.

No new long GPU experiment is selected. The next reproduction should cross the first epoch boundary and reach beyond reported global batch 52, then identify the first operation whose output differs. The old two-/four-batch execution prefixes did not cover that point. A future corrected candidate run should check inputs incrementally before model updates, preserving the original equality rule.

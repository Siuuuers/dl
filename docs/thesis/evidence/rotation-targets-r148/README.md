# R148 native affine target audit

Completed 30 December 2026, Asia/Hong_Kong. This evidence package measures
target geometry and availability using the pinned native transform. It does
not run a detector or claim improved recognition. Read the
[research note](../../research-rotation-targets-r148.md) for findings,
interpretation and the next bounded experiment.

## Evidence

| File | Purpose |
|---|---|
| [protocol.json](protocol.json) | Fixed F113 scope, condition grid, measures and exclusions; approved before source-target analysis |
| [preanalysis-seal.json](preanalysis-seal.json) | Protocol/analyzer/test hashes and nine pre-run fixture results |
| [results.json](results.json) | All 196 conditions, centered per-photo details, stress occurrence totals and private-ledger receipts |
| [independent-audit.json](independent-audit.json) | Separate parser/formulas, exact discrete checks, numeric tolerances and preserved float32 boundary cases |
| [native-source-contract.json](native-source-contract.json) | Authenticated training-transform and loss/assignment source facts |
| [rotation-label-ambiguity.png](rotation-label-ambiguity.png) | Exact synthetic counterexample, not an actual cassette label review |

The source capsule is [R144 inputs.zip](../detector-holdout-r144/inputs.zip),
SHA256 `2eaa60c5cab5b1718381fc95e7fd59eaac08545c55fc73a9a0ddb3c6f3ef3693`.
The private R144 role manifest `audit.json` has SHA256
`6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385`.
The analyzer authenticates these inputs and parses only 113 fitting-label
members; no C/DEV member is parsed or scored. Both implementations require
the authorized role manifest and the pinned source package. Public outputs
use anonymous photo IDs; actual source IDs and target arrays stay private.

## Reproduce

Run from the repository root using the authenticated Ultralytics 8.4.182
runtime. Its relevant source hashes must match the protocol; substituting an
unverified newer release is not an equivalent replay. The recorded runtime
uses Python 3.13.5, NumPy 2.4.6 and Torch 2.14.1+cpu. No GPU is needed.

Set these paths to the authorized local copies:

```bash
R148_PYTHON=/path/to/runtime/bin/python
R148_NATIVE_ROOT=/path/to/runtime/lib/python3.13/site-packages/ultralytics
R148_ROLES=/path/to/r144/inputs/audit.json
R148_PRIVATE=/path/to/private/r148-replay
```

Verify the nine focused cases. They read no source labels or camera images:

```bash
"$R148_PYTHON" -m unittest discover -s tests \
  -p test_audit_rotation_targets_r148.py -v
```

Execute the fixed source-target audit into a new private directory, keeping
the committed result intact:

```bash
"$R148_PYTHON" scripts/audit_rotation_targets_r148.py \
  --roles "$R148_ROLES" \
  --native-root "$R148_NATIVE_ROOT" \
  --private-output "$R148_PRIVATE" \
  --output "$R148_PRIVATE/results.json"
```

Run the independent numerical audit against those newly generated files:

```bash
"$R148_PYTHON" scripts/audit_rotation_targets_independent_r148.py \
  --roles "$R148_ROLES" \
  --native-root "$R148_NATIVE_ROOT" \
  --private-dir "$R148_PRIVATE" \
  --results "$R148_PRIVATE/results.json" \
  --output "$R148_PRIVATE/independent-audit.json"
```

The independent implementation imports NumPy but no native transform,
project analyzer, image reader, model or loss. Its analytic coordinates and
separate native-precision arithmetic replay have different purposes: the
former checks geometry within 0.001 pixels; the latter verifies strict
filter decisions exactly. Timestamps and compressed-file receipts may
change on replay, so compare measured arrays/counts and verified input
identity rather than expecting the entire newly generated JSON hash to be
identical to the historical receipt.

Regenerate the synthetic figure with the standard plotting environment:

```bash
python scripts/plot_rotation_ambiguity_r148.py
```

## Verification result

The native run completes 196 distinct conditions: 14 centered suite
memberships and 189 rectangular stress memberships, with seven shared
conditions executed once. It parses 113 labels covering 3,131 fronts and
5,676 known endpoints. All staged/full-native row identities and flags match;
box/point discrepancies in that native comparison are zero.

The independent audit checks every condition, all 613,676 target-condition
records, 1,227,352 endpoint-slot records including unknown slots, 22,148
per-photo summaries, 1,582 centered overlap summaries and seven stress
totals. All native-precision discrete outcomes agree. Maximum analytic
coordinate discrepancy is 0.0002447521 pixels. No raw or surviving-known
endpoint X ties are found.

Nine ideal-float64 versus native-float32 predicate differences are retained
in the receipt: six area-boundary cases change retention by +6 native target
occurrences; three aspect-boundary cases do not change retention because
height already fails. All are zero-angle conditions. Neither an epsilon nor
a five-pixel tolerance is substituted for the native strict predicates.

An initial invocation stopped at the import-path guard before reading any
label. Passing the actual installed package path, with unchanged verified
content hashes, resolved that preflight. There was one successful full
native run; independent arithmetic reconstruction is accounted separately.

## Private evidence and limits

`results.json` authenticates these private artifacts:

- `private-source-and-condition-ledger.json`: photo/row/source identities,
  condition inventory and per-condition photo accounting.
- `private-target-arrays.npz`: normalized/source targets, all raw and clipped
  geometry, matrices, availability, filters and enclosure-area ratios.

Both implementations consume the same F annotations and native contract.
Neither inspects actual front silhouettes. Enclosure expansion or increased
target overlap does not by itself establish label error, false positives or
a reason to alter suppression. The deterministic stress grid is not a
training-frequency estimate. No source admission, threshold selection,
training run or model promotion follows automatically.

Five pixels remains a user-confirmed accuracy diagnostic with no operational
tolerance attached. The application retains its accepted-detection output;
an optional human-facing "needs review" group is not part of this change.

# R147 — cached orientation failure diagnosis

The completed analysis uses all 96 saved study-head arrays from R146 and
performs **zero new detector forwards**. It separates same-anchor ordered
corner geometry, object confidence, point confidence and recorded selection.
All views, both heads and the fixed 5/10-pixel radii are retained.

## Main finding

Primary five-pixel complete-pair capacities on the same canvas are:

| View | Raw geometry | Both score gates | Native | Final |
|---|---:|---:|---:|---:|
| −20° | 76 | 60 | 60 | 50 |
| 0° | 131 | 128 | 128 | 127 |
| +20° | 67 | 26 | 26 | 24 |

The denominator is 136 complete known-corner references. At +20°, 69 have no
adequate raw ordered pair at five pixels, and 44 still lack one at ten pixels.
Confidence changes cannot create those coordinates. Geometry-only coverage is
a reference-aware upper bound, potentially including accidental low-score
matches; it is not a usable inference rule or a detector recall claim.

Both score masks are also measured separately. At +20°/5 px, primary raw,
object-only, point-only and joint capacities are 67, 27, 48 and 26. Gate order
cannot be used to claim independent causal contributions. Primary dense-joint
and native capacities agree throughout; alternate native selection removes
more available capacity. Neither result establishes a safe suppression change.

![Fixed-view corner capacities](r147-corner-capacity.png)

Read [research-orientation-failure-r147.md](../../research-orientation-failure-r147.md)
for every view, per-photo concentration, the literature, primary miss/extra
objective, limitations and bounded next step.

## Existing-source orientation census

A separate protocol was fixed before retrieving unseen source coordinates.
All 320 original white-box label files match their retained intake hashes.
They contain 12,987 raw front rows: 12,200 measurable two-corner angles and
787 unknown angles. No row fails the declared syntax/order/support checks;
this does not certify annotation semantics.

There are 314 sources outside current R144 F/C. Their photograph medians span
−6.35° to +6.27°, wholly inside the fitting interval −10.82° to +9.18°.
The four previously complete unused candidates, measured with their latest
reviewed labels, span −2.68° to +5.43°. Neither group supplies the observed
+22.07° scene-median condition. Individual unused-source edges still reach
−14.44° to +14.45°; a photo median is not the whole orientation distribution.

The 314 unused sources comprise four complete candidates, fourteen whole-photo
holds and 296 not previously reviewed in the bound ledgers. This census clears
no hold, revises no labels and admits no training source. The four reviewed
versions are separate measurements of existing identities, not four new
independent photographs. Source angles are projected annotated edge slopes,
not camera roll or measured augmented training exposure.

Files:

- [source-coverage-protocol.json](source-coverage-protocol.json): frozen full-pool
  census and role/review accounting, with exact source bindings.
- [source-coverage.json](source-coverage.json): all anonymous photo and population
  summaries, including missing angles and individual-edge ranges.
- [source-coverage-check.json](source-coverage-check.json): separate numerical
  check of all 324 raw/reviewed label versions, plus public identity scan.
- [audit_orientation_sources_r147.py](../../../../scripts/audit_orientation_sources_r147.py):
  source-only census; no image or model runtime.

The independent source check agrees within 1.09e-13 degrees. Its receipt
records a separate implementation check; the complete independent dense-array
audit below concerns the R146/R147 prediction experiment, not this source
coverage census.

## Evidence and code

- [protocol.json](protocol.json): post-R146 declaration fixed before this dense
  numerical analysis, including all four score/geometry masks.
- [preanalysis-seal.json](preanalysis-seal.json): exact protocol, analyzer and
  four focused-fixture source hashes recorded before first R147 scoring.
- [results.json](results.json): anonymous per-photo, pooled and equal-photo
  results; source and private-ledger bindings; zero-forward work accounting.
- [independent-audit.json](independent-audit.json): separate original-label
  parser, inverse transform and SciPy Hopcroft–Karp matching implementation.
- [analyze_orientation_failure_r147.py](../../../../scripts/analyze_orientation_failure_r147.py):
  authenticated cached analysis; raw data and detailed matches stay private.
- [audit_orientation_failure_r147.py](../../../../scripts/audit_orientation_failure_r147.py):
  independent numerical audit without repository scorer or detector imports.
- [test_analyze_orientation_failure_r147.py](../../../../tests/test_analyze_orientation_failure_r147.py):
  same-anchor pairing, gate boundaries/interactions, crowded matching,
  unknown corners, original support and empty-reference tests.
- [plot_orientation_failure_r147.py](../../../../scripts/plot_orientation_failure_r147.py):
  figure generated from the complete public aggregate record.

The independent audit reproduces all 1,152 photograph/view/head/radius/mask
snapshots and all 384 R146 stage/radius comparisons. It validates every saved
candidate graph, support category and maximum matching. Its maximum endpoint
error reconstruction difference is 3.59e-13 pixels; the nearest threshold
boundary is 0.000400833 pixels away. Its 73,175 assertions are software checks,
not independent research observations. Selection identities are authenticated
and consumed as fixed subsets rather than rerun.

## Reproduce

Use the exact R146 raw run, source-role manifest and public input capsule.
Keep detailed outputs outside Git and keep the original raw-run inventory
unchanged. Both analysis output paths must be fresh. NumPy is the analyzer's
only nonstandard numerical dependency; the independent audit also uses SciPy.

```sh
python scripts/analyze_orientation_failure_r147.py \
  --run-directory /private/r146/run \
  --roles /private/r144/audit.json \
  --output /private/r147/replayed-results.json \
  --private-output /private/r147/replayed-details.json.gz

python scripts/audit_orientation_failure_r147.py \
  --repo . \
  --run /private/r146/run \
  --roles /private/r144/audit.json \
  --private /private/r147/replayed-details.json.gz \
  --seal docs/thesis/evidence/orientation-failure-r147/preanalysis-seal.json \
  --output /private/r147/replayed-audit.json

python -m unittest discover -s tests \
  -p 'test_analyze_orientation_failure_r147.py' -v

python scripts/plot_orientation_failure_r147.py \
  --results docs/thesis/evidence/orientation-failure-r147/results.json \
  --output /private/r147/replayed-figure.png

python scripts/audit_orientation_sources_r147.py \
  --repo . \
  --protocol docs/thesis/evidence/orientation-failure-r147/source-coverage-protocol.json \
  --source-labels /private/r147/source-labels \
  --roles /private/r144/audit.json \
  --output /private/r147/replayed-source-coverage.json \
  --private-output /private/r147/replayed-source-details.json
```

The audit checks the public result committed with this source tree and the
matching private ledger. Preserve the exact preanalysis sources when replaying
their hashes. Do not substitute a new model, source edition or threshold.
The source census reads its intake/review files from the current checkout or
HEAD Git objects and authenticates them by hash. The protocol's local
preparation commit is provenance only, not a required remote revision.

## Boundaries

The six occupied photographs trained the detector. The two empty photographs
retain null pair fractions. Unpaired corner outputs are not detection extras:
ten incomplete-corner fronts lie outside this diagnostic denominator and stay
in R146's all-front enclosure-proxy analysis. Common-canvas rotation still
includes interpolation and spatial-position changes. Source families are not
verified independent videos.

No new model, policy or notebook is delivered. The source-bound R100 manuscript
remains unchanged; this research evidence updates the evolving synthesis and
its guides. Qualified source coverage or transformed-target supervision must
precede a separately controlled training treatment.

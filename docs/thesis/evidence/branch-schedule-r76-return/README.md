# Verified R76 training return

The [result interpretation](../../branch-schedule-results-r76.md) reports the completed paired experiment and its limits. All analysis here uses the immutable [PR159 return](https://github.com/Siuuuers/dl/pull/159), commit `31cad55b89772ac4ca4ad46e63b0c1655b6ce022`, executing source `0d1987eabac059ae740fa4bb0ccc3dd0a0cdbbed`.

## Evidence layers

| File | Purpose |
| --- | --- |
| `acquisition.json` | Exact Git blob and SHA-256 identities of all seven returned files |
| `archive-receipt.json` | Complete result archive identity and upstream location |
| `independent-execution-contract.json` | Verification of 139 archive members, 118 source files, checkpoint reconstruction, staged labels, consumed schedules, common inputs and update counts |
| `verify-execution-contract-independent.py` | Standalone contract verifier, without checkpoint unpickling or training |
| `summary.json`, `plan.json`, `preflight.json`, `inventory.json`, `source.json`, `cpu-guard.json` | Exact returned experiment and execution records |
| `native-predictions.json.gz` | All 2,786 returned native prediction records, before the common clipping/suppression and averaging reconstruction |
| `predictions.json.gz`, `associations.json.gz`, `suppression.json.gz`, `cases.json.gz`, `per-image.json.gz` | Exact saved outputs and scoring details |
| `independent-outcome-validation.json` | Independent reconstruction of 80 image pipelines, 16 reference/arm/output comparisons, 320 image scores and 10,568 reference cases |
| `independent-outcome-summary.json` | Complete independently reproduced numerical outcomes |
| `verify-outcomes-independent.py` | Independent scorer with no project-scoring imports and zero model forwards |
| `independent-case-interpretation.json`, `analyze-cases-independent.py` | Continuous-error, recovery and boundary-sensitivity analysis |
| `case-review/` | Nine visually inspected original-pixel panels, image identities, numeric joins and a visual-review receipt |

The full 3,784,362-byte result archive has SHA-256 `fa9a376ff42a457b1c3d7147f2c1a90dbce9e9e3585234c53bd95aed3cf1581d`. The wrapped model parts and full archive remain in the immutable return, avoiding a second repository copy. The outer upload ZIP was not committed and its declared hash is not independently verified here.

The execution audit verifies recorded GPU execution against immutable source and data identities. It does not rerun that execution. The outcome audit independently reconstructs saved post-filter prediction processing and scores, with maximum floating-point discrepancy 8.88e-16. It cannot reconstruct absent below-cutoff or pre-native-suppression candidate pools.

All new analysis in this review used zero model forwards and zero optimizer updates. The original training result is complete. The proposed second-seed notebook is a separate pending experiment.

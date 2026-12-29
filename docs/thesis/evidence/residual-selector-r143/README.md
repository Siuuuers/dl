# R143 residual-selector evidence

30 December 2026, Asia/Hong_Kong. Completed two-arm supervision study.

**Decision:** neither arm is adopted. Arm A abstains on calibration and receives no DEV scoring. Arm B passes calibration, then changes R139 primary **12 misses / 14 extras to 10 / 19**, worse on both counts than the published R142 **9 / 18**. Read the [research explanation](../../research-residual-selector-r143.md).

## Evidence map

| Path | Contents |
| --- | --- |
| `protocol.json` | Prospective two-arm cohorts, inherited recipe, calibration gate and stop rule |
| `implementation.json` | 117 source hashes sealed before both fits |
| `cohort-preflight.json` | Independent TRAIN-only qualification before fitting |
| `fit/cohort.json.gz` | All 4,192 eligibility records and 134 isolated-addition targets |
| `fit/split.json` | Exact 113/30 whole-photograph partition |
| `fit/residual_original/` | A's 115 fitting examples, model, twelve calibration trials, abstaining policy and summary |
| `fit/residual_usefulness/` | B's 121 fitting examples, model, twelve calibration trials, selected policy and summary |
| `fit/sealed-fit.json` | Both fitted models, policies, ledgers and source bindings sealed before DEV |
| `fit-calibration-audit.json` | Independent replay completed before the permitted DEV evaluation |
| `dev/results.json` | Explicit A skip and B evaluation status, counters and summaries |
| `dev/comparators.json.gz` | Fixed R139 primary/alternate matching results |
| `dev/residual_usefulness/` | B's complete predictions, scores, matching and measurements |
| `independent-audit.json` | Independent full fit/calibration/B-DEV replay |
| `comparison-summary.json` | Descriptive R142 versus R143 identity differences and calibration rankings |
| `report-manifest.json`, `report-control-audit.json` | Standalone user-report bindings and JavaScript verification |
| `release-audit.json` | Final inventory, sealed-source and fitted-artifact integrity |

Original photos, detector weights, R139 native arrays and the complete cached 5.50 MB TRAIN export are inherited authorized inputs, not duplicated in this evidence folder. Their exact bytes are bound by the R142 and R143 receipts. R143 needs no new detector load or forward.

## What executed

- Two actual classifier fits, each converging in eight iterations, with zero detector forwards or updates.
- A: fourteen positive and 101 negative examples. B: the same fourteen positives and 107 negatives. Each cohort has 62 contributing fitting photographs, with positives in ten photographs.
- Twenty-four finite calibration thresholds, twelve per arm, plus explicit abstention. The unchanged primary calibration result is 5 misses / 15 extras.
- Every A threshold that recovers a front also adds at least one extra. It abstains.
- B's sole feasible threshold, 1.4399061880204396, recovers `new_000128/R025` without extra growth, producing 4 / 15.
- One B-only evaluation on twenty saved development frames. A has no DEV score or prediction files.
- Independent audit: 82,948 assertions, no classifier refit or detector forward. All 1,217 common endpoint errors remain exactly unchanged against primary. Pair totals stay 569/583 at five pixels and 582/583 at ten pixels.
- Five focused synthetic tests. The report's native browser layout is not claimed as verified.

B's seven additions comprise two recovered fronts, four unmatched alternate outputs and a matching-owner change that makes the preserved primary `new_000089/A10007` a duplicate. Compared with R142, B loses recoveries `new_000008/R033` and `R034`, gains `new_000058/R020`, and keeps `new_000010/R032`. This is one more miss, one more extra and two fewer available endpoints than R142.

The numerical audit reports independent feature and margin differences at floating-point rounding scale. Its descriptive first-order residual checks the serialized balanced L2 objective, including the penalized synthetic intercept. These are software checks, not independent recognition observations.

## Reproduction

Use the exact R142 helper environment in `requirements-r142-helper.txt`: NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and threadpoolctl 3.6.0. The existing scikit-learn penalty deprecation warning was retained. It did not change the recipe or prevent convergence.

Obtain the authorized staged TRAIN labels, cached export, old fitted evidence and R139 native diagnostics described in the [R142 reproduction guide](../head-selector-r142/README.md). Preserve their hashes. The original R133 split may be outside a sparse checkout, so supply its authenticated local copy to the independent auditor.

The following commands are reproduction instructions. They are not pending work for the reported experiment. Use fresh output paths, as the programs refuse to overwrite existing evidence.

~~~bash
python scripts/run_residual_selector_r143.py seal \
  --protocol docs/thesis/evidence/residual-selector-r143/protocol.json \
  --output /fresh/r143/implementation.json

python scripts/run_residual_selector_r143.py fit-calibrate \
  --protocol docs/thesis/evidence/residual-selector-r143/protocol.json \
  --implementation /fresh/r143/implementation.json \
  --train-data /private/r142-data \
  --train-export /private/r142-train-export \
  --r142-fitted /private/r142-fit \
  --census docs/thesis/evidence/head-selector-r142/incremental-admission-census.json \
  --output /fresh/r143/fit
~~~

Complete the independent fit/calibration audit before evaluation. The exact audit CLI is available with `python scripts/audit_residual_selector_r143.py --help`. Use its `--fitted` and `--implementation` options for the completed study, and leave DEV options absent during the pre-development audit.

~~~bash
python scripts/run_residual_selector_r143.py evaluate \
  --protocol docs/thesis/evidence/residual-selector-r143/protocol.json \
  --implementation /fresh/r143/implementation.json \
  --fitted /fresh/r143/fit \
  --native /private/r139-native \
  --output /fresh/r143/dev
~~~

The evaluation command reads native data only when at least one arm has passed calibration, then scores only those arms. A null-threshold policy is an explicit skip. When all arms abstain, `--native` is unnecessary and no DEV data are opened. Do not relax calibration after inspecting outcomes.

The retained JSON models are compatible with `head_selector_r142.decision_function` and `apply_frame`. They are research artifacts, not new default deployment models.

## Interpretation

The supervision extension changes a calibration ranking, but fails to preserve its precision on development. All calibration photographs trained the detector, there are only fourteen fitting positives and three individual calibration opportunities, and the reused development set shares a recording source with part of TRAIN. No unseen-recording improvement or causal data-shortage explanation is established. B remains the primary treatment and A the ablation, regardless of the outcomes. No third fit or DEV threshold search belongs to R143.

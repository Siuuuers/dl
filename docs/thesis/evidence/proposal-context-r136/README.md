# R136 proposal-context evidence

26 December 2026, Asia/Hong_Kong.

**Decision: do not adopt this candidate.** The context verifier's rejection and secondary combined policies produce **9 misses / 17 total extras**, compared with R133/R134 rejection's **7 / 18**. One additional extra is removed, but two correct fronts and a successful corner pair are lost. Admission abstains and returns the original baseline's **7 / 19**. All twelve arms and the first adverse outcome are retained.

The [research note](../../research-proposal-context-r136.md) gives the methodology, comparison table, literature motivation and limitations. The [results](dev/results.json) and [independent audit](independent-audit.json) are the machine-readable evidence for the decisions below.

## Observed changes

Relative to R133 rejection, R136 rejection/combined remove:

| Output identity | Result |
| --- | --- |
| `new_000088/A12384` | One additional extra removed |
| `new_000010/A17161` | Correctly detected reference `new_000010/R014` lost |
| `new_000055/A14734` | Correctly detected reference `new_000055/R020`, its two available endpoints and its five-/ten-pixel pair lost |

The 657 retained match identities and 1,216 retained endpoint errors remain unchanged. Pairs within five pixels change from 570/583 to 569/583; pairs within ten pixels change from 581/583 to 580/583. All three empty DEV photographs stay empty. The lower conditional median comes from removing endpoints from the evaluated population; it is not a localization gain.

Admission restores only the original baseline's extra `new_000089/A17078` relative to R133 rejection and recovers no front. Rejection/combined still remove that extra, as R133 already did.

## Fixed treatment and calibration

The model uses the exact ordered R134 4,005-row supervision: 3,454 positives and 551 negatives, with the same 112 fit / 30 calibration whole-photograph split. It concatenates the original 1,620-value inside HOG with a second 1,620-value HOG from one expanded crop. Per-side padding is `max(8.0, 0.25*w)` horizontally and `max(8.0, 0.25*h)` vertically, using the original floating-point box dimensions. The original ROI is validated before expansion; crops are clipped to actual original pixels and use no artificial fill. The expanded descriptor includes the inside region.

The fit-only StandardScaler and L2 logistic recipe use C=1, balanced classes, `lbfgs`, a 2,000-iteration cap, seed 133 and one fitting thread. One actual fit converges in 104 iterations; recorded native/portable parity is exact on all 4,005 fit rows. The JSON model is 250,302 bytes. Adding surrounding pixels also doubles feature/coefficient count; the representation change is not isolated from every capacity/regularization consequence.

Calibration evaluates 74 admission thresholds and 534 rejection thresholds. Any admission threshold recovering a front introduces at least fourteen new unmatched identities, so admission abstains. Rejection selects **logit < -11.662707102691591** and removes `new_000123/A10328`, `new_000123/A14605` and `new_000128/A307`. Calibration changes from six misses / twelve extras to six / nine without a lost baseline front.

The predeclared secondary combined policy performs one composition check using the independently selected thresholds. Its no-lost-reference/no-new-extra guard passes. Since admission abstains, combined equals rejection. There is no joint threshold search, old-model cascade, new detector forward or detector update.

## Evidence inventory

| Artifact | Contents |
| --- | --- |
| [protocol.json](protocol.json) | Fixed question, representation, fit, parent hashes and success criteria |
| [fit/run-start.json](fit/run-start.json) | First fit/calibration start and expected protocol identity |
| [fit/fit-input-summary.json](fit/fit-input-summary.json) | Ordered parent selection gate, label/feature hashes and class/corner census |
| [fit/split.json](fit/split.json) | Exact 112 fit / 30 calibration photo partition |
| [fit/model.json](fit/model.json) | Portable 3,240-feature scaler, coefficients, intercept, versions and parity record |
| [fit/calibration.json.gz](fit/calibration.json.gz) | Saved scores, all primary trials, selected policies and combined check |
| [fit/fit-summary.json](fit/fit-summary.json) | Fit count, convergence, timings, bytes and selected thresholds |
| [fit/sealed-fit.json](fit/sealed-fit.json) | Fit-file, source and input hashes sealed before DEV scoring |
| [dev/evaluation-start.json](dev/evaluation-start.json) | Seal binding and replay of all nine inherited control arms |
| [dev/results.json](dev/results.json) | All twelve measurements, changes, preservation checks and work counts |
| [dev/details.json.gz](dev/details.json.gz) | Prediction records, reference matching and endpoint outcomes for every arm |
| [dev/scores.json](dev/scores.json) | All 765 DEV proposal rows and policy membership |
| [independent-audit.json](independent-audit.json) | Thirty-five independent artifact/measurement checks and stated replay scope |
| [delivery.json](delivery.json) | Standalone HTML identity, original-image/overlay checks and rendering limits |

The protocol SHA-256 is `448daad4a1e13209f88809190736132c2ad8b3aa0e47efd9408bddb99b4f5f03`; model SHA-256 is `531e8f31436cd4cee5bedb62152d7ac00234b640bb3c58751ebd9fded59ec777`; seal SHA-256 is `d5192ea9ada5f7dae2d5576787c11591015ccbe3da07832d2319def2931a2e80`.

## Reproduction

Use the recorded runtime: Python with NumPy 2.4.6, Pillow 13.0.0, scikit-image 0.25.2, SciPy 1.17.0, scikit-learn 1.8.0 and threadpoolctl 3.6.0. The actual numerical pass does not execute Torch or Ultralytics. Their historical sources and outputs remain bound through the authenticated parent export.

The public R135 numeric payload is stored as two byte parts because of the publication transport limit. Assemble the exact sealed parent NPZ before R135/R136 input validation:

```bash
python scripts/materialize_proposal_rbf_r135.py
```

The assembler verifies the original whole-file SHA-256. This is a packaging step, not another SVC fit or a changed R136 dependency. Keep the protocol and source pins unchanged.

From the repository root, supply the authenticated R127 evidence, staged originals/labels and original R133 TRAIN export. Choose a fresh output directory:

```bash
R136_EVIDENCE=/absolute/path/to/authenticated-r127-evidence
R136_DATA=/absolute/path/to/r133-staged-data
R136_EXPORT=/absolute/path/to/r133-train-export
R136_RUN=/absolute/path/to/new-r136-run

python scripts/run_proposal_context_r136.py fit-calibrate \
  --evidence "$R136_EVIDENCE" --data "$R136_DATA" \
  --train-export "$R136_EXPORT" --output "$R136_RUN/fit"

python scripts/run_proposal_context_r136.py evaluate \
  --evidence "$R136_EVIDENCE" --data "$R136_DATA" \
  --fitted "$R136_RUN/fit" --output "$R136_RUN/dev"
```

The commands preserve existing output directories and write a failure receipt on an unsuccessful attempt. A later reproduction must not replace the published first result. R136 remains an inspectable research candidate; there is no adopted live adapter.

## Validation and limits

Six focused tests pass. One suite execution makes one 24-row synthetic logistic fit for software portability checks, separate from the single 4,005-row study fit. The independent audit passes 35 checks covering all twelve arms, every primary calibration trial, the single combined guard, all 765 DEV score joins, exact endpoint and pair identities, and all fourteen direct parent bindings. It also checks 120 sealed source files, six sealed fit artifacts and all 162 original image/label hashes.

One held-out proposal's inside and expanded crops are independently clipped, converted, resized and described with HOG. Compensated scalar linear arithmetic exactly reproduces its saved logit. The audit performs zero classifier refits and zero detector forwards. It does not independently reconstruct the full fit feature matrix or rerun the recorded all-fit native parity comparison.

The model/policies are sealed at 15:14:31 HKT (07:14:31 UTC), before DEV scoring begins at 15:15:00 HKT (07:15:00 UTC), on 26 December 2026. The standalone report preserves six byte-exact originals and sixteen case cards. DOM-stub button tests and exact coordinate checks passed; native browser rendering and mobile layout were not tested.

The reused DEV collection shares a source video with part of TRAIN, and the detector trained on the helper's calibration photographs. DEV also influenced initializer selection. These are adaptive development measurements, not independent-recording validation, calibrated correctness probabilities or a future guarantee against lost fronts. Preserve the R133 optional candidate and all failed R136 arms; the historical seed-46 detection/corner tradeoff, accepted labels, application defaults and R100 manuscript remain separate.

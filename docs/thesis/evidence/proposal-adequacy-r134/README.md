# R134 proposal-adequacy supervision experiment

26 December 2026, Asia/Hong_Kong. The [research note](../../research-proposal-adequacy-r134.md) explains the hypothesis, literature, measured outcomes and limits.

## Measured outcome

**No incremental improvement:** R134 rejection is structurally identical to R133 rejection, with 659 matched fronts, seven misses and eighteen total extras. Admission abstains, retaining the original baseline's seven misses / nineteen extras. All 1,218 available endpoint errors and the 570/583 five-pixel and 581/583 ten-pixel pairs remain unchanged. The independent audit reconstructs all six arms and all 608 calibration trials. Every admission threshold recovering any calibration front adds at least fifteen extras.

One real classifier fit converged in 93 iterations; fitting plus calibration took about 39.93 seconds. No detector was executed or updated. Both new policies were sealed before DEV scoring, and all first results are retained. R134 is not substituted for the smaller existing R133 artifact solely for identical output behavior.

## Fixed treatment

R134 reuses R133's frozen R127 detector proposals, originals, accepted labels, 112/30 whole-photograph split, HOG feature implementation, logistic recipe and separate admission/rejection calibration rules. It adds the 403 previously ignored partial-overlap proposals to the negative class because their maximum reference IoU is below 0.50. Their crops can contain real cassette pixels; the target is proposal adequacy, not physical background.

All 3,454 positives and 148 original negatives retain their identities and order. The 61 repeated adequate representatives, seven multi-owner cases and 52 invalid proposals remain ignored. The new fit has 4,005 examples: 3,454 positive and 551 negative. All positive corner groups are preserved, including tiny fragments and zero-known-corner fronts. The automatically balanced weights and fitted scaler change as expected from the expanded training set.

One new helper is fitted; the detector is not rerun or updated. The new margins are calibrated before DEV scoring. The four frozen controls remain bare R127, its lower-score floor and both R133 policies. Admission and rejection are separate alternatives; they are not cascaded. The reference for further improvement is R133 rejection's seven misses / eighteen extras.

## Evidence files

| Path | Purpose |
| --- | --- |
| [protocol.json](protocol.json) | Fixed before R134 features, fitting, calibration and DEV scoring. |
| [implementation.json](implementation.json) | Pre-fit source, focused tests and independent review binding. |
| [fit/run-start.json](fit/run-start.json) | Actual fitting invocation start. |
| [fit/split.json](fit/split.json) | Exact reused 112 fit / 30 calibration photo partition. |
| [fit/fit-examples.json.gz](fit/fit-examples.json.gz) | Every selected/ignored proposal, including its original parent status. |
| [fit/fit-input-summary.json](fit/fit-input-summary.json) | Example counts and exact preservation of prior selected identities. |
| [fit/model.json](fit/model.json) | New portable linear coefficients with explicit R134 target metadata. |
| [fit/calibration.json.gz](fit/calibration.json.gz) | Every candidate threshold, complete-pipeline outcome and selected policy. |
| [fit/fit-summary.json](fit/fit-summary.json) | Actual fitting work, counts, convergence and selected policies. |
| [fit/sealed-fit.json](fit/sealed-fit.json) | Sources, parent evidence, inputs and fitted artifacts sealed before DEV. |
| [dev/evaluation-start.json](dev/evaluation-start.json) | Seal binding and DEV scoring start. |
| [dev/details.json.gz](dev/details.json.gz) | Six complete output arms, matches, extras and corners. |
| [dev/scores.json](dev/scores.json) | All new verifier scores and output membership. |
| [dev/results.json](dev/results.json) | Measurements, changes versus both comparators and strict-preservation checks. |
| [independent-audit.json](independent-audit.json) | 33 successful independent checks, including all 608 calibration trials. |
| [delivery.json](delivery.json) | Saved standalone report, exact image/overlay/interaction validation and rendering limits. |

The [parent R133 evidence](../proposal-verifier-r133/README.md) supplies the unchanged original/label manifest, TRAIN export and control outputs. Their exact hashes are in the R134 protocol. They are not duplicated here. Private access URLs, checkpoint bytes and raw native array archives are not republished.

## Reproduction

Use the exact feature/fitting runtime recorded by R133: NumPy 2.4.6, Pillow 13.0.0, scikit-image 0.25.2, scikit-learn 1.8.0, SciPy 1.17.0 and the recorded threadpool control. The unchanged core checks feature versions and the fitting contract. Keep the R133 input directory containing hash-checked original images/labels and the authenticated R127 evidence directory. The parent README documents staging those inputs.

Run from the repository root. Set task-specific paths and choose a fresh output root. Every phase refuses to overwrite an existing result.

```bash
R134_EVIDENCE=/absolute/path/to/authenticated-r127-evidence
R134_DATA=/absolute/path/to/staged-r133-data
R134_RUN=/absolute/path/to/new-r134-run

python scripts/run_proposal_adequacy_r134.py fit-calibrate \
  --evidence "$R134_EVIDENCE" --data "$R134_DATA" \
  --train-export docs/thesis/evidence/proposal-verifier-r133/export \
  --output "$R134_RUN/fit"

python scripts/run_proposal_adequacy_r134.py evaluate \
  --evidence "$R134_EVIDENCE" --data "$R134_DATA" \
  --fitted "$R134_RUN/fit" --output "$R134_RUN/dev"

cp docs/thesis/evidence/proposal-adequacy-r134/protocol.json "$R134_RUN/protocol.json"

python scripts/render_proposal_adequacy_r134.py \
  --evidence "$R134_RUN" --data "$R134_DATA" \
  --output "$R134_RUN/cassette-proposal-adequacy-r134.html"
```

The new runner authenticates the old export against its legitimate R133 protocol, then binds the new experiment separately. It does not pretend the old detector export was produced under R134. The new fitted artifact intentionally uses the unchanged portable numerical schema, with R134 experiment and adequacy-target metadata. Do not pass it to the old R133 adapter, which deliberately accepts only the exact R133 model and calibration.

The independent report renderer reads completed outcomes; it performs no inference, feature extraction, fitting or recognition rescoring. It preserves all semantic changes against R133 rejection and all lower-floor recovery opportunities. Original image bytes are embedded once per image, and SVG overlays use saved coordinates. Mere shifts in local prediction-list indices are excluded from semantic changes.

## Interpretation

Strict further improvement requires no lost R133-detected front; misses and extras both no worse with at least one lower; no new empty-image output; no lost endpoint availability or worsening of common endpoint errors; no five/ten-pixel pair loss; and unchanged retained prediction records. A count benefit with a preservation failure is a tradeoff. The inherited calibration rule is unchanged; these additional checks determine how to interpret the fixed DEV result.

The experiment retains its first completed result, including abstention and harm. The twenty DEV photographs are reused and share a known video with part of TRAIN; the thirty verifier-calibration photographs trained the detector. A sealed follow-up is still adaptive development evidence. It does not establish independent-recording generalization, calibrated correctness probability or a future no-loss guarantee. The historical seed-46 checkpoint remains a separate detection/corner tradeoff. Application defaults, accepted labels and the source-bound R100 manuscript are unchanged.

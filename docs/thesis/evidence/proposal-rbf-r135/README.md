# R135 executed fixed RBF proposal verifier

26 December 2026, Asia/Hong_Kong. The [research note](../../research-proposal-rbf-r135.md) explains the hypothesis, implementation and literature.

**Decision: do not adopt this candidate.** All three new policies return the original baseline records, with **7 misses / 19 total extras**. R133 and R134 rejection retain **7 / 18**. The one restored extra is `new_000089/A17078`; all 659 matched reference/anchor identities and 1,218 available endpoint errors are preserved, but no miss is recovered.

| Output arm | Matched fronts | Misses | Duplicate extras | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original R127 baseline | 659 | 7 | 1 | 18 | 19 |
| Unverified lower floor | 664 | 2 | 4 | 97 | 101 |
| R133 admission | 659 | 7 | 1 | 18 | 19 |
| R133 rejection | 659 | 7 | 1 | 17 | 18 |
| R134 admission | 659 | 7 | 1 | 18 | 19 |
| R134 rejection | 659 | 7 | 1 | 17 | 18 |
| R135 admission | 659 | 7 | 1 | 18 | 19 |
| R135 rejection | 659 | 7 | 1 | 18 | 19 |
| R135 combined | 659 | 7 | 1 | 18 | 19 |

## What changed

The sole study fit replaces the linear classifier with one fixed RBF C-SVC. The 4,005 ordered HOG examples, labels, exact R134 scaler, 112/30 whole-photo partition, native detector outputs and candidate floors remain unchanged. Positive examples number 3,454; inadequate/background negatives number 551. No new detector forward, detector update or accepted-label edit occurs.

The fixed recipe uses C=1, gamma resolved by the documented scale rule, balanced classes, tolerance 0.001, shrinking, a 256 MB cache, no probability fitting and a 100,000-iteration cap. It converges after 1,757 iterations with **1,244 support vectors**, comprising 523 negative and 721 positive rows. The resolved gamma is **0.0006172839506172842**.

The score is an **SVM decision margin**. Inherited policy fields named `threshold_logit` contain that margin and are explicitly labeled accordingly. They are not logistic logits, continuous IoU estimates or calibrated correctness probabilities.

## Calibration and outcome

The thirty calibration photographs contain 528 fronts. The baseline has six misses and twelve extras. Every admission threshold recovering any front adds at least **25 new unmatched image/anchor identities**, so admission abstains. The selected rejection rule is **margin < -1.0812968226670492**. It removes `new_000123/A14605` on calibration, leaving six misses and eleven extras.

The predeclared secondary combined policy applies these same two independently calibrated thresholds once. Its calibration guard passes; admission adds nothing, so the combination equals rejection. There is no joint threshold search or extra fit. Both attempted and selected composition outcomes are retained.

On DEV, A17078 has margin **-0.5815313649124605**, above the rejection cutoff. All three R135 arms therefore keep it and reproduce the bare detector's records. Its neighboring R042 front remains correctly detected by A9514; the additional poorly matched box is an extra, not a recovered front.

Complete-pair success remains **570/583 at five pixels** and **581/583 at ten pixels**. Two-/one-/zero-known-corner detections remain 583/583, 57/60 and 19/23. All three empty DEV images remain empty. These unchanged quantities are reported together with the one-extra regression relative to R133 rejection.

## Evidence map

| File | Role |
| --- | --- |
| [protocol.json](protocol.json) | Prospective fixed classifier recipe, primary policies, secondary composition and stop rule. |
| [implementation.json](implementation.json) | Implementation and software-test binding. |
| [fit/split.json](fit/split.json) | Exact reused 112-fit / 30-calibration photograph IDs. |
| [fit/fit-input-summary.json](fit/fit-input-summary.json) | Ordered feature/label hashes, counts and exact parent-scaler reuse. |
| [fit/model.json](fit/model.json) | Portable metadata, scaler, gamma, intercept, model versions and parity record. |
| [fit/support-vectors.storage.json](fit/support-vectors.storage.json) | Transport manifest for the two ordered parts of the exact sealed numeric support-vector payload. |
| [fit/calibration.json.gz](fit/calibration.json.gz) | All 74 admission and 534 rejection thresholds, plus the one combined check. |
| [fit/fit-summary.json](fit/fit-summary.json) | Convergence, support counts, selected policies, measured runtime and bytes. |
| [fit/sealed-fit.json](fit/sealed-fit.json) | Source, parent and input identities sealed before DEV scoring. |
| [dev/evaluation-start.json](dev/evaluation-start.json) | Start time and successful replay of all six frozen controls. |
| [dev/details.json.gz](dev/details.json.gz) | All nine output sets, matching records, extras and endpoint outcomes. |
| [dev/scores.json](dev/scores.json) | Every candidate margin, invalid-ROI abstention and new-policy membership. |
| [dev/results.json](dev/results.json) | Measurements, all policy changes and strict comparisons with R133 rejection. |
| [independent-audit.json](independent-audit.json) | Independent 31-check replay of matching, calibration, numeric inference and bindings. |
| [storage-validation.json](storage-validation.json) | Four post-experiment storage checks: exact reconstruction, repeat no-op, altered-part rejection and preservation of a differing existing file. |
| [delivery.json](delivery.json) | Root-owned visual report delivery and validation receipt. |

The unchanged selected-example ledger is bound through [R134](../proposal-adequacy-r134/fit/fit-examples.json.gz). The unchanged original-image/label manifest and TRAIN proposal export remain in [R133](../proposal-verifier-r133/README.md). They are referenced by exact digest rather than republished as new data.

The principal published artifact identities are:

| Artifact | SHA-256 |
| --- | --- |
| Protocol | `db59754625e51bea693f89a5aa67957566c749b306befe246b42632e515c06f5` |
| Model JSON | `4b18b999d9db3b7b7755db8fdf7942dfd9e427df4c3afd4a49c7b527f6befa16` |
| Support-vector NPZ | `f2895c2ef221e79e02aaafd509c8b26c8c0911504d78b422f24f804d4b47d207` |
| Sealed fit | `9414c6171839803544e227314beffd60f1cafc6c66e61daeae737a5ea9d57395` |
| Independent audit | `333da2252307dd0a7b0b904e70b6fc0c1175cd3f9cf3346a111fdac379e835de` |

## Portable artifact and measured cost

`model.json` is **85,924 bytes**. `support-vectors.npz` is **14,155,083 bytes**, approximately 14.2 MB. The NPZ contains float64 support vectors and dual coefficients plus integer support indices. It is loaded with `allow_pickle=False`; hashes, array inventory, dtypes, dimensions, finiteness and class conventions are checked. No private estimator serialization is required.

The repository stores this research payload as two ordered binary parts because its base64 upload exceeded the GitHub connector's 16 MiB request-body limit. The [storage manifest](fit/support-vectors.storage.json) binds each part and the complete artifact. This is a publication packaging change made after the experiment; it changes no model bytes, selected policy, score or recorded seal.

| Transport file | Bytes |
| --- | ---: |
| [support-vectors.npz.part-000](fit/support-vectors.npz.part-000) | 8,388,608 |
| [support-vectors.npz.part-001](fit/support-vectors.npz.part-001) | 5,766,475 |

The standard-library [materializer](../../../../scripts/materialize_proposal_rbf_r135.py) verifies the manifest, ordered part names, each part's size and digest, and the reconstructed artifact's fixed size and SHA-256 before creating `fit/support-vectors.npz`. The assembled file is intentionally ignored by Git. An identical existing file is left unchanged; a differing existing file is preserved and rejected. The [storage validation receipt](storage-validation.json) records all four checks without another model fit or detector forward.

Before calibration, portable decision margins are compared with the native fitted SVC on all 4,005 fit rows. The maximum absolute difference is **1.5721e-13**, within the fixed 1e-9 absolute and relative tolerances. Scoring uses squared Euclidean distances, fixed batches of 64, float64 reduction and one thread.

Feature reconstruction, the study fit and calibration take **68.27 seconds** in this CPU workspace. DEV image reading/hash checking, HOG extraction and kernel scoring take **3.206 seconds** total over twenty photographs, with a **137 ms** median. That diagnostic pass scores 764 valid proposals and reports one invalid-ROI abstention. It includes three empty images, excludes the detector and is not a production latency guarantee. The larger kernel artifact has no measured recognition benefit in this comparison.

## Reproduce

Use the published source revision and the exact authenticated inputs from R133/R134. First reconstruct the sealed research payload from the repository root. This command uses only the Python standard library and performs no fitting or scoring:

```bash
python scripts/materialize_proposal_rbf_r135.py
```

Run this step before reproduction or evaluation, including later experiments that authenticate the R135 parent artifact. It restores the exact NPZ expected by the existing model and fit seal; it does not replace them with a new result.

The runner checks all parent seals, source files, original-image/label identities and the exact ordered feature/label hashes. Keep the source-bound R127 evidence directory locally; it supplies staging, saved DEV native arrays and the R116 reference. The unchanged R133 TRAIN export and staged original data must also be available.

Use the recorded runtime: NumPy 2.4.6, Pillow 13.0.0, scikit-image 0.25.2, SciPy 1.17.0 and scikit-learn 1.8.0, with the recorded `threadpoolctl` version. No Torch/Ultralytics detector forward is required. Their historical source/output identities remain bound through the parent export.

From the repository root, set task-specific local paths and choose a fresh run directory:

```bash
R135_EVIDENCE=/absolute/path/to/authenticated-r127-evidence
R135_DATA=/absolute/path/to/r133-staged-data
R135_EXPORT=/absolute/path/to/r133-train-export
R135_RUN=/absolute/path/to/new-r135-run

python scripts/run_proposal_rbf_r135.py fit-calibrate \
  --evidence "$R135_EVIDENCE" --data "$R135_DATA" \
  --train-export "$R135_EXPORT" --output "$R135_RUN/fit"

python scripts/run_proposal_rbf_r135.py evaluate \
  --evidence "$R135_EVIDENCE" --data "$R135_DATA" \
  --fitted "$R135_RUN/fit" --output "$R135_RUN/dev"
```

The commands preserve existing output directories. A failed attempt receives an explicit failure receipt. Do not substitute later reproduction artifacts for the published first result. There is no adopted live adapter for R135; its reusable numerical program exists to reproduce and inspect this measured research candidate.

## Validation and limits

Six focused tests pass. One suite execution includes **two 32-row synthetic SVC fits** for software portability checks; these are separate from the **one 4,005-row study fit**. They cover unseen synthetic margins, sign, batch invariance, numeric loading and failure contracts, exclusion of rejected strong boxes from composition, and complete baseline fallback if the combined guard fails.

The independent audit passes **31 checks** across all nine arms. It reconstructs every primary calibration trial and the combined check, independently matches detections and endpoint/pair outcomes, verifies every DEV score join, and confirms the sole regression relative to R133. One held-out crop's direct RBF margin agrees within **4.44e-16**. The native all-fit parity is checked as a source-bound recorded result; the auditor does not claim to have refitted the model or rerun that native comparison independently.

The model/policies are sealed at **07:07:01.887736 UTC**, before DEV scoring starts at **07:07:13.000491 UTC** on 26 December 2026. TRAIN calibration descriptions inherited from the generic comparison routine do not constitute DEV improvement.

The twenty repeatedly used DEV photographs share a source video with part of TRAIN; the detector also trained on the verifier-calibration photographs, and DEV influenced initializer selection. These are adaptive development results. They do not establish unseen-recording behavior, a calibrated probability, a future zero-loss guarantee or a universal failure of nonlinear classifiers. Preserve the R133 optional candidate, all failed R135 arms, accepted labels, native detector behavior and the historical R100 manuscript.

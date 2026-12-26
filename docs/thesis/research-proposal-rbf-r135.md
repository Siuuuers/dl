# R135: a nonlinear classifier for the fixed proposal features

26 December 2026, Asia/Hong_Kong.

**Executed result: the fixed RBF classifier did not improve the current helper.** Admission, rejection and the predeclared combined policy each return the original baseline records: **7 misses / 19 extras**, compared with **7 / 18** for R133/R134 rejection. Preserve this adverse result and do not adopt the R135 model. The [complete evidence and reproduction instructions](evidence/proposal-rbf-r135/README.md) include every control and new arm.

## Question and controls

[R134](research-proposal-adequacy-r134.md) adds 403 inadequate-overlap examples to the linear verifier's supervision but returns exactly the R133 rejection output: seven misses / eighteen extras. Its admission policy still abstains. R135 asks whether a different classifier family can make more useful decisions from those same features and labels.

The [fixed protocol](evidence/proposal-rbf-r135/protocol.json) specifies one RBF support-vector classifier before R135 feature reconstruction, fitting, calibration or DEV scoring. All 4,005 ordered examples and their labels must reproduce R134's array hashes. The mean and scale arrays are reused exactly from R134, retaining the same TRAIN-only normalization. The HOG crop, descriptor, accepted labels, 112/30 photograph partition, detector export and candidate floors remain unchanged.

The direct comparison is against R133/R134 rejection, not only the bare detector. The experiment retains the first outcome, including a null result or harm. The repeated DEV collection remains adaptive development evidence.

## Classifier-family intervention

The binary RBF decision function is

\[
f(\mathbf h)=\sum_{i\in SV}c_i
\exp\left[-\gamma\left\|(\mathbf h-\boldsymbol\mu)/\boldsymbol\sigma-\mathbf s_i\right\|^2\right]+b.
\]

The support vectors are selected from the standardized fit examples. The output is an SVM decision margin, not a logistic logit, a continuous IoU prediction or a calibrated probability. The official scikit-learn 1.8 documentation describes this representation and exposes the support vectors, coefficients and intercept needed for a portable implementation [1,2].

Use one fixed `SVC` recipe: C=1, RBF kernel, gamma resolved by the documented `scale` rule on the exact standardized FIT matrix, balanced classes, tolerance 0.001, shrinking enabled, 256 MB kernel cache, probability estimation disabled and a 100,000-iteration solver cap. The recorded random-state value is 133, but it has no effect when probability estimation is disabled. Require successful convergence; there is no C, gamma or kernel search.

This changes both the decision surface and the training objective relative to logistic regression. Equal numerical C values do not imply equal regularization across the objectives. A positive result would support this fixed classifier-family alternative, without identifying nonlinearity alone as the cause.

## Portable inference and provenance

Store the exact numerical model as JSON metadata/scaler and compressed NPZ arrays. The NPZ contains float64 support vectors and dual coefficients with integer support indices, loads with `allow_pickle=False`, and is bound by a digest. Validate dimensions, dtypes, class order, finite values, source versions and convergence.

Portable scoring uses float64 squared Euclidean distances, a fixed row-batch size of 64, the RBF exponential and a row-wise reduction. Compare every fit-row margin with the native fitted SVC before calibration, with prospective absolute and relative tolerances of 1e-9. Synthetic unseen-row tests check general scoring behavior. Kernel scoring adds an explicit compute/storage cost; measure it rather than assuming the small linear helper's runtime still applies.

The original frozen detector is not executed or updated. The same source originals supply the HOG crops, and existing native arrays supply DEV proposals. The new model, all calibration records and selected policies are sealed before DEV feature scoring. Every old control remains source-bound and unchanged.

## Primary policies and separate integration check

The two primary comparisons reuse the existing calibration rules. Admission preserves original baseline outputs and accepts weak candidates only when calibration loses no detected reference and adds no unmatched image/anchor identity. Rejection removes as many calibration extras as possible while preserving every baseline-detected reference. Both select fresh thresholds from SVC margins. The old numerical cutoffs are not transferred.

For compatibility with the existing policy ledger, a field named `threshold_logit` may still carry a number. Its R135 `score_kind` is explicitly `svm_decision_margin`; the legacy field name does not turn the score into a logit or probability.

Before fitting, the protocol also specifies one **secondary integration check**: apply the selected rejection rule, then the selected admission rule using only original lower-floor candidates with native confidence <=0.25. Rejected strong baseline proposals cannot be added back. The thresholds come directly from the two primary TRAIN calibrations; there is no additional threshold grid or fit.

Evaluate that single composition on calibration. If it loses any original baseline-detected reference or introduces any new unmatched image/anchor identity, its selected output falls back to the original baseline. Retain both the attempted composition and selected outcome. All three new policies are then reported together. This is a separate integration comparison, not part of the isolated classifier-family claim, and it never cascades the R133 or R134 models.

## Interpretation and boundaries

Further strict improvement uses the existing R134 criteria against R133 rejection's seven misses / eighteen extras: no previously detected reference lost; neither primary count worsened and at least one improved; no new empty-scene output; no lost available endpoint, worsened common endpoint error or lost five-/ten-pixel pair; and unchanged retained records. Complete identity ledgers remain necessary because equal detection counts can conceal changed matches and corners.

A candidate that improves one count but violates another preservation condition is a tradeoff. The historical seed-46 result remains ten misses / fifteen extras, with two more ten-pixel pair successes than the R127 comparator; it is not automatically replaced by a detection-only comparison.

No post-DEV parameter revision, accepted-label change or automatic live promotion belongs to this experiment. The twenty reused DEV photographs share a known recording with part of TRAIN, the verifier-calibration photographs trained the detector, and DEV influenced initializer selection. These results cannot establish unseen-recording performance or a future no-loss guarantee. A verifier also cannot recover a front that has no adequate proposal in its fixed candidate pool.

## Executed fit, calibration and cost

The actual run reconstructs all 4,005 ordered HOG rows and labels and matches both R134 array hashes before the study fit. The 3,454 positive and 551 inadequate/background examples, 112 fit photographs, 30 calibration photographs and exact parent scaler remain unchanged. One SVC fit converges after 1,757 iterations. It uses **1,244 support vectors**, comprising 523 negative and 721 positive examples, with resolved gamma **0.0006172839506172842**. There are no new detector forwards, detector updates, scaler fits or hyperparameter trials.

The [model JSON](evidence/proposal-rbf-r135/fit/model.json) contains 85,924 bytes. Its hash-bound [numeric support payload](evidence/proposal-rbf-r135/fit/support-vectors.storage.json) contains 14,155,083 bytes, approximately 14.2 MB. All-fit native-versus-portable decision margins agree to a maximum absolute difference of **1.5721e-13**, within the prospective absolute and relative tolerances of 1e-9. Feature reconstruction, fitting and calibration take **68.27 seconds** in the recorded CPU workspace. These are measured research costs; the larger artifact does not bring a recognition gain in this experiment. See the [fit summary](evidence/proposal-rbf-r135/fit/fit-summary.json).

For publication, the exact sealed NPZ is stored in two ordered binary parts of 8,388,608 and 5,766,475 bytes because its base64 upload exceeded the connector's 16 MiB request-body limit. This transport-only change follows the completed experiment and preserves the model digest, scores and seal. Before reproduction or evaluation, run `python scripts/materialize_proposal_rbf_r135.py` from the repository root. The standard-library utility verifies both parts and the complete artifact before restoring the intentionally untracked `fit/support-vectors.npz`. It leaves an identical existing file unchanged and refuses to replace a differing file. The [storage manifest](evidence/proposal-rbf-r135/fit/support-vectors.storage.json) and [four-check validation receipt](evidence/proposal-rbf-r135/storage-validation.json) document the packaging; there is no additional fit or score pass.

The calibration population contains 528 fronts. The original operating point has six misses and twelve extras. Admission examines 74 weak-proposal margin thresholds; every threshold recovering any front introduces **at least 25 new unmatched image/anchor outputs**. Admission therefore selects no additions. Rejection examines 534 baseline-margin breakpoints and chooses the strict rule **margin < -1.0812968226670492**. This removes only `new_000123/A14605` on calibration, yielding six misses and eleven extras while preserving detected fronts and available corner errors.

The single combined calibration check passes its two guards. Because admission abstains, that composition is identical to rejection; it is not a third independently fitted model. The [calibration ledger](evidence/proposal-rbf-r135/fit/calibration.json.gz) preserves all primary trials and both attempted and selected composition outcomes. Interpretation strings inherited from the generic comparison routine inside this TRAIN ledger refer to calibration behavior, not DEV improvement.

The fitted artifacts, all thresholds and source/input identities are [sealed](evidence/proposal-rbf-r135/fit/sealed-fit.json) at **07:07:01.887736 UTC**, before the [DEV scoring start](evidence/proposal-rbf-r135/dev/evaluation-start.json) at **07:07:13.000491 UTC** on 26 December 2026.

## Development outcome and sole regression

All nine arms remain in the [saved results](evidence/proposal-rbf-r135/dev/results.json): the original baseline, unverified lower floor, two R133 policies, two R134 policies and three R135 policies.

| Saved output policy | Matched fronts | Misses | Duplicate extras | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original R127 baseline | 659 | 7 | 1 | 18 | 19 |
| Unverified score > 0.10 | 664 | 2 | 4 | 97 | 101 |
| R133 admission | 659 | 7 | 1 | 18 | 19 |
| R133 rejection | 659 | 7 | 1 | 17 | 18 |
| R134 admission | 659 | 7 | 1 | 18 | 19 |
| R134 rejection | 659 | 7 | 1 | 17 | 18 |
| R135 admission | 659 | 7 | 1 | 18 | 19 |
| R135 rejection | 659 | 7 | 1 | 18 | 19 |
| R135 combined | 659 | 7 | 1 | 18 | 19 |

The three R135 output sets are exactly the original baseline prediction records. Relative to R133 rejection, each retains the extra **`new_000089/A17078`**, whose SVC margin is **-0.5815313649124605**. It lies above the rejection cutoff, so the new rule keeps it. This is the sole regression relative to the existing helper; no new miss is recovered. The correct A9514 detection of neighboring reference R042 remains unchanged, as do its available corner and unknown-corner semantics.

All 659 matched reference/anchor identities and all 1,218 available endpoint errors remain unchanged. Five-pixel complete pairs remain 570/583 and ten-pixel pairs 581/583. The known-corner groups remain 583/583 two-known, 57/60 one-known and 19/23 zero-known detections, and all three empty DEV photographs remain empty. These preserved quantities do not cancel the extra output: the strict comparison correctly rejects all three R135 arms as improvements over R133's seven misses/eighteen extras.

DEV scoring processes 764 valid lower-floor proposals and retains one invalid-ROI abstention. Original-image reading, hash verification, HOG extraction and kernel scoring total **3.206 seconds** across twenty images, with a median of **137 ms per image**. The measurement includes three empty images and excludes the detector, which is not executed. It is not a production latency guarantee or a controlled deployment speed comparison.

## Validation and retained conclusion

Six focused software tests pass. A single suite execution includes two separate 32-row synthetic SVC fits, one for portable inference and one native oracle; these are distinct from the **one real 4,005-row study fit**. The tests cover native/portable margins on fit and 145 unseen synthetic rows, class sign, batch invariance, numeric-only artifact loading, contract failures, combined-policy exclusion of rejected strong boxes and complete baseline restoration when its guard fails.

The [independent audit](evidence/proposal-rbf-r135/independent-audit.json) passes **31 checks**. It verifies all input and source bindings, all nine arms with an independent scalar matcher, every calibration trial and threshold choice, the combined guard, every DEV score/outcome join and preserved endpoint/pair identities. An independent direct RBF calculation on one held-out crop agrees with its recorded margin within 4.44e-16. The audit does not refit the study model or create an independent recording.

**Retain the simpler R133 helper as the existing optional research candidate.** The fixed RBF alternative has larger storage and kernel-scoring costs and fails to preserve its one-extra benefit. This result does not show that all nonlinear classifiers are inferior, that HOG can never help recovery, or that data insufficiency is the sole remaining problem. It establishes the outcome of this particular classifier-family intervention with its unchanged features, labels and decision rules.

The same-video overlap, repeated DEV inspection, detector-in-sample calibration and initializer-selection history still apply. No accepted labels, native detector geometry/scores, current application defaults or source-bound R100 manuscript change. No model was selected by searching DEV thresholds, and no post-result retuning belongs to R135.

## References

1. scikit-learn 1.8.0. [SVC API documentation](https://scikit-learn.org/1.8/modules/generated/sklearn.svm.SVC.html), accessed 26 December 2026.
2. scikit-learn 1.8.0. [Support Vector Machines user guide](https://scikit-learn.org/1.8/modules/svm.html), accessed 26 December 2026.

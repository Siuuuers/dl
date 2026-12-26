# R134: supervising inadequate overlapping proposals

26 December 2026, Asia/Hong_Kong.

## 1. Executed result: no incremental improvement

**R134 rejection returns exactly the same output records as R133 rejection: seven misses and eighteen total extras.** Admission abstains and returns the bare detector's seven misses / nineteen extras. The expanded-supervision hypothesis therefore produces no further development improvement under this fixed recipe. Its first result is retained in full.

| Output policy | Matched fronts | Misses | Duplicate extras | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bare R127 score > 0.25 | 659 | 7 | 1 | 18 | 19 |
| Lower-floor control > 0.10 | 664 | 2 | 4 | 97 | 101 |
| Frozen R133 admission | 659 | 7 | 1 | 18 | 19 |
| Frozen R133 rejection | 659 | 7 | 1 | 17 | 18 |
| R134 admission | 659 | 7 | 1 | 18 | 19 |
| R134 rejection | 659 | 7 | 1 | 17 | 18 |

All 659 matched reference/anchor identities and all 1,218 available endpoint errors remain unchanged. Five-pixel pairs remain 570/583, ten-pixel pairs 581/583, and all three empty DEV photographs remain empty. R134 rejection removes only `new_000089/A17078`, already removed by R133; R042 remains correctly detected by A9514. Relative to R133 rejection, the abstaining admission arm restores that extra because it returns the original baseline. The [complete results](evidence/proposal-adequacy-r134/dev/results.json) distinguish those comparisons.

The actual fit uses all 4,005 declared examples, converges in 93 iterations, and takes approximately 39.93 seconds including feature extraction and calibration. It makes one new classifier fit and zero detector forwards or updates. The model and thresholds are sealed at 06:54:17 UTC, before DEV scoring starts at 06:55:06 UTC on 26 December 2026. The separate DEV crop/HOG/scoring pass takes approximately 1.97 seconds in this workspace; it is not a production latency benchmark.

Calibration selects rejection at margin < -18.956864878380085. It removes `new_000123/A10328` and `new_000123/A14605`, preserving all previously detected calibration fronts. This is a different removal pair from R133 even though both reduce calibration extras from twelve to ten. Every R134 admission threshold recovering any calibration front adds at least **fifteen** extras, compared with eight in R133. The admission abstention is therefore preserved; the changed learning problem does not provide better recovery ordering under this criterion.

Six focused software tests passed. A [33-check independent audit](evidence/proposal-adequacy-r134/independent-audit.json) verifies all six output arms, every endpoint error, all 608 calibration trials, the exact supervision change, source/input bindings and a held-out crop. The [standalone report receipt](evidence/proposal-adequacy-r134/delivery.json) records five byte-exact originals, all displayed rectangle/corner coordinates and working button handlers. Native browser rendering and mobile layout were not exercised.

The result does not establish that inadequate-box supervision is generally useless. It closes this particular one-fit, fixed-feature treatment. The next separately fixed [R135 classifier-family experiment](research-proposal-rbf-r135.md) keeps these exact examples and fitted scaler while changing the decision function; R134 is not retuned around its DEV outcome. The existing R133 helper remains the simpler artifact for the identical observed rejection behavior.

## 2. Question and fixed comparison

Can the separate appearance helper improve proposal selection when its supervision includes boxes that overlap real visible cassette fronts but localize them inadequately?

R133's fixed rejection helper changed the R127 zero-added-rotation seed-47 comparator from seven misses / nineteen extras to seven / eighteen. Its admission policy abstained. The [R134 protocol](evidence/proposal-adequacy-r134/protocol.json) fixes one follow-up before R134 feature extraction or fitting: add the previously ignored overlapping inadequate TRAIN proposals to the negative class while keeping the descriptor, fitting recipe, photograph split, detector, candidate universe and policy selection rules unchanged.

The immediate comparator is R133's seven misses / eighteen extras. The older retained seed-46 research result remains ten / fifteen, with 570/583 five-pixel and 583/583 ten-pixel pairs; the R127/R133 comparator has 570/583 and 581/583 respectively. Improving a helper on R127 does not by itself establish an unconditional best checkpoint across detection and corner outcomes.

## 3. Research motivation

IoU-Net distinguishes classification confidence from localization confidence: recognizing object content and assessing the fit of a bounding box are different tasks [1]. Its trained predictor can accompany a frozen detector, but it uses a deep model and continuous IoU targets. Its training also excludes sampled boxes below IoU 0.50, so it is not direct precedent for this experiment's added binary negatives.

Generalized Focal Loss discusses the risk of quality predictions on negatives when quality supervision covers only positives, and develops joint classification/localization-quality supervision [2]. This motivates examining R133's omitted inadequate proposals. R134 does not implement GFL, alter the native detector loss or introduce quality awareness to YOLO for the first time. It is a separate crop-verifier supervision ablation using the existing logistic recipe. Neither paper establishes that it will improve cassette recognition.

The visible-front target remains unchanged. A poorly localized box can contain real cassette pixels. The added label means that this proposal fails the fixed geometric adequacy criterion, not that the crop depicts physical background. Adequate duplicate crops remain ignored by this independent crop classifier: redundancy depends on other predictions, while the cropped object can be real and well localized.

## 4. One expanded-supervision treatment

The authenticated R133 fit ledger contains the following fixed groups. R134 changes only the partial-overlap group.

| Proposal group | R133 treatment | R134 treatment | Rows |
| --- | --- | --- | ---: |
| Selected adequate front | Positive | Same positive | 3,454 |
| No intersection with any annotated front | Negative | Same negative, distinct status | 148 |
| Positive intersection, maximum IoU below 0.50 | Ignore | Inadequate-proposal negative | 403 |
| Repeated adequate representative | Ignore | Same ignore | 61 |
| Multiple eligible reference owners | Ignore | Same ignore | 7 |
| Invalid geometry | Ignore | Same ignore | 52 |

The added 403 rows occur in 93 fit photographs. Their maximum IoUs range up to 0.496437; 39 are at least 0.45 and eight are at least 0.49. These near-boundary cases remain included under the fixed criterion. No new exclusion band is selected after inspecting outcomes.

All 3,454 positive image/anchor/reference identities must match the parent ledger exactly, including 2,939 two-known-corner, 406 one-known-corner and 109 zero-known-corner fronts. There is no minimum visible size, typical-dimension test or requirement for two known corners. Existing accepted image labels remain unchanged.

The learning recipe stays HOG with 1,620 values from the original RGB crop, the same grayscale resize and normalization, a fit-only StandardScaler and one L2 logistic fit with C=1, balanced classes, `lbfgs`, `random_state=133`, a 2,000-iteration limit and one fitting thread. The fit seed stays 133 to isolate the data treatment. Whole photographs retain the exact 112 fit / 30 calibration partition.

Expanding negatives from 148 to 551 changes fitted scaler moments and automatic class balancing. Under the unchanged balanced-class rule, the positive per-row factor changes from about 0.5214 to 0.5798 and the negative factor from 12.1689 to 3.6343. These are expected consequences of expanding supervision, not fixed numerical weights. There is no regularization, feature-family, context-padding or architecture search in this experiment.

## 5. Calibration, evaluation and decision rules

R134 reuses the authenticated 142-image R133 detector export. That export correctly retains its original R133 protocol binding; the new supervision study records its own protocol and source binding separately. No new detector forward or weight update is needed. The portable linear-model schema remains compatible with the unchanged R133 numerical core, with explicit R134 experiment and target metadata.

The new model's margins are recalibrated on the same thirty TRAIN calibration photographs. The old numerical cutoff is not transferred. Admission preserves baseline outputs and chooses only a threshold that recovers a reference without losing a baseline-detected reference or adding any newly unmatched image/anchor identity. Rejection maximizes removed extras while preserving every baseline-detected reference. Ties, suppression, native-score ordering and invalid-ROI handling stay identical to R133. The policies are evaluated separately, without a cascade.

The fit model, every calibration trial, selected policies and source/input identities must be sealed before DEV feature scoring. The first completed result is retained. Evaluation replays the same twenty R116 photographs and 666 fronts, with the bare R127 baseline, lower-floor control and both frozen R133 policies as controls.

Further strict improvement requires no lost R133-detected front; misses and total extras both no worse with at least one lower; no new empty-scene output; no lost endpoint availability or worsened common endpoint error; and no regression in complete-pair success. Full reference/anchor changes remain visible even when counts agree. A benefit accompanied by a failed preservation condition is reported as a tradeoff. This development success check does not change the inherited calibration rule.

## 6. Scientific scope

R134 is an adaptive continuation informed by previous development results. Its prospective fit/calibration seal prevents a new threshold choice from its DEV outcomes; it does not make the repeatedly inspected collection an independent test set. The thirty verifier-calibration photographs trained the detector, and all twenty DEV photographs share a known video with 106 TRAIN photographs. The supplied initializer also used DEV for model selection.

The experiment cannot establish calibrated correctness probability, unseen-recording performance or a future guarantee against lost detections. A fixed accept/reject helper cannot recover a reference absent from its candidate pool. No accepted labels, detector weights, application defaults, historical research checkpoint selection or source-bound R100 manuscript are changed automatically.

## References

1. Jiang, B., Luo, R., Mao, J., Xiao, T., and Jiang, Y. “Acquisition of Localization Confidence for Accurate Object Detection.” ECCV, 2018. [Official paper](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Borui_Jiang_Acquisition_of_Localization_ECCV_2018_paper.pdf).
2. Li, X., Wang, W., Wu, L., Chen, S., Hu, X., Li, J., Tang, J., and Yang, J. “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection.” NeurIPS, 2020. [Official proceedings paper](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf).

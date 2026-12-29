# R142: a TRAIN-calibrated alternate-head selector

30 December 2026, Asia/Hong_Kong. Completed CPU inference and helper fitting, followed by one sealed development evaluation. This continues the [R141 proposal](evidence/real-return-r141/next-study.md) on the completed [R139 candidate from PR219](https://github.com/Siuuuers/dl/pull/219). The [experiment evidence](evidence/head-selector-r142/README.md) contains the prospective protocol, source seals, fit, calibration, evaluation and audits.

## 1. Decision and exact result

The fixed selector recovers three fronts and adds four total extras. It changes the R139 candidate primary result from **654 matched / 12 misses / 14 extras** to **657 / 9 / 18**. No previously detected reference identity is lost. This is a recognition tradeoff, and it fails the existing joint miss/extra improvement criterion. It is not adopted as an application default.

| Fixed output set | Matched fronts | Misses | Total extras | Duplicates | Five-pixel pairs | Ten-pixel pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R139 candidate primary | 654 | 12 | 14 | 0 | 569/583 | 582/583 |
| R142 selected admission | 657 | 9 | 18 | 1 | 569/583 | 582/583 |
| R139 candidate alternate alone | 661 | 5 | 27 | 1 | 570/583 | 582/583 |
| Historical R127 primary | 659 | 7 | 19 | 1 | 570/583 | 581/583 |
| Historical optional R133 rejection | 659 | 7 | 18 | 1 | 570/583 | 581/583 |

The first three rows share the frozen R139 candidate checkpoint. The last two provide historical context, not a paired R139 training control. R142 has two more misses than the optional R133 policy at the same total-extra count; the corner comparison is also retained rather than folded into one unqualified ranking. Both R116 and R111 give identical aggregates on the same predictions, not independent replication. All three empty development photographs remain empty, and the final R142 development outputs have no invalid boxes.

This study performs **144 actual frozen-detector CPU forwards**, comprising one parity image and 143 TRAIN photographs, and **one helper-classifier fit**. Both trained heads are decoded from each shared forward. Development uses the authenticated saved R139 arrays and adds zero detector forwards. Detector parameters receive no optimization updates.

## 2. Hypothesis and relation to earlier work

R141 found seven reference identities detected by the alternate head but missed by the primary head. The alternate also produces more extras. The question was whether two-head confidence and geometric agreement contain enough information for a small selector to retain useful additions.

This differs from R133–R136's HOG crop-appearance verifiers. R142 uses no image descriptor, additional neural network, image filter, box expansion or corner-completion rule. It consumes boxes and scores already produced by the two trained heads. YOLOv10's dual-assignment discussion motivates inspecting the heads' distinct behaviors; its published inference strategy discards the one-to-many head. Our two-head helper is therefore a separate project experiment, not a reproduction of that paper's deployment method or gains [1].

The exact hypotheses, supervision, feature equations, candidate pool, conflict handling and calibration tie-break were recorded in `protocol.json` before the first detector forward. The exporter/core/stager source seal preceded export, and the fit/evaluation source seal preceded the single helper fit. The complete fitted model, calibration trials and chosen policy were sealed before development helper scoring. The original development diagnosis motivated the research question, so the study is not a previously untouched holdout experiment.

## 3. Eight features and one linear rule

Let \(b\) denote an already accepted alternate-head proposal with detector score \(s_a\). Let \(p_j\) denote valid, original-coordinate boxes from the primary head's native top-300 pool, with scores \(s_j\). This support pool includes weak scores below 0.25 and receives no further suppression. It supplies features only: possible output additions still come exclusively from the alternate head's unchanged final outputs above 0.25.

Choose support using

\[
j^*(b)=\operatorname*{arg\,max}_j s_j\operatorname{IoU}(b,p_j).
\]

Native pool order breaks ties. If the pool is empty or the maximum product equals zero, support is explicitly absent; an unrelated first box is not selected. Probabilities are clipped to \([10^{-6},1-10^{-6}]\) before a logit. A dimension floor of \(10^{-6}\) pixels prevents numerical failure and is not a minimum visible-front rule.

The eight features, in their sealed order, are:

| Feature | Definition and purpose |
| --- | --- |
| Alternate score | \(\operatorname{logit}(s_a)\), the proposing head's score |
| Primary support score | \(\operatorname{logit}(s_{j^*})\), including weak primary evidence |
| Support overlap | \(\operatorname{IoU}(b,p_{j^*})\) |
| Weighted support | \(s_{j^*}\operatorname{IoU}(b,p_{j^*})\) |
| Relative width | \(\log(w_b/w_{j^*})\) |
| Relative height | \(\log(h_b/h_{j^*})\) |
| Edge distance | \(\min(x_{\min}/W,y_{\min}/H,(W-x_{\max})/W,(H-y_{\max})/H)\) |
| Accepted-primary overlap | Maximum IoU with any already accepted primary box |

Missing support gives a raw support score of zero before clipping, and zero for its IoU, weighted support and log size ratios. An empty accepted-primary output gives a final feature of zero. No reference label, image identifier or corner visibility enters these features. Boxes are never resized to a typical physical cassette size.

Fit-only standardization gives \(z=(x-\mu)/\sigma\), with scale one for constant features. One balanced L2 logistic classifier produces the margin

\[
g(b)=\beta_0+\beta^{\mathsf T}z(b).
\]

The fit uses `C=1`, `liblinear`, `dual=False`, `class_weight="balanced"`, seed 47, tolerance \(10^{-8}\), at most 2,000 iterations, and one numerical fitting thread. It converges in eleven iterations. With `intercept_scaling=1`, liblinear regularizes the synthetic intercept feature as well as the eight coefficients; the intercept is not unpenalized [2]. The serialized model is 2,844 bytes and reproduces the fitted estimator's margins within the predeclared numerical check. Its margin is an adequacy-ranking score, not an established probability of correctness.

The policy preserves every primary output record and its original order. Candidates satisfying \(g(b)\ge\tau\) are considered in descending helper margin, then descending alternate detector score, then ascending native anchor ID. An addition is rejected if its IoU with any protected primary output or previously admitted addition is **strictly greater than 0.50**. Equality is retained. There is no extra merged top-300 truncation: at most 600 records are possible. Every added box, original detector score and corner record is unchanged.

## 4. Data, supervision and the calibration result

The original 142-image R133 split is reused exactly: 112 fitting photographs and thirty calibration photographs. The newly qualified `frame_0127` joins fitting only, giving **113 fit / 30 calibration** photographs. All 143 photographs trained the frozen R139 detector; calibration is held out from the helper, not the entire pipeline. The source union contains 4,041 fronts and thirteen empty photographs.

Training examples come from all accepted alternate outputs in fitting photographs, including proposals that conflict with an accepted primary box. An adequate proposal must overlap exactly one reference at IoU at least 0.50. Among multiple unique-owner adequate proposals for one reference, highest IoU selects the representative, followed by higher detector confidence and lower anchor ID. Multiple-owner and other adequate duplicate proposals remain explicitly excluded. Proposals whose maximum same-class reference IoU is below 0.50 are inadequate-geometry negatives, including partially overlapping cassette material.

The actual fit uses **3,481 positives and 148 negatives**: 123 partial-overlap negatives and 25 with zero reference intersection. Thirteen adequate duplicates and three multiple-owner proposals are excluded. A zero-reference-overlap label does not independently establish physical background, and an inadequate partial-overlap box is not called an image with no cassette.

The primary head detects 523 of the calibration set's 528 fronts, with five misses and fifteen extras. Four of those missed fronts have adequate accepted alternate proposals. One conflicts with a protected primary output, leaving **three** individually available admission opportunities. Thus the 528 reference instances do not provide 528 independent examples of useful recovery.

The fixed calibration gate requires at least one recovered front, no lost baseline matched identity and no increase in total extras. It evaluates twelve distinct scores among candidates not blocked by protected primary boxes, plus explicit abstention. Feasible thresholds are ranked by most recoveries, then fewest extras, then highest threshold. Scores come from the reloaded serialized model, not a separate estimator path.

The selected threshold is

\[
\tau=-4.583577276830993.
\]

It recovers `new_000128/R025`, a zero-known-corner front, and changes calibration **5 misses / 15 extras to 4 / 15**. No baseline matched identity, endpoint error or complete-pair result changes. Every lower recorded threshold adds at least one extra. At the least restrictive trial, three fronts are recovered but nine extras are added. The full twelve-trial ledger remains available; no threshold is subsequently selected from development outcomes.

## 5. Development: all seven additions and the matching blind spot

The selected policy adds seven output records across six development photographs:

| Added output | Result after unchanged greedy matching |
| --- | --- |
| `new_000008/one2many/A16958` | Recovers `R033` |
| `new_000008/one2many/A17118` | Recovers `R034` |
| `new_000010/one2many/A10489` | Recovers `R032` |
| `new_000009/one2many/A16184` | New other extra |
| `new_000054/one2many/A9495` | New other extra |
| `new_000088/one2many/A17089` | New other extra |
| `new_000089/one2many/A9847` | Matches already-detected `R055`; retained primary `A10007` becomes a duplicate extra |

This last case is important: keeping every original prediction byte-identical does **not** guarantee that every original prediction remains the match owner. The scorer sorts by original detector confidence. The added alternate wins the existing R055 match, while the unchanged original output remains in the list and is counted as a duplicate. The number of detected reference identities is preserved, but a prediction's matching role changes. A pairwise prediction-IoU rule can also permit two boxes that each match one reference; prediction overlap and shared reference ownership are different relations.

The bookkeeping identity is exact:

\[
\Delta FP=N_{\mathrm{added}}-\Delta TP
          =N_{\mathrm{added}}-N_{\mathrm{gained}}+N_{\mathrm{lost}}.
\]

Here \(7-3+0=4\) additional extras. The four new-extra identities comprise three added alternate outputs and one retained primary output whose ownership changed. The result must not be described as four unmatched added boxes.

There is also a useful mathematical restriction for this exact implementation. Under unchanged old prediction scores/order, unchanged reference-IoU preferences, and pure appending with no subsequent suppression or truncation, inserting one prediction gives \(\Delta TP\in\{0,1\}\) and cannot remove an already matched reference identity. Its downstream reassignment moves at most one newly occupied reference through the confidence-ordered matcher. Consequently \(\Delta FP=1-\Delta TP\in\{0,1\}\): an append-only helper cannot reduce existing total extras under this contract. To hold extras constant, the final additions must collectively create as many new matches as added records. Prediction ownership and available corner measurements can still change. The [scoped proof](evidence/head-selector-r142/append-matching-lemma.md), written after the experiment, does not apply to box fusion, score changes, output truncation or other matching rules. Explicit matching/loss checks remain in the sealed software.

All 1,217 previously available endpoint errors are unchanged exactly. Two newly available known endpoints belong to R033 and R034, increasing availability to **1,219/1,226**. No endpoint is lost. R032 and the reassigned R055 have zero known reference corners. Complete-pair results remain **569/583 within five pixels and 582/583 within ten pixels**. The improved endpoint-availability count does not mean that existing corner coordinates became more accurate.

All seven R141 alternate-only recovery opportunities survive the protected-primary conflict gate on development. Three are selected; four remain below the fixed selector threshold: `new_000008/R007`, `new_000056/R016`, `new_000058/R020`, and `new_000088/R057`. Five other misses have no adequate proposal in the accepted alternate pool. The maximum bipartite matching bound is 661/666 both before and after primary-conflict pruning, but that reference-aware calculation ignores addition conflicts, helper ranking and fixed greedy matching. It is not a usable 5-miss/14-extra policy.

## 6. Execution and verification

The original R139 candidate checkpoint bytes, wrapped parts and outer return archive are authenticated before loading. The candidate file has 21,740,782 bytes and SHA256 `b38ac3a99f63f8669776e00689ad5a4c24e6378b4e0bf09d0de5d67d53b5277d`. Original image and TRAIN label bytes are authenticated separately. No new accepted data release is implied.

The isolated inference environment uses Torch 2.14.1+cpu, TorchVision 0.29.1+cpu, Ultralytics 8.4.182, NumPy 2.4.6 and OpenCV headless 5.0.0.93. The required native implementation files match the recorded hashes. A fixed `new_000007` parity forward precedes TRAIN export. Its input tensor hash, both heads' strict 0.25 masks, native/final anchor order and all 52 selected feature-support identities are exact. Full support pool membership/order is also exact in this execution.

Maximum decoded coordinate error is 0.00048828125 pixels, below the predeclared 0.05-pixel bound. Maximum probability difference is approximately 0.000003338, below 0.0001. The largest feature difference is approximately 0.00001343, below the fixed 0.01 dimensionless bound. CPU arrays are numerically qualified, not bit-identical to the historical GPU arrays. The checkpoint tensor state is authenticated and unchanged across export.

The TRAIN export performs exactly 143 forwards, without labels reaching the detector. It retains 4,079 primary and 4,192 alternate outputs. One primary TRAIN box has zero clipped height (`new_000031/A14591`); it remains in the protected output and counts as an invalid other extra. Excluding invalid geometry from feature support must not silently delete it from detector output counts.

The fitting environment uses NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Numerical helper checks, independent feature/target/matching replay, serialized-policy application and report-control checks are documented in the evidence README. These verify software and measurement claims. They do not turn the reused development collection into independent recognition evidence.

## 7. What this establishes and what to do next

The study demonstrates actual information complementarity: a fixed, label-free runtime selector can recover some accepted-alternate opportunities. Its calibration precision does not carry over to development. This single eight-feature linear treatment therefore fails the project's joint criterion. It does not establish that all two-head methods fail, that every missed front lacks a proposal, or that data shortage alone caused the errors.

The effective recovery calibration support is small: five primary misses, three geometrically admissible opportunities, one selected recovery. Moreover, all calibration images trained the detector and the development set shares a source video with part of TRAIN. The finite-sample and repeated-selection limitations are central to interpreting another small helper result [3]. A classifier's sigmoid, one accepted calibration example and numerous software assertions do not establish a low future false-admission probability.

The independent post-fit census makes the supervision limitation more specific. Of 3,481 adequate positive fitting proposals, **3,467 conflict with a protected primary output and fourteen do not**. Those fourteen comprise eight zero-known, three one-known and three two-known-corner proposals. Of 148 inadequate negatives, 101 are free of primary conflict (84 partial-overlap and seventeen zero-intersection). This is a substantial difference between the fitting population and the residual proposals on which admission decisions matter. It is a descriptive finding after the outcome, not an ablation proving the cause of failure. The conflict-free count alone does not identify recoveries; the separate single-addition census below verifies the corresponding distinct recoveries.

The image-89 duplication identifies a second distinction: a geometrically adequate proposal can still be unnecessary because the front is already detected. A prospective helper target could measure **incremental usefulness conditional on existing outputs**, rather than adequacy alone. With protected output set \(P\), a TRAIN-only diagnostic can compute \(u(b\mid P)=TP(P\cup\{b\})-TP(P)\), together with lost-reference identities and \(\Delta FP=1-u\). These reference-aware quantities are supervision or diagnostics, never runtime features. Training a predictor for that new target has not been executed in R142. The small residual positive population and limited calibration support must be qualified before treating it as another reliable admission model.

The supplementary [TRAIN-only counterfactual census](evidence/head-selector-r142/incremental-admission-census.json) executes that calculation for 134 eligible proposals, without another fit, detector forward or development read. On the 113 fitting photographs, 122 proposals yield fifteen individually useful additions: fourteen are the original unambiguous adequate positives, and one was excluded for overlapping multiple eligible references. That fifteenth proposal remains excluded; a favorable metric does not resolve its ownership. The other 107 comprise 101 inadequately localized proposals, four adequate unmatched duplicates and two redundant matching-owner reassignments. On the thirty calibration photographs, twelve proposals yield three useful additions and nine inadequate ones; the three useful reference identities occur in only two photographs. The fitting set's fifteen metric-useful reference identities occur in ten photographs.

Thus a prospective, ambiguity-preserving residual fit would currently have only **fourteen useful positives and 107 non-useful negatives**. Those are qualified candidate counts for a future study, not a newly fitted classifier or an improved output policy. The census confirms that all fourteen original conflict-free positives are useful when tested individually; it does not show that their labels were wrong. It also confirms that six excluded adequate duplicates could supply a different negative target, meaning unnecessary admission rather than physical background. Several proposals that are useful in isolation can compete when admitted together, so the set-level policy still needs its own fixed calibration and matching check.

The minimal recommendation is to retain the simpler existing candidates and stop this fixed selector study. Do not combine R142 with R133's different-checkpoint verifier, change score cutoffs, or search successive feature families on these development cases and report the best survivor as independent evidence.

The next recognition hypothesis remains a separately qualified real-data treatment with broader source coverage of currently visible border-truncated and heavily obscured fronts. Its photo bank must include complete reviewed ownership, preserve held photographs, and document actual transformed target exposure. R139 already supplied 93 new-bank zero-known-corner targets and 25 new-bank targets with shorter input side at most twelve pixels after augmentation, so those regimes were not wholly absent. The next bank must offer a concrete coverage change rather than merely repeat one photograph more often. Any subsequent paired training comparison needs a fixed source/exposure schedule, final-checkpoint rule, unchanged evaluation and the proven continuation framework.

The thesis now has a measured sequence from candidate availability through selection and transfer failure. It can support a complete, bounded argument without adding another model solely to accumulate experiments. No new notebook is required for R142: export, fitting, calibration and development scoring have all completed.

## References

1. Wang et al. (2024), [YOLOv10: Real-Time End-to-End Object Detection](https://arxiv.org/html/2405.14458v1). Used for dual-assignment and head-behavior context, not as evidence of this helper's performance.
2. scikit-learn 1.8, [LogisticRegression documentation](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html). The executed estimator's regularization, class weighting and intercept semantics.
3. Cawley and Talbot (2010), [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). Finite-sample selection limitations; no cassette-specific bias magnitude is claimed.

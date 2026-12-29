# R143: residual usefulness as an admission target

30 December 2026, Asia/Hong_Kong. Two completed helper fits, calibration and one permitted fixed development evaluation. The [prospective protocol](evidence/residual-selector-r143/protocol.json) and [complete evidence](evidence/residual-selector-r143/README.md) continue the completed [R142 study](research-head-selector-r142.md).

## 1. Decision and measured result

The residual-usefulness treatment does not improve the current result. It changes the protected R139 primary output from **12 misses / 14 extras to 10 / 19**. Compared with R142's **9 / 18**, it has one more miss, one more extra and two fewer available endpoints. It is not adopted. The simpler residual-cohort ablation fails calibration and receives no development scoring.

| Output on the existing 20 photographs | Matched fronts | Misses | Total extras | Available endpoints | Five-pixel pairs | Ten-pixel pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R139 candidate primary | 654 | 12 | 14 | 1,217 | 569/583 | 582/583 |
| Published R142 selector | 657 | 9 | 18 | 1,219 | 569/583 | 582/583 |
| R143 B: residual usefulness | 656 | 10 | 19 | 1,217 | 569/583 | 582/583 |

All rows use the same R139 candidate checkpoint and 666-front development reference. The first two are authenticated existing comparators. R143 A is deliberately absent from the measurement table. Its null-threshold policy returns the primary output by construction, but that implication is not a newly executed development result. R116 and R111 rescore the same predictions and give identical results, not independent replications.

This study executes **two classifier fits, zero detector forwards and zero detector updates**. B is scored on twenty saved development frames once. A is scored on zero development frames. The source seal, completed fit seal and independent calibration audit precede B's evaluation. Existing application defaults, accepted labels and the source-bound R100 manuscript remain unchanged. No additional notebook is required for this completed study.

## 2. Why change the supervision?

R142 fitted 3,481 adequate positive proposals, but only fourteen remained eligible after excluding conflicts with protected primary predictions. Most fitting positives were therefore unavailable for admission under the protected-primary policy. Proposal conflict alone does not establish whether the corresponding reference front was detected. The TRAIN-only census also found six uniquely owned, adequately localized proposals that would add no new detected reference.

The distinction is between an adequate box and a useful addition. For a proposal \(b\) and protected output set \(P\), define the TRAIN-only target

\[
u(b\mid P)=TP(P\cup\{b\})-TP(P).
\]

A positive addition increases TP, loses no previously matched reference and does not increase total extras. A negative need not be physical background. It can be an adequate box for a front already detected. References define supervision and calibration outcomes only. They are never available to the runtime feature extractor or admission rule.

Hosang, Benenson and Schiele study learning non-maximum suppression from boxes and scores, making the selection of one useful output per object a learned problem [1]. This provides relevant context for distinguishing object appearance from output usefulness. R143 uses a small protected-prefix admission classifier, not their NMS network, architecture or reported benchmark results.

## 3. The two fixed fits

The existing 113/30 whole-photograph split is preserved. Both new fitting cohorts contain proposals from **62 of the 113 fitting photographs**, with their fourteen positive proposals occurring in ten photographs.

| Arm | Examples | Positive | Negative | What changes |
| --- | ---: | ---: | ---: | --- |
| A: residual original | 115 | 14 | 101 | Restrict the original R142 selected examples to valid proposals that do not conflict with primary outputs |
| B: residual usefulness, primary treatment | 121 | 14 | 107 | Add six unambiguous adequate-but-unnecessary proposals as usefulness negatives |

A first reproduces R142's representative selection on the complete alternate pool, then applies the conflict filter. Reselecting representatives only after filtering would change the ablation. All 115 common labels, feature values and support identities are preserved. B's extra six negatives are four unmatched duplicates and two redundant matching-owner changes. The useful but multiple-owner proposal `new_000006/A14854` remains excluded from fitting. A favorable count cannot resolve ambiguous ownership.

Both arms reuse R142's eight features, support selection, fit-only standardization, class-balanced L2 logistic classifier and admission policy. The classifier uses C=1, liblinear, seed 47, tolerance \(10^{-8}\), at most 2,000 iterations and one numerical thread. Both fits converge in eight iterations. Each cohort gets its own fitted scaler and corresponding class weights, so those changes are part of the specified fitting treatment. No hyperparameter or feature search occurs.

The runtime score remains

\[
g(b)=\beta_0+\beta^\mathsf{T}\frac{x(b)-\mu}{\sigma}.
\]

This is an uncalibrated ranking margin. Adding usefulness supervision does not make its sigmoid an established correctness probability. B's model metadata explicitly identifies its conditional-usefulness target, while preserving the compatible R142 numerical model format.

All primary records remain in original order. Possible additions are unchanged accepted alternate outputs with detector score strictly above 0.25. The margin threshold is inclusive. Candidate order is descending margin, descending detector confidence and ascending anchor ID. An IoU strictly greater than 0.50 with a protected primary or previous addition blocks admission. Equality is retained. There is no hidden-size completion, corner-availability gate, box modification or merged-output truncation.

## 4. Calibration distinguishes A from B

Each arm independently evaluates every distinct finite score among the same twelve eligible calibration proposals, plus abstention. The fixed gate requires at least one recovered reference, no lost baseline matched identity and no extra growth. Feasible choices are ranked by most recoveries, fewest extras and highest threshold. All twenty-four actual finite-threshold trials are retained.

| Arm | Calibration result | Fixed policy | DEV permission |
| --- | --- | --- | --- |
| A | No feasible threshold | Abstain, keep primary | No |
| B | 5 misses / 15 extras becomes 4 / 15 | Margin at least 1.4399061880204396 | Yes |

A ranks the non-useful `new_000123/A9836` first, at margin 1.5235027102477563. The useful `new_000128/A17336` follows at 1.4546441751688737. Any threshold that recovers a reference therefore already includes an extra.

B reverses the top two. The useful proposal reaches 1.4399061880204396 and the non-useful one reaches 1.4272748434159055. B's only feasible threshold admits the first and recovers `new_000128/R025`. The difference is about 0.01263 margin units, not a probability difference or an estimate of future reliability. Every lower recorded threshold adds extras.

Thus the six-example extension changes the calibrated decision in this fixed experiment. It does not demonstrate a development improvement. B's calibration result is the same one-recovery result achieved by R142, and is still supported by only one selected example. The calibration set contains three individually useful opportunities in two photographs, despite containing 528 annotated fronts overall.

## 5. Development: two recoveries and five additional extras

The model and all policies were sealed before B's development scoring. Its seven additions produce:

| Added alternate output | Matching outcome |
| --- | --- |
| `new_000009/A16184` | Other extra |
| `new_000010/A10489` | Recovers `R032` |
| `new_000011/A16264` | Other extra |
| `new_000054/A9495` | Other extra |
| `new_000058/A9527` | Recovers `R020` |
| `new_000088/A17089` | Other extra |
| `new_000089/A9847` | Takes the existing `R055` match, leaving preserved primary `A10007` as a duplicate |

Consequently,

\[
\Delta FP=7-\Delta TP=7-2=5.
\]

The five new extras comprise four added alternate outputs and one preserved primary output whose matching role changes. No R139-primary reference identity is lost. All 1,217 common available endpoint errors are exactly unchanged, with no new or lost endpoints. Both recovered references have zero known corners. Complete-pair counts remain 569/583 within five pixels and 582/583 within ten pixels. All three empty photographs remain empty and no invalid development output is introduced.

The comparator qualification is essential. Relative to R142, B loses the recoveries `new_000008/R033` and `R034`, gains `new_000058/R020`, and retains `new_000010/R032`. The two lost R142 recoveries account for two fewer available endpoints. “No lost fronts” must therefore always identify R139 primary as its comparator.

The [comparison summary](evidence/residual-selector-r143/comparison-summary.json) retains the exact set differences and calibration ranking change. It is a post-outcome descriptive report, not another threshold search or inference experiment.

## 6. Verification and interpretation

The [independent audit](evidence/residual-selector-r143/independent-audit.json) reconstructs all 134 isolated TRAIN additions and 4,192 eligibility records, both fitting cohorts, feature values, scaling, serialized-model margins, all calibration trials, policy decisions, matching, endpoints and B's development records. It performs zero refits. It also verifies that A has no development scores, predictions or evaluated result.

Five focused synthetic tests cover full-pool representative selection, ambiguous ownership, the exact overlap boundary, preservation of invalid primary output and avoidance of DEV access after abstention. The pre-development fit/calibration audit passes before the permitted evaluation. Numerical and source checks establish implementation correspondence, not independent recognition evidence.

The two-arm comparison supports a narrow conclusion: restricting training to the residual population does not yield a qualifying calibration rule, while adding six non-useful adequate proposals yields one. That rule fails to transfer its no-extra-growth behavior to development and performs worse than the published R142 selector. Neither treatment is adopted.

The small positive cohort is measured on photographs that trained the detector. It cannot establish how often useful recovery opportunities occur in unseen scenes or prove that insufficient physical data caused the failure. The detector-in-sample proposal distribution, small helper sample, feature limitations and the reused calibration collection remain possible contributors. Repeated model selection on finite data can itself create optimistic evaluation conclusions [2].

## 7. Research decision

This completes the predeclared two-fit study. Do not add another threshold, feature or third fit in response to these development cases. Preserve the simpler current pipeline and close this fixed eight-feature residual-helper comparison.

The next substantive work should change the information available to learning or qualify additional data, rather than continue selecting operating points on the same twenty photographs. A future proposal-training study could use predictions on photographs withheld from the detector's own training, if a valid clean initialization and a separately declared training budget are available. Merely excluding photographs during a final fine-tuning stage does not undo their use by an earlier initializer. That is a future design consideration, not an executed out-of-fold study or a promise of improvement. The existing held real-photo review queue remains available under its whole-photo ownership requirements.

The thesis can now report a completed supervision ablation, a calibration benefit that fails on development, and a concrete limitation of the available residual training population. No new recording, notebook or user decision is required to reproduce the measurements already completed here.

## References

[1] J. Hosang, R. Benenson and B. Schiele, “Learning non-maximum suppression,” CVPR, 2017. [Author project](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/object-recognition-and-scene-understanding/learning-nms) and [paper](https://arxiv.org/abs/1705.02950).

[2] G. C. Cawley and N. L. C. Talbot, “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,” Journal of Machine Learning Research, vol. 11, pp. 2079–2107, 2010. [Paper](https://www.jmlr.org/papers/v11/cawley10a.html).

# R140: TRAIN-only normalization refresh and the R139 Colab return

28 December 2026, Asia/Hong_Kong.

## Question and scope

Can one fixed recalculation of BatchNorm running statistics improve the existing R127 zero-added-rotation model, without changing learned weights or adding an inference component?

This is a separate hypothesis from R139's one-photo training treatment. [PR217](https://github.com/Siuuuers/dl/pull/217) contains successful R139 CPU and full-resolution GPU pilots, with no completed 200-pass pair or new recognition evaluation. Its [independent return audit](evidence/training-real-r139/colab-results/INDEPENDENT_AUDIT.md) and [continuation review](evidence/training-real-r139/colab-results/continuation-review.md) establish what completed and preserve the existing fresh full-run workflow.

R140's exact protocol and executable source were published at [`88ff5f2c3df5a8a236be558d48700dcacebc3c60`](https://github.com/Siuuuers/dl/commit/88ff5f2c3df5a8a236be558d48700dcacebc3c60) before the first new model forward. One variant is permitted. There is no layer selection, mixture with original buffers, batch-size search or development-selected threshold.

## Measured outcome

The fixed refresh does **not** improve the primary detection tradeoff. It increases misses from seven to eight while decreasing extras from nineteen to eighteen. No old miss is recovered. The newly lost zero-known-corner front is `new_000009/R057`. Keep the current recognition settings; retain this bounded negative result without trying another statistics mixture or threshold on the same DEV outcomes.

| Outcome | Fresh R127 baseline | Fixed BN refresh |
|---|---:|---:|
| Correctly matched fronts | 659 | 658 |
| Misses | 7 | 8 |
| Total extras | 19 | 18 |
| Duplicate extras | 1 | 2 |
| Other extras | 18 | 16 |
| Available known endpoints | 1,218 / 1,226 | 1,221 / 1,226 |
| Complete pairs within five pixels | 570 / 583 | 569 / 583 |
| Complete pairs within ten pixels | 581 / 583 | 582 / 583 |
| Empty-image outputs | 0 | 0 |

All 583 two-known fronts remain detected. One-known coverage stays 57/60; zero-known coverage declines from 19/23 to 18/23. The lost front has no annotated corners, so more available endpoints can coexist with worse front detection. The newly available complete pair, `new_000008/R003`, has endpoint errors 5.2903 and 3.3998 pixels: it improves the ten-pixel count but does not enter the five-pixel count. The third gained endpoint belongs to one-known `new_000008/R001`. No previously available endpoint disappears.

On the same 1,218 common endpoints, mean error changes from 1.82843 to 1.84181 pixels, median from 1.67059 to 1.67580, and p95 from 3.81206 to 3.80445. Report these mixed changes together. At five pixels, `new_000056/R002` gains pair success while `new_000008/R005` and `R006` lose it.

The zero-forward failure diagnostic finds adequate dense geometry for all eight candidate misses. For R057, the old matched output A10328 changes from score 0.25071576 and IoU 0.59709 to score 0.23762645 and IoU 0.57259. It remains in the native top 300 but falls below the unchanged strict 0.25 cutoff. All seven old misses' best adequately overlapping scores also decrease and remain below the cutoff. This explains the observed failure stage; it does not identify why those feature statistics changed or establish data scarcity as the sole cause.

The net extra reduction also needs care. `new_000010/A18024` drops below the score cutoff. On `new_000086`, A17008 remains an output but becomes the match for R051, while A17088 remains an output and becomes a duplicate. Comparing extra output positions gives seventeen shared, two leaving and one entering the extra set. This is not the deletion of two physical false detections. See the [complete saved-output failure diagnostic](evidence/normalization-refresh-r140/failure-findings.md).

All 76 planned model forwards completed in 404.54 seconds in this CPU workspace, excluding input acquisition and installation. There were zero optimizer updates. All twenty baseline numerical checks passed, with maximum coordinate difference 0.000885 pixels and probability difference 0.000012815 from the historical saved output. Baseline detection, matching identities and fixed corner outcomes reproduce the established comparator. The candidate changes all 252 permitted BN statistics buffers, with every other registered tensor state preserved and no negative variance clamping.

## Why this is a distinct test

[R112](research-normalization-r112.md) compared stored statistics with current statistics from nine DEV photographs in batches of four, four and one. It used an earlier R104 model, retained no new running statistics and did not evaluate a persistent TRAIN-only calibration on the full reference collection. Its mixed result did not establish that every normalization calibration fails. That note explicitly named TRAIN-only calibration as a remaining hypothesis.

R140 uses the exact existing R127 checkpoint whose SHA-256 is `d229d6fc8fca7e2686d7783132e46481f300628087a67230b171d5592e81ed01`. The recovered archive's part wrappers, uncompressed parts and assembled model all authenticate. All 142 accepted TRAIN originals and 20 DEV originals are staged through the unchanged R133 script, with exact image and label hashes. The BN estimator consumes only TRAIN pixels; it uses no box, corner, loss or predicted class label.

The method concerns intermediate feature-channel statistics, not a replacement image-brightness normalization. Ordinary BatchNorm inference uses a stored channel mean and variance:

\[
y=\gamma\frac{x-\mu}{\sqrt{v+\epsilon}}+\beta.
\]

We preserve every learned weight, including the affine parameters \(\gamma,\beta\), and every epsilon. Only \(\mu,v\) are recalculated. The research motivation is the distinction between history-weighted running estimates and statistics of a fixed model on a declared data population. Wu and Johnson discuss this and its limitations; official fvcore provides the selected population-moment estimator. These sources motivate an experiment and do not predict a cassette improvement. [1–2]

## Fixed procedure

| Item | Fixed choice |
|---|---|
| Initialization | Authenticated, unfused R127 zero-added-rotation final EMA |
| Arithmetic | Native FP32 CPU forwards; FP64 moment accumulation |
| Calibration photographs | All 142 accepted old TRAIN photographs; new R139 photograph excluded |
| Order | Ascending image identity from the authenticated staging manifest |
| Preprocessing | Existing R133 clean native LetterBox, RGB CHW divided by 255 |
| Tensor shape | Each image: 3 × 736 × 1280 |
| Batches | Thirty-five batches of four and one batch of two |
| Module modes during calibration | Full model EVAL except all 126 BN modules temporarily TRAIN |
| Native BN momentum during calibration | 1, exposing the current batch's moments |
| Persistent state changes | BN running means and variances only |
| Gradient training | Zero loss calls, backward calls or optimizer updates |
| Primary recognition policy | Existing one-to-one head, native top 300, score strictly greater than 0.25 and unchanged postprocessing |
| Evaluation | Same 20 DEV photographs and R116 reference: 666 fronts, 1,226 known corners, 583 complete pairs |

Twenty baseline forwards first check the actual CPU path against authenticated R127 saved arrays. All images must reproduce exact input tensors, both fixed cutoff admission masks and retained anchor orders, with the inherited coordinate/probability bounds. Calibration then uses 36 full TRAIN forwards. The candidate statistics, complete state hash, source identities and moment ledger are sealed before twenty ordinary candidate DEV forwards and before the runner reads reference-label contents. The planned total is 76 full-model forwards covering 182 image presentations.

The runner authenticates R116 labels after export, reproduces the historical baseline's discrete measurements and matched front/anchor identities, and reports all gains, losses, extras, empty outputs and corner changes. Frozen baseline and candidate inference must leave model state unchanged. There is no per-current-DEV-image normalization adaptation.

## Pooling the moments correctly

For batch \(b\) at one BN layer, let \(n_b=N_bH_bW_b\), \(m_b\) be its channel mean and \(s_b^2\) its native unbiased variance. The selected estimator is

\[
q_b=m_b^2+\frac{n_b-1}{n_b}s_b^2,\qquad
\mu=\frac{\sum_b n_bm_b}{\sum_b n_b},
\]

\[
v=\frac{\sum_b n_bq_b}{\sum_b n_b}-\mu^2.
\]

The factor \((n_b-1)/n_b\) removes the native per-batch Bessel correction. The between-batch mean term remains in the pooled variance. Because the final batch contains two images, it receives half the weight of a four-image batch at the same spatial shape. Taking an unweighted average of 36 batch variances would implement a different estimator. [2]

Our implementation accumulates equivalent shifted moments around the first batch mean in FP64. The protocol declares a small numerical tolerance before execution: raw variance must be at least minus `64 * eps64 * (abs(shifted_second_moment) + mean_shift_squared + 1)`. Only values within that roundoff allowance may be clamped to zero. The ledger preserves the raw minimum, clamped count, every actual per-layer element count and every batch's native mean/unbiased variance. An independent central-moment merge can reproduce the final buffers without rerunning the detector.

The native model remains FP32. Counts of spatial activations are computational weights, not counts of independent observations. In particular, the millions of spatial values do not turn 142 correlated photographs into millions of independent camera examples.

## What is restored and checked

On success, only the 252 allowed running-statistic buffers can persistently change. The implementation restores original counters, momenta, module flags, unrelated registered state, parameter gradient fields and native shape/anchor caches. Any exception restores original BN statistics too. The model enters DEV scoring fully frozen in EVAL mode.

The [independent execution audit](evidence/normalization-refresh-r140/INDEPENDENT_AUDIT.md) passes 26,601 checks without another model forward. It reconstructs all clean inputs, all saved BN moments and the entire detection/corner evaluation. The selected shifted estimator reproduces every final FP32 statistics buffer exactly in independent NumPy replay.

Sixteen synthetic numerical and state-restoration checks cover direct concatenated activation moments, unequal batch/spatial counts, the short final batch, between-batch variation, Bessel correction, large offsets, unvisited/reused/untracked BN layers, nonfinite activations, unexpected non-BN mutation, incomplete input and inference-tensor cache restoration on success and failure. These checks concern implementation correctness; the complete development comparison measures recognition.

## Interpretation limits

All BN layers are refreshed simultaneously. During calibration, an earlier layer normalizes each mini-batch using that batch's statistics; deeper layers therefore observe those batch-dependent features. Once every layer is frozen, their input distributions can differ. This one-pass procedure is an approximation, not an exact fixed point of the final network or an all-142-images giant-batch result. The primary paper discusses this dependence and a more expensive layer-by-layer alternative. We do not add that alternative after inspecting R140's result. [1]

The cohort and evaluation remain small and familiar. Part of TRAIN and DEV share a source video; the detector and this research direction have a development-selection history. A prospective procedure seal prevents changing this variant after its candidate result, but it does not make the overall study a blinded independent benchmark. Cawley and Talbot explain the broader risk of adapting model selection to a finite evaluation sample. [3]

The primary decision compares misses and total extras together: neither may increase and at least one must decrease to call the fixed operating point jointly improved. Corner outcomes remain explicitly reported secondary tradeoffs, with fixed-denominator pair counts and errors on common available endpoints. A changed conditional median on a changed endpoint set is insufficient. There is no automatic application promotion, and R133 is not added to either arm of this contrast.

## Implications for the next data experiment

The historical bare R127 baseline detects all 583 two-known-corner fronts but misses four of 23 zero-known and three of 60 one-known fronts. Those annotation-availability strata identify where the residual misses occur; they do not establish their physical cause.

The R139 bank contains 33 two-known and ten one-known fronts, no zero-known front, and no box whose shorter source side is at most twelve pixels. Its successful GPU pilot demonstrates that the new examples actually reach the native training targets. It does not establish that this bank covers every remaining failure mode. Complete the existing fixed R139 full pair before interpreting its data hypothesis.

A subsequent coverage treatment should first qualify whole real photographs containing the missing thin/unknown-corner situations, preserving unresolved ownership holds. If synthetic occlusion is chosen separately, reviewed material masks must update visible extents and corner availability. For a front-material mask \(M_i\) and inserted occluder \(O\), the intended visible target is \(V_i=M_i\cap O^c\), with box \(\operatorname{BBox}(V_i)\). Fully hidden visible targets disappear; newly covered physical corners become unknown. Rectangle annotations alone do not supply these ownership masks. Copy-Paste provides a relevant target-maintenance precedent in instance segmentation, not measured evidence for this cassette system. [4]

Another global confidence rescaling is a lower-priority direction. For a strictly increasing score transform \(g\), \(g(s)>t\) is equivalent to \(s>g^{-1}(t)\): it does not improve ranking. The existing lower-threshold control already exposes the practical tradeoff, from 7 misses/19 extras to 2/101. A useful new method must add relevant discriminative information or change learned representations, rather than merely rename a threshold.

## Reproduction and evidence

See the [evidence README](evidence/normalization-refresh-r140/README.md), [fixed protocol](evidence/normalization-refresh-r140/protocol.json), [runner](../../scripts/run_bn_refresh_r140.py) and [BN estimator](../../scripts/refresh_bn_r140.py). Original checkpoint/data access is required; no private Drive identifiers or signed transfer URLs belong in the public evidence. Historical R100 manuscript and current recognition defaults remain separately source-bound.

## Primary references

1. Yuxin Wu and Justin Johnson. [Rethinking “Batch” in BatchNorm](https://arxiv.org/html/2105.07576v1), 2021, §3.2 and Appendix A.3.
2. [Official fvcore PreciseBN source](https://detectron2.readthedocs.io/en/v0.6/_modules/fvcore/nn/precise_bn.html), especially `_PopulationVarianceEstimator` and `update_bn_stats`.
3. Gavin C. Cawley and Nicola L. C. Talbot. [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html), JMLR 11, 2010.
4. Golnaz Ghiasi et al. [Simple Copy-Paste Is a Strong Data Augmentation Method for Instance Segmentation](https://openaccess.thecvf.com/content/CVPR2021/papers/Ghiasi_Simple_Copy-Paste_Is_a_Strong_Data_Augmentation_Method_for_Instance_CVPR_2021_paper.pdf), CVPR 2021, §3.

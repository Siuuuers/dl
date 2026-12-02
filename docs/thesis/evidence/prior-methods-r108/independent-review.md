# R108 independent review

Review date: 2 December 2026, Asia/Hong_Kong. **Completed, with documented serialization recovery.** The source, inputs, prospective protocol, continuation and both raw-vector outputs are internally consistent. The result establishes local classifier-gradient trade-offs; it does not establish a recognition improvement. The reviewer made no model forward, backward or optimizer call.

## Input checks

The two recovered R93 batch archives match their recorded SHA-256 values in `selection.json`: `nonempty.npz` is `9507126674337ef77fad62857c1a97fbe17f878942a5311aec3dd9148a6a30d8`, and `mixed.npz` is `5df7b8378892144ab8059ba9327acb754702e6332d071a6235d3f50896bfe623`. Both image tensors have shape `(4, 3, 736, 1280)` and dtype FP32. The saved augmented labels contain 103 and 95 targets respectively. Their 0/1/2-known-corner counts are **5/10/88** and **5/14/76**.

All **142** archived R93 training-label files were independently compared byte for byte with `datasets/reference/labels/train/` in the R104 supplied-start return. The filename membership agrees exactly and no label byte differs. The inspected R104 evidence archive has SHA-256 `8e2c825bd0d67627ceeeec2cdb764dfac2a334ceb2ed309d1079b921fe8986d8`. Reusing the R93 augmentation realization therefore does not introduce an older underlying label revision. It remains a fixed earlier augmentation realization, not a recovered final R104 training batch.

## Direct classifier-gradient scope

The pinned native source establishes that other losses have **no direct differentiable path** to `model.23.one2one_cv3.` in this fixed training graph:

- `Detect.forward_head` computes scores and boxes through separate modules.
- `Pose26.forward_head` computes keypoints and their sigma through separate pose modules.
- In training mode, the one-to-one branch receives detached backbone features.
- Assignment receives detached scores, boxes and keypoints; `TaskAlignedAssigner.forward` is decorated with `torch.no_grad()`.
- Box, keypoint, visibility and RLE losses consequently use their own predictions and detached targets, rather than differentiable classifier outputs.

This conclusion follows from the inspected dependency paths; it is not a newly measured other-loss backward. The source SHA-256 values are `b471bb8a39cc1e38672c20feaa8c28bdf43739adb8eafd14226807b34b31f3ee` for `nn/modules/head.py`, `f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2` for `utils/loss.py`, and `7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd` for `utils/tal.py`.

This local statement does not remove indirect interactions through future assignments, feature changes, optimizer state or global clipping. No such interaction is measured by the classifier-only frozen calculation.

## Protocol and execution review

The [initial protocol](classifier-initial-protocol.json) was written before model loading and binds the runner, input identities, cohorts, scalar convention, one candidate and numerical gates. Its SHA-256 is `02a7f7537ab3a7684a388cec221fca1a714774fefef59ab2c04b53660839e1e6`; the frozen [initial runner](classifier-initial-runner.py) SHA-256 is `793d9e5e479b6c5aee9b178620804669d2d7130b15b0397a3de1efbb6eea2448`. Both and the input-validation file agree with [the initial freeze receipt](classifier-initial-protocol-freeze.json).

The round-robin image/earliest-row target selection was independently reproduced from the label arrays without importing the runner. Selected global augmented rows are partial `[0,45,13]` and complete `[1,34,42]` for the mixed batch, and partial `[6,38,102]` and complete `[0,29,39]` for the nonempty batch. An unassigned preselected target is retained as unassigned without a prediction-based replacement. The partial cohort includes two zero-known-corner targets.

Static review confirms that the implementation captures the native foreground mask and owner, including any foreground anchor with quality zero. It divides foreground by the consumed visibility labels, retains detached quality targets and differentiates the complete QFL modulator. All groups share native final branch weight 0.9, class gain 0.5, batch multiplier 4, and the unchanged unweighted target-score denominator. A fresh native criterion otherwise starts with one-to-one weight 0.2; explicitly setting the declared endpoint convention avoids silently using that initialization value.

The baseline sums the three component gradients. Its single factor-two candidate doubles only partial foreground, with unchanged ownership and normalization. Probe decomposition retains the signed own contribution `a_i J_i`, other partial foreground, other complete foreground and background. An over-target prediction can request a decrease; an upward projection is therefore not automatically beneficial. Responses per unit classifier-gradient norm and negative cosine alignment have separately named fields, preserving their different units.

Before each graph, the runner snapshots parameters, all named buffers including nonpersistent buffers, per-module modes, parameter gradient flags and Python/NumPy/Torch CPU RNG. It requires absent existing `.grad` fields and verifies that autograd leaves them absent. A `finally` block restores the snapshot, including temporarily updated BatchNorm buffers. The runner contains no optimizer step, EMA update, finite-step perturbation, inference scoring or automatic retry. The completed restoration evidence and its recovery limitation are described below.

The prospective numerical gates communicated before execution are scalar closure `1e-5 + 3e-6 × |native|`, component-gradient closure `2e-6 + 5e-5 × sum(|components|)`, analytic derivative agreement `2e-8 + 1e-5 × |analytic|`, and FP64 dot sensitivity `1e-12 + 256 × eps64 × sum(|products|)`. These are engineering consistency checks. Dot sensitivity for stored derivatives is not a statistical confidence interval or a bound on every error in the neural model.

## Independent raw-vector recalculation

The initial mixed-batch graph completed its calculations and restoration, and saved its raw NPZ, but JSON serialization then failed on a NumPy Boolean. The [initial execution receipt](classifier-initial-execution.json) records one started and completed model forward, four component/native-classification gradient calls, one direct-logit gradient call and six Jacobians. Its `completed_graphs=0` counts fully serialized records, not model forwards. No second graph ran in that failed invocation.

The mixed NPZ SHA-256 is `3c95c3f77ca4b7d0df085a448d96c7e9f652bb0a88dc1bc12f61f7e6a4a99233`. It retains three 179843-element component vectors, an independently backpropagated native-classification vector, six full probe Jacobians, logits, detached quality targets, native owners, masks, visibility groups and direct logit derivatives. The reviewer recalculated their arithmetic in NumPy without importing the producer's calculation functions. Dot products were independently accumulated with `math.fsum` after FP64 promotion.

The mixed gradient reconstruction passes the original envelope: the maximum absolute residual is **1.2522e-5**, and the largest componentwise fraction of its allowed envelope is **0.28441**. Independently evaluating the QFL derivative with the declared gains and an FP64 reconstructed target-sum normalizer gives maximum absolute discrepancy **2.017e-9**, at most **0.01717** of the unchanged derivative envelope. This reconstructed normalizer is not presented as the lost original Torch scalar. There are 95 actual positives, split into 19 partial and 76 complete, with 77185 background anchors and no quality-zero positive.

All three mixed-batch partial probe directions are already upward and become more upward under factor two. The third partial probe is **over target** (`p=0.96258`, `q=0.92998`), so its own term requests a decrease; the larger upward direction is not an improvement for that individual objective. No mixed partial sign reversal occurs.

The complete probe `new_000018`, augmented local row 1, is below its target (`p=0.83015`, `q=0.95534`). Its own negative-gradient projection is `+2.53694`, other partial foreground contributes `+21.13044`, other complete foreground contributes `+10.41663`, and background contributes `-96.68609`. Their sum is `-62.60208`; factor two changes this to `-41.47164`, still downward. This provides a concrete current-graph example of background opposition outweighing foreground contributions. It is not a finite optimizer-step measurement.

## Continuation and final verification

The authorized [continuation](classifier-continuation-protocol.json), SHA-256 `0a1688bbd18003697c8f4f964b60a703a9051c9397dd64494dacba42d23228a8`, was reviewed and frozen before the remaining graph. A direct source diff confirms that the scientific runner changed only by converting the offending Boolean to a Python `bool`. The wrapper permits only the unconsumed nonempty graph, keeps the original gates and selection, and starts its counters from the initial receipt. It reconstructs the mixed report without a model call. Initial source, protocol, receipt and raw bytes remain preserved.

The recovered mixed record explicitly lists unavailable original timing, native scalar/vector metadata, parameter-layout metadata and before/after state hashes. Its restoration assertion is supported by frozen source control flow: the raw archive is saved only after `frozen_graph` returns from its restoration and equality checks. It is not represented as a recovered state-hash measurement.

The nonempty graph retains its complete original record. Its before/after model hashes both equal `ba5e26d2d6967fc0d88ad25793935a6e46dfd0046050798d4650da87a9a59b53`, with 378 named buffers temporarily changed and then restored. It retains 103 native positives: 15 partial, 88 complete, no quality-zero positives, and 77177 background anchors. Native-gradient closure reaches at most **0.25044** of its original envelope; independently recomputed analytic derivatives reach at most **0.01370** of their envelope. The nonempty raw SHA-256 is `1c1bd70c6565dce8502d53a125827fe3859780aba5705e4f3d65218a4f1137ac`.

Independent recalculation checked all recorded aggregate and probe dot products, cosine alignments, responses per unit gradient norm, own/other partitions, probability derivatives and request-agreement flags. It also reconstructed owners' visibility groups from the input labels, checked native-gradient and scalar closure, reproduced analytic derivatives, and verified all **20** artifact hashes in the final [classifier validation](classifier-validation.json), whose SHA-256 is `6cb4804b68d3803e3767984494f6aa5244f45c7aaec3282a3186e4481c59e0a4`. The arithmetic comparison included **1111** scalar/dot fields, using the raw arrays without importing producer calculation helpers. The final producer note and post hoc support record agree with these independent values, and both executable hashes still match the continuation freeze. No numerical gate was loosened.

The completed receipts report **2 model loads, 2 full-model forwards, 8 component/native-classification gradient calls, 2 direct-logit gradient calls and 12 selected Jacobian calls** across the original invocation and continuation. There are zero optimizer updates, EMA updates and recognition evaluations. The mixed graph was not repeated.

## Interpretation checked against all probes

All **6 partial probes** already have upward combined-gradient projections, and factor two makes each more upward. Five request an increase; the sixth is over target. Across all 12 probes, 9 request an increase and 3 request a decrease. Seven of the 9 score-raising requests agree with the combined direction; 2 complete probes point downward. All 3 score-lowering requests instead point upward. Factor two reverses none of these 12 direction signs, so it rescues no opposed request in this cohort.

The second below-target complete probe, `old_000010`, augmented local row 0, has foreground contributions `+0.06338` from its own term and `+0.06875` from other complete targets, against background `-9.31289`. Its partial-group projection is zero; both baseline and factor-two projections remain `-9.18076`. Thus current background opposition is observed in two preselected complete targets, while the earlier R98 downward partial pattern does not recur in these six current partial probes. These selected training observations are not the development miss cohort.

A separately labelled [post hoc level-support explanation](classifier-level-support.json) was also checked from the same saved vectors. Splitting the classifier into its three independent scale blocks gives partial-gradient norms `0.90213 / 0.31587 / 0`, while this probe's Jacobian norms are `0 / 0 / 51.81468`. Their nonzero parameter entries do not overlap. This explains the exact zero partial projection for this probe without a new model call, gradient calculation or selected target. It does not establish that every batch has this support pattern.

Equal-norm comparison preserves a material cost. Define group descent as `g_group dot g_direction / norm(g_direction)`; a positive value is a first-order loss-decreasing direction for that group. The fixed candidate improves partial-group descent but decreases complete-group descent in both batches:

| Batch and group | Baseline descent per unit gradient norm | Factor-two descent per unit gradient norm |
| --- | ---: | ---: |
| Mixed partial | 0.26551 | 1.06750 |
| Mixed complete | 1.07500 | 0.97546 |
| Mixed background | 2.36327 | 1.29451 |
| Nonempty partial | 0.16233 | 0.46869 |
| Nonempty complete | 2.23706 | 2.03798 |
| Nonempty background | 0.08565 | -0.16542 |

The nonempty background objective changes from local descent to local ascent under the factor-two direction. That is evidence of a first-order objective trade-off, not a measured duplicate increase. Raw gradient norms also rise, so showing only raw projected magnitudes would miss the equal-norm complete-group cost.

The native-gradient closure check directly validates the baseline sum. The candidate is a linear combination of the measured components; its reused baseline closure envelope is a sensitivity comparison, not a separate native candidate-backward accuracy certificate. Neither the arithmetic reduction envelope nor that baseline consistency gate bounds every neural-model approximation error. The calculation has no inherited AdamW moments, finite optimizer step, changed feature state, future assignment, detection threshold or independent-scene test. It supports retaining the current detector while investigating the observed trade-offs; it does not justify automatically promoting partial weighting.

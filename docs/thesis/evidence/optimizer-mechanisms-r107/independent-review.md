# R107 independent numerical and source review

Reviewed 2 December 2026, Asia/Hong_Kong. **Passed within the declared saved-array scope.** This review found no remaining numerical blocker after the gradient-comparator output correction described below. It does not establish a trained recognition improvement.

## Scope and independent method

The reviewer read the fixed protocol before new scoring, ran the unchanged R98 verifier separately on both production observer directories, and obtained **3/3 passing captures in each arm**. The verifier's SHA-256 matched the archived executable source: `8c7ebf06b39179f21cf2646e60081ba6696440840a685ffb4237d3dff7a5d053`.

A separately written NumPy calculation then read the six raw NPZ captures directly. It did not import the R107 implementation or call its component functions. It reconstructed the current-gradient, inherited-first-moment and decay terms from recorded arrays and live group settings, projected them with independent `numpy.vdot` reductions, and compared the results with the final R107 output. All 18 identities, anchors and saved finite changes were retained. The additional resource-trial capture and reduced-resolution CPU captures were excluded.

The independent reconstruction used the recorded updated second moment in the new decomposition. It separately reconstructed the original canonical formula, parameter-rounding allowance and observed-denominator bridge. For each parameter it checked the original canonical inequality and the derived triangle inequality. It also checked both projected sum closures, per-group contributions, the actual parameter-difference projection and summary counts.

| Check | Outcome |
| --- | --- |
| Additional inherited-verifier capture checks | 6 passed |
| Independently reconstructed capture/probe sets | 6 captures / 18 probes |
| Whole-classifier projected-value comparisons | 198: 11 fields for each of 18 probes |
| Additional per-group projected-value comparisons | 594: the same fields for all 3 groups |
| Maximum absolute difference across compared projections | `2.2737367544323206e-13`, in an ordinary unscaled-gradient projection |
| Maximum absolute difference for update-unit projections | `2.7755575615628914e-17` |
| Reduction comparisons | All inside the sum of the two existing FP64 reduction bounds |
| Maximum elementwise observed-denominator reconstruction error / derived bound | `0.24841200114590764` |
| New model loads, forwards, autograd calls or optimizer steps | 0 |

The direct calculation was performed once on the six unique captures. Its retained arithmetic results were compared with the initial and final output generations; those comparisons did not create new observations or new counterfactual policies. These reviewer operations are additional to the two production generations in [generation-accounting.json](generation-accounting.json).

## Numerical contract

The original verifier reconstructs the updated second moment from the previous moment and current gradient. R107 instead conditions its decomposition on the **recorded** updated second moment. Those are distinct finite-precision quantities. If `A` is the observed parameter delta, `K` the original canonical delta, and `T` the new conditional decomposition, the original gate supplies

`abs(A - K) <= original_parameter_bound`.

The reported translation follows the triangle inequality:

`abs(A - T) <= original_parameter_bound + abs(K - T)`.

Both the original gate and the translated comparison passed. The original tolerance was neither replaced nor loosened. Projection bounds use the absolute saved Jacobian, and the original FP64 reduction allowance is added for the sums.

The implementation respects the distinction between a missing gradient and a present zero gradient. It reads each parameter's live group learning rate, betas, epsilon, decay and state step. Its branches for `maximize` and AMSGrad were reviewed; the six production captures have both flags false. Their states advance from 4 to 5, 39 to 40, and 79 to 80. The classifier has 42 retained parameter tensors per capture.

The component signs have two meanings which remain separate in the output:

- **Algebraic sign:** the sign of the specified calculation on the saved arrays, with the FP64 reduction allowance.
- **Bridge-envelope sign:** an additional conservative sensitivity screen in update units. It is not a statistical confidence interval, a bound on model generalization, or a theorem assigning native optimizer rounding error separately to each component.

The ordinary, LR-weighted and bias-factor-weighted gradient comparators use their algebraic signs only. At update 5, the bias learning rate is `0.0001`, while the weight and batch-normalization learning rate is `0.0000046296296296296296`, a ratio of 21.6. At updates 40 and 80, the three groups have equal learning rates. The intermediate comparators are therefore necessary before attributing a changed direction to adaptive division alone.

## Checked findings and interpretation

All 18 current-component signs agree with their ordinary-gradient, LR-weighted-gradient and bias-factor-weighted-gradient comparator signs. There is no observed sign reversal at those transformations in this selected cohort. This statement concerns these saved calculations; it is not a general claim that adaptive scaling cannot reverse a projection.

Removing the inherited first moment produces **6 positive-to-negative modelled projection changes and 0 negative-to-positive changes** under the declared bridge-envelope screen. All current and ablated signs are resolved by that screen. Thus this particular counterfactual supplies no positive-direction rescue for an actual negative projection.

Among the 16 probes whose own foreground derivative requests a higher score, the saved actual finite change is positive for 7 and negative for 9. The ablated first-order projection is positive for 2; 5 of the 7 actual upward cases become negative in the ablated projection, while none of the 9 actual downward cases becomes positive. Finite actual responses and first-order counterfactual projections remain different measurements.

One of the 6 upward reversals in the full cohort is the candidate's update-80 `new_000125` local target 40. That probe is already above its own quality target, so its pointwise foreground term requests a lower score. An upward logit change must not automatically be called beneficial. Likewise, a local sign change does not establish survival through filtering and matching, or a better final detector.

The largest absolute decay projection is `2.8869921598799045e-7`. Removing the history term does not remove second-moment history, change the recorded step, or simulate a fresh optimizer. The whole classifier block is nonlinear: the saved finite actual response is not interchangeable with its first-order projection, and no finite counterfactual replay was performed.

Every probe has fewer than two known corners. The reference arm is the experimental control; these captures contain no separate complete-front control cohort. Training local target indices are augmented-batch annotation indices, not original-photo `R` identifiers or identified development misses.

## Native classification dataflow

The reviewer also inspected immutable native source at commit `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`. The retrieved `head.py`, `loss.py` and `tal.py` hashes exactly match `native_evaluation_sources` in the R98 returned `evaluation/summary.json`; `loss.py` and `tal.py` also match the native training-source inventory. The version file reports `8.4.182`. This was source inspection, with no package import or model execution.

| Native source | SHA-256 |
| --- | --- |
| [Detection and Pose26 heads](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/nn/modules/head.py) | `b471bb8a39cc1e38672c20feaa8c28bdf43739adb8eafd14226807b34b31f3ee` |
| [Detection, Pose26 and end-to-end losses](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/loss.py) | `f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2` |
| [Task-aligned assignment](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/tal.py) | `7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd` |

`Detect.forward_head` evaluates the box and classification submodules separately. The one-to-one classifier is a deep copy of the one-to-many classifier, not shared classification parameters. During training, `Detect.forward` detaches the input feature tensors before the one-to-one head. `Pose26.forward_head` separately evaluates the pose, keypoint and sigma submodules.

The native loss passes detached scores and boxes into assignment, and `PoseLoss26` also passes detached keypoints. `TaskAlignedAssigner.forward` runs under `torch.no_grad`. Classification BCE consumes the score tensor; box and keypoint losses consume their separate outputs. The project wrapper in the archived [one2one_background_r95.py](https://github.com/Siuuuers/dl/blob/c8046572228878e283380a2a0467898769ea1cf9/scripts/one2one_background_r95.py) replaces classification BCE while retaining the native assignment and loss bodies. `E2ELoss` combines the two separately computed branch losses with their scheduled coefficients.

Consequently, the **direct gradient of `one2one_cv3` comes from its own classification branch**. A proposal to separate its foreground and background classification contributions is consistent with this dataflow. It would be inaccurate to describe the observed classifier conflict as a measured direct opposition from the one-to-many, box or keypoint loss. Other objectives can affect the common global clipping factor and the features supplied on later forwards; geometry also affects future detached assignment targets. Those indirect routes require separate measurements. The detached one-to-one inputs mean that this branch does not directly backpropagate into the backbone.

## Correction retained during review

The first output generation applied the common native-update sensitivity envelope to gradient-direction comparators as well as update-unit projections. Because the comparator scales differ, that extra screen did not have the claimed update-discrepancy meaning there. The implementer and independent reviewer identified this issue independently.

The final generation limits those comparators to their FP64 reduction bounds and reports the additional screen as not applicable. It also clarifies the foreground-request subgroup and derivative wording. The protocol, cohort, sole counterfactual, tolerances and all projected values and algebraic signs are unchanged. The complete initial source and outputs remain in [superseded-first-run](superseded-first-run), and [generation-accounting.json](generation-accounting.json) verifies equality of the underlying numerical results across generations.

## Reviewed final identities

| Artifact | SHA-256 |
| --- | --- |
| `protocol.json` | `26095d8f5116af24a51c4463a6366d91778d12efb2dcba9560aaeeb138a4e190` |
| `scripts/audit_optimizer_mechanisms_r107.py` | `f2fd5f39701ee25882ddd9aa8b6e2314ecbc00b38cd068e24ea840afc691e3fb` |
| `results.json` | `130327da02ddd29230f8d2357c2e042ab5b36314a3b0ec9fdfc6076c5893c8db` |
| `validation.json` | `0ed10e03c261ffe512d6bade38ee63948dfe10844cd49c5fcd4542f343bdc2c1` |
| `generation-accounting.json` | `a7932ce8d185452565333ebbd9cf5c012ce9e9c0aaab1194afc5b0b55f41187d` |
| `note.md` | `d0afe214bbc5105b302273146f4a4aa0e536f69d75c77081850f50a4654efd02` |

R104 checkpoint export was assessed from the separate [pinned source-policy record](checkpoint-policy.json); this review did not deserialize or add a binary inventory of those checkpoints. R107 remains an audit of the separately retained real R98 optimizer captures. It does not reconstruct late R104 training history, isolate the causal loss effect between evolved arms, or establish performance on independent photographs.

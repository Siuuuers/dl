# Scientific review of the fixed local-support experiment

4 December 2026, Asia/Hong_Kong. This is a separate post-execution scientific review. It does not modify the frozen source, protocol, input records, output arrays or original receipt. No model, feature detector, optical-flow solver or registration was run in this review.

## Reviewed scope and integrity

The pre-execution static review covered guarded coordinate containment, feature selection, both tracking initializations, reverse initialization, finite/status checks, patch correlation, ambiguity selection, previous-owner witnesses, same-image validation, admission and scoring in `scripts/run_local_support_r119.py`. The fixed two-pixel guard was settled before the experiment freeze. The frozen source SHA-256 is `b0e688c86b6c3ae717946a82b783964d8d2dcc04ba3167214779b4c09043fa06`. Working and frozen source bytes match.

After execution, this review read the [protocol](protocol.json), [user confirmation](user-confirmation.json), [support seal](support-seal.json), [summary](summary.json), [same-image check](same-image-check.json), selected records from `support-records.json.gz` and `outcomes.json.gz`, the selected Image 8 coordinates in `support-arrays.npz`, and the [original execution receipt](receipt.json). All nineteen receipt-listed files match their recorded byte sizes and SHA-256 hashes. This authenticates the reviewed artifact set relative to its receipt. It does not independently observe the original execution.

Simple reconstruction from the saved candidate records confirms forty-six admitted weak candidates, thirty-eight of them suppressed and eight remaining as added final outputs. Thirty-five of those suppression events use native high-score suppressors and three use weak suppressors. No new coordinates or model scores were computed.

The separately implemented [numerical review](review/verification-receipt.json) is now complete and passes with zero mismatches. It covers 1,253 candidate records, 33,589 point records, sixty condition/image sets and 1,998 reference case records. Native and final geometry, scores, keypoints and anchor identities agree exactly. Raw LK coordinates, statuses and errors are authenticated rather than independently re-solved. Grayscale conversion and float32 bilinear patch extraction are shared numerical primitives. The reviewer independently computes correlation arithmetic and the downstream decisions. Its receipt discloses these limits. This scientific reviewer received that result after preparing the interpretation and inspected the completed receipt before finalizing this note.

## Measured result and required conclusion

| Condition | Misses | Duplicate extras | Other extras | Total extras | Outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline above 0.25 | 10 | 0 | 15 | 15 | 671 |
| Fixed local gate | 10 | 2 | 21 | 23 | 679 |
| Positive-area control above 0.10 | 4 | 7 | 125 | 132 | 794 |

The local gate recovers no front, loses no baseline match and removes no baseline extra. It adds two duplicate and six other extras. No existing extra changes subtype. All high-score final records and originally matched anchor identities remain unchanged. The gate therefore has no measured advantage over the baseline on the stated error objectives and should not be adopted.

Do not describe its lower extra count relative to broad 0.10 admission as a successful detection trade-off. It also loses every recovery obtained by that broad control. The appropriate primary comparison is with the unchanged baseline. The six zero-area weak records remain visible in the audit but are excluded from the positive-area control, explaining why its other-extra count is 125 rather than the earlier raw reconstruction's 131.

The same-image check passes on 1,223 unique selected points, with zero status failures, zero displacement, zero round-trip error and correlation exactly one. It verifies execution bookkeeping for that input. It does not establish tracking accuracy on the sixteen preceding-image pairs.

## Scientific interpretation requirements

**Current visibility.** Every emitted box is a current-frame detector proposal. There is no copied hidden box or synthesized corner. This respects the confirmed output contract but does not certify that every emitted candidate depicts a valid visible front. The eight added extras remain errors under the current reference.

**Mechanical arrangement.** Camera attachment to the gripper and possible cassette motion relative to the rack invalidate a blanket assumption that one global image transform applies to every object. They do not identify any specific held cassette in a saved image. Zero and global-affine initializations must remain unnamed motion hypotheses. Neither a rigid grasp nor a rack-only transform was measured.

**Feature evidence.** Shi–Tomasi texture features are not the annotated pose corners. A zero-known-corner front can contain trackable texture, and a one-known-corner front may have no eligible patch. The required integer guard envelope can exclude a valid narrow visible fragment. Such an exclusion is a limitation of this measurement rule, not absence of the annotated cassette.

**Containment.** The guard uses floor and ceiling around center plus or minus six pixels, with continuous closed box bounds and image pixel centers from zero through width or height minus one. It is a conservative endpoint/interpolation guard. It does not audit every iterative LK sample, segment a physical surface or remove occluder texture contained inside a rectangle.

**Round-trip and appearance tests.** Independent reverse initialization avoids seeding the validation at the original desired point. Nevertheless, successful round trips and high correlation can accompany a consistent wrong match. Repeated appearances remain unresolved. Two accepted points with sufficient separation are an operational witness, not a fitted common motion model or independently verified identity. Agreement between two initializations also does not supply physical ground truth.

**History availability.** Four availability starts have no preceding image. Sixty-eight weak proposals consequently receive `previous_unavailable`. Numeric filename adjacency does not verify elapsed time, recording boundaries or identity. No future images or recursive prior outputs enter the gate. Only previous baseline final detections above 0.25 can supply owners, so absence of an owner can also reflect previous detector failure or score filtering.

**Reason precedence.** The support-status categories and feature-status categories are separate ledgers. Their counts differ because unavailable history is selected before some feature failures as the terminal support reason. For example, weak empty-guard counts are thirty-four at feature selection and thirty-one in the final support ledger. Reporting them as contradictory totals would be incorrect.

**Selection history.** The configuration was frozen before local outcomes, but after the cutoff and global-registration observations. This is a development experiment on already inspected photographs. Shared recordings and development-based initializer selection remain unresolved for generalization. Correlated proposals and texture points must not be presented as independent objects or independent evaluation trials.

## Named cases and constraints on the next experiment

For Image 8 R001, A239 has eligible reference overlap but is suppressed by higher-scored A14759. Both current proposals are above 0.25 and remain in the native pool. They select the same two zero-initialized correspondences, and neither obtains a qualifying previous owner. A238 retains only one of those points. These facts show no local-support discrimination in the named competition. They do not establish the physical surface tracked by those points.

For Image 58 R020, useful A9687 scores 0.168612 and has reference IoU 0.512783. When the cutoff is lowered, A9527 at score 0.238139 and reference IoU 0.455617 suppresses it. The current experiment selects eight source features for A9687 and eleven for A9527, with zero passing correspondences from either initialization for both. This separates low admission score from the subsequent suppression problem without claiming that physical past support is absent.

All six references recovered by broad positive-area admission remain missed by the local gate. Four candidates have no accepted points or no available history. Image 58 R019 has four accepted points but no qualifying previous owner. Image 87 R048 has two accepted points, with only one contained guarded patch in previous A9366. The saved reasons therefore include both point failure and ownership failure.

Per-candidate owner uniqueness also permits many current proposals to use one prior detection. Image 89 A9528 and A9848 both select prior A17003, and image 90 A9688 and A10168 both select prior A10007. This is a real omission from a cross-candidate exclusivity constraint, but the present output contract and unverified identity do not justify silently adding such a constraint. It would be another experiment.

The next bounded mechanism study should resolve the prepared actual-TRAIN thin-front assignment diagnostic. Its eight surviving targets and two wholly out-of-view augmentation drops remain the fixed cohort, with all competing batch targets retained. Do not infer success from unrecovered interrupted artifacts or replace the cohort after seeing outcomes. The existing one-known-corner treatment also does not directly address the zero-known Image 58 front. An assignment change would require subsequent learning evidence before any claim about final score order or missed-front recovery.

## Review conclusion

No scientific blocker was found that invalidates the narrowly stated negative result. The implementation and retained arithmetic support an unsuccessful fixed admission rule on this development cohort. They do not establish physical correspondence accuracy, absence of earlier visible evidence, general failure of optical flow, or performance on unseen recordings. Keep the detector and inference defaults unchanged, retain the negative outcome, and direct the next mechanism question toward verified current-frame supervision and ranking evidence.

The [research companion](../../research-local-support-r119.md) supplies the full interpretation and primary literature links for Lucas–Kanade registration, Shi–Tomasi feature selection, forward–backward error and the distinction between this single-level test and a pyramidal tracker.

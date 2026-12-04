# R120 — Thin-front TRAIN assignment: geometry coverage is already present

4 December 2026, Asia/Hong_Kong. **Completed mechanism diagnostic; no training update or model promotion.**

## Decision and observed result

Retain the current model recipe. The prescribed CIoU-only one-corner assignment does not recover a previously uncovered thin TRAIN front in this experiment. Both checkpoints already assign all eight retained thin fronts to boxes with ordinary IoU at least 0.50. The candidate changes one thin-front anchor and improves its box overlap, while selecting an existing probability below the current 0.25 diagnostic cutoff. The reference changes none of the eight. Neither checkpoint gains or loses an IoU-qualified thin assignment.

Across the entire retained population, all 907 targets per checkpoint receive one positive with ordinary box IoU at least 0.50 under both conditions. Candidate assignment changes affect ten one-known targets; reference changes affect seven. Zero- and two-known owners and q values remain unchanged. The main intervention effect is lower class-quality targets for most one-known rows, together with a changed shared loss denominator. Those measurements do not establish learned score improvement, fewer missed fronts, or fewer extras.

The [producer summary](evidence/thin-training-r120/summary.json), [independent reconstruction](evidence/thin-training-r120/review/saved-array-review.json), [full independently reconstructed target rows](evidence/thin-training-r120/review/independent-targets.json), and [scientific review](evidence/thin-training-r120/scientific-review.md) preserve the complete result. R120 does not rescore deployment outputs. The previously verified current development result remains **10 misses, 0 duplicate extras and 15 total extras**, as documented in [R119](research-local-support-r119.md).

## 1. Why this sample and what was actually executed

[R116](research-annotation-assignment-r116.md) tested this assignment contrast on actual corrected TRAIN tensors, but its nineteen one-known rows did not cover the proposed thin-source regime. [R117](research-recording-validation-r117.md) then froze the source-cohort rule and the exact native augmentation realization before the present model calls. The rule is: exactly one source corner with availability greater than zero, and an original-image box short side at most 12 pixels. It identifies ten rows across nine photographs.

Eight rows survive the frozen native augmentation as one-known targets. Their seven original four-image batches are retained in full, including every other target and two images with no retained GT rows. No dropped row is forced back into the view, and no more convenient replacement is sampled. The selected batch indices are 3, 10, 16, 19, 20, 21 and 29. The population per checkpoint is 28 images and 907 targets: eight primary thin one-known rows, 104 other one-known rows, 26 zero-known rows and 769 two-known rows. The [input materialization receipt](evidence/thin-training-r120/input/materialization.json) and [frozen protocol](evidence/thin-training-r120/protocol.json) authenticate these choices.

All 142 original TRAIN image/label pairs and the 36-batch augmentation pass match the earlier R116 source and mapping records. The seven selected five-tensor batches match R117 byte for byte. The independent input audit also exposes seven two-known source rows that become one-known after augmentation, and one that becomes zero-known. The intervention follows post-augmentation availability, so those seven rows legitimately enter its one-known group. “Known” is an annotation/transform state; it is not a quantitative measurement of physical occlusion.

Each of the candidate and reference final R113 EMA checkpoints is loaded once, unfused in FP32. Every selected batch starts from its original checkpoint state, uses ordinary TRAIN BatchNorm, and then restores all parameters, persistent/nonpersistent buffers, module modes, gradient flags, RNG and head-cache presence/values. This is a diagnostic of current checkpoint behavior on prescribed TRAIN inputs. It does not replay a historical online-model update or accumulate BatchNorm adaptation across the seven batches.

| Actual operation | Count |
|---|---:|
| Model loads | 2 |
| Completed detector TRAIN forwards | 14 |
| Native E2E criterion calls | 28 |
| Native PoseLoss26 calls | 56 |
| Native assignment calls and assignment-inner entries | 56 each |
| Passive native RLE loss calls | 56 |
| Backward/autograd calls, optimizer updates, EMA updates | 0 |
| New recognition evaluations or parameter sweeps | 0 |

The complete recorded run used about 98.93 seconds and peaked at 1,409,310,720 bytes of resident memory, approximately 1.31 GiB. The [execution receipt](evidence/thin-training-r120/receipt.json) records the exact counters and state restoration. No GPU notebook was required.

### Source thinness and consumed geometry

The source threshold does not imply that every transformed axis-aligned box remains at most 12 pixels on its short side. Rotation and scaling change the axis-aligned extent. Four of the eight retained boxes still meet that numerical size threshold after augmentation; the prescribed source cohort remains all eight. Width and height below are projected image-box dimensions, not physical cassette dimensions.

| Source TRAIN row | Original box, px | Augmented box, px | Native center-eligible anchors |
|---|---:|---:|---:|
| new_000020/L15 | 130.00 × 7.00 | 133.35 × 9.93 | 42 |
| new_000026/L51 | 11.28 × 22.00 | 12.96 × 22.71 | 9 |
| new_000026/L53 | 8.28 × 20.00 | 9.83 × 20.49 | 7 |
| new_000027/L14 | 216.00 × 8.00 | 193.44 × 15.77 | 60 |
| new_000031/L41 | 11.00 × 25.00 | 14.20 × 28.41 | 8 |
| new_000051/L24 | 10.00 × 21.00 | 12.36 × 24.23 | 8 |
| new_000120/L4 | 108.81 × 6.07 | 96.05 × 7.34 | 30 |
| new_000130/L58 | 27.00 × 11.00 | 26.24 × 10.87 | 8 |

Both roles consume these same boxes. The native center test expands a valid GT side smaller than 16 pixels to 16 for candidate-center testing; it does not enlarge the annotated GT or evaluation box. Consequently a raw box-overlap search and a native-center-eligible search are distinct quantities. Both are retained for every target. In the sixteen thin-row/checkpoint combinations here, their best ordinary IoU values agree.

Two source rows remain dropped. `new_000024/L1` has an affine box entirely above the image, from y = −43.7071 to −27.2731; `new_000066/L19` lies from y = −25.9629 to −6.5100. Clipping gives both zero height. Their [preserved source-to-retained mapping](evidence/thin-training-r120/input/source-to-retained.json) and [R117 geometric audit](evidence/recording-validation-r117/thin-protocol/augmentation-audit.json) support these dispositions. This realization supplies no evidence that a visible front was wrongly deleted by a retention threshold. Batch 31, containing only the first dropped cohort row, receives no R120 detector call.

## 2. The intervention changes both selection and target strength

Let c denote nonnegative CIoU and o denote OKS over available corners. For a GT row with exactly one available corner, native pair quality is u = (c + o)/2. The alternative uses u = c in the one2one branch. Zero- and two-known pair formulas remain native, and all one2many behavior remains native.

The native assignment uses alignment t = p^0.5 u^6, initial top-seven selection, full conflict resolution and a final top-one per GT. Conflict resolution compares the eligible quality tensor across GTs, so its implementation is more specific than choosing the best box among an anchor's initial claimants. The native center gate, GT population, predictions, scores and keypoints are identical between conditions. No corner coordinate is invented or changed.

The final soft target is normalized from alignment and pair quality. With one retained positive for a GT, its scalar form is

\[
q = \frac{t\,u}{t+10^{-9}}.
\]

Thus q is an assignment-derived quality target. It is not ordinary evaluation IoU, and it is not a calibrated probability of physical object identity. CIoU includes center-distance and aspect-ratio terms in addition to ordinary overlap [3]. Replacing pose-quality u by CIoU changes supervision even when the assigned anchor stays identical.

TOOD motivates examining selection and quality-weighted supervision together: its task-aligned mechanism combines classification and localization signals, followed by target normalization [1]. The pinned Pose26 implementation here has its own CIoU/OKS quality, exponent 0.5 on p, and top-seven/top-one procedure. A paper's method name does not establish equivalence to this implementation or validate a particular quality formula for two-corner cassette annotations.

## 3. All eight primary targets in both checkpoints

The following tables list all retained primary targets. `L` means the one-based line in the original corrected TRAIN label file. An arrow means native pose quality → one-corner CIoU-only; a single value is unchanged. Scores belong to fixed existing predictions. They did not change through learning.

### Candidate checkpoint

| Source TRAIN row | Assigned anchor | Box IoU | Selected existing score p | Target q | Best raw / eligible IoU |
|---|---:|---:|---:|---:|---:|
| new_000020/L15 | 430 → 589 | 0.736571 → 0.789746 | 0.302792 → 0.166252 | 0.860981 → 0.789482 | 0.805348 / 0.805348 |
| new_000026/L51 | 10638 | 0.795941 | 0.164843 | 0.873706 → 0.793333 | 0.795941 / 0.795941 |
| new_000026/L53 | 10957 | 0.653469 | 0.304750 | 0.787374 → 0.638925 | 0.653469 / 0.653469 |
| new_000027/L14 | 1202 | 0.893014 | 0.278636 | 0.943719 → 0.892967 | 0.893014 / 0.893014 |
| new_000031/L41 | 13556 | 0.826196 | 0.496592 | 0.910806 → 0.823851 | 0.826196 / 0.826196 |
| new_000051/L24 | 13814 | 0.832951 | 0.297385 | 0.910782 → 0.831954 | 0.832951 / 0.832951 |
| new_000120/L4 | 734 | 0.893378 | 0.192638 | 0.941641 → 0.893314 | 0.893378 / 0.893378 |
| new_000130/L58 | 10503 | 0.646303 | 0.423468 | 0.820249 → 0.645124 | 0.646303 / 0.646303 |

The only primary anchor switch is `new_000020/L15`: A430 → A589. Its ordinary IoU rises from 0.736571 to 0.789746, an absolute increase of 0.053174. The selected existing score falls from 0.302792 to 0.166252, while q falls from 0.860981 to 0.789482. The raw best eligible IoU is still higher, 0.805348, because the assignment retains its score term and CIoU quality; it is not a pure ordinary-IoU maximizer.

Candidate mean primary IoU changes 0.784728 → 0.791375, mean selected p changes 0.307638 → 0.290571, and mean q changes 0.881157 → 0.788619. The count of selected positives with p > 0.25 changes 6 → 5. This is an assignment-cohort score statistic. It is not an observed additional deployed miss.

### Reference checkpoint

| Source TRAIN row | Assigned anchor | Box IoU | Selected existing score p | Target q | Best raw / eligible IoU |
|---|---:|---:|---:|---:|---:|
| new_000020/L15 | 430 | 0.844185 | 0.286514 | 0.908767 → 0.843939 | 0.844185 / 0.844185 |
| new_000026/L51 | 10638 | 0.754841 | 0.201733 | 0.851969 → 0.751378 | 0.754841 / 0.754841 |
| new_000026/L53 | 10957 | 0.671001 | 0.283104 | 0.810714 → 0.658944 | 0.671001 / 0.671001 |
| new_000027/L14 | 1202 | 0.878670 | 0.127909 | 0.929120 → 0.878654 | 0.878670 / 0.878670 |
| new_000031/L41 | 13556 | 0.766588 | 0.519983 | 0.879571 → 0.765452 | 0.766588 / 0.766588 |
| new_000051/L24 | 13815 | 0.775123 | 0.521160 | 0.885535 → 0.774552 | 0.775123 / 0.775123 |
| new_000120/L4 | 734 | 0.886469 | 0.154399 | 0.939550 → 0.886388 | 0.886469 / 0.886469 |
| new_000130/L58 | 10503 | 0.710717 | 0.459496 | 0.854522 → 0.709804 | 0.710717 / 0.710717 |

The reference keeps every primary anchor. Mean IoU stays 0.785949 and mean p stays 0.319287. Mean q falls 0.882468 → 0.783639, and five of eight selected positives remain above 0.25. All eight q values decrease in both checkpoints. Every primary selected p remains below its own q in both conditions.

These records support a narrow observation: a box-focused assignment can prefer a somewhat better existing extent in one candidate case, but this study finds no missing primary geometric assignment to recover. It does not support launching a new training run solely from that single overlap increase.

## 4. Complete cohort accounting and collateral effects

| Post-augmentation group | Targets per role | Candidate anchor changes | Reference anchor changes | Candidate selected p > .25 | Reference selected p > .25 |
|---|---:|---:|---:|---:|---:|
| Prescribed thin one-known | 8 | 1 | 0 | 6 → 5 | 5 → 5 |
| Other one-known | 104 | 9 | 7 | 96 → 89 | 101 → 95 |
| Zero-known | 26 | 0 | 0 | 17 → 17 | 15 → 15 |
| Two-known | 769 | 0 | 0 | 767 → 767 | 768 → 768 |
| All retained targets | 907 | 10 | 7 | 886 → 878 | 889 → 883 |

All 907 targets per role remain assigned, and all their selected ordinary IoUs remain at least 0.50 in both conditions. There are no lost or gained IoU-qualified rows and no undefined before/after IoU comparisons. Every changed anchor has greater ordinary box IoU in this cohort, but the changed identities can have lower existing scores. No prediction probability is updated by this counterfactual assignment calculation.

For the candidate, q decreases on 110 one-known rows and increases on two. For the reference it decreases on 111 and increases on one. The remaining 795 zero- and two-known rows preserve their exact owners and q values. The full [independent target ledger](evidence/thin-training-r120/review/independent-targets.json) contains all rows, rather than only favorable changes.

### Unchanged targets can still receive changed normalized loss weight

For the one2one classification branch, batch size four and class gain 0.5 give

\[
L_{\mathrm{cls,weighted}}=\frac{1.8}{S}\sum_i
\operatorname{BCE}(z_i,q_i)\,|\sigma(z_i)-q_i|^2,
\qquad S=\max\left(\sum_i q_i,1\right).
\]

Generalized Focal Loss supplies the continuous-target QFL construction; for a fixed target its ideal scalar probability is the target value [2]. The local implementation combines that term with native assignment, batch normalization of the loss and both E2E branches. A lower scalar objective under changed q does not imply a better learned detector.

All fourteen one2one batch denominators decrease. For unchanged zero-/two-known foreground subsets, the saved masks, logits, probabilities, q values and QFL numerators are identical between conditions. Their normalized contributions therefore increase by **0.3644% to 2.4250%** according to batch and role. The one2many branch, including its arrays and loss vector, remains byte-identical.

The two images with zero retained targets make the shared-denominator effect especially clear. Their predictions and all-zero q arrays are unchanged, and neither gains foreground. Yet their one2one classification contributions rise because other images in the same batch reduce S:

| Role / empty retained image | One2one denominator, native → alternative | Weighted QFL contribution, native → alternative | Increase from normalization alone |
|---|---:|---:|---:|
| candidate / new_000136 | 49.959003 → 49.732887 | 0.000648386 → 0.000651334 | 0.4547% |
| candidate / new_000131 | 81.023560 → 80.132004 | 0.000480486 → 0.000485832 | 1.1126% |
| reference / new_000136 | 49.948719 → 49.723457 | 0.001884350 → 0.001892887 | 0.4530% |
| reference / new_000131 | 81.173882 → 80.336517 | 0.001265398 → 0.001278587 | 1.0423% |

These per-image and control-group contributions come from the explicitly post-outcome [normalization supplement](evidence/thin-training-r120/review/normalization-supplement.json). It reconstructs float64 QFL numerators using the retained native FP32 denominators and checks complete branch classification losses with the original review tolerances. They are not separately captured native per-image reductions. The supplement creates no model call, assignment condition, gradient or training update.

### Full native loss response

The following are sums of the native E2E-weighted component vectors over seven batches, not an epoch metric or an accuracy score. The E2E weights are 0.1 one2many and 0.9 one2one.

| Native weighted component, summed over seven batches | Candidate native → CIoU-only | Reference native → CIoU-only |
|---|---:|---:|
| Box | 26.209455 → 25.941409 | 25.935332 → 25.668159 |
| Known-corner location | 0.327859 → 0.341580 | 0.322558 → 0.321689 |
| Corner availability | 2.863413 → 2.881960 | 2.774576 → 2.704451 |
| Classification QFL | 0.939354 → 0.944594 | 1.080763 → 1.086290 |
| Normalized box L1 | 0.081570 → 0.080911 | 0.080900 → 0.080316 |
| RLE | 0.231096 → 0.198722 | 0.000000 |

The candidate's RLE component is nonzero in this cohort. Its scalar inputs, flow log-probabilities, pre-clamp result and final aggregation are preserved. The independent review checks the scalar RLE arithmetic without recreating the learned flow. Box loss decreases while classification QFL increases in both roles. The candidate also increases its known-corner location and availability components. No single scalar change is treated as a performance benefit.

## 5. What the independent review establishes

The independent NumPy/scalar reviewer verifies 2,968 condition-array references representing 918 distinct tensor identities. It reconstructs target packing, center eligibility, sparse CIoU/OKS quality, initial ranking validity, conflict resolution, final masks, owners and q. It checks all 1,814 role-target records and all 3,628 role-condition target records. Published group, geometry and positive-value summaries match its reconstruction.

Native top-k identities are retained only as numerical tie-boundary inputs after checking their values, uniqueness, ordering and cutoff. No positive boundary tie is found in this run. The independently reconstructed final masks and owners agree exactly. Pair CIoU maximum absolute discrepancy is approximately 5.96×10⁻⁸; q discrepancy is 2.38×10⁻⁷. The largest first-five-loss discrepancy is 2.36×10⁻⁶, within the frozen combined absolute/relative bound. RLE raw-scalar discrepancy is 1.43×10⁻⁷. Native Torch and NumPy reductions are reported separately, and the captured native FP32 denominator is used for native loss verification.

### Preserved initial reviewer failure and narrow parser amendment

The first frozen reviewer halted before numerical review on a scalar descriptor. The producer's descriptor function first applies `np.ascontiguousarray`, which gives a zero-dimensional scalar a canonical shape `[1]`; the NPZ archive preserves that scalar's raw shape `[]`. The original reviewer compared the raw shape with the canonical descriptor.

The [failed log](evidence/thin-training-r120/initial-review-failure.log), original [review plan](evidence/thin-training-r120/review-plan.json) and original source remain preserved. A separately identified [parser amendment](evidence/thin-training-r120/review-parser-amendment.json) changes that one descriptor comparison to use the same contiguous-shape convention. Its [exact diff](evidence/thin-training-r120/review-parser-amendment.diff) also adds explicit amended-source bookkeeping. This adapter was prepared after results existed and after the first failed review. It is not presented as an original pre-outcome parser freeze.

The assignment/loss arithmetic, scientific conditions and numerical/rank tolerances are unchanged. The amended reviewer passes without a model, native criterion or native assigner import/call. The producer is never rerun. State restoration is checked through frozen-source assertions and retained hashes/receipts, without another checkpoint load.

## 6. Current inference problems and the next decision

R120 closes the specific thin-TRAIN coverage gap left by R116. It supplies no basis to promote CIoU-only one-corner assignment or to start its expensive training comparison now. Current architecture, QFL, augmentation, labels and deployed output policy remain the working baseline.

A separate [identity carry-forward audit](evidence/thin-training-r120/assignment-carryforward.json) checks the existing assignment evidence for Images 8 and 58 against the current reference. It authenticates all 57 competing reference rows, 228 role/condition records and the five named current predictions, with no new assignment or detector call. In Image 58, useful A9687 already receives the native positive target q = 0.505247, while suppressor A9527 has q = 0. The one-known intervention leaves their assignments and pair qualities unchanged because the named reference has zero known corners. In Image 8, native assignment selects A238; the two named competing predictions A239 and A14759 are background in that native assignment. These are reference-conditioned development diagnostics, not proof that those images were consumed as TRAIN supervision.

The remaining distinction is between a local supervision request and the score ordering produced by the learned model. Repeating a completed threshold, suppression, partial-weighting, normalization-mode or current-assignment probe would require a concrete new reason. R112 already completed a stored-versus-batch normalization comparison with mixed outcomes; its earlier prospective R111 plan must not be mistaken for unfinished work.

The [dedicated prior-work audit and next-decision note](evidence/thin-training-r120/next-diagnostic.md) governs the next step. It retains negative evidence and separates any later learning trajectory or paired training study from this completed counterfactual diagnostic. No new notebook is requested by the present result, and no unexecuted follow-up is counted as improvement.

The thesis can now state more precisely what has been ruled out in the tested cohort: failure to obtain a box-IoU-qualified native one2one training positive is absent in all eight prescribed thin rows. That finding is conditional on these checkpoints, selected TRAIN examples, native augmentation and current state. It does not identify the historical cause of development misses, estimate independent-scene performance, or establish that normalization, features, optimizer history or another objective is the unique explanation. Reused rows across checkpoints are paired observations, not independent experimental replications.

## Primary references

1. Feng, C. et al. **TOOD: Task-Aligned One-Stage Object Detection.** ICCV, 2021. [Primary paper, Section 3.2](https://arxiv.org/pdf/2108.07755). Motivation for examining assignment selection and normalized quality supervision together; the tested local native implementation is specified separately.
2. Li, X. et al. **Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection.** NeurIPS, 2020. [Primary paper](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf). Continuous class-quality targets and QFL; this study uses the existing beta-two wrapper.
3. Zheng, Z. et al. **Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression.** AAAI, 2020. [Primary paper](https://arxiv.org/abs/1911.08287). CIoU includes center-distance and aspect-ratio information beyond ordinary intersection over union.

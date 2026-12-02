# R108: classifier trade-offs and remaining duplicate identities

Prepared 2 December 2026, Asia/Hong_Kong.

## Finding and decision

**A larger partial-front classification weight is not yet justified as the next training run.** A completed two-batch CPU diagnostic on the R104 supplied-start checkpoint finds that doubling partial-foreground QFL strengthens the upward direction of all five selected under-target partial scores. Those five already point upward under the baseline. The change reverses none of the adverse directions among the 12 preselected probes, drives three over-target scores farther upward, and introduces a first-order increase in the background objective in one batch.

The study also identifies a concrete mechanism: in two under-target complete-front controls, background classification contributions outweigh the positive foreground contributions. One of these controls has exactly zero response to the added partial gradient because the two vectors occupy different classifier levels. These are current-state derivative findings, not a newly trained recognition result or an explanation of the historical updates that produced the remaining development misses.

The completed continuation attributes the two selected thin edge terms to about **15.54% and 15.69%** of their respective partial/background gradient opposition. The remainder stays opposing. It also explains the two current formal duplicates using the actual retained prediction pairs: their mutual box overlaps are below the existing suppression threshold, and neither pair has two mutually confident corresponding corners. These findings narrow the next diagnostic without establishing a trained recognition improvement.

The [evidence index](evidence/prior-methods-r108/README.md) provides the fixed protocol, original vectors, complete results, independent review and reproduction commands. The [historical review](evidence/prior-methods-r108/historical-review.md) and [primary-literature note](evidence/prior-methods-r108/literature-note.md) explain why these earlier methods were worth examining again. No new GPU notebook is required for the completed work.

## Why revisit this older method?

In [PR146](https://github.com/Siuuuers/dl/pull/146), doubling the classification weight of partial foreground changed misses / duplicates / other extras from **15 / 13 / 71 to 11 / 23 / 89**. It recovered four fronts but added 10 duplicates and 18 other extras. That comparison used BCE on both heads, the older 654-front R50 reference, confidence above 0.13 and suppression above IoU 0.70.

The current model uses QFL, a one-to-one primary output and a different inference policy. R108 therefore tests a clearly stated adaptation: factor 2 for partial-foreground QFL in the one-to-one classifier only. The older result motivates a question; its counts are not an isolated comparison with R104. The [R51 audit](../partial-classification-r51-results.md) preserves its original conditions and adverse results.

[R107](research-optimizer-mechanisms-r107.md) supplied a second reason. In its older recorded optimizer observations, all nine selected score-raising foreground cases with an adverse actual classifier response already had a downward current-gradient contribution. R108 moves to a current R104 checkpoint and separates classification groups. It does not transfer the old optimizer history to the current model.

## What was fixed before prediction?

The protocol selects three partial and three complete targets from each of two saved R93 training batches by round-robin image order and earliest eligible target row. It uses no prediction to choose targets and allows no replacement for an unassigned target. All 12 receive native assignments. The batches contain **198 targets: 34 partial and 164 complete**. Partial means fewer than two nonzero corner visibilities in the consumed augmented labels; it is not a measured physical occlusion percentage.

The original 142-image training cohort has exactly the same image and label identities as R104's supplied-start training cohort. Independent byte comparison also verifies all 142 training-label files. Each saved input tensor is FP32 with shape **4 × 3 × 736 × 1280**. These are fixed earlier augmentation realizations, not recovered final R104 batches.

The model is the supplied-start final stripped EMA export from [PR181](https://github.com/Siuuuers/dl/pull/181). Native TRAIN mode, including BatchNorm, is retained. Exactly 42 one-to-one classifier tensors, containing 179843 parameter values, are differentiated. The native one-to-one feature inputs and assignment targets are detached. The classification gradients therefore exclude direct box, corner and one-to-many loss contributions to this parameter block. Future feature changes, global clipping and optimizer history remain separate mechanisms.

All terms use the original unweighted target-score denominator, class gain 0.5, batch multiplier 4 and declared final one-to-one branch weight 0.9. Setting this coefficient does not recreate a historical final update. The export has no historical optimizer moments, and loading its FP16-stored values into FP32 does not recover discarded precision.

Write the three classifier gradients as partial foreground, complete foreground and background:

$$G=G_P+G_C+G_B, \qquad G'=2G_P+G_C+G_B.$$

For selected logit $z_i$ with classifier Jacobian $J_i$, the ordinary-gradient first-order direction is $d_i=-J_i^\top G$. The candidate adds exactly $-J_i^\top G_P$. Its own foreground contribution is $-a_i\lVert J_i\rVert^2$, where $a_i=\partial L/\partial z_i$. An individual below-target QFL score requests an increase; an above-target score requests a decrease. The report compares raw directions, response per unit classifier-gradient norm and alignment with that individual request.

## What happened to the selected scores?

| Preselected group | Targets | Individual QFL request | Baseline directions | Factor-2 directions |
| --- | ---: | --- | --- | --- |
| Partial, below quality target | 5 | Increase | 5 upward | 5 upward |
| Partial, above quality target | 1 | Decrease | 1 upward | 1 upward |
| Complete, below quality target | 4 | Increase | 2 upward, 2 downward | 2 upward, 2 downward |
| Complete, above quality target | 2 | Decrease | 2 upward | 2 upward |

Every probe preserves its baseline sign. The five under-target partials have a larger upward projection both in raw units and per unit gradient norm. That is a favorable local sensitivity for those targets, but it does not rescue an adverse partial direction: none was present in the selected six partial probes. All three over-target probes instead move farther upward, away from their own current quality targets. The complete controls are fixed comparison cases, not size- or appearance-matched counterfactuals.

The two adverse under-target controls show why an individual positive term cannot settle the combined update. In mixed-batch `new_000018`, retained augmented row 1, probability is 0.83015 and quality target is 0.95534. The contributions to its ordinary-gradient logit direction are:

| Contribution | Baseline | Partial factor 2 |
| --- | ---: | ---: |
| Selected target's own term | +2.53694 | +2.53694 |
| Other partial foreground | +21.13044 | +42.26089 |
| Other complete foreground | +10.41663 | +10.41663 |
| Background | −96.68609 | −96.68609 |
| Combined | **−62.60208** | **−41.47164** |

The background contribution outweighs the foreground contributions. Extra partial weight weakens the downward direction but does not reverse it. These values are first-order logit responses per unit gradient-descent step; no such finite step was applied.

![Classification contributions for one preselected complete-front probe](evidence/prior-methods-r108/classifier-contributions.png)

The second case, nonempty-batch `old_000010`, retained row 0, has probability 0.91178 below target 0.94693. Its own term contributes +0.06338, other complete foreground +0.06875, background −9.31289 and partial foreground exactly 0. The combined direction stays −9.18076. The [post hoc parameter-level decomposition](evidence/prior-methods-r108/classifier-level-support.json) explains the zero: its selected-logit Jacobian is supported only on classifier level 2, while this batch's partial-foreground gradient is supported only on levels 0 and 1. This is saved-vector inspection of an already selected target, with no additional model or derivative call.

## Group objectives reveal a trade-off

For group gradient $G_k$, define its first-order loss reduction per unit classifier displacement as $G_k^\top G/\lVert G\rVert$. Positive means its aggregate loss decreases along the direction; negative means it increases. This compares directions without confusing a larger overall gradient norm with a better trade-off.

| Saved batch | Group objective | Baseline reduction | Factor-2 reduction |
| --- | --- | ---: | ---: |
| Mixed | Partial foreground | +0.26551 | +1.06750 |
| Mixed | Complete foreground | +1.07500 | +0.97546 |
| Mixed | Background | +2.36327 | +1.29451 |
| Nonempty | Partial foreground | +0.16232 | +0.46869 |
| Nonempty | Complete foreground | +2.23706 | +2.03798 |
| Nonempty | Background | **+0.08565** | **−0.16542** |

The partial-group descent strengthens, while complete-group descent weakens in both batches. In the nonempty batch, background loss changes from descent to ascent. Both aggregate foreground objectives can decrease even while individual foreground scores move against their own requests. No duplicate or extra-output count is measured here, so background-loss ascent must not be relabelled as an observed increase in false detections.

## Other prior methods and a useful blind spot

The old corner-agreement suppression requires mutual clipped-box IoU greater than 0.60. Today's primary output has already passed greedy hard suppression above 0.50 on the same clipped boxes. Appending that old rule is therefore structurally inactive. A replacement would require its own controlled comparison and could release duplicates. The historical review retains the earlier favorable corner-filter results without claiming that they transfer to a stage where the rule cannot act.

Fixed linear Soft-NMS has already been transferred to current saved outputs in R105 and changes nothing. Current same-anchor cross-head score sharing was rejected in R106 after losing four supplied-model matches through the top-300 selection stage. Neither result supplies a reason to repeat the same experiment or quietly retune its cutoff.

### Completed edge-strip attribution

Two selected partial targets are narrow strips against the augmented image edge: `new_000101` retained row 3 is **3.69577 pixels high** at the top edge, and `new_000069` retained row 0 is **2.74646 pixels high** at the bottom edge. Thus the visibility-defined group includes extreme retained training fragments. Their exact original annotation rows have not been reconstructed, and this observation alone does not prove that cropping created either strip from a complete original front.

The [post hoc attribution](evidence/prior-methods-r108/edge-note.md) uses each already saved scalar derivative and classifier Jacobian to form $G_E=a_iJ_i$, then separates $G_P=G_E+G_R$. It introduces no new target selection, model call or weighting candidate. The negative dot $G_B^\top G_P$ means that adding the partial-gradient direction reduces first-order descent of the background objective. This is a gradient interaction, not a count of extra detections.

| Saved batch | Entire partial/background dot | Selected edge term | Remaining partial terms | Edge share |
| --- | ---: | ---: | ---: | ---: |
| Mixed | −3.050785 | −0.474161 | −2.576624 | 15.54% |
| Nonempty | −0.677661 | −0.106296 | −0.571365 | 15.69% |

Most of the measured opposition remains in the other partial terms. Each edge term also has **exactly zero projection onto all three complete probes in its batch**. Independent parameter-support inspection shows why: the edge gradient occupies classifier level 0, while those complete probes occupy other levels. These two edge terms therefore do not directly explain the adverse complete-control directions in this measured block. The calculation is an attribution of the existing weighted sensitivity, not an experiment that deletes fragments or changes assignment or normalization.

The [completed R80 audit](research-current-augmentation-r80.md) already established that clipping can change corner availability: among its earlier retained diagnostic presentations, 99 source-complete targets became incomplete and 13 one-known-corner targets lost their remaining point. Those were three earlier diagnostic passes, not these consumed R93 batches. Keep naturally unavailable corners, pre-existing image-edge fronts and augmentation truncation distinguishable before choosing a group-wide intervention. Neither result justifies deleting source labels or padding boxes with rack material.

Another useful conditional comparison is whether a selected adverse direction persists with inference BatchNorm statistics. Native training BatchNorm couples examples through batch/spatial statistics, whereas evaluation normally uses stored running estimates ([PyTorch documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm2d.html)). Restoring buffers makes this diagnostic passive; it does not make its response an inference response.

## Why two formal duplicates survive current suppression

The [saved-output pair audit](evidence/prior-methods-r108/duplicate-pairs-note.md) examines both R104 primary outputs, including every formal duplicate and every retained same-image prediction pair. The supplied model has two formal duplicate extras, both in `new_000089`; the generic model has none. A formal duplicate overlaps an already matched reference by at least 0.50. Hard NMS instead compares two predicted boxes with each other. The relations are different.

| Reference owner | Extra / matched dense anchor | Extra-to-reference IoU | Mutual prediction IoU | Corresponding-corner evidence |
| --- | --- | ---: | ---: | --- |
| R049 | A9861 / A9863 | 0.51092 | 0.41206 | Right points agree within 1.56 px; the low-confidence left points differ by 26.04 px |
| R041 | A9195 / A16998 | 0.50748 | 0.47631 | Left points agree within 2.33 px; the low-confidence right points differ by 31.81 px |

Both mutual overlaps are below 0.50, so retention is consistent with the existing hard-NMS rule. Neither pair provides the two confident corresponding corners required by the old corner rule. One matching point alone does not establish equal front extent; the earlier R94 analysis already retained a counterexample to that assumption. These observations do not select a new suppression threshold or establish that a one-corner merge is safe for neighbouring fronts.

The supplied model's other 26 unmatched outputs also remain distinct from these two formal duplicates: 12 have best reference overlap in $[0.25,0.50)$ and 14 below 0.25. These are overlap descriptions, not physical background labels. Loose extent, a reference-boundary disagreement, excluded visible material and true background require original-pixel ownership review to distinguish. All source identities remain available in the pair audit.

## The smallest next research step

The selected R108 partial probes contain no adverse under-target baseline direction, so they cannot establish the cause of the seven score-limited development misses. The next priority is to connect the diagnostic to the **eight actual current misses and two duplicate owners**, preserving detected partial controls and the actual inference preprocessing, classifier level and BatchNorm mode. R105 and R106 already establish their stage fates and current assignments; those completed findings should be reused.

The [next diagnostic design](evidence/prior-methods-r108/next-diagnostic.md) separates three questions: whether the current quality target favours the desired candidate, which classification contributions oppose its logit, and whether the measured direction persists under inference statistics. Native background means unassigned classifier anchors; some are competing predictions on real fronts. A geometry-defined partition can distinguish those alternatives from other anchors without treating every unmatched output as verified negative material.

Choose one training or suppression change only when this bridge identifies a repeatable mechanism. Any trained comparison must report recovered and lost front identities, duplicates, other extras and complete-pair accuracy under the same reference and output policy. Fewer duplicates obtained by losing their owning fronts are not a free improvement. The present record supplies a concrete next question, not a validated new notebook or a promised gain.

## Validation and practical limits

Exactly **two model forwards**, **two checkpoint loads**, **eight component/native classifier-gradient calls**, **two direct-logit derivative calls** and **12 selected Jacobians** were executed. There are zero optimizer updates, EMA updates or recognition evaluations. The independent reviewer recomputed 1111 scalar/dot fields, mask partitions, cohort identities and derivative/gradient checks without model calls.

The first graph completed its checks and restoration and saved the raw vectors, but report serialization failed on a NumPy Boolean. Its source, protocol, failure receipt and raw bytes remain preserved. A reviewed one-Boolean serialization fix and separately frozen continuation recovered the first report from the saved arrays and executed only the remaining graph. The first graph was not repeated. Its lost original timing, scalar/vector metadata and before/after state hashes are explicitly unavailable; the nonempty graph retains its full receipt and restoration hashes. That graph took 7.60 seconds and reached approximately 1.41 GB process peak memory in the recorded CPU environment. This is not a total runtime for both graphs.

The baseline component sum passes an independently backpropagated native-gradient closure check. The candidate is an exact weighted combination of the saved components; it has no separate native candidate backward. Its reused closure-envelope field is a baseline reconstruction sensitivity threshold, not a certificate for every candidate-gradient numerical error. FP64 dot bounds and native consistency checks are not statistical confidence intervals.

The resumed independent saved-array review checks 24 sealed artifact identities, all 12 selected directions, 168 classifier scalar comparisons and 52 edge-attribution comparisons using wider-precision products and accumulation. Maximum scalar discrepancies are $2.84\times10^{-14}$ and $3.55\times10^{-15}$ respectively, with no model call. Its [verifier and report](evidence/prior-methods-r108/independent-resumption-review.md) supplement the earlier 1111-check review rather than replacing it. The duplicate audit performs saved-output geometry analysis without a new recognition evaluation or output change. The original classifier artifacts and their checksums remain intact.

A [separate duplicate verifier](evidence/prior-methods-r108/independent-duplicate-review.md) checks all 30,785 pairs with exact rational geometry, reproduces all 2,466 extra/reference overlaps within $5.89\times10^{-15}$, and validates every retained detection and corner record. It includes the two zero-height generic outputs in the original totals, preserving the earlier R105 validity result as a separate comparison. No original-pixel ownership judgment is added from these coordinate checks.

These two familiar training batches and 12 probes do not establish generalization, a trained improvement or the cause of the eight remaining R104 development misses. Retain the existing recognition result, visible-front labels and inference defaults. Keep this study in the thesis research addendum; the source-bound R100 Word manuscript and its page-validation records remain intact pending a coherent rendered revision.

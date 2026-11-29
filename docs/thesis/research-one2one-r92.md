# Investigating the current one-to-one QFL recipe

30 November 2026, Asia/Hong_Kong.

## Decision

Keep the current **QFL one-to-one head with the existing IoU 0.50 suppression** as a promising complete recipe and an explicit comparator. Its corrected-reference counts are 21 misses, one duplicate and 27 other extras, compared with 19, zero and 41 for QFL one-to-many with the same additional threshold. The same twenty development photographs support this comparison. The user prefers the cleaner one-to-one output, but this does not establish that its lost fronts are unimportant or provide a numerical exchange rate between detection errors.

The next experiment should measure three fixed objectives on the same frozen training-mode forward graphs: existing QFL, a background-only mixture in the one-to-one branch, and that mixture in both branches. This refines the [preceding batch protocol](research-assignment-mechanisms-r91.md#42-prospective-notebook-frozen-training-mode-batches) by separating where the proposed change acts. It adds an objective comparison, not a training run or a parameter sweep. The inference head, confidence cutoff, suppression rule, labels and nonclassification losses remain fixed within that comparison.

The head-specific [residual-case audit](evidence/one2one-r92/README.md) is essential. The earlier one-to-many assignment counts cannot be transferred to this head. All local loss arguments below describe frozen, reference-conditioned supervision, not the historical cause of an error or a newly trained improvement.

## 1. The residual cases change the emphasis

The current one-to-one 0.50 recipe produces 637 matched fronts and 28 extra outputs. Duplicates are included in that total of extras.

| Final evaluation group | Outputs | Native foreground | Native background |
| --- | ---: | ---: | ---: |
| Matched | 637 | 619 | 18 |
| Duplicate | 1 | 1 | 0 |
| Other extra | 27 | 3 | 24 |

Native assignment flags require reference annotations. They are available for training and this audit, not an inference-time rule for deleting outputs. A background-assigned prediction can still be the useful evaluation match for a physical front. All eighteen such matches must remain visible as protection cases.

The twenty-one misses separate at the output stages as follows:

| First relevant obstruction in the saved candidate pool | Missed fronts |
| --- | ---: |
| Eligible raw geometry exists, but its score does not exceed 0.25 | 18 |
| No raw box reaches the evaluation overlap requirement | 2 |
| An eligible above-cutoff candidate is removed by postclip suppression | 1 |

All eighteen confidence-limited misses nevertheless have a sole assigned foreground candidate with target above 0.25 and prediction below its target. Four of these assigned candidates fail the box-overlap requirement even though another raw candidate has eligible geometry. The highest-score eligible candidate is foreground in ten cases and background in eight. Thus a confidence-limited evaluation miss can coexist with a foreground-selection or box-extent problem. A proposal should retain both the stage classification and the actual owner/candidate identities.

All twenty-one missed references have at most one known corner: sixteen have one and five have none. This is an annotation-availability stratum, not a measured occlusion fraction. The head change also retains only two of the six original QFL recoveries. Those six identities remain in the audit so that cleaner output totals do not conceal which earlier improvements were lost.

These observations favor investigating score learning and its interaction with assignment before making suppression stronger. The category counts do not predict that a particular loss will recover eighteen fronts. Geometry, scores, assignments and competition can all evolve during training.

## 2. Why one-to-one training can still leave duplicate outputs

YOLOv10's consistent dual-assignment argument uses a matching metric

\[
m=s\,p^\alpha\operatorname{IoU}(\hat b,b)^\beta.
\]

It couples the branches through proportional exponents, \(\alpha_o=r\alpha_m\) and \(\beta_o=r\beta_m\), taking \(r=1\) by default. For identical prediction values, the metric ordering agrees. Its derivation initially assumes the two heads produce the same scores and boxes. The paper uses top-one selection and reports a comparison with Hungarian matching [1, Section 3.1 and Appendix A.2].

Our pinned implementation uses the same exponent values, \(\alpha=0.5\) and \(\beta=6\), in both branches, but its pose-aware quality combines clamped box CIoU and known-corner OKS. The one-to-many branch uses top-k ten. The one-to-one branch first considers seven candidates and applies top-k one after conflict resolution [2, 3]. In the current corrected-reference cache, every one of the 658 references owns exactly one foreground anchor. No owner has multiple final foreground anchors.

The source and the measurement therefore agree about training assignment cardinality. That property does not constrain all other inference scores to remain below 0.25. The branch outputs can differ after training, and the evaluator can assign a prediction to a different role than native training assignment does. The empirical unfiltered one-to-one result, 20 misses, fifty duplicates and 33 other extras, is a recognition measurement rather than a contradiction in the definition of top-k one.

OneNet provides a useful related diagnosis: its experiments find that one-positive assignment alone leaves redundant predictions in several CNN detectors. Adding classification information to matching improves the score separation between competing predictions [4, Sections 3.2–3.4]. Its theoretical analysis uses a linearly separable perceptron setting. Our native metric already contains a classification factor, so adding classification-aware matching is not a new missing feature. A useful transferred question is whether the selected positive and the relevant rival are separated in the desired direction for each measured case. The OneNet result is not a guarantee for this nonlinear pose model or these cassette images.

### The actual remaining duplicate

For `new_000010/R033`, foreground anchor 11129 has score approximately 0.260559 and target 0.769732. The current evaluation winner, anchor 10969, is background-assigned and has score approximately 0.269955. Their mutual box IoU is approximately 0.441610. Both accepted corner pairs are unavailable.

The existing IoU 0.50 suppression cannot directly suppress this pair because their mutual overlap is below its threshold. The known duplicate is therefore not evidence that the filter failed to implement its stated rule. Tightening the threshold to fit this one pair would introduce another operating-point choice and could remove neighboring fronts. Corner agreement also lacks an accepted pair for this case.

At the current frozen values, foreground QFL asks the first score to increase, while the background term asks the second score to decrease. This provides a concrete mechanism for separating the pair. It does not show that future updates will preserve the reference match or remove exactly one output. The score ordering and the fresh matched representative must be recomputed after every intervention.

The single suppression loss supplies a second useful pair. For `new_000009/R056`, foreground anchor 10155 has score 0.447474, target 0.799922 and reference box IoU 0.612449. Background anchor 10156 has the higher score 0.615197, lower reference IoU 0.427015, and suppresses it at mutual IoU 0.594456. Here the proposed mixture increases direct downward pressure on the suppressor while preserving the foreground term. This is a reason to inspect score ordering and the actual parameter effect, without assuming that the suppression loss will be recovered.

## 3. The background mixture has both a target group and a protection group

The preceding derivation gives the ratio between exponent-two QFL and BCE background logit derivatives as

\[
r(p)=p^2-2p(1-p)\ln(1-p).
\]

The equal BCE/QFL mixture strengthens downward direct score pressure below the mathematical crossover near 0.702363445 and weakens it above. That crossover is not a proposed confidence threshold. The actual foreground mask defines where the mixture applies, including preservation of foreground anchors whose target is zero.

For the current one-to-one recipe:

| Background-assigned output group | Stronger downward pressure | Weaker downward pressure |
| --- | ---: | ---: |
| Other extras | 23 | 1 |
| Useful matches | 12 | 6 |

This differs materially from the preceding one-to-many result, where all four matched background outputs received weaker direct downward pressure. A one-to-one-specific experiment must retain the twelve useful matches whose local pressure increases. Stronger pressure on unwanted outputs alone is insufficient evidence to promote the mixture.

If each of those twelve matched rows is individually removed from the current fixed final pool, eleven fronts have no surviving replacement. The twelfth is the residual duplicate pair, whose foreground alternative becomes the useful match. These deletion counterfactuals establish protection relationships within the saved output set. They do not forecast which scores would cross the cutoff after training.

The eighteen confidence-limited misses have assigned positives with \(p<q\), so their direct QFL correction is already upward at this checkpoint. A background-only change preserves those foreground terms at fixed predictions and targets. It can nevertheless alter shared classifier parameters and future outputs. The training-batch diagnostic measures parameter effects. The development ledger retains the candidate identities that supplied eligible geometry, so a later trained comparison can check which fronts changed.

## 4. Three objectives isolate the location of the change

Let \(L_0\) be the current complete QFL objective, including both native branch weights and all unchanged box/corner terms. For branch \(h\), define the unweighted mixture increment

\[
D_h=\frac{n_b\lambda_{\mathrm{cls}}}
{2\max(\sum_i q_{hi},1)}
\sum_{i:F_{hi}=0}\left[B(p_{hi},0)-L_Q(p_{hi},0)\right],
\]

where \(n_b\) is batch size, \(F\) is the actual foreground mask, and the sum includes every background candidate in that native batch. Targets remain detached. The three compared objectives are

\[
L_0,\qquad L_o=L_0+w_oD_o,\qquad
L_{mo}=L_0+w_oD_o+w_mD_m.
\]

All three use the same graph, images, targets, owners, native denominators and branch schedule context. The planned graphs consume native augmented training batches, not a replay of the twenty development photographs. They can diagnose the loss mechanism but cannot establish survival of those eighteen useful background matches. That protection check requires fresh evaluation of any subsequently trained candidate. The objectives require no additional optimizer steps and no changed runtime recognition path. Do not remove the one-to-many training branch merely because one-to-one is the preferred inference head. The one-to-many branch still provides the existing feature-learning signal.

In native training mode, the one-to-one head receives detached shared features [5, `Detect.forward`]. With fixed detached targets, \(D_o\) consequently has no direct gradient into the shared backbone/neck. The increment should reach the one-to-one classification parameters, with no direct increment to the box, corner or shared RLE parameters. The complete baseline continues to supply its existing gradients. Absence of a connection must be reported separately from a connected numerical zero.

This makes the extra objective informative. If the both-head increment materially changes shared feature gradients but the one-to-one-only increment avoids that route, the diagnostic distinguishes the mechanism and cost of treating the auxiliary branch. It does not declare which trained result will be better. The declared initial 0.8/0.2 and terminal 0.1/0.9 contexts remain visible because the same unweighted increment has different weighted strength in them [2].

### Global clipping is an important limit on the interpretation

The pinned trainer unscales gradients and applies `clip_grad_norm_` across all model parameters with maximum norm 10 before taking an optimizer step and updating EMA [6, `BaseTrainer.optimizer_step`]. Thus a larger one-to-one gradient can change the common clipping multiplier on the unchanged backbone gradient in actual training. Zero direct backbone contribution from \(D_o\) does not imply identical future backbone updates.

The frozen diagnostic should report preclip total and group gradients. A computed clipping-factor sensitivity for each full gradient norm may be reported without altering gradients or performing an update. The factors must use the complete objective, not a sum of selected case derivatives. There is no optimizer state or training trajectory reconstruction in such a calculation. AdamW moments are per parameter, so generic cross-head coupling should not be attributed to AdamW alone.

## 5. Quality targets remain a smaller, distinct problem in this head

The three foreground other extras all concern one-known-corner fronts. Their actual owner is also the greatest-overlap reference:

| Reference | Clamped box CIoU | Known-only OKS | Ordinary box IoU | Fixed-owner box target |
| --- | ---: | ---: | ---: | ---: |
| `new_000008/R001` | 0.30427 | 0.99526 | 0.40155 | 0.304269 |
| `new_000011/R057` | 0.47339 | 0.94313 | 0.48000 | 0.473389 |
| `new_000089/R048` | 0.46132 | 0.99610 | 0.49350 | 0.461317 |

All three targets exceed 0.25. Accurate placement of the known endpoint does not establish accurate visible-front extent. This preserves the rationale for the earlier quality-target investigation, but its eleven one-to-many cases and protection counts must not be substituted for the current three-case subgroup.

The new fixed-owner box-quality calculation lowers these targets, but all three remain above 0.25. The preceding one-to-many result, where nine of eleven unwanted targets fell below the cutoff, does not transfer. Their box-only fixed-target optima can still be compatible with emitted scores while their geometry fails the evaluation overlap requirement. Lower target values alone therefore do not establish removal of these extras.

A later quality intervention must retain all current useful one-corner representatives and specify separately whether it changes classification targets, assignment ranking, normalization or box-regression weights. The preceding counterfactual already exposed useful targets that would be weakened. The current three-case calculation further limits what a box-only substitution can be expected to accomplish without changes to learned geometry.

### Why rank decay is not the immediate one-to-one fix

The published Align-DETR uses candidate ranks \(r\in\{0,\ldots,k-1\}\), quality \(q=p^\alpha u^{1-\alpha}\), and target \(t_c=e^{-r/\tau}q\). Its intermediate decoder layers use \(k>1\), while the final layer uses \(k=1\). Its published soft focal formulation and regression weighting also differ from simply inserting the factor into QFL [7, Section 3.3, Equations 2–7].

For our current one-to-one final foreground sets, each owner has one anchor and therefore rank zero. Applying only this within-owner target factor would multiply every selected target by one. It would be a no-op. Making it active would require changing the candidate set/assignment or applying it to the auxiliary one-to-many branch, which is a separate intervention. It would not directly act on the 24 background other extras. Keep the idea as a later alternative if a specific multi-positive mechanism needs treatment, rather than adding it to the background-mixture comparison.

## 6. Research order and evidence boundary

1. Complete and retain the head-specific residual ledger, including the twelve matched background protection cases, eighteen confidence-limited misses, two geometry misses and the suppression loss.
2. Measure the three frozen objectives under native training semantics. Save exact batches, raw assignments, local score derivatives, full/group parameter gradients, native schedule context and state-restoration checks. No optimizer or EMA update belongs to this diagnostic.
3. Use that result to choose one isolated paired-training hypothesis. Keep the current one-to-one 0.50 recipe and the one-to-many 0.50 recipe as declared evaluation comparators. Gains and losses of individual fronts remain part of the result.
4. Investigate the three one-corner foreground extras separately. Preserve the physical annotation definition and unavailable-corner labels.

The previous Soft-NMS, crop, intensity and branch-weight findings remain in the [historical reassessment](research-prior-findings-r91.md). A new score or IoU sweep is not required to explain the current errors. Ordered frames remain a future source of evidence, while these twenty photographs cannot be treated as a verified sequence.

The essential full papers and pinned implementation sources below were accessible for this investigation. No missing book or paywalled essay currently blocks the next experiment. Source-derived claims and the new cassette measurements are kept distinct, and no new detection improvement is claimed by a frozen gradient or target calculation.

## Primary sources

1. A. Wang et al., “YOLOv10: Real-Time End-to-End Object Detection,” *NeurIPS*, 2024. Section 3.1 and Appendix A.2. [Published paper](https://papers.neurips.cc/paper_files/paper/2024/file/c34ddd05eb089991f06f3c5dc36836e0-Paper-Conference.pdf).
2. Ultralytics 8.4.182, `ultralytics/utils/loss.py`. `v8DetectionLoss`, `PoseLoss26` and `E2ELoss`. [Pinned source](https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/utils/loss.py).
3. Ultralytics 8.4.182, `ultralytics/utils/tal.py`. `TaskAlignedAssigner.select_highest_overlaps` and `PoseTaskAlignedAssigner`. [Pinned source](https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/utils/tal.py).
4. P. Sun et al., “What Makes for End-to-End Object Detection?,” *ICML*, PMLR 139, pp. 9934–9944, 2021. Sections 3.2–3.4 and the theoretical setting in Section 4. [Published record](https://proceedings.mlr.press/v139/sun21b.html), [full author manuscript](https://arxiv.org/html/2012.05780v2).
5. Ultralytics 8.4.182, `ultralytics/nn/modules/head.py`. `Detect.forward`, inherited by `Pose26`. [Pinned source](https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/nn/modules/head.py).
6. Ultralytics 8.4.182, `ultralytics/engine/trainer.py`. `BaseTrainer.optimizer_step`. [Pinned source](https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/engine/trainer.py).
7. Z. Cai et al., “Align-DETR: Enhancing End-to-end Object Detection with Aligned Loss,” *BMVC*, 2024. Section 3.3, Equations 2–7. [Published paper](https://bmva-archive.org.uk/bmvc/2024/papers/Paper_211/paper.pdf). This is the published Align Loss formulation, not the earlier IA-BCE preprint formula.

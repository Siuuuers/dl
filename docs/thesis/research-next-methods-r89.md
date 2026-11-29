# After both classification-strength returns: separate learning pressure from duplicate identity

30 November 2026, Asia/Hong_Kong.

## Decision

The second return does not support increasing the classification gain as a general improvement. The direction of the missed-front change reverses, the complete-pair five-pixel change reverses, and the duplicate count remains unchanged within both pairs. Keep the established method. The next useful model measurement is the already proposed frozen native/QFL assignment diagnostic, with a new, explicitly conditional comparison that restores BCE pressure only on native background anchors.

The existing corner-qualified output rule remains a small, separately supported intervention on these development images. The seed-47 replay removes seven extras from each arm without changing any matched output or known-corner result under any of the four references. This finding does not require another training method. It also does not show that prediction agreement proves physical identity.

This note adds a mechanism, a fixed mathematical comparison and the requirements for a future diagnostic. No model is trained, promoted or deployed here. The completed synthetic scalar probe verifies the proposed loss and its limits. It does not measure recognition improvement.

## 1. What repeated and what changed

The [seed-47 audit](classification-gain-results-r89.md) verifies PR164 at `873d454dc64fbfbf39119628ffe4cc453c9b27dc`, with result-archive SHA-256 `c8ec3304a941269bd9503ea35e98d08647b0e592d4c06bc495c38e1905b58cd8`. Each arm uses the same 137 training photographs, 3,784 fronts and 30-epoch budget. Within each pair, the initial state, consumed augmented batches and non-classification settings are paired. The only numeric training-setting difference is classification gain 0.5 versus 1.0.

| Reviewed 658-front reference, established two-view output | Seed 46, gain 0.5 | Seed 46, gain 1.0 | Seed 47, gain 0.5 | Seed 47, gain 1.0 |
| --- | ---: | ---: | ---: | ---: |
| Missed fronts | 18 | 17 | 15 | 16 |
| All extra outputs | 50 | 48 | 54 | 54 |
| Duplicate subset | 13 | 13 | 14 | 14 |
| Other extras | 37 | 35 | 40 | 40 |
| Complete pairs within 5 px, out of 583 | 572 | 570 | 571 | 574 |
| Complete pairs within 10 px, out of 583 | 583 | 583 | 583 | 583 |
| Known individual corners returned, out of 1,223 | 1,209 | 1,210 | 1,213 | 1,211 |
| Known individual corners within 5 px, out of 1,223 | 1,196 | 1,194 | 1,198 | 1,199 |
| Known individual corners within 10 px, out of 1,223 | 1,209 | 1,210 | 1,213 | 1,211 |

The second pair loses the one-known-corner front `new_000090/R039`, without recovering another reference. Its control match has score about 0.2624 and reference IoU 0.6135. The candidate's greatest-overlap saved original output has a much higher score, about 0.7406, but reference IoU only 0.4529. This is evidence of an observed extent mismatch, not a case where that particular saved candidate needs a higher score. The truncated output cache cannot exclude a different lower-score or earlier-suppressed eligible proposal.

A different, still-detected one-known-corner front, `new_000089/R049`, no longer returns its known corner: the endpoint confidence crosses from about 0.5028 to 0.4980, below the fixed 0.50 gate. Its raw coordinate distance changes only from about 1.48 to 1.58 px. Coordinate accuracy and permission to return the point are separate measurements. Together the lost detection and unaccepted endpoint account for the decrease of two returned known points. The complete-pair metric cannot reveal either failure. No cutoff is retuned to rescue these cases. The original-view candidate also loses a ten-pixel complete-pair success at `new_000008/R010`, which reflection averaging restores in the two-view output. [Case audit](evidence/classification-gain-r89/summary.json).

Equal duplicate totals do not mean identical error cases. In seed 47, each arm has twelve duplicate-owner identities, with ten in common and two unique to each. Across all four models, eight duplicate-owner identities recur, while thirteen reference fronts remain missed by every model. These are useful fixed case groups for further diagnosis. They are repeated observations of the same photographs, not independent examples or stable prediction identities across networks. [Cross-return case evidence](evidence/classification-gain-r89/cross-seed-comparison.json).

Seed 46 ran on an L4 and seed 47 on a T4. Hardware is paired within each return but changes alongside the seed between returns. The evidence therefore establishes two within-pair treatment comparisons. It does not isolate the effects of random seed from those of hardware or estimate a general seed distribution. The repeated twenty development photographs also remain the same twenty photographs.

The [same fixed output rule](evidence/classification-review-r89/summary.json), with box IoU greater than 0.60 and both corresponding accepted corners within 5 px, gives the following results.

| Pair and gain | Misses | Extras after the rule | Duplicates after the rule | Complete pairs within 5 px |
| --- | ---: | ---: | ---: | ---: |
| Seed 46, gain 0.5 | 18 | 44 | 11 | 572 / 583 |
| Seed 46, gain 1.0 | 17 | 45 | 11 | 570 / 583 |
| Seed 47, gain 0.5 | 15 | 47 | 12 | 571 / 583 |
| Seed 47, gain 1.0 | 16 | 47 | 11 | 574 / 583 |

The rule preserves the matched prediction identities and known-corner outcomes within every arm under all four references. In the second pair, its removals comprise two duplicates and five other extras for gain 0.5, and three duplicates and four other extras for gain 1.0. This separates an output-rule effect from a classification-training effect. It also prevents choosing a gain from the unfiltered extra count while applying a different filter afterwards.

## 2. A duplicate can be a positive training sample

The training assignment and the evaluation matching answer different questions. One-to-many assignment can supervise several anchors for one reference front. Evaluation accepts one match and counts further eligible outputs as duplicates. An output counted as extra is therefore not automatically a background term in the classification loss.

For a fixed logit, let \(p\) be its sigmoid score and \(q\) the detached native soft target. BCE and exponent-two QFL have their pointwise minimum at \(p=q\). QFL was designed to learn continuous classification-quality targets [1]. It does not impose a one-output-per-front constraint. The actual pinned pose assigner combines box and known-corner agreement before alignment normalization, so \(q\) is not simply the evaluated box IoU. The existing [source-checked description](research-next-methods-r88.md#2-separate-score-pressure-from-the-target-itself) remains authoritative for the completed implementation.

A synthetic example illustrates the distinction. Suppose two anchors for one front both receive \(q=0.6\). If both reach \(p=0.6\), their fixed-target BCE and QFL logit derivatives are zero, yet both scores exceed the operating cutoff of 0.25. Changing the modulation or multiplying the gain does not change that fixed optimum. These numbers are a counterexample, not measured targets of the new duplicate cases.

This does not establish that every observed duplicate is positively assigned. A final prediction can be unassigned, assigned to its evaluation owner, assigned to another front, or assigned with a target below its current score. The exact native foreground mask, owner and target are needed to distinguish those situations.

## 3. Score order and pairwise identity are different mechanisms

The seed-47 duplicate-to-retained-output IoUs range from approximately 0.536 to 0.699 in the control and from 0.493 to 0.700 in the candidate, with every reported value below the 0.70 native threshold. The seed-46 ranges were also below that threshold. These are prediction-to-prediction overlaps, not their overlaps with the reference owner. [Duplicate geometry](evidence/classification-gain-r89/summary.json).

Two boxes can each overlap the same reference sufficiently while overlapping each other less. For a synthetic unit-width reference and equal heights, a box spanning \([-0.4,1]\) and another spanning \([0,1.4]\) each has reference IoU \(1/1.4\), approximately 0.714. Their mutual IoU is \(1/1.8\), approximately 0.556. They can both qualify for the same reference and still survive pairwise suppression at 0.70.

At fixed box geometry, changing which member has the higher score cannot make this pair suppress each other at 0.70. A score change can still cross the confidence cutoff, alter suppression against a third box, or accompany changed geometry after training. The narrow geometric statement should not be expanded into a claim that ranking is irrelevant. The R85 archives contain only operating outputs after native suppression and confidence filtering, so they cannot reconstruct the full original suppression process or reveal lower-score alternatives.

Hosang, Benenson and Schiele train a joint rescoring network with labels produced by one-to-one matching: matched predictions are positive and surplus predictions are negative [2]. Its relevance is the coupling between detections and the training definition of uniqueness. Merely substituting another pointwise quality loss does not introduce that coupling. A learned suppression network would add a model, training proposals and its own verification burden, so it is not selected here.

Huang and colleagues use paired full-body and visible-region boxes and perform suppression using the representative visible region [3]. Their result motivates asking which geometry distinguishes neighboring instances. The current cassette target already describes the visible front. Adding their full/visible pair would require a different output and supervision, and cannot be presented as an existing cassette option. Two predicted lower corners are also not equivalent to a reliably observed visible-region identity.

A small future cached audit could tabulate candidate relationships at the two already specified overlaps, 0.60 and 0.70, distinguishing repeated evaluation owners, distinct matched owners and unavailable ownership. It would identify the ambiguity faced by a rule without tuning new thresholds. Reference ownership would be diagnostic information only. A deployable rule cannot consult reference labels or their corner-availability flags. Since the fixed suppression replay already records its actual costs, this audit is optional and does not take priority over measuring missing native targets.

## 4. A more selective loss hypothesis: a BCE floor only on native background

The previous note fixes a global 50:50 BCE/QFL mixture as a prospective diagnostic comparison. Preserve it. A new conditional alternative asks whether the same background pressure can be restored while leaving every native foreground term's direct QFL gradient unchanged at a frozen snapshot.

Define

\[
C(p,q)=-q\log p-(1-q)\log(1-p),\qquad d=p-q,
\]

\[
L_Q=d^2C,\qquad L_{\mathrm{global}}=\tfrac12 L_Q+\tfrac12 C.
\]

Let \(f\in\{0,1\}\) be the **actual detached native foreground assignment flag**, and let \(m=1-f\). Set \(\lambda=1/2\), fixed for this diagnostic. The background-only variant is

\[
L_{\mathrm{background}}
=(1-\lambda m)L_Q+\lambda m C.
\]

This is a project hypothesis derived from the loss definitions. No cited paper establishes its benefit on these data. The native mask selects the terms. Evaluation-extra status, descriptive nearest-reference ownership and the test \(q=0\) must not replace it. A foreground anchor with zero target remains a foreground term under this definition and retains QFL. A truly unassigned anchor must have zero native target in the present single-class setup.

For a fixed target and mask, the derivatives with respect to the logit are

\[
g_Q=d\left[d^2+2p(1-p)C\right],
\]

\[
g_{\mathrm{global}}=\tfrac12g_Q+\tfrac12d,
\qquad
g_{\mathrm{background}}=(1-\lambda m)g_Q+\lambda m d.
\]

For a native background anchor at \(p=0.25\), the QFL derivative is approximately 0.17038 times the BCE derivative. Both 50:50 mixtures give approximately 0.58519 times the BCE derivative. On a native foreground anchor, the background-only variant is exactly QFL, whereas the global mixture can change both upward and downward pressure. A mixture can reduce pressure on hard background cases where QFL already has a larger derivative than BCE, so it is not universally stronger. All comparisons retain the same native target-sum denominator, branch weighting, classification gain and batch multiplier. Coefficients summing to one do not equalize gradient norms across objectives.

| Fixed synthetic situation | What the comparison must establish |
| --- | --- |
| Unassigned anchor, \(q=0,p=0.25\) | Background-only and global mixtures coincide and strengthen the downward direct logit derivative relative to QFL |
| Foreground anchor, \(q=0,p=0.25\) | Background-only remains QFL, showing why a \(q=0\) shortcut is incorrect |
| Foreground anchor, \(q=0.6,p=0.3\) | Global mixing changes upward pressure, while background-only retains QFL |
| Foreground anchor, \(q=0.6,p=0.8\) | The same selectivity holds for downward pressure |
| Two foreground anchors, \(p=q=0.6\) | All fixed-target derivatives vanish while both outputs remain above the operating gate |
| An evaluation match that is unassigned in the diagnostic | Background-only pressure can still lower a useful detection, so evaluation gains are not protected by definition |

The [completed scalar proof](evidence/background-floor-r89/scalar-proof.json) checks 280 analytic derivatives against central finite differences, with maximum absolute error below 8 × 10⁻¹¹, and verifies exact foreground loss and derivative preservation on 60 fixtures. It includes the zero-target foreground case, the above-cutoff positive-target duplicate counterexample and a hard-background case where the mixture weakens QFL pressure. These are synthetic calculations with zero model forwards and zero optimizer updates. The [script](../../scripts/probe_background_floor_r89.py) and [example table](evidence/background-floor-r89/examples.csv) make the calculation reproducible.

The last row matters. Native foreground membership and useful evaluation output are not identical. Even if a recovered output is foreground in one snapshot, changed shared-parameter updates and later assignment can alter its training trajectory. The selective identity applies only to direct foreground logit terms at unchanged predictions, targets and masks. It does not promise identical model gradients, identical future positives, or preservation of the six earlier QFL recoveries.

VarifocalNet provides a relevant example of treating positive and negative terms differently [4]. Its usual negative term is \(0.75p^2C(p,0)\), which supplies 0.75 times the exponent-two QFL derivative at a zero target when normalized identically. That is weaker negative pressure, not the background floor proposed here. Its positive quality weighting and the new proposal should therefore remain distinct. The previous [VFL and Rank & Sort review](research-qfl-cases-r87.md#4-what-the-primary-literature-can-and-cannot-justify) already explains why neither is an automatic duplicate remedy.

## 5. The next model measurement stays bounded

Use the exact native and QFL checkpoints from the original paired QFL return, with the hashes and case inventory already specified in [the earlier diagnostic plan](research-next-methods-r88.md#4-concrete-diagnostic-scope). This asks about the QFL trade-off itself. The newly returned native-BCE gain models do not substitute for those checkpoints, and the original QFL training cohort has 142 photographs rather than the 137 used in the gain comparison.

The proposed pass remains 40 original-image forwards, two checkpoints times twenty development photographs. Each forward records both native heads. Use CPU FP32 evaluation, no augmentation and no optimizer. Original-view boxes, logits and actual predicted corners supply assignment. Reflection-averaged corners remain outcome metadata and must not silently replace the corners used by the native assigner.

A future notebook should make four stages reviewable: immutable source and artifact staging, zero-forward guards, the frozen pass, and cached replay with packaging. No ready-to-run notebook or completed forward result is claimed by this research note. Its implementation should satisfy the following requirements before use.

1. **Freeze cases and their provenance first.** Retain every operating extra and missed-reference selector, all six prior QFL recoveries and the complete-pair ten-pixel regression. Bind the exact case inventory, original images, labels and checkpoints with hashes. Use r50 as the primary reconstructed-assignment reference, with a separately labeled r73 sensitivity calculation on the same raw outputs.

2. **Record foreground membership independently of target value.** Save native branch, anchor index, foreground flag, native owner, actual logit, probability, target, CIoU, known-only OKS, combined assignment quality and native normalizer. Keep the two branches separate. Retain all background anchors and empty-image records for aggregate pressure calculations.

3. **Link actual cases to actual anchors.** Reproduce the archived original-view decisions, record coordinate and score differences, and resolve correspondence after the same clipping. An ambiguous or changed correspondence stays unavailable. It must not be filled using a nearby convenient prediction. An unfused diagnostic can differ numerically from fused inference.

4. **Compare objectives on identical values.** Native BCE, QFL, the previously fixed global mixture and the newly specified background-only variant use the same logits, targets, masks and native scaling. Compute analytic derivatives and independent numerical or autodifferentiation checks. Keep masks and targets detached and the QFL modulator differentiable.

5. **Retain failure cases and state limits.** Check parameter and buffer hashes before and after the pass. Save exact counts of forwards and optimizer updates. Report zero/one/two-known-corner groups, duplicates, other extras, missed-front candidates and recovered fronts separately. Reconstructed development targets explain current signals, not historical signals during training. Sums of direct logit derivatives are not shared-parameter gradient norms.

The earlier foreground-only training cache cannot supply this missing observation: it concerns different images and does not retain every background logit. A compact new all-anchor cache is the useful evidence to preserve, so future scalar comparisons need not rerun the model.

### How the diagnostic changes the next decision

| Actual case evidence | Justified next direction |
| --- | --- |
| Unwanted outputs are often native background, with weak QFL downward pressure | Evaluate the selective background-floor hypothesis, preserving the global mixture as the declared comparator and checking all useful recoveries |
| Duplicate outputs often receive positive targets above the operating cutoff | A same-target pointwise floor cannot establish uniqueness, so inspect ownership, extent and competing detections before any assignment or joint-rescoring design |
| The unwanted output has a different native owner from its evaluation association | Inspect assignment and visible extent, without relabeling it from overlap alone |
| No saved or newly traced eligible geometry exists for a missed front | Investigate the proposal/geometry stage rather than infer a confidence-only failure |
| Strong background pressure already acts on the unwanted cases | A background floor has no demonstrated local rationale, so do not launch it merely because it is simple |

One favorable fixed-target measurement would justify designing a new matched training comparison. It would not establish recognition gains. No new gain, mixture coefficient, threshold or checkpoint is selected from these development outcomes.

## 6. Keep the architecture simple by asking a narrower question

The seed-46 observation of improved detection with fewer precise complete pairs does not repeat in seed 47. It therefore supplies no new empirical trigger for adding gradient surgery. PCGrad's negative shared-gradient inner product is a measurable optimization condition, not an inference from opposite aggregate metric changes [5]. A gradient-conflict measurement remains conditional on stronger evidence, with the one-to-one head's detached shared features handled correctly.

The current model already has one-to-many and one-to-one branches. Its one-to-one inference and branch-weight alternatives have measured coverage and corner trade-offs, so they should not be offered again as unexplored fixes. Ordered future frames may support temporal reasoning, but the existing development photographs have no verified sequence identities. A repeated false output can be temporally consistent, so persistence alone is not a physical-identity test.

The immediate design remains one full-image detector with the established coordinate handling. Both returns narrow the problem: classification gain alone has not reduced duplicate counts, while a small corner-qualified output rule removes some extras without observed match loss. The remaining research question is whether unwanted QFL outputs are being weakly rejected, positively supervised, or represented with the wrong visible extent. Measuring that distinction is more useful than choosing another loss from its name.

## Primary references

[1] X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” in *Advances in Neural Information Processing Systems*, vol. 33, 2020. [Primary paper](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf), Eq. (2) and fixed-target minimum. The new background-only mixture is a project derivation, not a method proposed in this paper.

[2] J. Hosang, R. Benenson, and B. Schiele, “Learning Non-Maximum Suppression,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 2017, pp. 4507–4515 in the CVF proceedings. [Primary paper](https://openaccess.thecvf.com/content_cvpr_2017/papers/Hosang_Learning_Non-Maximum_Suppression_CVPR_2017_paper.pdf), Section 4.1, and [publication page](https://openaccess.thecvf.com/content_cvpr_2017/html/Hosang_Learning_Non-Maximum_Suppression_CVPR_2017_paper.html). Used for joint detection processing and matching-derived labels, not to claim a tested cassette architecture.

[3] X. Huang, Z. Ge, Z. Jie, and O. Yoshie, “NMS by Representative Region: Towards Crowded Pedestrian Detection by Proposal Pairing,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2020, pp. 10750–10759 in the CVF proceedings. [Primary paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Huang_NMS_by_Representative_Region_Towards_Crowded_Pedestrian_Detection_by_Proposal_CVPR_2020_paper.pdf) and [publication page](https://openaccess.thecvf.com/content_CVPR_2020/html/Huang_NMS_by_Representative_Region_Towards_Crowded_Pedestrian_Detection_by_Proposal_CVPR_2020_paper.html). Its paired full/visible pedestrian targets differ from the cassette target.

[4] H. Zhang, Y. Wang, F. Dayoub, and N. Sünderhauf, “VarifocalNet: An IoU-Aware Dense Object Detector,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2021, pp. 8514–8523. [Primary paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.pdf), Eq. (2). Used to distinguish asymmetric weighting from restoration of background pressure.

[5] T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, and C. Finn, “Gradient Surgery for Multi-Task Learning,” in *Advances in Neural Information Processing Systems*, vol. 33, 2020, pp. 5824–5836. [Primary paper](https://proceedings.neurips.cc/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf), Sections 2–3. Its gradient condition is not established by the present metric comparison.

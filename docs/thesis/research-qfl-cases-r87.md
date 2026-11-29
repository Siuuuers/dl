# QFL: retain recovered fronts while reducing extra outputs (R87)

## Decision and evidence status

The completed QFL experiment recovered six fronts at the established operating threshold and produced 34 more extra outputs, including 13 more duplicates. The immediate research question is which part of that tradeoff comes from score placement, box extent, repeated predictions for one front, or reference definitions. These mechanisms require different remedies.

R87 adds a case audit of saved predictions, a consolidation of output rules already tested, a necessary score-separation bound and a fixed-target algebra check. It does not run a model, change the deployment threshold, add a training launch, or promote a new default. The [case verification receipt](evidence/qfl-case-audit-r87/verification.json) checks the returned archive, reconstructed outputs and scoring. The [existing-output review](evidence/qfl-output-review-r87/README.md) reproduces 64 archived matrix rows, representing 44 distinct arm/reference/rule combinations, and verifies their changed-reference identities.

The [R85 native classification-gain experiment](research-classification-gain-r85.md) remains pending and unchanged. Its later training data and checkpoints must not be treated as the completed 142-photo QFL experiment.

## 1. What the paired experiment and case audit establish

The original paired experiment trained on 142 photographs with 3,999 labelled fronts, for 30 epochs with seed 46. It changed classification BCE to differentiated QFL modulation while preserving the native target-construction rules, target-sum normalizer, branch schedule and other losses. Independently trained arms can nevertheless acquire different predictions, realized targets and assignments. See [the original results and implementation record](quality-focal-results.md).

The primary comparison below retains the reviewed r50 reference: 654 fronts, including 583 complete corner pairs, across the same 20 development photographs. Object confidence is strictly greater than 0.25; detection matching requires IoU at least 0.50. Corner acceptance and complete-pair scoring retain their established definitions. The two-view step averages eligible corner coordinates; it does not add reflected boxes or change original box scores.

| Unchanged two-view output | Native BCE control | QFL | QFL minus native |
| --- | ---: | ---: | ---: |
| Matched fronts | 636 | 642 | +6 |
| Missed fronts | 18 | 12 | -6 |
| All extra outputs | 49 | 83 | +34 |
| Duplicate subset of extras | 4 | 17 | +13 |
| Other extras | 45 | 66 | +21 |
| Complete pairs within 5 px | 568 / 583 | 570 / 583 | +2 |
| Complete pairs within 10 px | 583 / 583 | 582 / 583 | -1 |

Duplicates are already included in extras. A count difference does not identify which output persisted or was newly created across independently trained arms. The case ledger records prediction identities within each arm and reference identities across arms. [Audit summary](evidence/qfl-case-audit-r87/summary.json) · [Per-photo counts](evidence/qfl-case-audit-r87/per-photo.csv).

### The six recoveries already had eligible low-score native outputs

For every recovered r50 front, the native arm's saved low-floor output pool contains at least one box with IoU at least 0.50. None of those eligible native boxes passes the operating confidence cutoff. The table compares the highest-scored eligible saved native box with QFL's selected operating match; these are different predictions, not a tracked box whose score alone changed.

| r50 reference ID | Known reference corners | Highest eligible native score | Selected QFL match score |
| --- | ---: | ---: | ---: |
| new_000008/R001 | 1 | 0.092053 | 0.488102 |
| new_000010/R014 | 0 | 0.153972 | 0.266976 |
| new_000010/R030 | 1 | 0.056669 | 0.263815 |
| new_000010/R032 | 0 | 0.171633 | 0.276723 |
| new_000011/R059 | 1 | 0.096152 | 0.262949 |
| new_000089/R043 | 1 | 0.211555 | 0.270594 |

No native matched reference is lost in the unchanged QFL comparison. All four recovered fronts with a known corner have that corner returned within 5 px after the established averaging step. The other two have no known reference corner, so their emitted coordinates cannot establish corner accuracy. Five of the selected QFL matches score only about 0.263–0.277. The completed score-separation check below measures the narrow room for raising a common confidence gate while retaining them. [Misses and recoveries](evidence/qfl-case-audit-r87/misses-and-recoveries.json).

Among QFL's 12 remaining r50 misses, nine also have eligible saved boxes only below the operating cutoff. Three lack an eligible box in this saved pool: new_000009/R051, new_000011/R057 and new_000011/R060. Their maximum saved overlaps are approximately 0.473, 0.304 and 0.400, respectively.

This distinction is bounded by the cache. Its records have already passed native suppression at a 0.001 score floor, with at most 300 retained outputs per image. They are not all raw proposals. The three cases therefore mean “no eligible box in the saved pool,” not proof that the network never proposed one. Low-score support does not recover historical training targets, assignments, gradients or a causal explanation for the final scores.

### A common confidence gate can remove only six extras before a protected loss

The separate [score-separation receipt](evidence/qfl-output-review-r87/score-separation.json) examines the fixed completed QFL outputs and every eligible cached alternative for each protected r50 reference. Whether protecting the six recovered fronts alone or all 642 baseline matches, raising a strict confidence gate from 0.25 requires

\[
0.25\leq t<0.26294946670532227.
\]

The upper endpoint is excluded because acceptance requires confidence strictly greater than \(t\). The limiting reference, new_000011/R059, has only one eligible output in this completed cache. At or above that output's score, no rematching can recover this reference from the remaining cached predictions.

Before that boundary, a common confidence gate can remove at most **six extras: three duplicates and three other extras**. Replaying the representable threshold immediately below the boundary changes 12 misses / 83 extras / 17 duplicates to **12 / 77 / 14**, while preserving all 642 matched-reference identities, their selected prediction records and known-corner outcomes. The remaining 77 extras show that this scalar gate cannot resolve most of the tradeoff while preserving the six recoveries.

This is a necessary bound, shown to be tight for this cache, not a proposed deployment threshold. The [reproduction script](evidence/qfl-output-review-r87/score_separation.py) evaluates the baseline and one boundary condition; it does not perform a broad threshold sweep. The receipt records the excluded real boundary and floating-point predecessors separately. Predictions already removed by earlier stages are outside this bound, and the result remains specific to r50 on these reused photographs.

### The other extras are not automatically physical background

QFL's 66 formal other extras comprise 54 positive-overlap boxes below the 0.50 matching requirement, 11 boxes with no positive reference overlap, and one preserved zero-height clipped box. The latter is counted as an invalid extra, not silently removed.

Of the 54 positive-overlap cases, 46 have their greatest reference overlap with a one-known-corner front. In that descriptive group, 38 boxes are wider than the associated reference, the median width ratio is about 1.846, and 36 outputs return the known corner within 5 px. This pattern supports inspecting box extent and reference boundaries alongside scores. It does not establish the physical identity of a box, prove that the reference is wrong, or justify accepting the box because one corner is close. The association is defined by greatest positive overlap, not a new successful detection match. [Other-extra ledger](evidence/qfl-case-audit-r87/other-extras.json).

The 17 formal duplicates each have one eligible reference owner under this audit; none overlaps multiple references at the matching requirement. Their owners include one zero-known-corner, nine one-known-corner and seven complete-corner fronts. Duplicate score medians are about 0.452 for native and 0.292 for QFL, but those medians describe different pools of four and 17 outputs. They are not a paired calibration measurement. [Duplicate ledger](evidence/qfl-case-audit-r87/duplicates.json).

### The newer reference changes attribution, not the main tradeoff

The separate [R73 reference-only replay](evidence/qfl-case-audit-r87/r73-reference-only-replay.json) scores the same old predictions against 658 fronts and 583 complete pairs. Predictions and thresholds remain unchanged.

| Reference | Native misses / extras / duplicates | QFL misses / extras / duplicates |
| --- | ---: | ---: |
| Original r50, 654 fronts | 18 / 49 / 4 | 12 / 83 / 17 |
| Current r73, 658 fronts | 21 / 48 / 4 | 15 / 82 / 17 |

The same six QFL recoveries and absence of native-match losses remain. In both arms, one former extra in new_000010 now matches appended reference R034. The three other appended fronts, new_000009/R055, new_000009/R056 and new_000053/R022, remain missed in both arms. The edited boundary of new_000090/R039 does not change its missed status. Complete-pair scores remain 568 versus 570 within 5 px and 583 versus 582 within 10 px.

All pre-existing reference row identities are verified as unchanged in this particular replay. It is a reference sensitivity check on the same photographs, not retraining on the newer 137-photo training set or an independent test.

## 2. Existing output rules already constrain the answer

These are completed rules rescored against r50, each applied to both training arms. Each rule starts from its defined archived inputs; the table does not stack them.

| Existing rule | Native misses / extras / duplicates | QFL misses / extras / duplicates | Original six QFL recoveries retained |
| --- | ---: | ---: | ---: |
| Unchanged two-view output | 18 / 49 / 4 | 12 / 83 / 17 | 6 / 6 |
| Require mutual reflected-view box support | 22 / 25 / 2 | 16 / 46 / 5 | 5 / 6 |
| Additional hard suppression at IoU > 0.60 | 22 / 35 / 0 | 14 / 58 / 4 | 6 / 6 |
| Additional hard suppression at IoU > 0.50 | 23 / 26 / 0 | 16 / 42 / 0 | 4 / 6 |
| IoU > 0.60 suppression, qualified by both accepted corners within 5 px | 18 / 45 / 4 | 12 / 77 / 16 | 6 / 6 |
| Add unpaired reflected outputs, then established IoU > 0.70 suppression | 12 / 61 / 9 | 8 / 116 / 33 | 6 / 6 |

The corner-qualified rule provides a small demonstrated reduction in QFL extras while retaining all r50 matches, matched-output identities and known-corner outcomes: it removes one baseline duplicate and five other extras. It does not solve the remaining 16 duplicates or 61 other extras. Preservation is reference-specific: under the older supplied664 and frozen666 references, that same rule loses one target. See the [all-reference matrix](evidence/qfl-output-review-r87/matrix.csv).

Preserving the six recoveries is also insufficient by itself. QFL's bare 0.60 suppression retains all six but loses two other detections. Both bare 0.60 and 0.50 suppression rematch new_000056/R014 to a different surviving output, worsening its known left-corner error from about 2.435 px to 15.263 px. The front remains detected, and it is outside the complete-pair denominator. Unchanged complete-pair totals therefore conceal this cost.

Under every identical rule, QFL has fewer misses and more extras than its matched native control. Comparing a filtered QFL recipe with unfiltered native outputs is a valid recipe comparison, but does not isolate QFL's training effect. The full [output review](evidence/qfl-output-review-r87/README.md) retains these distinctions, all known-corner outcomes, and case identities. These results do not justify repeating a generic suppression sweep or relabelling a later different-checkpoint crop experiment as a QFL test.

## 3. What the differentiated loss does

Let \(z\) be a classification logit, \(p=\sigma(z)\), and \(q\in[0,1]\) the native detached soft target. Write

\[
C(p,q)=-q\log p-(1-q)\log(1-p),\qquad d=p-q.
\]

The completed QFL adaptation uses the classification form in [1],

\[
L_Q=d^2 C(p,q).
\]

It retains native pose-aligned targets rather than replacing them with raw box IoU. It is not a full reproduction of GFL's architecture or distributional box regression.

For fixed detached \(q\), the exact derivatives are

\[
\frac{\partial C}{\partial z}=d,
\qquad
\frac{\partial L_Q}{\partial z}
=d^3+2d\,p(1-p)C
=d\left[d^2+2p(1-p)C\right].
\]

The second term is essential: the probability-dependent modulator is differentiated. Detaching it would implement a different loss. The native branch gradient also includes its original class weight, classification gain, actual batch multiplier, branch weight and inverse target-sum normalizer. The denominator uses the original target sum, not modulated targets. The [source and archived guard audit](evidence/qfl-output-review-r87/README.md#5-exact-loss-derivative-and-normalization) verifies those details.

The bracket is nonnegative, so BCE and QFL move toward the same pointwise fixed target \(q\). Their magnitudes differ. QFL's gradient is not simply BCE's gradient multiplied by \(d^2\), and it is not always smaller: at \(q=0,p=0.9\), its magnitude is about 1.2245 times BCE's.

For a zero-target term,

\[
\frac{\partial L_Q}{\partial z}
=p^3+2p^2(1-p)[-\log(1-p)]
\sim 3p^3 \quad\text{as }p\to0,
\]

whereas BCE gives \(p\). This is the easy-negative weakening associated with focal modulation [1,2].

| Synthetic zero-target score | QFL exponent 2 gradient / BCE gradient | QFL exponent 1 gradient / BCE gradient |
| --- | ---: | ---: |
| \(p=0.05\) | 0.007373 | 0.098729 |
| \(p=0.25\) | 0.170381 | 0.465762 |

The [scalar gradient probe](../../scripts/probe_qfl_gradient_r87.py) checks the differentiated expressions against finite differences and verifies the normalized-mixture identity below. Its [JSON receipt](evidence/qfl-gradient-r87/gradient-algebra.json) and [gradient-ratio plot](evidence/qfl-gradient-r87/negative-gradient-ratio.svg) describe synthetic fixed-target terms only: no cassette image, trained network, assignment or optimizer is used.

Exponent one also changes smoothness. For an interior soft target \(0<q<1\), the loss \(|p-q|C(p,q)\) has a cusp at \(p=q\), with opposite one-sided logit slopes of magnitude \(q(1-q)C(q,q)>0\). There is no two-sided derivative at that point. The probe chooses the zero subgradient of the absolute-value term at exact equality and excludes these cusp points from derivative verification. A larger easy-negative gradient is therefore only one consequence of reducing the exponent, not a complete account of the optimization change.

These values are algebraic examples, not measurements of the training causes behind the extra outputs. An evaluation extra is not necessarily a zero-target training example. A duplicate can receive a positive native target; strengthening its classification gradient can promote it. Even a downward gradient need not remove a detection: when \(p>q>0.25\), movement toward the current target can leave the score above the operating cutoff.

Actual parameter updates also combine many logits through shared network parameters, other losses and an optimizer. Targets and assignments evolve between steps. Frozen-logit derivatives cannot establish the result of retraining. The later R84 four-model diagnostic is relevant context but is not a gradient replay of the original paired QFL/control checkpoints.

## 4. What the primary literature can and cannot justify

**GFL [1].** QFL regresses a joint classification-quality target, with pointwise optimum \(p=q\). The paper's exponent-two preference comes from its ATSS/COCO ablation. It makes a smaller exponent a coherent prospective comparison, but does not establish an optimum for this pose task or introduce a one-output-per-front constraint.

**Focal Loss [2].** Its modulating factor reduces contributions from numerous well-classified examples in dense detection. This explains why checking negative-gradient magnitude is sensible. Its hard-label RetinaNet experiments do not prove that such weakening caused this project's extras or that undoing it will preserve the six recoveries.

**VarifocalNet [3].** With the original quality weighting, its loss is

\[
L_{\mathrm{VFL}}=
\begin{cases}
q\,C(p,q),&q>0,\\
\alpha p^\gamma C(p,0),&q=0.
\end{cases}
\]

Positive examples retain quality-weighted BCE; focal modulation is applied to negatives. The official implementation differentiates the probability-dependent weight. At identical logits, targets and normalization, the usual \(\alpha=0.75,\gamma=2\) gives exactly 0.75 times the QFL gradient on zero-target terms. VFL therefore cannot be presented as a restoration of easy-negative suppression. It changes positive-target emphasis, but can still promote positively assigned duplicate candidates.

**Rank & Sort [4].** The objective averages current minus desired ranking/sorting error over positives,

\[
L_{\mathrm{RS}}=\frac{1}{|\mathcal P|}
\sum_{i\in\mathcal P}
\left[\ell_{\mathrm{RS}}(i)-\ell_{\mathrm{RS}}^*(i)\right].
\]

It ranks positives above negatives and sorts positives by localization quality, using a dedicated error-driven Identity Update. This motivates checking whether better boxes outrank competing outputs. It does not impose per-object uniqueness: multiple anchors for the same front can remain positives. Its training adaptation is substantially larger than a scalar loss-shape change.

**Focal-loss calibration theory [5].** For conventional hard-label focal loss, the paper distinguishes correct classification decisions from accurate posterior probabilities. This supports caution when using an identical numeric confidence cutoff across losses. Its posterior-recovery transformation is not established for dynamic, pose-aligned soft targets. Here \(q\) is not a measured probability of a cassette's existence.

The original-view AP50 values, approximately 0.983865 and 0.983953, are nearly equal. That does not establish pure calibration: AP aggregates ranking outcomes and is measured with a different, low-floor original-view protocol from the two-view operating table. A strictly increasing score transformation preserves a fixed prediction pool's ordering; changing its threshold cannot repair an ordering in which unwanted and necessary outputs are interleaved.

## 5. A prospective BCE/QFL mixture, with its limits

The completed experiment has no additive BCE component or residual floor. One mathematically explicit future hypothesis would be

\[
L_\lambda
=(1-\lambda)L_Q+\lambda C
=\left[\lambda+(1-\lambda)d^2\right]C,
\qquad 0<\lambda<1.
\]

Its differentiated form is

\[
\frac{\partial L_\lambda}{\partial z}
=d\left[
\lambda+(1-\lambda)\left\{d^2+2p(1-p)C\right\}
\right].
\]

It preserves a BCE contribution and the same pointwise fixed-target optimum \(p=q\). This exponent-two/BCE mixture is smooth in the logit for fixed interior targets. For easy zero-target terms its gradient behaves as

\[
\lambda p+3(1-\lambda)p^3.
\]

A normalized additive floor is exactly the same family:

\[
\frac{d^2+\epsilon}{1+\epsilon}C
=L_\lambda,
\qquad \lambda=\frac{\epsilon}{1+\epsilon}.
\]

Without division by \(1+\epsilon\), the additive floor also increases the overall classification scale by that factor. Normalization makes the coefficient relation explicit; it does not make gradient magnitudes equal across the two objectives. Loss shape and total gain still need to be distinguished.

This is a project hypothesis derived from the loss equations, not a result demonstrated by the cited papers or this repository. It can strengthen upward signals on positively assigned duplicates, cannot correct an unsuitable target by itself, and gives no guarantee that the six recovered detections or their corner outcomes survive retraining.

## 6. Ranked next steps that preserve a minimal design

1. **Use the completed case identities to choose the mechanism.** Distinguish low-score saved support, lack of saved eligible geometry, repeated outputs for one reference, and other extras with ambiguous or extended boundaries. Keep the reference version explicit. Inspect physical boundaries before interpreting other extras as background or turning descriptive overlap associations into labels.

2. **Keep R85 as the prepared training comparison.** Native classification gain 0.5 versus 1 tests classification strength without a new loss or inference component. Preserve its declared pairing, seeds, dataset and evaluation. It is not an unreported QFL hybrid, and its result is still pending.

3. **Consider at most one QFL loss-shape comparison only if the case evidence warrants it.** If paired QFL/control evidence identifies weak downward correction on unwanted zero-target terms, exponent one uses the existing QFL parameter but introduces the interior-target cusp described above; a normalized exponent-two/BCE mixture exposes a deliberate BCE floor while remaining smooth. Neither is currently selected or tested in training. Positively assigned extras, targets above the operating gate, and boundary errors call for a different explanation. Do not combine exponent, mixture coefficient and gain changes into an uncontrolled search.

4. **Retain output-rule and accuracy costs in any decision.** The already-tested corner-qualified rule offers a small r50-preserving reduction; bare suppression and view-support gates have documented coverage or known-corner costs. Evaluate retained original matches, the six recoveries, other known corners and complete pairs together. Complete-pair scores alone omit partial-front failures.

5. **Defer larger replacements until simpler explanations are resolved.** The current evidence does not justify a new head, Rank & Sort integration, a broad VFL trial, renewed crop sweeps or a temporal architecture. Ordered frames may support later work, but they are not required to interpret the present single-image comparison.

The present result remains one paired seed evaluated repeatedly on the same development photographs. Reference alternatives and rule replays add diagnostic information, not independent generalization evidence. No causal training claim, new-capture improvement or new deployment default follows from this note.

## Primary sources

1. Xiang Li et al. **Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection.** NeurIPS, 2020. [Paper](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf), especially QFL Equation 2 and Table 1(c).

2. Tsung-Yi Lin et al. **Focal Loss for Dense Object Detection.** ICCV, 2017. [Paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf), especially Section 3.2.

3. Haoyang Zhang et al. **VarifocalNet: An IoU-Aware Dense Object Detector.** CVPR, 2021. [Paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.pdf); [authors' implementation](https://github.com/hyz-xmaster/VarifocalNet/blob/master/mmdet/models/losses/varifocal_loss.py); [official MMDetection source documentation](https://mmdetection.readthedocs.io/en/dev/_modules/mmdet/models/losses/varifocal_loss.html).

4. Kemal Oksuz et al. **Rank & Sort Loss for Object Detection and Instance Segmentation.** ICCV, 2021. [Paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Oksuz_Rank__Sort_Loss_for_Object_Detection_and_Instance_Segmentation_ICCV_2021_paper.pdf), especially Equations 6–12.

5. Nontawat Charoenphakdee et al. **On Focal Loss for Class-Posterior Probability Estimation: A Theoretical Perspective.** CVPR, 2021. [Paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Charoenphakdee_On_Focal_Loss_for_Class-Posterior_Probability_Estimation_A_Theoretical_Perspective_CVPR_2021_paper.pdf), especially the distinction between classification calibration and strict properness.

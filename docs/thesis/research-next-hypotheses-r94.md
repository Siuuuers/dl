# R94 — two bounded follow-ups after the R93 audit

## Decision

Keep the prepared paired **QFL control versus one-to-one native-background half BCE/QFL** training experiment unchanged. Keep the current one-to-one inference rule. This note records only two additional hypotheses: a conditional background-loss alternative and a completed, rejected fusion diagnostic. Detailed development evidence belongs here, rather than in the main thesis.

The reference objective remains missed fronts, duplicate outputs, and other unmatched outputs. A predicted-corner distance used below only decides whether to average two already selected boxes. It does not accept or reject a detection, and it does not make 5 px reference accuracy a primary objective.

## 1. Conditional next training hypothesis: background exponent one

**Hypothesis.** If the planned half-BCE mixture improves false outputs but harms recall, a background focal exponent of one might retain useful pressure on moderately confident background anchors while reducing the contribution from very low scores. This is a single, prespecified alternative to consider after the paired result; it is not an additional arm in the current notebook.

### Why this is worth keeping, and what is already known

The R93 audit already answers the first gradient-budget question. At the returned QFL checkpoint, background anchors with scores below 0.1 contribute **49.50%** of the half-mixture's summed downward background logit derivatives on the mixed batch and **71.34%** on the nonempty batch. The empty image contributes only **1.68%** of the mixed batch's corresponding sum. These figures were recomputed from the committed aggregate fields; they are not a new backward pass. They concern sums of direct scalar derivatives, not parameter-gradient norms or eventual detection outcomes. A large low-score contribution is a reason to investigate allocation of training pressure, not proof that those examples are useless. [R93 audit](evidence/training-batch-r93/audit.json); [R94 recomputation](evidence/next-hypotheses-r94/scalar-background.json).

Focal Loss motivates smoothly reducing easy-example contributions while retaining all anchors. QFL extends that mechanism to continuous quality targets. Neither paper establishes which exponent is best for these cassettes or for this one-to-one head. The proposed foreground/background split is our adaptation. [Lin et al., ICCV 2017, full paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf); [Li et al., NeurIPS 2020, full paper](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf).

### Exact change, if the later experiment is justified

Let \(p=\sigma(z)\), let \(q\) be the native quality target, and let \(F\) be the **actual native foreground assignment mask**. With \(B(p,q)\) denoting binary cross entropy, the candidate is

\[
L_1=F\,|p-q|^2 B(p,q)+(1-F)\,p B(p,0).
\]

Only the one-to-one background term changes. Foreground QFL, assignment, normalization, branch weights, box losses, keypoint losses, and inference settings remain fixed. An assigned foreground anchor with \(q=0\) remains foreground; selecting the modified term by `q == 0` would be incorrect. Assignment is training information, not an inference filter.

For background, define \(b=-\log(1-p)\). The complete logit derivative of \(p^\gamma b\) is

\[
g_\gamma(p)=p^\gamma\left[p+\gamma(1-p)b\right].
\]

The current QFL background term has \(\gamma=2\); the candidate has \(\gamma=1\); the prepared half mixture has derivative \((p+g_2)/2\). This derivative includes the change in the focal factor itself. The following values are **unnormalized scalar derivatives**, not measured model updates. A positive value means gradient descent would lower that scalar logit if it were adjusted independently.

| Background score \(p\) | QFL, exponent 2 | Prepared half mixture | Conditional exponent 1 |
|---:|---:|---:|---:|
| 0.001 | 0.000000002999 | 0.0005000015 | 0.0000019995 |
| 0.01 | 0.0000029900 | 0.0050014950 | 0.0001994983 |
| 0.10 | 0.0028964893 | 0.0514482446 | 0.0194824464 |
| 0.25 | 0.0425951943 | 0.1462975971 | 0.1164403886 |
| 0.50 | 0.2982867951 | 0.3991433976 | 0.4232867951 |
| 0.90 | 1.1020187851 | 1.0010093925 | 1.0172326584 |
| 0.99 | 1.0605695460 | 1.0252847730 | 1.0256911848 |

Exponent one supplies more pressure than exponent two at low and moderate scores, while substantially reducing the half mixture's very-low-score pressure. It is **not uniformly between the other derivatives**: at 0.50 it exceeds the half mixture, and at 0.90 it is below exponent two. The scalar audit checks all 28 loss/score combinations by central finite differences, with maximum absolute error **2.31 × 10⁻¹¹**, and preserves all 16 foreground fixtures, including four assigned-foreground fixtures with zero quality. [Calculation and evidence](evidence/next-hypotheses-r94/scalar-background.json).

### Constraints and stopping rule

The present one-to-one output contains **18 correct matches from native-background anchors** on r73. Stronger background pressure can damage useful detections as well as suppress unwanted outputs. Of the 21 remaining misses, 18 are confidence-limited, two have no eligible raw geometry, and one is caused by suppression. These are distinct causes; this scalar loss change cannot be assumed to solve all three. [R92 case evidence](evidence/one2one-r92/cases.json.gz); [R92 summary](evidence/one2one-r92/summary.json).

The saved R93 Gram matrices describe the original component-gradient sums. They cannot reconstruct the parameter gradient for an arbitrary new per-anchor exponent because the individual anchor-gradient vectors were not returned. The table therefore does not predict clipping, AdamW updates, score changes, or recall. A later native paired experiment would be needed.

**Do not run an exponent sweep.** First complete the current half-mixture comparison. Only if that produces a concrete recall or background-budget problem should exponent one become a fixed, paired follow-up. It must improve the joint count objective without sacrificing protected matches on the existing development checks before it merits further evaluation. If it only changes scalar gradients, there is no detector improvement to report.

Hard-negative mining is deferred, not added as a third hypothesis. SSD selects high-loss negatives at up to three per positive; OHEM selects hard RoIs and uses overlap suppression to avoid filling its sample with correlated regions. Those are useful mechanisms, but they add selection and normalization choices here. SSD explicitly sets its objective to zero when its matched-positive count is zero. Copying that behavior could silence an all-background batch; applying a 3:1 quota independently per image would also silence each empty image. The existing data include empty images, so this behavior must never be inherited accidentally. A smooth exponent change avoids that discrete selection rule. [SSD, full paper, §2.2](https://ar5iv.labs.arxiv.org/html/1512.02325); [OHEM, full paper, §4](https://openaccess.thecvf.com/content_cvpr_2016/papers/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.pdf).

## 2. Completed and rejected: corner-corroborated box pairing

**Hypothesis.** Predicted corner agreement might stop the harmful associations found in R93's box averaging, while leaving a useful geometry-only fusion. R93 had already shown that a valid one-to-one box can be paired with an invalid one-to-many box. The two heads share a model; agreement is not independent confirmation.

Weighted Boxes Fusion provides a published example of averaging detector boxes after association, using confidence weights and changed scores. Our diagnostic uses an equal mean, preserves the one-to-one score and keypoints, and adds a predicted-corner association rule. It is **not a reproduction of WBF**, and the paper does not establish the validity of this guard. [Solovyev et al., full paper](https://ar5iv.labs.arxiv.org/html/1910.13302).

### Fixed diagnostic

The [protocol](evidence/next-hypotheses-r94/preregistration.json) was written and hashed before scoring the new recipe, after the R93 failures had already been inspected. This is a development diagnostic, not an independent validation.

1. Use exactly the saved R93 selected one-to-one and one-to-many rows. Require cross-head box IoU **greater than 0.50**.
2. A left/right corner slot is jointly accepted when both predictions give that slot confidence **at least 0.50**. Require at least one such slot, and require every jointly accepted slot to be within **5 px** across heads.
3. Sort edges by accepted-slot count descending, maximum accepted-slot distance ascending, box IoU descending, then the two anchor indices ascending. Greedily pair without reusing either row.
4. Average only the four box coordinates. Retain every one-to-one output, its order, confidence, class, and keypoints. Leave unpaired boxes unchanged. Add no one-to-many-only outputs and no extra suppression.
5. Recompute reference matching on both r50 and r73. Reference labels and known-corner counts are used only for the subsequent audit.

The 5 px value is exclusively a **pairing diagnostic**. Low corner confidence leaves a one-to-one detection in place. This recipe cannot restore a below-threshold candidate by changing its score; it changes neither the candidate pool nor the confidence cutoff.

### Result: stop this fusion direction

| Reference | Recipe | Missed fronts | Duplicate extras | Other unmatched extras |
|---|---|---:|---:|---:|
| r50 | One-to-one control | 18 | 1 | 28 |
| r50 | Historical box mean | 20 | 1 | 30 |
| r50 | Corner-corroborated mean | 19 | 1 | 29 |
| r73 | One-to-one control | 21 | 1 | 27 |
| r73 | Historical box mean | 23 | 1 | 29 |
| r73 | Corner-corroborated mean | 22 | 1 | 28 |

The guard adds **zero newly matched fronts**, prevents one historical loss, and still loses `new_000009/R051`. All 18 useful native-background matches on r73 remain matched, as do the same two of the original six QFL recovery identities retained by the one-to-one control. These protections do not outweigh the remaining additional miss. [Fresh results](evidence/next-hypotheses-r94/summary.json).

For `new_000056/R014`, both overlapping partners fail the corner check. The original valid one-to-one box is therefore retained. This is abstention from averaging, not evidence that the guard selected a better partner. For `new_000009/R051`, the two boxes have one jointly confident corner, only **2.60 px** apart, so the harmful mean still passes. Its reference IoU falls from approximately **0.508** for the one-to-one box to **0.490** after averaging. Both affected reference fronts have one known corner. Agreement at a visible corner does not establish the correctness of the rest of a partial box. [Pair and match records](evidence/next-hypotheses-r94/cases.json.gz); [Original failure records](evidence/head-fusion-r93/summary.json).

There are 660 box-overlap edges: **640 selected pairs, 18 corner-disagreement rejections, and two edges without any jointly confident corner**. All prediction records contain two corner slots; the last category means insufficient confidence, not missing coordinates. The 665 one-to-one rows split into 640 paired, 16 with corner disagreement, eight with no eligible box partner, and one with no jointly confident corner.

The matched r73 fronts show where the guard lacks support:

| Known reference corners, audit only | Baseline matched fronts | Paired | Corner disagreement | No jointly confident corner | No box partner |
|---:|---:|---:|---:|---:|---:|
| 0 | 13 | 9 | 2 | 1 | 1 |
| 1 | 41 | 37 | 3 | 0 | 1 |
| 2 | 583 | 581 | 2 | 0 | 0 |

Nine zero-known-corner fronts still receive a pair because the models predict confident corners; the absent reference coordinates cannot validate those predictions. This table describes support among already matched one-to-one fronts. It does not demonstrate recovery of the 18 confidence-limited misses.

The preregistered stopping rule rejects a recipe that merely restores baseline counts or worsens them. This one remains worse. **Retain the one-to-one inference rule and stop this fusion direction.** Do not adjust the 5 px tolerance, confidence threshold, averaging weight, or ordering around the observed failure.

## Reproducibility and scope

The diagnostic verifies 51 bound input files and exactly replays all **80 control image/reference evaluations**: 20 images × two references × two controls. It also regenerates the historical IoU-only associations and mean boxes exactly. The new recipe uses fresh official matching, with a separate maximum-cardinality matching diagnostic. There are **zero new model forwards, parameter backward calls, or optimizer updates**. The original raw return archive was unavailable in this workspace; the calculation binds the committed R93 evidence and reference files instead of claiming to revalidate that archive.

The [evidence README](evidence/next-hypotheses-r94/README.md) contains the rerun command and file inventory. All observations use the repeatedly inspected development photographs. Neither the scalar calculation nor the rejected fusion diagnostic establishes generalization to a new capture session.

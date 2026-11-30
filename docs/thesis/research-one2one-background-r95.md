# R95: test a different allocation of background score pressure

## Decision and evidence

Run one paired training comparison: retain the established quality-focal objective, but use focal exponent one on the candidate's actual native one-to-one background assignments. This is a hypothesis motivated by the returned R94 result, not a demonstrated improvement.

The [PR168 return audit](research-r94-return-misses.md) found that the half-BCE/QFL candidate changed the primary R73 one-to-one result from 24 misses, one duplicate and 27 other extras to 33 misses, no duplicates and 20 other extras at the same strict confidence cutoff of 0.25. All nine newly lost fronts still had an IoU-eligible raw box inside the native top300 pool, but its score was below the cutoff. This identifies the immediate failure stage; it does **not** prove that each corresponding anchor was native background during training or that a particular gradient caused its loss.

The [new reference-informed suppression-order diagnostic](evidence/quality-ranking-r95/README.md) tests one particular ordering. It recovers one of the candidate's 33 misses while holding that score gate fixed, and creates an extra duplicate in the control. This limited result strengthens the priority of examining score pressure; it is not an optimal upper bound on other ranking methods. Ranking and visible-front extent remain separate questions. The [quality follow-up note](research-quality-followups-r95.md) gives their implementation conditions.

## Objective and mechanism

Let \(p=\sigma(z)\) be a single-class score, \(q\) the native detached continuous target, and

\[
B(p,q)=-q\log p-(1-q)\log(1-p).
\]

The established QFL term is \(|p-q|^2B(p,q)\). On actual native background, \(q=0\), so it becomes \(p^2B(p,0)\). The three relevant background terms are:

| Objective | One-to-one background term |
|---|---|
| QFL control | \(p^2B(p,0)\) |
| Returned R94 candidate | \(\tfrac12(1+p^2)B(p,0)\) |
| Proposed R95 candidate | \(pB(p,0)\) |

Only the third is the new intervention. Both arms preserve beta-two QFL for **all assigned foreground**, including foreground with a zero soft target, and for the complete one-to-many branch. The actual assigner foreground mask supplies the route. A zero target or an unknown corner does not identify background.

Focal Loss motivates changing the contribution of easy background examples. Generalized Focal Loss extends this idea to continuous quality targets. Neither paper establishes that exponent one is optimal for this detector; choosing it is our prespecified hypothesis. See [Lin et al., ICCV2017](https://openaccess.thecvf.com/content_iccv_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html) and [Li et al., NeurIPS2020, §3](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf).

For a background term \(L_\gamma=p^\gamma B(p,0)\), differentiation through the modulation gives

\[
\frac{\partial L_\gamma}{\partial z}
=p^\gamma\left[p-\gamma(1-p)\log(1-p)\right].
\]

As \(p\) approaches zero, the leading terms are \(3p^3\) for QFL beta two, \(2p^2\) for exponent one, and approximately \(p/2\) for the R94 mixture. Exponent one therefore introduces more easy-background pressure than the QFL control and much less than the mixture at very low scores. These are individual unnormalized classification derivatives; native gain, target-sum normalization, branch weighting and global clipping still affect actual parameter updates.

| Background score | QFL beta-two derivative | R94 mixture derivative | R95 exponent-one derivative |
|---:|---:|---:|---:|
| 0.01 | 0.000002990 | 0.005001495 | 0.000199498 |
| 0.50 | 0.298286795 | 0.399143398 | 0.423286795 |

The second row matters: exponent one is **not** an interpolation between the other two gradients at every score. Its loss value is no greater than the mixture for \(0\leq p\leq1\), but that ordering does not imply the same ordering of derivatives. The tests check the differentiated factor explicitly.

**Hypothesis:** reallocating background gradients away from the very-low-score tail may preserve useful partial fronts better than the half-BCE mixture, while retaining some pressure on unwanted predictions relative to QFL. It can still fail by increasing extras, losing different fronts, changing realized assignments, or altering globally clipped updates. A fresh baseline is required to assess the contrast.

## Controlled experiment and decision

The [machine-checked protocol](evidence/one2one-background-r95/protocol.json) fixes the original 142 training photographs, 3,999 fronts, thirteen empty photographs, fresh epoch173 initializer for each arm, seed 46, batch four, input size 1280, native FP32 AdamW, and thirty epochs. The expected per-arm budget is 1,080 consumed batches, eighty optimizer updates and 4,260 image presentations. Initial state, order and consumed augmented tensors must match. The final epoch30 native EMA checkpoint is fixed in advance.

Both native heads are evaluated separately on the same twenty development images. The primary R73 reference and R50 sensitivity reference remain fixed. The one-to-one path retains native top300, strict score above 0.25 and mutual-IoU suppression above 0.50. The one-to-many path retains its established native and postclip suppression sequence. No threshold tuning, fusion or additional loss change is included in this training contrast.

Assess the fixed-cutoff result in this order:

1. Compare missed fronts, duplicate extras and other extras separately for the paired arms; also compare their identities.
2. Inspect the nine R94 newly lost fronts, three lower-cutoff gains, residual geometry/top300/suppression cases, historical useful-background matches and original six QFL recoveries.
3. Check whether an apparent duplicate reduction merely removes that front entirely, and whether a gain replaces another useful identity.
4. Report known-corner results, complete-pair accuracy and any changes in the one-to-many comparator. Five-pixel accuracy is secondary, not an automatic veto.

Fewer misses without increased unwanted outputs would be stronger evidence for this candidate. A trade-off must be reported as a trade-off; the notebook does not combine the categories into an invented deployment cost or automatically select a new model. This remains a single-seed developmental comparison. Repeated inspection of these twenty photographs does not create an independent generalization test, and agreement between R73 and R50 is annotation sensitivity on the same images.

## Delivery and implementation status

The [experiment README](evidence/one2one-background-r95/README.md) links the runnable notebook, loss/controller, driver, tests and validation receipts. The new R95 modules are explicit derivatives so earlier R94 source hashes and returned evidence remain reproducible.

The local numerical and native CPU checks validate implementation, not recognition improvement. The prepared notebook still requires its GPU resource trial, complete paired training and final-checkpoint evaluation. Keep all physical annotations and unknown-corner labels fixed. No selected model is changed by preparing this experiment.

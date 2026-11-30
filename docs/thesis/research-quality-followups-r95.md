# R95 research: score pressure, quality ranking, and visible-front extent

## Decision

Keep the prepared background-exponent-one comparison as the single immediate training intervention. The PR168 audit identifies nine new score-gated losses, while most residual geometry and suppression cases already existed in its paired control. A large detector replacement or a new quality head would therefore answer a broader question before the targeted loss hypothesis has been tested.

This note records three bounded follow-ups. The first is a current-checkpoint assignment diagnostic. The second is a local pairwise-ranking feasibility probe, conditional on the first. The third is a separate localization-quality estimator, whose limited scope is illustrated by a completed reference-informed ordering experiment below. None is an established cassette improvement.

## 1. The installed quality target is not plain box IoU

The official pinned [Ultralytics 8.4.182 source](https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/utils/tal.py), inspected for this research, defines a pose-aware quality. Let \(c\) be nonnegative-clamped box CIoU, and let \(o\) be OKS computed using only known reference keypoints. Then

\[
Q=\begin{cases}(c+o)/2,&\text{at least one known keypoint},\\c,&\text{no known keypoints}.\end{cases}
\]

The assignment alignment is \(a=p^\alpha Q^\beta\). After top-k and conflict selection, the soft class target is formed from the selected alignment, its per-reference maximum, and the selected maximum quality. It is not simply the ordinary IoU used by the evaluation matcher. The existing [native observer](../../scripts/current_assignment_measurements_r74.py) reconstructs this normalization and retains masks, owners, CIoU, known-only OKS, and alignment components.

A known corner can be accurate while the rest of a tiny visible-front box extends into the gripper. The earlier [R92 analysis](research-one2one-r92.md#5-quality-targets-remain-a-smaller-distinct-problem-in-this-head) already measured three one-to-one foreground extras with low box quality but high known-corner quality. However, replacing their fixed-owner targets with box quality still left all three targets above the 0.25 score cutoff. Earlier one-to-many counterfactuals also weakened useful matches. A wholesale box-only target swap is consequently not justified by the new miss count.

The central distinction is between **a candidate's native training owner**, **its continuous quality target**, **its score**, and **the front it matches after suppression**. These are related but different quantities. Generalized Focal Loss explains continuous classification/quality supervision; it does not make every low score a probability that no cassette exists. [GFL, §3](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf).

## 2. Completed experiment: reference-informed suppression ordering

IoU-Net motivates the question of whether localization quality can select a better box during suppression. Its published method learns an IoU predictor from visual features and uses that estimate in its inference procedure. Our completed diagnostic instead supplies reference IoU directly to test the role of ordering on the saved output pool. It does not train IoU-Net or claim a realizable runtime gain. [Jiang et al., ECCV2018, §§3.1–3.2](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Borui_Jiang_Acquisition_of_Localization_ECCV_2018_paper.pdf).

For each above-0.25 native one-to-one row, compute its greatest ordinary box IoU with any reference in the image. Use that value to order the existing greedy suppression, retaining the mutual-IoU>0.50 rule. Keep original confidence values, boxes, keypoints, and class unchanged, and restore original confidence/native-index order before official matching. This deliberately requires evaluation labels and is only a hindsight sensitivity check. Greedy reference-IoU ordering is not guaranteed to maximize the final number of unique matches, so it is not called an optimal-performance bound.

| Reference | Arm | Original misses / duplicates / other extras | Reference-informed ordering |
|---|---|---:|---:|
| R73 | QFL control | 24 / 1 / 27 | 23 / 2 / 27 |
| R73 | Half-BCE/QFL candidate | 33 / 0 / 20 | 32 / 0 / 19 |
| R50 | QFL control | 21 / 1 / 28 | 21 / 2 / 29 |
| R50 | Half-BCE/QFL candidate | 30 / 0 / 21 | 30 / 0 / 21 |

Only `new_000009/R056` is recovered on R73, with no lost identities. Complete-pair accuracy identities remain unchanged. The same target is absent from R50, so there is no R50 recovery. The [reproducible probe and complete records](evidence/quality-ranking-r95/README.md) verify 156 input files and exactly replay 80 baseline per-image records, with zero model forwards and optimizer updates.

The control's added duplicate illustrates why better local quality alone is insufficient. For `new_000090/R042`, a better-localized representative replaces the original box, but its overlap with another above-cutoff candidate falls from 0.5577 to 0.4802. That second candidate now escapes suppression and becomes a duplicate. Similarly, replacing the representative of `new_000010/R034` exposes an additional other extra. The selected set and fresh matching must be assessed together, even when the ordering uses reference information.

This experiment leaves the native score gate fixed, so it cannot recover the 28 candidate misses caused by below-cutoff eligible scores. Its limited improvement strengthens the priority of the score-pressure experiment, while preserving quality ranking as a distinct, smaller problem.

## 3. Three follow-ups with explicit rejection conditions

### A. Refresh native ownership and target reconstruction on the returned checkpoints

**Hypothesis:** some useful partial-front candidates are penalized as native background, or their assigned replacements receive inadequate quality/score support after the R94 update. Historical protection-set membership does not establish their current assignment status.

**Smallest experiment:** reuse the R90/R74 observer on the two PR168 final checkpoints and identical fixed inputs. Record all native masks and owners, detached target \(q\), score \(p\), ordinary IoU, CIoU, known-only OKS, normalized alignment, and the selected positive replacement. Audit the nine newly lost identities, the historical useful-background set, the R056 competitor pair, and the R057/R060 extent cases. Keep label-conditioned assignment analysis separate from inference. No optimizer update is required.

**What changes the decision:** if a useful anchor becomes background while its assigned replacement is weak, investigate assignment/competition. If the same adequate positive target remains and \(p<q\), the pointwise foreground loss already asks its score to rise; the next explanation must include shared-parameter gradients and optimization rather than simply inventing a larger target. If high pose quality raises \(q\) for a visibly oversized box, preserve that as a target-quality subgroup rather than a reason to change all fronts.

**Why earlier work does not settle it:** R90/R92 assignments describe earlier checkpoints. R94 saves decoded predictions but not fresh per-anchor training-assignment masks. The newly trained models can have different realized masks and targets even though the assignment algorithm is fixed.

### B. A local ordering probe before adopting a ranking loss

**Hypothesis:** a targeted relation between a useful selected positive and a competing inferior box may improve their score separation without adding downward pressure to every easy background anchor.

RankDetNet studies global foreground/background ranking and IoU-guided relations between positive proposals. Rank & Sort also ranks positives over negatives and sorts positive quality. These papers justify examining relations between predictions, but neither validates the following project-specific adaptation. [RankDetNet, CVPR2021](https://openaccess.thecvf.com/content/CVPR2021/html/Liu_RankDetNet_Delving_Into_Ranking_Constraints_for_Object_Detection_CVPR_2021_paper.html); [Rank & Sort, ICCV2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Oksuz_Rank__Sort_Loss_for_Object_Detection_and_Instance_Segmentation_ICCV_2021_paper.pdf).

**Smallest experiment:** after A, form pairs from fixed **training batches**, using actual native owners and decoded box geometry. A useful positive must have better ordinary IoU with its owner than its spatial rival. Reject a proposed background rival if it supplies an eligible match for a different labelled front. For a retained pair, an illustrative score-only relation is

\[
L_{\mathrm{pair}}=\log(1+\exp(z_r-z_p)),
\]

where \(p\) denotes the better positive and \(r\) its inferior rival. Treat pairing and quality comparisons as detached diagnostic selections. Measure its full parameter-gradient contribution and effects on protected candidates before choosing a normalized training coefficient. This formula is our proposed feasibility probe, not a reproduction of either paper's objective.

**Reject or defer it** if few valid pairs exist, the selected positive is itself worse than the rival, the relevant rivals are useful representatives of another front, or the measured parameter direction conflicts with protected true detections. A new pair selector, coefficient, and normalization would make this a separate training experiment; do not add it to the exponent-one arm.

**Why this differs from prior work:** the native matcher already uses classification in its alignment, so “add classification-aware matching” is not a missing feature. Align-DETR's within-owner rank decay is also a no-op on a final one-to-one foreground set containing only rank-zero anchors. A pairwise feasibility probe would explicitly involve a spatial rival and therefore must justify that additional relation.

### C. A separate box-quality estimator only if broader evidence warrants it

**Hypothesis:** visual features and proposed-box extent contain enough information to predict localization quality separately from the native pose-aware class score.

**Smallest later implementation:** freeze the detector, collect feature/box examples from the existing training photographs, and train a small localization-quality estimator against box IoU. Evaluate its pair ordering on the development set while preserving the original detection pool and box/keypoint geometry. Declare how it affects suppression before scoring. Train only on training photographs; do not fit the nine inspected development losses. Include low-quality and background boxes if they will appear at inference, rather than silently copying a paper's different sampling support.

IoU-Net is a closer architectural reference than directly copying GFLv2's distribution-guided predictor. GFLv2 uses statistics of learned multi-bin box distributions. The current pinned Pose26 contract has `reg_max=1`, with four direct distance channels, so those distribution statistics are absent. Adding them would change box representation, losses, and checkpoint compatibility, not merely add a tiny quality module. [GFLv2, §3 and Fig.3](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalized_Focal_Loss_V2_Learning_Reliable_Localization_Quality_Estimation_for_CVPR_2021_paper.pdf); [current contract](../../scripts/one2one_background_r94.py).

**Defer this architecture change now.** The completed reference-informed probe recovers only one fixed-gate R73 front and can create a duplicate in the control. A learned predictor has additional estimation error. A compelling case would require a larger, repeated ranking-error subgroup or a prospectively specified role beyond this narrow ordering change. Even a successful reranking module cannot invent missing geometry or restore candidates excluded before it receives them.

## 4. Geometry remains a separate question

`new_000011/R057` and R060 have best raw IoUs of about 0.4829 and 0.4651. Their boxes extend too far vertically around tiny exposed fronts. R057 already emits an above-cutoff box, so the existence of a detection does not establish correct extent. Earlier work already investigated scalar box-loss changes, NWD, and repulsion derivatives; another coefficient sweep would not isolate this failure.

The useful next measurement is signed error on each visible box edge, native owner/quality, and similarity of training partial-front examples. Keep the physical visible-front annotation definition and unknown-corner labels fixed. Do not enlarge a ground-truth box to make a prediction pass IoU, or infer an unseen lower corner from a rack/gripper edge.

## Research scope

The four rows of the ordering table are new completed offline measurements. The three follow-ups are hypotheses and implementation plans, not executed training results. All use the existing data constraint. Independent capture-session evidence remains necessary for claims about generalization, and no selected model or inference policy is changed by this note.

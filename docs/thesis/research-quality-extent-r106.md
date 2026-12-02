# R106 — why useful cassette boxes can still receive weak scores

Prepared 2 December 2026, Asia/Hong_Kong. This is a companion research addendum to the source-bound R100 manuscript.

## Finding and decision

The remaining errors do not share a single demonstrated cause. At fixed cached predictions, the current assigner selects an oversized positive whose accurate known corner raises its quality. Removing the corner contribution changes the selected anchor to a better-fitting box in that case. Another failure already has a well-fitting native positive whose score remains low. All 8 supplied-start misses and all 13 generic-start misses receive a positive in the current assignment diagnostic. Their assigned scores are below their quality targets. Missing current positive assignment therefore does not explain these cases.

Keep the visible embedding-cassette front as the target. Neither weak scores nor small reference boxes justify padding labels into the rack, deleting difficult fronts or inventing corner coordinates. The existing assigner already expands sides below 16 pixels for its candidate-center search while leaving the supervised box unchanged. Context for finding a front and the extent that its output must describe are separate.

This investigation uses the [PR181 return audited in R105](research-initialization-return-r105.md). It adds a full-cohort property study, a native assignment and box-quality counterfactual, a fixed score-sharing experiment, and a focused primary-literature review. It performs **0 model loads, 0 model forwards and 0 optimizer updates**. Native assigner execution is counted separately. Detailed results and reproduction records are in the [evidence index](evidence/quality-extent-r106/README.md).

## 1. Fixed reference and useful controls

The evaluation remains all **658 R102 fronts in 20 familiar development photographs**, including **1224 known corners and 583 complete pairs**. The remaining **75 partial references** have fewer than 2 known corners. This is an annotation-availability group, not a measured occlusion fraction or visible-material area. No reference membership or coordinate is changed.

The unchanged supplied-start one-to-one output has 8 misses, 2 duplicates and 26 other extras. Its one-to-many output has 4, 5 and 33. The corresponding generic-start outputs have 13/0/30 and 11/2/43. All 583 complete-corner fronts are detected in all 4 outputs. These fixed results provide the controls for this investigation, rather than a new comparison against the historical main checkpoint. [R105 scoring evidence](evidence/initialization-return-r105/README.md).

### Partial training examples exist, but coverage remains an open question

Both training arms contain identical reviewed cohorts of 3999 fronts across 142 photographs. The current audit verifies both arms' stored label copies and their provenance. There are **137 fronts with 0 known corners, 465 with 1 and 3397 with 2**. Thus **602 partial training fronts occur across 93 photographs**. These are counts for one shared cohort, not twice as much independent data.

This rules out the blanket explanation that partial examples were absent. It does not establish enough independent captures or sufficient coverage of the particular edge fragments, occlusions and arrangements that remain difficult. More repeated examples of the same appearance need not answer that coverage question. The photographs containing the 0-, 1- and 2-corner groups overlap, so their image counts must not be added. [Full geometry and training-visibility audit](evidence/quality-extent-r106/geometry-note.md).

## 2. Head scores differ most clearly for partial fronts

For each reference, the full-cohort study finds the highest score among all dense boxes that meet the ordinary evaluation overlap criterion, IoU at least 0.50. The reference is used only to measure this diagnostic. It is not available to choose outputs at deployment.

Switching from one-to-one to one-to-many in the supplied model raises this eligible-box score for **69/75 partial fronts (92.0%)**, with a median paired change of **+0.130359**. For complete-corner fronts, it falls for **414/583 (71.0%)**, with a median paired change of **−0.023207**. A uniform shift in every front's score does not describe the observed pattern.

![Paired eligible-box scores for the supplied model, grouped by reference corner availability](evidence/quality-extent-r106/geometry-head-score-comparison.png)

Each point is one reference in both heads. Dashed lines indicate equal scores and dotted lines show the operating cutoff. The highest eligible score can belong to a different box from the maximum-IoU box. The heads also predict different geometries, so the comparison does not isolate a classification change or establish score calibration.

For partial fronts, the two marginal score medians are 0.476410 and 0.704970. Their difference is not the median of the paired changes. The median paired maximum-dense-IoU change is approximately +0.0000284, while the two marginal maximum-IoU medians are 0.842508 and 0.859008. These different statistics must not be substituted for one another. The complete 2632-observation ledger retains all fronts and all 4 outputs.

### Wider boxes can outrank eligible boxes, including in a detected control

Under the declared local rule, **7/75 partial fronts and 0/583 complete fronts** have an inadequate box with reference IoU in [0.25, 0.50) whose score exceeds every eligible box for that reference. The inadequate box must be associated with this reference by maximum overlap. This is geometric association, not a certification of physical ownership.

Six of the 7 fronts are missed. The detected control is `new_000010/R032`. Its retained inadequate box and matched eligible box have mutual IoU 0.260821, so both can survive the existing 0.50 suppression rule. In the 7 cases, the competing inadequate box has **2.03–3.76 times the reference-box area**. That area ratio describes rectangular extents, not how much cassette material is visible or which pixels caused the score.

Descriptive slices also retain their detected controls. Among partial references, boundary-touching fronts have 4/11 misses, compared with 4/64 away from the boundary. Short sides below 16 pixels have 3/8 misses, sides from 16 to below 32 have 3/46, and sides at least 32 have 2/21. These small, overlapping, confounded groups support targeted inspection. They do not prove an independent size or boundary effect. [Definitions, identities and ledger](evidence/quality-extent-r106/geometry-note.md).

## 3. What the native quality target actually measures

The pinned native implementation uses nonnegative complete IoU, which includes additional box-geometry penalties, and agreement at known reference corners. For a front with at least one known corner, its pair quality is

\[
Q=\frac{\operatorname{CIoU}_{+}+\operatorname{OKS}_{\mathrm{known}}}{2}.
\]

With no known corner, it uses CIoU alone. The alignment metric combines the prediction score and this quality as \(p^{0.5}Q^6\). The one-to-one path selects candidates, resolves ownership conflicts, keeps at most one positive per reference and normalizes its classification target.

Three quantities have different jobs: ordinary **evaluation IoU** decides whether the output extent qualifies, **Q** helps select and value a training pair, and normalized **q** is its classification target. Accurate known corners can raise Q even when ordinary box overlap is inadequate. A high Q or q is not proof that a box satisfies the evaluation criterion.

The exact current contract uses sigma values [0.5, 0.5], reference area multiplied by 0.53 for OKS, top 7 followed by conflict resolution and top 1, and a 16-pixel minimum side only for the candidate-center search. These details were established from the returned configuration and immutable native source. [Native contract and all missed-reference tables](evidence/quality-extent-r106/assignment-note.md).

### Current positives are present for every reference

Both initializers give **658/658 references a native positive**. All 8 supplied-start misses and all 13 generic-start misses have an assigned prediction with **p below q**. Each also remains below its box-only target when the native positive mask is frozen.

Assignment presence does not guarantee evaluation-quality extent. Two supplied-start positives, `new_000011/R060` and `new_000053/R022`, remain below ordinary IoU 0.50. All generic-start assigned positives meet that geometric criterion. An eligible dense box existing elsewhere is a different claim from its being the selected positive.

With the detached target q held fixed, the elementwise QFL classification term has a score-raising direction when p is below q. Shared parameters, other examples, other losses, optimizer state and changing assignments can still affect the actual update. The current calculation uses unaugmented development references and returned predictions. It does not recover historical training masks, prove insufficient epochs or identify which earlier update caused the final low score.

## 4. Three cases distinguish the mechanisms

### A corner-accurate box can have the wrong extent: new_000053/R022

The native selected anchor A245 has ordinary reference IoU **0.397901**, below the 0.50 match requirement. Its CIoU is 0.288521, but known-corner OKS is **0.988234**. Its normalized classification target becomes **q = 0.638378**, while its score is **p = 0.185080**.

Keeping the native positive and owner fixed, replacing mixed quality with box-only quality lowers q to **0.288520**. Rerunning assignment with box-only quality selects a different anchor, A241, with much better ordinary IoU **0.759695**. Its current score is only **0.000139**, however. Better selected extent is a measured counterfactual effect, not a newly detected cassette.

### The broad suppressor is already background: new_000089/R048

R105 found that useful A9381 is suppressed by higher-scoring, less accurate A17089. The current assignment study finds that **both are background**. The actual native positive is a third box, **A9542**, with ordinary IoU **0.783982**, p **0.189765** and q **0.884382**. Box-only reassignment keeps A9542.

The current target therefore already identifies a tighter foreground box and treats the broad suppressor as background. The final score ordering does not realize those requested directions. This is a reason to inspect actual optimization and selection, rather than assuming that the native target rewards the bad suppressor.

### This zero-known-corner case is unchanged: new_000011/R060

This reference has no known corners, so its own native pair quality is already box-only. Its current positive has ordinary IoU **0.483198**, p **0.161418** and q **0.481892**. The box-only calculation empirically changes neither owner nor target in this case. In general, changing other references' qualities could still affect cross-reference ownership conflicts. This unchanged control prevents one corner-quality explanation from being stretched across all remaining misses.

### Cohort cost of the counterfactual

Full box-only reassignment changes the selected anchor for **19/658 supplied-start references** and **40/658 generic-start references**. Those include correctly detected fronts. Only 1/8 supplied misses and 3/13 generic misses change selected anchor. With the native masks frozen, mean q for supplied partial fronts falls from **0.8527 to 0.7662**.

Removing the corner contribution is therefore not a selective repair for one problematic fragment. It changes supervision across the cohort. The fixed-mask and full-reassignment calculations isolate different effects, and neither trains a model. [Full cohort and case evidence](evidence/quality-extent-r106/assignment-summary.json).

## 5. One fixed operational score experiment

The completed score-sharing diagnostic is reported in the [score experiment note](evidence/quality-extent-r106/score-note.md). It tests one declared rule, without a threshold or averaging-weight search. Where the two heads' boxes at the same dense anchor overlap by at least 0.50, it replaces the one-to-one score with their arithmetic mean. Elsewhere it preserves the original score. It then repeats the existing top-300 selection, strict score cutoff and added hard suppression.

Every anchor retains its one-to-one box and corners, but the selected representatives can change when scores change. Reference labels and known-corner availability do not enter the rule. This differs from the previously rejected [R93/R94 coordinate-averaging probes](research-next-hypotheses-r94.md), which kept scores fixed and changed box coordinates. The new comparison retains all missed, duplicate, unmatched, corner and empty-scene outcomes for both starts.

| Initializer and rule | Misses | Duplicates | Other extras | Complete pairs within 5 / 10 px, out of 583 |
| --- | ---: | ---: | ---: | ---: |
| Supplied, unchanged one-to-one | 8 | 2 | 26 | 573 / 582 |
| Supplied, fixed score sharing | 10 | 1 | 16 | 573 / 582 |
| Generic, unchanged one-to-one | 13 | 0 | 30 | 560 / 583 |
| Generic, fixed score sharing | 19 | 2 | 23 | 552 / 577 |

The supplied-start recipe gains `new_000008/R033` and `new_000089/R048`, but loses `new_000009/R049`, `new_000009/R055`, `new_000011/R058` and `new_000088/R043`. It reduces extras while adding 2 net misses. The generic recipe gains no fronts, loses 6 and worsens complete-pair success. Neither introduces empty-scene outputs.

All 4 supplied-start losses occur at the **top-300 truncation**, before added suppression. Their best eligible modified scores remain approximately 0.400–0.435, above the 0.25 cutoff, but their ranks fall to 311–417. Across the 20 views, the count of dense boxes above the cutoff increases from **787 to 5947** in the supplied arm and **857 to 6109** in the generic arm. These are candidate counts before selection, not delivered detection counts. Two generic losses have no eligible score above the cutoff, with one also outside top 300. The other 4 have eligible above-cutoff boxes outside top 300. These are sufficient bottlenecks rather than a reordered pipeline.

The rule therefore creates a candidate-pool bottleneck that was absent from the original supplied misses. It also changes the representative for 13 supplied and 184 generic references that remain detected, which is why unchanged per-anchor coordinates do not guarantee unchanged corner accuracy. The recorded stages identify where the rule fails. No larger cap is tested after observing those ranks.

**Reject this fixed recipe under the declared joint-improvement criterion.** Its local recoveries do not establish a better operating point across the cohort. There is no tuning of the overlap threshold, mean weight or score cutoff after seeing these failures, and no application default changes. The experiment shows that keeping every anchor's coordinates does not protect final detection or corner outcomes when scores change the selected representatives. It does not prove that all possible cross-head methods must fail.

## 6. What the literature helps us ask

The [primary-literature review](evidence/quality-extent-r106/literature-review.md) follows four relevant mechanisms, rather than collecting unrelated architecture suggestions.

- **TOOD** motivates measuring classification/localization alignment, ownership and target normalization. The current detector already has task-aligned assignment. Its pose extension must be assessed on its own implementation.
- **IoU-Net** motivates predicting localization quality for suppression ordering. An oracle using reference IoU is unavailable during deployment and is not an implementation of that learned model.
- **Rank & Sort** distinguishes ordering positives above background from ordering positives by localization quality. A new ranking loss still needs evidence beyond an observed bad order when current pointwise targets already request useful directions.
- **GFLv2** derives quality information from multi-bin box-coordinate distributions. The current Pose26 contract has `reg_max=1`, so that representation is absent. Its quality predictor is not a direct addition to this checkpoint.

These papers explain possible mechanisms. They do not show that an imported method will improve our cassettes, validate a chosen threshold or establish novelty for a diagnostic counterfactual.

## 7. Next work and thesis implications

The most informative next optimization question is whether late-stage real updates raise the scores of well-fitting assigned positives while lowering their broad background competitors. A future observer must preserve actual optimizer state, batch content and assignment, and distinguish fixed-feature classifier changes from a full-model next-forward change. The older R98 observations cannot be silently transferred to these R104 models.

An extent-focused training comparison remains a conditional second question. Its protocol must state whether it changes ownership, normalized score targets or both, retain the keypoint objective and compare against a fresh paired control. It must score all references, including detected partial controls and complete-corner fronts. The current case does not justify silently promoting a global box-only objective.

Before another training run, display epochs, actual update budget, expected per-arm runtime and total cost. The completed R104 pair took approximately 3 hours 39 minutes of arm training, and changing its epoch budget would also change the schedule. A shorter continuation is a different experiment and cannot be called equivalent to the completed initialization comparison. No new 200-epoch run or GPU notebook is required by this investigation.

Access to genuinely new capture arrangements would change the next priority. A reserved set of new photographs could test whether a locked candidate carries its gains beyond the repeatedly inspected development images. New captures used for training and review must be kept separate from any final held-aside check. If no new data are available, conclusions should remain explicitly development-bound.

For the thesis, the useful contribution is the separation of label extent, assignment, score quality and output selection. The evidence now rejects absent current positive assignment as the explanation for these misses and identifies different mechanisms in concrete cases. Keep the main report concise and place the full diagnostic ledgers here. The R100 Word source and its rendered validation remain unchanged until a coherent manuscript revision incorporates the settled reference and measured results.

## Validation and limits

The geometry audit checks all 658 references across 4 outputs, both training-label cohorts, all 20 reference-label hashes, all 80 decoded-array hashes and the prior R105 case ledger. The full NPZ has 400 arrays, whose file hash is verified separately.

The assignment audit compares an independent NumPy implementation with hash-verified native CPU functions. It makes **80 native assigner calls in the final generation**, with another **80 preserved calls in the first generation**, for **160 recorded investigation calls**. All foreground masks and owners agree exactly. Maximum target discrepancy is **1.78813934 × 10⁻⁷**, within the unchanged declared tolerances. All 2632 native/counterfactual assigned-box comparisons agree on the ordinary 0.50 overlap decision. Native CPU assignment is not new model inference or GPU training replay.

The same familiar development photographs and one training seed support every result. No independent-scene performance, cause of a historical update, annotation error or model reliance on rack/gripper pixels is established. The [delivery validation](evidence/quality-extent-r106/delivery-validation.json) binds the final scripts, evidence, independent reviews and entry guides.

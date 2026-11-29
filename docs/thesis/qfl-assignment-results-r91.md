# What the returned QFL assignments change

30 November 2026, Asia/Hong_Kong.

**The next useful experiment is a frozen training-batch gradient comparison of QFL and the already specified background-only 50:50 BCE/QFL mixture.** The returned evidence supports a background-rejection hypothesis and a separate box/pose-quality hypothesis. It does not establish a trained improvement. A new cached comparison of the existing one-to-one head is already complete and provides another detection trade-off.

The [PR165 return](https://github.com/Siuuuers/dl/pull/165) is verified at commit `49a46bbc1d41c6a7e7c4c8cb64124079e70878e1`. The original R90 notebook and its source pin remain unchanged. No rerun is needed. [Independent evidence and reproduction](evidence/qfl-assignment-r91/README.md), [loss mechanisms and primary literature](research-assignment-mechanisms-r91.md), and [the historical PR reassessment](research-prior-findings-r91.md) provide the detailed records.

## 1 What was completed

Eight wrapped part ZIPs reconstruct the 150,088,271-byte results archive, SHA256 `83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966`. Every extracted member is compared to the verified ZIP. All 214 inventoried files and 147 embedded source/reference files are checked, including comparison to published source `9f8c710fb2f14f14c9508c3206af905088e1a239` and the executed local dependencies.

The return records 40 frozen image forwards, 80 branch-images and 160 reference-conditioned assignments. Independent NumPy calculations verify 3,091,200 assignment entries, all 1,410 bounded and collision-free operating-output correspondences, 2,820 case rows, and the target normalization. The independent audit does not repeat the producer's Torch model execution or exact Torch FP32 BCE/NMS. Only seven operating records are bitwise equal to the older archive, so numeric-bound correspondence is kept distinct from bitwise identity.

All subsequent analysis here uses saved predictions and makes zero new model forwards or optimizer updates. The original 654-front reference and corrected 658-front reference remain separate. These are development findings on twenty photographs, not a new independent test set.

## 2 Fresh output categories are essential

| Corrected-reference recipe | Misses | Duplicate extras | Other extras | All extras |
| --- | ---: | ---: | ---: | ---: |
| Native unchanged | 21 | 4 | 44 | 48 |
| Native additional IoU 0.50 | 26 | 0 | 25 | 25 |
| QFL unchanged | 15 | 17 | 65 | 82 |
| QFL additional IoU 0.50 | 19 | 0 | 41 | 41 |

Duplicates are part of all extras. The three primary objectives are misses, duplicates and other extras, with no invented exchange rate and no five-pixel corner veto.

The returned mechanism table contains two retained identities with an original `duplicate` category. After fresh matching, both become the surviving match for their front. The final additional-0.50 recipe therefore has zero duplicates. Removing those identities by their old category would remove useful outputs. The [audit](evidence/qfl-assignment-r91/audit.md) records their suppressed predecessors and their new matches.

The additional 0.50 rule loses four fronts compared with unchanged QFL: `new_000010/R030`, `R031`, `new_000089/R042` and `R043`. Their competing predicted boxes overlap by approximately 0.510–0.629. Maximum-cardinality matching agrees with the official matching in every evaluated image, so changing the evaluator cannot restore these four fronts from the retained pool. A new suppression proposal must distinguish these neighboring detections from redundant predictions of the same front.

## 3 Background rejection and positive target quality are different problems

The unfiltered QFL extras contain 36 background assignments and 46 foreground assignments. Among the final 41 other extras, nineteen are background and twenty-two are foreground. Eleven of the foreground targets exceed the operating cutoff of 0.25.

Every one of those eleven belongs to a front with exactly one known corner. Their actual assigned owner agrees with the greatest-overlap reference. Known-only OKS is 0.9758–0.9989, but clamped box CIoU is 0.2078–0.4610. Here, the arithmetic mean of box and corner quality can reward accurate endpoint placement while the visible-front box remains insufficiently accurate. This is a measured subgroup, not a claim that every one-corner target is wrong.

A new fixed-owner counterfactual substitutes box CIoU into the quality calculation and recomputes alignment and normalized targets. It keeps the actual foreground set and owners, does not redo top-k or conflict resolution, does not modify the training denominator, and changes no predictions.

| Fixed-owner target group | Native mean q | Box-quality mean q | Native q >0.25 | Box-quality q >0.25 |
| --- | ---: | ---: | ---: | ---: |
| Eleven retained above-cutoff-target extras | 0.518237 | 0.117451 | 11 | 2 |
| Currently matched one-corner foreground outputs | 0.793030 | 0.590068 | 41 | 38 |

Nine unwanted targets fall below the cutoff, but three useful matched targets do too. All six original QFL recovery matches remain above it, yet one recovery's target falls below its current prediction and reverses the score correction direction. Thus the earlier box-only idea now has a more precise rationale and explicit protection cases, not permission for wholesale adoption. Full target and case details are in the [independent audit](evidence/qfl-assignment-r91/audit.md#fixed-owner-box-quality-target-calculation).

## 4 What the proposed background mixture actually changes

For a fixed background target and exponent-two QFL, the ratio of its logit derivative to BCE is

\[
r(p)=p^2-2p(1-p)\ln(1-p).
\]

It crosses one at approximately `0.702363445`. A 50:50 mixture strengthens downward direct score pressure below that value and weakens it above. This is a mathematical crossover, not a proposed detection threshold. In the final QFL 0.50 pool, seventeen of nineteen background extras receive stronger downward pressure. Two extras and all four matched background outputs receive weaker pressure. Assigned foreground terms remain exactly unchanged at the fixed logits, targets and flags.

The dense budget requires careful normalization. On the QFL one-to-many head, summing the existing per-image normalized background derivatives gives 0.419616 for QFL and 3.337644 for the mixture, a 7.95-fold ratio. Three empty images contribute 89.06 percent of the increase because their individual denominator is one. On nonempty images alone, the ratio is 1.88.

An additional algebraic sensitivity calculation pools the saved images in immutable plan order, four per denominator, clamps the summed unmodified q once, and includes the native batch-size multiplier. It gives 0.395365 versus 0.813179, a ratio of 2.06. It changes bookkeeping only. Actual training mode can change BatchNorm outputs, feature detachment, assignments and augmented inputs. Neither ratio is a measured shared-parameter gradient or a training result.

This finding refines the next step. A fixed training-batch diagnostic should measure the intended mixture under native training semantics before a full paired training run. It should not invent a cap merely to make the evaluation-cache ratio look smaller. The [prospective protocol](research-assignment-mechanisms-r91.md) describes deterministic batch selection, state restoration, native branch routing and gradient reporting. It is a research specification, not a newly executed or delivered GPU notebook.

## 5 A previous idea was transferred and measured now

The return already caches both current heads. Selecting the existing one-to-one head therefore needs no additional forward pass. Every above-cutoff score is unique, and the largest selected pool has 66 candidates, well below the existing cap of 300. The fixed original-coordinate mapping and all 200 image/recipe selection lists were independently checked.

| QFL head and output recipe, corrected reference | Misses | Duplicates | Other extras |
| --- | ---: | ---: | ---: |
| One-to-many, existing output | 15 | 17 | 65 |
| One-to-many, additional 0.50 | 19 | 0 | 41 |
| One-to-one, no suppression | 20 | 50 | 33 |
| One-to-one, postclip 0.70 | 20 | 9 | 30 |
| One-to-one, postclip 0.50 | 21 | 1 | 27 |

The one-to-one 0.50 recipe improves the count vector against unchanged native output, from 21/4/44 to 21/1/27, but exchanges four detected fronts for four different fronts. Against QFL one-to-many 0.50 it trades two more misses and one duplicate for fourteen fewer other extras. Neither QFL recipe dominates the other. Native one-to-one results and the older 654-front sensitivity are retained in the [complete matrix](evidence/qfl-assignment-r91/head-matrix.csv).

This is an exploratory reconstruction from saved decoded rows, not a new Torch end-to-end replay. It uses original-view corners. Reflected-view predictions were not in this cache, so no new two-view corner result is inferred.

## 6 What deserves another look from the earlier PRs

The [historical audit](research-prior-findings-r91.md) revisits the actual operating points and populations. Its most useful conclusions are:

- **Branch weighting:** seed 46 improves 18/15/36 to 16/12/34 in misses/duplicates/other extras, despite three fewer five-pixel successes. Seed 47 changes 15/14/40 to 16/11/41. The first result deserves recognition as a detection improvement, but the benefit does not repeat across both pairs.
- **Corner-agreement filtering:** the branch-weight × corner-rule transfer was already recorded. Its absent raw return is distinguished from newly reproducible evidence. Repeating it would be verification, not a new hypothesis.
- **Soft-NMS:** its only final historical deletion had score about 0.13649, below today's 0.25 gate. It recovered no front. This does not support prioritizing a current-QFL Soft-NMS transfer over the mechanisms above.
- **Box losses:** stronger native L1, NWD and different-owner repulsion already have specific derivative checks. Their limits must inform another geometry proposal. A new quality-target mechanism is different from repeating a scalar box-loss multiplier.
- **Brightness, CLAHE, crops and reflected unions:** retain their measured miss/duplicate/other trade-offs. Dropping the five-pixel veto does not turn all earlier adverse results into winners.

## 7 Next research decision

Proceed first with the small frozen training-mode batch comparison. It addresses an actual remaining uncertainty about the background mixture without modifying the runtime recognition program. Independently, investigate classification-target quality for the eleven one-corner extras, retaining the three matched protection cases and six recoveries. Rank-decayed secondary targets from Align-DETR are a later literature-backed hypothesis, with substantial transfer limits, rather than an implemented replacement for native assignment.

New captures are not required to continue these bounded experiments. They would eventually be needed for an independent generalization claim. Ordered input frames remain useful for a future temporal comparison, but the existing twenty photographs cannot be assumed to be a sequence. No new filtering default, training model, annotation definition or deployment choice is selected by this diagnostic.

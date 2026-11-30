# R99: can one tighter NMS threshold remove the remaining duplicate?

## Decision and scope

Keep the existing historical QFL one-to-one recipe at post-clip NMS IoU 0.50. In a bounded replay, changing only this threshold to 0.44 removed its sole duplicate but also removed two correctly detected embedding-cassette fronts. It did not reduce the 27 other extras or recover a missed front. This is an adverse result for the tested adjustment, not a proof that every suppression change must fail.

The alternative threshold was chosen **retrospectively**, just below the observed duplicate pair's mutual IoU of 0.4416098207. Only 0.50 and 0.44 were evaluated; no sweep, model inference, retraining, application change, or automatic promotion was performed. These are the same 20 development photographs already used for repeated method selection. The R50 and R73 references annotate the same photographs, so their agreement is not independent replication.

## Inputs and exact control replay

[`scripts/probe_suppression_r99.py`](../../scripts/probe_suppression_r99.py) reconstructs the complete fixed above-gate candidate pool from [R97's selected predictions](evidence/main-recipes-r97/README.md) and [R92's suppressed predictions](evidence/one2one-r92/README.md): 665 retained plus 56 suppressed candidates, 721 in total. It reapplies each NMS threshold to that original pool, allowing the usual greedy suppression dependencies to operate. It does not merely suppress the already-filtered 665 outputs a second time.

The original-view predictions, native top-300 selection, object score strictly above 0.25, post-clip coordinates, box matching at IoU at least 0.50, and corner-confidence requirement of 0.50 are unchanged. Reference labels are checked against saved hashes, and the scoring code is checked against immutable source `c8046572228878e283380a2a0467898769ea1cf9`. The 0.50 replay exactly reproduces R97's kept anchor order, aggregate measurements, every image's scores, and every front's outcomes on both references.

## Results

| Reference and NMS IoU | Missed fronts | Duplicates | Other extras | Both known corners within 5 px | Within 10 px |
|---|---:|---:|---:|---:|---:|
| R73, 0.50 control | 21/658 | 1 | 27 | 565/583 | 582/583 |
| R73, 0.44 probe | 23/658 | 0 | 27 | 565/583 | 582/583 |
| R50, 0.50 control | 18/654 | 1 | 28 | 565/583 | 582/583 |
| R50, 0.44 probe | 20/654 | 0 | 28 | 565/583 | 582/583 |

Exactly three outputs are removed and no outputs are added. The detected-front identity losses are `new_000087/R048` and `new_000090/R040` under both references; there are no gains. The remaining duplicate's owner, `new_000010/R033`, stays matched to the same anchor. No five- or ten-pixel complete-pair outcome changes.

The unchanged complete-pair result conceals a real regression: each newly lost front has only one annotated corner. On R73, detection among the 75 fronts with fewer than two annotated corners falls from 54/75 (72.0%) to 52/75 (69.3%). The 583-front complete-pair denominator cannot measure this loss. Annotation availability here is not a measured physical occlusion category.

## Why the duplicate survives 0.50, and what 0.44 removes

The duplicate pair in `new_000010/R033` has mutual IoU 0.44161, below 0.50. Its higher-score box, anchor 10969, has score 0.26995 and reference IoU 0.54173; the second box, anchor 11129, has score 0.26056 and reference IoU 0.77121. Greedy NMS therefore leaves both at 0.50. At 0.44 it keeps the higher-score, less accurate box and removes the better-fitting duplicate. R033 has no annotated corners, and neither candidate supplies an accepted complete corner pair, so complete-pair accuracy cannot distinguish them.

The same global change also removes these useful boxes:

| Lost front | Useful anchor: score / reference IoU | Higher-score suppressor: score / reference IoU | Mutual IoU |
|---|---|---|---:|
| `new_000087/R048` | 9209: 0.31378 / 0.87911 | 17005: 0.51208 / 0.47495 | 0.47477 |
| `new_000090/R040` | 9833: 0.39765 / 0.86603 | 17157: 0.55920 / 0.43022 | 0.46922 |

Both suppressors are already **other extras**, not useful matches. They extend substantially farther to the right than the good boxes and do not meet the reference-overlap criterion. R92 records both as native-background assignments with quality target zero. Thus the existing pointwise classification objective already requests lower scores for them; the observed bad ordering does not demonstrate that this requested direction is wrong. Removing those background assignments at inference is not an available runtime solution: their diagnostic identities require reference annotations.

## Implications for duplicates and unmatched outputs

The remaining duplicate and other extras require different explanations. In R92's reference-conditioned audit, 24 of the 27 other extras are native-background assignments; the remaining three are foreground assignments with one known corner and box IoU below 0.50. Those three illustrate that good known-corner agreement and correct visible-front extent are separate requirements. Conversely, 18 useful matched outputs are native-background assignments, so blanket stronger background suppression can also remove useful detections. These are current-checkpoint diagnostics, not a reconstruction of the whole training trajectory.

The smallest next training investigation remains the already prepared [R98 optimizer observer](research-optimizer-observer-r98.md): measure the actual parameter update and classifier response at later training stages before proposing another background-loss change. R98's recovered CPU prefix established observer consistency and a bounded update-direction example; the gated full GPU run and any resulting recognition improvement remain pending. A separate box-quality hypothesis may deserve a controlled test later, but this replay does not justify changing that target or adding architecture.

For the thesis, this result supports one compact statement: tightening NMS removed one duplicate at the cost of two additional misses. Preserve the main recipe, the adverse comparison, and the separate annotation-availability result. Complete case traces and reproduction details are in [the evidence directory](evidence/suppression-probe-r99/README.md).

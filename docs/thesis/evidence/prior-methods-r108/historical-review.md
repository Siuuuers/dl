# R108 historical methods review

Reviewed 2 December 2026, Asia/Hong_Kong. This review uses retained protocols and result audits, the actual implementation, and refreshed metadata for PR146, PR159, PR160, PR164 and PR181. It does not rerun historical training or pool results across different references and recipes.

## Priority: revisit partial-foreground emphasis as a current-state diagnostic

[PR146](https://github.com/Siuuuers/dl/pull/146) contains a useful earlier trade-off. Its isolated classification treatment doubles the whole native soft-target BCE term at anchors assigned to targets with fewer than two nonzero keypoint visibilities **after augmentation**. It applies to both native branches. It preserves assignment, soft targets, the original unweighted target-sum normalizer, background and complete-target terms, box and pose losses, and the branch schedule.

The executed source is `da5a67d4bec8171246c56c6b03b34ee20fc519e0`. The fetched [partial_classification_r51.py](https://github.com/Siuuuers/dl/blob/da5a67d4bec8171246c56c6b03b34ee20fc519e0/scripts/partial_classification_r51.py) has Git blob `0e00588534d1ef9dd98fc015534aeed0197775d5`, matching the inspected local source. PR146's verified head is `b7f64852e3de2a3ac8299783065ad56c03e0dea6`.

On the old R50 reference, misses / duplicates / other extras change from **15 / 13 / 71 to 11 / 23 / 89**. Four partial fronts are recovered and no reference match is lost, but the candidate adds 10 duplicates and 18 other extras. Both arms use 142 training photographs, 3999 fronts, 30 epochs and 80 updates. Evaluation uses the older 654-front reference, confidence above 0.13 and overlap suppression at 0.70. The [R51 audit](../../../partial-classification-r51-results.md) preserves every reference version and the adverse outcomes. These counts must not be placed beside R104's counts as an isolated treatment comparison.

The changed conditions justify a narrower question now. R104 uses QFL, the one-to-one primary output, confidence above 0.25 and added hard suppression above IoU 0.50. Its later model state also differs. [R107](../../research-optimizer-mechanisms-r107.md) found that the current classifier-gradient contribution already points downward in all nine retained observations where the individual foreground term asks for a higher score but the actual classifier response decreases. That supports measuring which classification group supplies the opposing contribution before retraining.

The selected R108 adaptation is therefore a **fixed-state calculation on the supplied-start R104 checkpoint**, separating partial foreground, complete foreground and background classification gradients. Its one fixed treatment doubles partial-foreground **QFL in the one-to-one branch only**. This is an explicit adaptation, not a reproduction of R51's BCE treatment on both heads. Keep native assignments, detached targets and the unweighted denominator fixed. A partial group is defined by the actual consumed visibility labels, not a measured occlusion percentage. Augmentation can change that group membership.

The old result supplies motivation, not a predicted improvement. Doubling all partial terms can strengthen competing partial targets as well as the selected probe's own term. A better pointwise derivative or projected direction is not a trained recognition gain. The missing component cannot be recovered from R98's total gradients and three selected Jacobians per capture, because those do not retain the gradients of every assigned partial foreground. A genuine model backward is required.

## The old corner-agreement filter cannot act after the current filter

The [R69 implementation](../../../../scripts/analyze_corner_suppression_r69.py) removes a lower-scoring, same-class prediction only when:

- clipped-box IoU is strictly greater than 0.60,
- both predictions have two accepted corners, each finite, in image bounds and with confidence at least 0.50,
- both corresponding corner distances are at most 5 pixels.

On the two seed-47 classification-gain models, this existing rule removes seven extras per arm. The native arm changes **15 / 14 / 40 to 15 / 12 / 35**, and the larger-gain arm changes **16 / 14 / 40 to 16 / 11 / 36**. Every matched output and known-corner measurement is preserved in that comparison. Its box-only 0.60 control instead loses a partial target. The [R89 audit](../../classification-gain-results-r89.md) reports these results and the earlier transfers.

The current R104 final pool has already passed same-class greedy suppression at IoU greater than 0.50, using the same clipped boxes. Every retained pair therefore has IoU at most 0.50. Appending a rule that requires IoU greater than 0.60 is a **structural no-op**, independent of corner confidence. This follows from the two predicates, not from a newly measured recognition result.

Replacing current suppression at the earlier pool would be a different experiment. It would need the old box-only 0.60 control to distinguish the changed overlap threshold from the corner guard, and could release many duplicates. The supplied R104 suppression failure at image 89 R048 involves predictions with mutual IoU 0.6644387, so a threshold-only change from 0.50 to 0.60 would still suppress the useful lower-scoring box. The [R105 case evidence](../initialization-return-r105/cases-suppression-example-source.json) records this pair. No replacement is tested in R108's selected gradient study.

## Lower-priority directions and the evidence they already have

| Earlier direction | Relevant outcome | Current decision |
| --- | --- | --- |
| Constant one-to-many branch weight 0.8 | Seed 46 changes 18/15/36 to 16/12/34. Seed 47 changes 15/14/40 to 16/11/41. | Duplicate reductions repeat, but the joint improvement does not. Revisit only if feature-gradient evidence motivates a schedule intervention. |
| Global classification gain 0.5 to 1.0 | Seed 46 changes 18/13/37 to 17/13/35. Seed 47 changes 15/14/40 to 16/14/40. | Do not substitute a global multiplier for the specific group-gradient question. |
| Linear Soft-NMS | The fixed transfer to current R104 outputs already returns exactly the original outputs. | R105 completes this transfer. Repeating it is not a new hypothesis. |
| Reflected detection union or anchor reversal | Earlier methods recover some fronts while adding duplicates or losing other matches. | Current R104 returns have no reflected predictions. A transfer needs new inference and a stated association policy. |
| Cross-head box averaging | R94's corner-corroborated mean gives 22/1/28 against 21/1/27, with no gains and one retained loss. | Corner agreement does not validate the remaining box extent. Keep this failure visible before another geometry-fusion proposal. |
| Brightness, CLAHE, scale and crops | Earlier gains have duplicate, recall or other-extra costs. | No newly demonstrated illumination failure supports a filter rerun. Crop inference was previously set aside. |

Sources: [branch-weight replication](../../branch-schedule-results-r77.md), [classification-gain replication](../../classification-gain-results-r89.md), [R105 completed output probes](../../research-initialization-return-r105.md), [R94 fusion](../../research-next-hypotheses-r94.md), and [R91 historical synthesis](../../research-prior-findings-r91.md). Counts are misses / duplicates / other extras within each named comparison. The references and training populations differ across rows.

## Verification boundary

Refreshed PR metadata match the recorded return heads: PR159 `31cad55b89772ac4ca4ad46e63b0c1655b6ce022`, PR160 `f81fa28d41b189cb961467558190c193ca5cf72c`, PR164 `873d454dc64fbfbf39119628ffe4cc453c9b27dc`, and PR181 `e6a08a907bf674f25ede7ee793621e5311230297`. This review reads existing audits rather than reconstructing every old archive. It changes no label, threshold, trained model or application default. The existing photographs remain development evidence.

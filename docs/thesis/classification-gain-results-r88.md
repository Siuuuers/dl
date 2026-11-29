# Native classification strength with seed 46

Updated 30 November 2026, Asia/Hong_Kong.

**The first paired result is a trade-off.** Increasing native classification gain from `0.5` to `1.0` recovers one reviewed front and removes two other extras, while the duplicate count remains thirteen. Two-view five-pixel complete-pair successes fall by two. The predeclared seed-47 pair is running according to the user's update and has no result in this analysis. Neither coefficient is promoted from this seed alone.

The [returned pack in PR163](https://github.com/Siuuuers/dl/pull/163) is independently reconstructed from saved outputs. The [case audit](evidence/classification-gain-r88/README.md) preserves every case and all sixteen original reference/arm/view rows. A separate [fixed-rule review](evidence/classification-review-r88/README.md) tests the existing corner-agreement filter without new inference or threshold tuning. [Research and the next diagnostic](research-next-methods-r88.md) explain what the result does and does not justify.

## What changed in training

Both arms use 137 photographs, 3784 fronts, the same initializer and seed 46, thirty epochs, 1050 batches, 4110 image presentations and 78 optimizer updates. They ran in the same NVIDIA L4 runtime. The receipts retain identical initial-state, photograph-order and consumed-augmentation hashes. All 1050 consumed loss configurations per arm are consistent with the declared recipe. Besides arm-specific file paths, classification gain is the only resolved training-setting difference.

This doubles foreground and background native classification terms together in both branches. It does not change native soft-target construction, foreground/background balance, assignment rule, branch-weight schedule or box/corner loss formulas. Shared feature updates and future assignments can still change. The archived fixed-input CPU guard verifies exact classification-loss and logit-gradient doubling, rather than doubling the full model's total parameter gradient.

This is separate from the earlier 142-photo QFL experiment. Comparing their raw counts cannot isolate a loss effect, because the training cohorts and execution pairs differ.

## Main result

The primary r73 reference contains 658 fronts on twenty reused development photographs. It has 583 complete pairs, 57 one-known-corner fronts and eighteen zero-known-corner fronts. Object confidence remains strictly above 0.25, matching IoU at least 0.50, and endpoint confidence at least 0.50. Duplicates are a subset of extras.

| Gain and output | Misses | Extras | Duplicates | Other extras | Pair within 5 px | Pair within 10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5, original | 18 | 50 | 13 | 37 | 570/583 | 582/583 |
| 0.5, two-view | 18 | 50 | 13 | 37 | 572/583 | 583/583 |
| 1.0, original | 17 | 48 | 13 | 35 | 569/583 | 582/583 |
| 1.0, two-view | 17 | 48 | 13 | 35 | 570/583 | 583/583 |

Both models detect all complete-pair fronts and return no detections on the three empty photographs. The two-view procedure changes eligible corner coordinates, not the original-view output boxes or detection count.

### Recovery and precise-corner changes

The only gained detection is `new_000008/R007`. No previously matched front is lost. Its candidate score is 0.2544724345 and reference IoU is 0.6417537877. Its one known left corner has an 8.013377-pixel error in both views. This is a recovered detection and a ten-pixel known-corner success, without five-pixel success or evidence for its unavailable right corner.

| Complete front | Control two-view maximum error, px | Candidate, px | Five-pixel change |
| --- | ---: | ---: | --- |
| `new_000008/R004` | 5.282398 | 4.871346 | Gain |
| `new_000008/R032` | 4.958907 | 5.049323 | Loss |
| `new_000059/R002` | 4.619061 | 5.085853 | Loss |
| `new_000059/R006` | 4.709089 | 5.324795 | Loss |

The original view loses five-pixel success only on `new_000059/R006`. Averaged mean maximum-corner error increases from 2.121276 to 2.129934 pixels. The small change at a fixed tolerance is retained rather than excused by its proximity to the boundary. Among all 1223 known individual corners, two-view five-pixel successes change from 1196 to 1194 and ten-pixel successes from 1209 to 1210. These denominators include known corners on partial fronts.

### Duplicates and other extras

Both arms' thirteen duplicates concern the same eleven reference owners with the same multiplicities. Ten duplicate outputs have one-known-corner owners, two have zero-known-corner owners and one has a complete owner. This compares reference identities, not persistent prediction identities across separately trained models.

Other extras fall from 37 to 35. Both models have three outputs without positive reference overlap. The other 34 and 32 overlap a reference but fail the 0.50 matching requirement. Most of those have their greatest overlap with one-corner references. Such overlap is a descriptive association, not proof that the output belongs to that physical cassette.

The available cache begins after native suppression and confidence filtering above 0.25. All eighteen and seventeen final misses lack an eligible box in that saved original-view pool. It cannot identify how many failed at the raw geometry, confidence or native-suppression stage. It also cannot reconstruct the earlier QFL experiment's low-floor AP or confidence-separation analysis.

## Completed check of the existing output rule

The rule is unchanged from the earlier corner-agreement experiment. In score order, it removes a lower-scoring output only when box overlap exceeds 0.60, both outputs have two accepted predicted corners, and both corresponding corner distances are at most five pixels. Reference annotations do not choose removals. The separate box-only control removes the corner requirements.

| Gain | Output rule | Misses | Extras | Duplicates | Pair within 5 px | Pair within 10 px |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.5 | Unchanged | 18 | 50 | 13 | 572/583 | 583/583 |
| 1.0 | Unchanged | 17 | 48 | 13 | 570/583 | 583/583 |
| 0.5 | Box-only IoU >0.60 | 19 | 31 | 2 | 572/583 | 583/583 |
| 1.0 | Box-only IoU >0.60 | 18 | 31 | 2 | 570/583 | 583/583 |
| 0.5 | Corner agreement | 18 | 44 | 11 | 572/583 | 583/583 |
| 1.0 | Corner agreement | 17 | 45 | 11 | 570/583 | 583/583 |

Corner agreement removes six control extras, comprising two duplicates and four other extras. It removes three candidate extras, comprising two duplicates and one other extra. Within each arm, every matched prediction record and every measured known-corner outcome remains unchanged across all four annotation versions. Prediction agreement still does not prove physical identity or correctness of an unavailable reference corner.

The box-only rule loses `new_000056/R014` under r73/r50 in both arms, with formerly accepted left-corner errors of 2.599 and 2.108 pixels. Under supplied664/frozen666 it loses `new_000090/R040`. Complete-pair scores remain unchanged because these are partial fronts.

**The complete recipe matters:** the unfiltered candidate has two fewer extras, but after the identical corner rule it has one more extra than the control. Its one-fewer-miss and two-fewer-five-pixel-pair trade-off persists. The same frozen rule should be checked on seed 47 when its archive arrives, without changing either training run.

## Provenance and thesis update

The returned evidence ZIP is 3,805,529 bytes with SHA-256 `d0562da2c2b55135db5a21e72a44749d3b418f02c901ec08e5eab011325ba151`, at return commit `3a9114dd389d4296109beb7fe3c95af3f4db8b60`. Executable source is `efc690a470b234c0e6acffaa2c7f986b53408dcb`.

The audit checks all 140 inventoried files, 120 archived source members against Git including 98 Python files, 157 nested training/validation labels, all sixteen metric rows and all six detailed output groups. The independent review reproduces the eight two-view baseline groups and all 120 fixed-rule selections against the earlier implementation, then scores 24 reference/arm/rule combinations. Checkpoint identities are checked against retained receipts. Model parts are not unwrapped and model execution is not claimed.

The manuscript adds Section 7.19 and Table 20, updates the methods and discussion, and records the L4 paired budget in Appendix 11.2. Earlier table bodies and six native equations are preserved. The source map separates this independently replayed return from older manuscript-only evidence. Seed 47 remains explicitly pending.

# Completed paired branch-weight experiment

29 November 2026, Asia/Hong_Kong.

**Status: the returned T4 experiment passed independent execution-contract and numerical-outcome checks. The constant-weight candidate improves detection on the corrected reference, with a mixed corner result. No model is promoted.**

The [frozen protocol](branch-schedule-r76.md) compares native decay of the one-to-many loss weight from 0.8 to 0.1 against keeping it at 0.8. The one-to-one weight remains complementary. Both final checkpoints use the established one-to-many inference procedure. Cropped inference and new suppression rules are absent from this experiment.

## Return and control

The results are in [PR159](https://github.com/Siuuuers/dl/pull/159), immutable return commit `31cad55b89772ac4ca4ad46e63b0c1655b6ce022`. Executed source is `0d1987eabac059ae740fa4bb0ccc3dd0a0cdbbed`. The complete result archive and wrapped model parts remain there. The [evidence guide](evidence/branch-schedule-r76-return/README.md) links exact saved analysis inputs and independent checks.

Both arms start from the supplied epoch-173 checkpoint, use the same reviewed labels on 137 training photographs, seed 46, thirty epochs, 1280-pixel inputs and batches of four. Each consumes 4,110 photographs over 1,050 batches and 78 optimizer updates. Initial model state, photograph order, actual consumed augmented image and target tensors, and update indices agree within the pair. All 2,104 recorded full-run and resource-trial branch-weight records match the prescribed schedules. The experiment uses a Tesla T4, PyTorch 2.14.1+cu130 and Ultralytics 8.4.182 with FP32 training and inference.

The fresh native arm is the comparator. Earlier L4 and CPU model outputs belong to different completed comparisons. Their small numerical differences are not attributed to hardware alone.

## Primary corrected reference

These results use the corrected 658-front reference on the same twenty development photographs. There are 583 complete reference pairs. Duplicates are included in extras.

| Arm | Output | Misses | Extras | Duplicates | Pair ≤5 px | Pair ≤10 px |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native decay | Original | 18 | 51 | 15 | 571/583 | 582/583 |
| Native decay | Two-view | 18 | 51 | 15 | 573/583 | 583/583 |
| Constant one-to-many | Original | 16 | 46 | 12 | 568/583 | 582/583 |
| Constant one-to-many | Two-view | 16 | 46 | 12 | 570/583 | 583/583 |

The candidate recovers two fronts and loses no primary-reference match. Extras fall by five, comprising three fewer duplicates and two fewer other extras. Both arms return no detections on the three empty photographs and no invalid output records under the declared output checks.

| Known corners in reference | Native matched | Candidate matched |
| --- | ---: | ---: |
| Zero | 13/18 | 14/18 |
| One | 44/57 | 45/57 |
| Two | 583/583 | 583/583 |

### The two recovered fronts

| Reference | Known corners | Candidate box IoU | Detection score | Measurable corner result |
| --- | ---: | ---: | ---: | --- |
| `new_000008/R007` | 1 | 0.64120 | 0.34116 | Known left corner error 8.67560 px, within ten but outside five pixels |
| `new_000010/R032` | 0 | 0.87880 | 0.25936 | No known physical corner, so no coordinate-accuracy claim |

For the first case, the candidate's other predicted endpoint lies at x = 1280 and fails the in-image gate. Its reflected association exists, but the complete-pair gate declines averaging. The valid left endpoint retains its original-view value. This does not invalidate the one-known-front detection, and it does not create a complete-pair success.

Both fronts already have qualifying reflected-view detections from the native control. The established two-view procedure retains original-view boxes and uses the reflected view only for accepted corner averaging. Therefore those reflected-only boxes are not added. The earlier reflected-union experiment already showed the need to measure added extras and duplicates before changing that rule.

The return contains post-filter native outputs, not the full decoded below-cutoff and pre-suppression proposal pools. It establishes the recoveries but cannot identify their original-view failure stage as confidence, suppression or geometry. The previous checkpoint's 13/5/0 failure partition must not be transferred to these two new checkpoints.

## Seven strict-tolerance changes

Two averaged complete pairs gain five-pixel success and five lose it. Every case retains a matched box and accepted endpoints in both arms. Cross-arm boxes are mutual-best partners with IoU 0.929–0.992. Every selected original/reflected association has exactly one eligible partner in each direction. Original-pixel review shows the same visible cassette, with no wrong-neighbour association in these selected cases.

| Reference | Change | Native maximum corner error, px | Candidate maximum corner error, px |
| --- | --- | ---: | ---: |
| `new_000008/R004` | Gain | 5.1636 | 4.2359 |
| `new_000008/R005` | Loss | 4.5849 | 5.1006 |
| `new_000008/R006` | Loss | 4.6055 | 5.1939 |
| `new_000008/R032` | Loss | 4.9361 | 5.3267 |
| `new_000010/R002` | Gain | 5.5215 | 4.7049 |
| `new_000055/R020` | Loss | 4.4832 | 5.5499 |
| `new_000059/R001` | Loss | 4.9982 | 5.4023 |

The last control result is especially close to five pixels. These are measured coordinate changes, not simply an accounting change. Candidate averaging creates the five-pixel failure for `new_000008/R005` and `new_000059/R001`, whose candidate original-view pairs pass. Other changes are already present in the original-view predictions. The net original-view difference is also three fewer five-pixel successes. No blanket claim that reflection association caused the trade-off is justified.

For `new_000055/R020`, box IoU improves from 0.8901 to 0.9375 while corner tolerance worsens. Better box overlap and better corner localization remain distinct outcomes.

### Continuous errors are supplementary

Over the fixed cohort of 583 complete pairs, two-view mean maximum-corner error improves slightly from 2.12048 to 2.11212 pixels. There are 324 improved pairs and 259 worsened pairs. The median changes from 1.94666 to 1.95520 pixels and the 95th percentile from 3.92905 to 3.81439 pixels. All 583 pairs stay within ten pixels.

These exploratory summaries explain how a slightly better mean can coexist with three fewer strict-tolerance successes. They do not replace the prespecified five- and ten-pixel criteria after the result is known. A general claim that corner accuracy worsens would be too broad, and a general improvement claim would hide the five-pixel losses.

## Sensitivity to earlier references

The rows below use two-view outputs. The evidence retains every original-view row as well. All references describe the same twenty photographs.

| Reference | Arm | Misses | Extras | Duplicates | Pair ≤5 px | Pair ≤10 px |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Reviewed r50, 654 fronts | Native | 15 | 52 | 15 | 573/583 | 583/583 |
| Reviewed r50, 654 fronts | Constant | 12 | 46 | 12 | 570/583 | 583/583 |
| Earlier fixed, 666 fronts | Native | 39 | 64 | 16 | 525/584 | 575/584 |
| Earlier fixed, 666 fronts | Constant | 39 | 61 | 12 | 520/584 | 574/584 |
| Supplied, 664 fronts | Native | 51 | 78 | 14 | 515/584 | 566/584 |
| Supplied, 664 fronts | Constant | 51 | 75 | 11 | 510/584 | 565/584 |

The supplied and earlier fixed references each gain `new_000008/R007` and lose `new_000011/R058`, giving unchanged coverage. Their five- and ten-pixel counts decline by five and one.

The third apparent recovery under r50 is `new_000090/R039`. The candidate box overlaps the old right boundary at 620 pixels by IoU 0.50152, but the adopted boundary at 615 pixels by only 0.45235. Its predicted right edge is approximately 646 pixels, while the known left corner error is 1.6554 pixels. This remains an example of an accurate visible corner beside an excessively wide box. It is not a third recovery under the accepted corrected reference. No annotation changes were made during this review.

## Decision and next experiment

Retain the candidate for a limited replication. Repeat the same two arms with one predeclared seed, 47, using the same initializer and all other recipe, annotation, selection and inference settings. Report the within-seed differences separately. Do not choose the best seed or pool repeated evaluations of the same fronts as independent new observations.

The [research and decision note](research-branch-replication-r77.md) explains why this is preferable to introducing a new corner loss from this one mixed result. A second pair checks whether the effect recurs under another randomized training trajectory. It does not establish seed stability, generalization to new captures or physical positioning accuracy. Full R77 training is pending.

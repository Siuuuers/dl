# Second paired seed: completed branch-weight comparison

## Decision

**Retain the established native schedule.** The constant one-to-many weight reduces the duplicate count by three in both paired seeds, but its recall and five-pixel corner effects change direction. It has not demonstrated a joint improvement on the declared outcomes. No checkpoint is promoted.

The returned [PR160](https://github.com/Siuuuers/dl/pull/160) executes the predeclared seed-47 replication. The [independent evidence](evidence/branch-schedule-r77-return/README.md) verifies the execution contract, complete checkpoint bytes and saved-output scoring. No training or detector inference was repeated during this return audit.

## Primary results

The corrected reference contains 658 fronts, including 583 complete pairs, 57 fronts with one known corner and 18 with neither. Duplicates are included in extras. All coordinates and tolerances use the original 1280 by 720 image.

| Paired seed | Training weights | Output | Misses | Extras | Duplicates | Both corners within 5 px | Within 10 px |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 46 | Native decay | Original | 18 | 51 | 15 | 571/583 | 582/583 |
| 46 | Native decay | Averaged | 18 | 51 | 15 | 573/583 | 583/583 |
| 46 | Constant | Original | 16 | 46 | 12 | 568/583 | 582/583 |
| 46 | Constant | Averaged | 16 | 46 | 12 | 570/583 | 583/583 |
| 47 | Native decay | Original | 15 | 54 | 14 | 570/583 | 583/583 |
| 47 | Native decay | Averaged | 15 | 54 | 14 | 571/583 | 583/583 |
| 47 | Constant | Original | 16 | 52 | 11 | 570/583 | 583/583 |
| 47 | Constant | Averaged | 16 | 52 | 11 | 573/583 | 583/583 |

Compare treatments **within each seed**. Comparing the best row from different seeds would change the randomized training conditions as well as the treatment.

| Candidate minus native control | Seed 46 | Seed 47 |
| --- | ---: | ---: |
| Misses | −2 | +1 |
| All extras | −5 | −2 |
| Duplicate subset | −3 | −3 |
| Other extras | −2 | +1 |
| Averaged five-pixel successes | −3 | +2 |
| Averaged ten-pixel successes | 0 | 0 |

The initializer is fixed across both pairs. Within a pair, initialization, consumed photograph order and augmented-input hashes agree. Across seeds, all 30 epoch-order hashes and all 30 consumed-input hashes differ. Each arm completes 30 epochs, 4,110 image presentations, 1,050 batches and 78 optimizer updates. This tests two randomized training conditions with a shared initializer, not initializer variation or seed stability.

## The new missed front

Seed 47 gains no reference match and loses `new_000090/R039`, the previously reviewed gripper case. It has one known endpoint. Native decay detects 47 of 57 one-corner fronts, while the constant arm detects 46. Both detect 13 of 18 zero-corner fronts and all 583 two-corner fronts. Every output method remains empty on the three reference-empty photographs, with no invalid outputs.

For this case, the native arm's accepted box has IoU approximately 0.6135 and score 0.2624. The constant arm's best-overlapping retained box has IoU approximately 0.4566 and score 0.7386. It fails the fixed IoU requirement of 0.50 despite its higher score. This comparison concerns retained outputs. It is not a fresh reconstruction of every decoded candidate or a transfer of the earlier checkpoint's 13-confidence/5-geometry diagnosis.

The two seeds therefore give a useful boundary to the claim: repeated duplicate reduction can coexist with a lost partial front and an additional nonduplicate extra. Twelve references are missed by all four models and twenty by at least one. These stable identities provide a focused set for the [size and brightness diagnostic](size-brightness-r78.md).

## Corner thresholds and continuous error

In seed 47, averaged five-pixel success improves for two fronts and worsens for none:

| Front | Native maximum corner error | Constant maximum corner error |
| --- | ---: | ---: |
| `new_000010/R027` | 5.2492 px | 4.9129 px |
| `new_000087/R054` | 5.1667 px | 4.9728 px |

Their boxes remain matched and their reflected partners are unambiguous. The changes are coordinate shifts across the declared tolerance. Original-view five-pixel success stays at 570, with one gain and one loss.

Across all 583 averaged pairs, mean maximum-corner error changes from 2.15526 to 2.17137 pixels. There are 249 improvements and 334 increases. The mean becomes slightly worse even though two more pairs cross the five-pixel boundary in the favourable direction. Seed 46 had the reverse pattern: mean error slightly improved while five-pixel success fell. Both metrics are retained because they answer different questions.

Under the supplied and earlier fixed references, seed 47 loses one match and one averaged ten-pixel success, while gaining one averaged five-pixel success. Under the earlier reviewed 654-front reference, detection coverage is unchanged and extras fall by three. The full four-reference matrix remains in the independent summary. The corrected reference remains primary.

## Duplicate identity is also informative

The aggregate reduction of three repeats, but it is not the same set of three duplicates. A diagnostic assigns each duplicate to its greatest-overlap already-matched reference. Only the reduction for `new_000009/R050` appears in both seeds. In seed 47, owner counts fall for that front and for `new_000010/R024` and `new_000011/R058`. These are owner counts, not persistent prediction identities across separately trained networks.

The [two-seed case audit](evidence/branch-schedule-r77-return/two-seed-case-analysis.json) retains all ownership changes, exact match gains and losses, threshold transitions and continuous errors. A repeated total alone does not establish a stable per-front mechanism.

## Verification and scope

The independent return audit checks seven Git blobs, 144 result-archive members, 123 archived source files including the 100-script import closure, all 118 inherited source files, both reconstructed 21,704,750-byte checkpoints, the archived seed-46 inputs and explicit seed-47 recipe delta. It verifies the consumed schedules and optimizer indices and replays 16 reference/arm/view combinations, 320 image scores and 10,568 reference-case rows.

Return commit: `f81fa28d41b189cb961467558190c193ca5cf72c`. Executed source: `4587a24b1b94d8668f2665a6a26a73e29b57d293`. Evidence ZIP SHA-256: `40b48566cb148213c651718b3545e1323f23e98cd4c099b222f856add801c7b9`.

The native model SHA-256 is `f489b50c8754efa689c43ff3516d542df811d5684c2b701ede622cd131e9f976`. The constant model SHA-256 is `995f7571bdce91056bb7c93a6148bf82c7f3fc82f802b1c6b89c768b19516d25`. Checkpoint verification reconstructs bytes without unpickling or executing the models.

These are two paired seeds on the same 20 development photographs. Fronts within a photograph share scene conditions. Reusing those photographs supports bounded comparisons and case analysis, but not a claim of new-capture generalization, statistical significance or a demonstrated gradient-conflict mechanism.

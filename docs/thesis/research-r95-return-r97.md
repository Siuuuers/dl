# R95 return: fewer extras, seven score-gate losses

## Decision

The completed L4 pair does not establish a better one-to-one operating point. At the prespecified strict score cutoff of 0.25, changing only actual native one-to-one background from beta-two QFL to exponent one reduces duplicates and other extras but loses seven previously detected fronts. All seven still have an IoU-eligible prediction inside the native top300 pool. Their scores fall below the gate.

A cached confidence sweep recovers all seven, but then the candidate has one more other extra than the control at its original cutoff. No attainable candidate threshold, with the native top300 pool and published suppression fixed, simultaneously matches the control's miss count and its separate duplicate/other-extra limits. These are retrospective development results. The selected model and original 0.25 comparison remain unchanged.

Evidence: [verified audit](evidence/r95-return-r97/summary.json), [per-front witnesses](evidence/r95-return-r97/new-losses.json), [exact score-event curves](evidence/r95-return-r97/confidence-curves.csv), and [validation receipt](evidence/r95-return-r97/validation.json). The source return is [PR172](https://github.com/Siuuuers/dl/pull/172), audited at immutable commit `df1b8f5578b1ea421815753ce8c5099a19feb0a3`.

## What was compared

Both arms start independently from the same epoch173 initialization and use the same 142 training photographs, 3,999 fronts, 30 epochs, 1,080 batches, 4,260 image presentations and 80 optimizer updates. Both retain beta-two quality focal loss on all assigned foreground and the complete one-to-many branch. The candidate alone uses exponent one on the actual native one-to-one background mask. A zero continuous quality target is not used as a proxy for background. The original [R95 protocol and objective note](research-one2one-background-r95.md) records this choice before the return.

Evaluation uses the same 20 development photographs, original views, final native EMA checkpoints, strict score greater than 0.25, and the published postclip suppression at IoU greater than 0.50. R73 is primary; R50 is a reference sensitivity. The one-to-many head retains its native 0.70 suppression and postclip 0.70 prepass before the common 0.50 pass. Matching is rebuilt independently for every evaluated set.

### Prespecified results

| Reference | Head | Arm | Misses | Duplicate extras | Other extras | Complete pairs within 5 pixels |
|---|---|---|---:|---:|---:|---:|
| R73, 658 fronts | One-to-one | QFL control | 21 | 1 | 28 | 568/583 |
| R73, 658 fronts | One-to-one | Background exponent one | 28 | 0 | 20 | 568/583 |
| R73, 658 fronts | One-to-many | QFL control | 21 | 0 | 45 | 568/583 |
| R73, 658 fronts | One-to-many | Background exponent one | 20 | 0 | 44 | 568/583 |
| R50, 654 fronts | One-to-one | QFL control | 18 | 1 | 29 | 568/583 |
| R50, 654 fronts | One-to-one | Background exponent one | 25 | 0 | 21 | 568/583 |
| R50, 654 fronts | One-to-many | QFL control | 18 | 0 | 46 | 568/583 |
| R50, 654 fronts | One-to-many | Background exponent one | 17 | 0 | 45 | 568/583 |

The one-to-one candidate gains no new detected identity and loses the same seven identities under both references. The one-to-many head gains `new_000008/R001` and loses none. Its small improvement does not remove the separate one-to-one losses. The shared model parameters can change even where a branch's objective formula is retained; the audit does not attribute this particular gain to a measured parameter-gradient mechanism.

The unchanged five-pixel total hides a detection tradeoff because the seven newly lost fronts all lack at least one known reference corner. Under R73, detection among zero-known-corner fronts changes from 13/18 to 10/18, and among one-known-corner fronts from 41/57 to 37/57. All 583 two-known-corner fronts remain detected. The complete-pair total also contains an offsetting exchange: `new_000058/R001` gains five-pixel success while `new_000008/R025` loses it. These corner-availability groups are annotation categories, not a visual classification of occlusion or visible extent. [Aggregate and identity evidence](evidence/r95-return-r97/baseline-audit.json)

## Where the seven losses occur

For every newly lost front, the candidate has a raw prediction with reference IoU at least 0.50, that prediction belongs to top300, and its score fails the strict 0.25 gate. The table shows the highest-scoring eligible candidate prediction. Scores and IoUs here are rounded for reading; the witness JSON retains their original precision.

| Front | Known reference corners | Control matched anchor / score | Candidate eligible anchor / score | Candidate reference IoU |
|---|---:|---|---|---:|
| `new_000008/R007` | 1 | 14877 / 0.292447 | 14877 / 0.204321 | 0.627859 |
| `new_000010/R014` | 0 | 17161 / 0.267511 | 17161 / 0.207490 | 0.748499 |
| `new_000010/R033` | 0 | 10969 / 0.274258 | 10969 / 0.167216 | 0.540315 |
| `new_000011/R058` | 0 | 17004 / 0.286517 | 17004 / 0.231505 | 0.608968 |
| `new_000087/R048` | 1 | 9209 / 0.307951 | 9209 / 0.240080 | 0.872853 |
| `new_000089/R043` | 1 | 9834 / 0.252736 | 9834 / 0.206492 | 0.779451 |
| `new_000089/R049` | 1 | 9864 / 0.253742 | 9863 / 0.176126 | 0.868311 |

This identifies the immediate decision stage. It does not establish that those anchors were assigned as background during training, that their quality targets were too small, or that their own background terms caused the score changes. Those statements need assignment and parameter-gradient evidence. The earlier [R96 current-assignment probe](research-returned-assignments-r96.md) used the R94 returned checkpoints; its per-anchor assignments cannot be transferred to these R95 checkpoints.

Across all R73 misses, the control has 16 confidence-gate cases, two top300 exclusions, one suppression case and two cases with no eligible raw geometry. The candidate has 23 confidence-gate cases and the same counts in the other stages. No miss is classified as final matching competition. The taxonomy reports the first failed stage; a top300-excluded anchor can also have a very low score. [All miss witnesses](evidence/r95-return-r97/misses.json.gz)

The five nongate cases retain separate explanations:

| R73 front | Current candidate stage | Diagnostic evidence |
|---|---|---|
| `new_000009/R055` | Top300 exclusion | Best eligible score 0.00015994074055925012, outside top300. |
| `new_000053/R022` | Top300 exclusion | Highest eligible score 0.0000032881030165299308, outside top300. |
| `new_000009/R056` | Postclip suppression | Anchor 10155 has score 0.334262 and reference IoU 0.605502; anchor 10156 suppresses it with score 0.521468, mutual IoU 0.591615, and reference IoU 0.427187. |
| `new_000011/R057` | No eligible raw geometry | Maximum reference IoU across all 19,320 decoded anchors is 0.480921. |
| `new_000011/R060` | No eligible raw geometry | Maximum reference IoU across all 19,320 decoded anchors is 0.462904. |

Lowering the score gate cannot restore top300-excluded anchors, reverse the existing higher-score suppressor in R056, or manufacture a box with IoU at least 0.50 in R057/R060. These are limits of this specific cached threshold intervention, not proof that every possible enhancement or ranking method fails.

## Protection identities

The frozen protection groups overlap; their counts must not be added as if they were disjoint. The following are current R73 one-to-one results for those historical identities.

| Frozen group | Group size | Control detected | Candidate detected | Newly lost within the group |
|---|---:|---:|---:|---|
| Useful background matches | 18 | 18 | 15 | `new_000010/R033`, `new_000011/R058`, `new_000089/R049` |
| Historical misses | 21 | 0 | 0 | None |
| Original six recoveries | 6 | 2 | 0 | `new_000010/R014`, `new_000089/R043` |
| R94 new losses | 9 | 9 | 4 | R007 in image 8; R014/R033 in image 10; R058 in image 11; R048 in image 87 |
| R94 lower-cutoff gains | 3 | 2 | 0 | `new_000089/R043`, `new_000089/R049` |
| R94 residual mechanisms | 5 | 0 | 0 | None |
| Historical duplicate owner | 1 | 1 | 0 | `new_000010/R033` |

The disappearance of the duplicate therefore cannot be celebrated on its own: the associated true front is also lost at 0.25. Complete R50/R73 outcomes, matched anchors and corner measurements are retained in [protection-outcomes.json.gz](evidence/r95-return-r97/protection-outcomes.json.gz).

## Confidence sensitivity: recovery costs extra outputs

The sweep uses cached one-to-one top300 rows only. It keeps published score ordering and postclip suppression fixed and rebuilds matching at every attainable score event. It includes 2,951 control event states and 2,975 candidate event states per reference, including the empty state, with 11,848 per-image fresh event matches overall. Reported operating points are then checked by full fresh evaluation across all 20 images.

The exact thresholds below are representable binary32 predecessors of observed probabilities. The strict greater-than test includes the event probability. Rounding a threshold can change which rows enter; use the exact values in the files for reproduction.

| R73 arm and diagnostic point | Exact strict threshold | Misses | Duplicates | Other extras | New losses recovered |
|---|---:|---:|---:|---:|---:|
| Control, primary | 0.25 | 21 | 1 | 28 | 7/7 |
| Candidate, primary | 0.25 | 28 | 0 | 20 | 0/7 |
| Candidate, best recall within control's separate extra limits | 0.1761263906955719 | 22 | 1 | 26 | 6/7 |
| Candidate, fewest extras at control recall | 0.16721613705158234 | 21 | 1 | 29 | 7/7 |
| Control, its own fewest-extras point at primary recall | 0.2527364194393158 | 21 | 1 | 27 | 7/7 |

At the six-recovery point, only `new_000010/R033` remains newly missed. At the seven-recovery point, the candidate detects exactly the same reference identities as the primary control; it gains no formerly missed reference. This restores recall at a cost of one additional other extra relative to the primary control, or two relative to the control's own retrospective best point at that recall.

The full candidate event inventory contains no point with at most 21 R73 misses, one duplicate and 28 other extras. R50 agrees: the candidate's six-recovery point is 19/1/27; restoring all seven gives 18/1/30, compared with the control's primary 18/1/29. This separates the immediate gate failure from the overall ordering tradeoff. Useful predictions are available, but the cached score order also admits extra outputs before the last lost front is recovered. It does not establish that all parts of the candidate's precision–recall curve are inferior, or that a particular learned ranking loss will fix the problem.

## What the audit establishes and what remains open

The audit reconstructed the six evidence parts and both complete checkpoints from the four model wrappers, verified all wrapper/member hashes and all 509 inner-file hashes, and bound the files to the immutable return Git objects. The manifest SHA-256 is `a27db1960a1bb155d2548a9d64d857ed38730663ae1bc9fe2464dfe6460174ac`; the 94,634,944-byte inner archive SHA-256 is `9c2331e898c84802358616babdf76d605a4d47d2e94c4b2e4ef1658a17060973`.

It verified the 111-file source closure against the published R95 source commit `537426e081c0f793507c1fcfc5dbc7c1a42bfe88`, regenerated the complete staging contract from the PR137 input archive, checked all 162 original photograph bytes, 324 paired training/validation label files, the initializer, and all 40 evaluation-label files. Native controller validation covers all 1,080 batches in each arm and both objective branches. Paired image order, consumed-tensor hashes and branch schedules agree. Historical augmented tensor bytes themselves are not retained in the return, so their saved hashes cannot substitute for a fresh reconstruction of every historical batch.

All 160 saved per-image evaluations and their aggregate results, prediction identities, duplicate ownership, corner outcomes and protection outcomes reproduce exactly. All 40 one-to-one native score selections reproduce from cached top300 arrays. All 80 decoded tensors are hash-checked, and the 20 original-image evaluation input tensors were independently rebuilt with identical hashes. For one-to-many, this audit begins with the hash-verified native preclip rows; it replays mapping, both postclip passes and scoring, but does not rerun the native torchvision NMS operator.

No checkpoint object was loaded. This audit performed **zero new model forwards, model backwards or optimizer updates**. The return's own evaluation receipt records 40 model forwards; its separate resource trial records four optimizer updates, outside the two full training arms. Both training arms report native global clipping at all 80 optimizer updates. That makes a future decomposition of actual parameter gradients and clipping more relevant than interpreting an isolated scalar derivative as an observed score trajectory; this audit did not perform such a decomposition.

R94 ran on T4 and R95 on L4, and their controls differ. The decrease from 33 candidate misses in R94 to 28 here cannot by itself establish that exponent one improves on the earlier mixture. The defensible comparison is each candidate against its own paired control. A stronger between-objective claim needs a common runtime and repeated paired seeds.

The next focused question is why the background treatment shifts useful incomplete-reference detections downward despite unchanged foreground loss formulas. A separate diagnostic could observe actual native owners and quality targets on fixed inputs, then measure foreground/background parameter-gradient contributions, their alignment and clipping. It should keep the seven score-gate cases distinct from R056's suppression ordering and R057/R060's inadequate extent. This is a proposed investigation, not an implemented or validated remedy.

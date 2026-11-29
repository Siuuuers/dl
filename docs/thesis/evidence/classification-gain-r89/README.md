# Seed-47 classification-strength audit and paired comparison

Updated 30 November 2026, Asia/Hong_Kong.

**The second pair does not reproduce the first pair's detection and corner directions.** On the reviewed 658-front reference, raising native classification gain from 0.5 to 1.0 changes misses from 15 to 16, retains 54 extras including fourteen duplicates, and increases two-view five-pixel complete-pair successes from 571 to 574 of 583. All complete pairs remain within ten pixels after averaging. Two measured known corners are lost when partial fronts are included. Neither gain is selected as an overall improvement.

The [seed-46 audit](../classification-gain-r88/README.md) remains unchanged. It found one fewer miss, two fewer extras, unchanged thirteen duplicates and two fewer five-pixel complete-pair successes. The two pairs use the same development photographs. Seed 46 ran on an L4 and seed 47 on a T4, so the contrast between pairs is not a pure seed effect.

## Sources and verification

The [returned PR164](https://github.com/Siuuuers/dl/pull/164) has immutable head `873d454dc64fbfbf39119628ffe4cc453c9b27dc`. Its evidence archive, `baomai-classification-gain-r85-seed47-results.zip`, contains 3,811,065 bytes and has SHA-256 `c8ec3304a941269bd9503ea35e98d08647b0e592d4c06bc495c38e1905b58cd8`. Executed source is `efc690a470b234c0e6acffaa2c7f986b53408dcb`.

The [audit script](../../../../scripts/analyze_classification_gain_r89.py) verifies all 140 inventoried archive members, the matching extracted bytes, 120 archived source members against the pinned Git tree including 98 Python files, and 157 nested training and validation label records. It replays sixteen metric rows across four references, two models and two views. All six detailed groups match exactly: native predictions, final predictions, suppression decisions, reflection associations, per-image scores and reference cases. The [verification receipt](verification.json) binds the script and eleven generated evidence files.

The paired receipts have identical initial-state, thirty photograph-order and thirty augmented-input hashes. Both arms complete thirty epochs, 1,050 batches, 4,110 image presentations and 78 optimizer steps on the same T4 runtime. All 1,050 consumed loss configurations per arm match the declared gain and native branch schedule. Apart from arm-specific file paths, `cls:0.5` versus `cls:1.0` is the only resolved training-setting difference. Both progress files exactly equal their completed receipts.

Training uses 137 photographs, 3,784 fronts, 6,837 known corners and 731 unavailable corner slots, including thirteen empty photographs. The archived fixed-input CPU guard verifies classification-loss and logit-gradient doubling with assignments and non-classification terms unchanged. The audit checks that retained record and its source binding. It does not rerun the guard or infer full-network gradient doubling. Checkpoint hashes are bound to receipts, but wrapped checkpoint parts are not downloaded, reassembled or loaded. This replay performs zero model forwards and zero optimizer updates.

For the paired comparison, the script also verifies the exact earlier seed-46 archive and all ten outputs bound by its published audit receipt. The two returns have identical archived source files, training and validation roles, counts, budget and inference protocol. Their recorded runtime dictionaries differ only in GPU model. A shared initializer does not make their subsequent training identical.

## Fixed-setting measurements

The primary reference has 658 fronts, consisting of 583 with two known corners, 57 with one and eighteen with none. It includes 1,223 known individual corners on twenty development photographs. Object confidence remains strictly greater than 0.25, matching IoU at least 0.50, endpoint confidence at least 0.50, and native and post-clipping suppression IoU 0.70. Reference coordinates do not select or modify predictions.

| Reference | Gain | Misses | Extras | Duplicate subset | Original pair ≤5 px | Two-view pair ≤5 px | Two-view pair ≤10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current 658 | 0.5 | 15 | 54 | 14 | 570/583 | 571/583 | 583/583 |
| Current 658 | 1.0 | 16 | 54 | 14 | 571/583 | 574/583 | 583/583 |
| Earlier reviewed 654 | 0.5 | 12 | 55 | 14 | 570/583 | 571/583 | 583/583 |
| Earlier reviewed 654 | 1.0 | 12 | 54 | 14 | 571/583 | 574/583 | 583/583 |
| Earlier fixed 666 | 0.5 | 36 | 67 | 12 | 526/584 | 525/584 | 576/584 |
| Earlier fixed 666 | 1.0 | 38 | 68 | 13 | 518/584 | 520/584 | 575/584 |
| Supplied 664 | 0.5 | 44 | 77 | 10 | 517/584 | 516/584 | 568/584 |
| Supplied 664 | 1.0 | 46 | 78 | 10 | 509/584 | 511/584 | 567/584 |

The [full replay](all-reference-replay.json) and [metric table](metrics.csv) preserve all original-view ten-pixel outcomes as well. In particular, the candidate loses one original-view ten-pixel complete pair under the current reference, from 583 to 582. Two-view averaging restores that pair within the existing tolerance.

Both models detect all 583 complete fronts and thirteen of eighteen zero-known-corner fronts. One-known-corner matches fall from 47 to 46 of 57. Both retain zero invalid outputs and zero detections on the three empty development photographs. Original and two-view outputs share boxes, scores and detection matches. Averaging changes eligible corner coordinates only.

## One lost detection and one rejected known corner

The only changed current-reference detection is `new_000090/R039`, with no gained detection. It is a one-known-left-corner front. The control output has confidence 0.2624049783, reference IoU 0.6134970286 and known-corner error 0.268799 px in the original view and 0.798142 px after averaging.

The candidate's saved original pool contains no box meeting the reference IoU requirement. Its greatest-overlap output has a much higher score, 0.7406091690, but IoU only 0.4528648623. Its box extends horizontally from approximately 568.08 to 645.64 pixels, against the reference extent 569 to 615 pixels. A high-scoring box can therefore remain ineligible under the unchanged visible-front matching criterion. This is an observed geometry mismatch in the saved output. The cache does not establish what happened to unsaved lower-scoring or suppressed candidates.

This target exists in both r50 and r73, with the same known corner and other box edges. The earlier r50 right edge is 620 pixels, giving width 51 rather than 46 pixels. The same candidate output has IoU 0.5020893039 under r50 and remains matched there. The control's IoUs are 0.6801814882 and 0.6134970286. The differing detection outcome is sensitive to the reviewed boundary, not to target inclusion. The exact references and matching records are retained in the summary's boundary-sensitivity field.

The inverse-reflected candidate does contain an eligible box, with score 0.7835729718 and IoU 0.5725700663. The established averaging recipe does not add reflected-only detections. This observation is retained as case evidence without selecting a union rule or modifying the frozen evaluation.

The other lost known-corner success is `new_000089/R049`. Its box remains matched in both arms. The accepted known right-corner confidence changes from 0.5027856827 to 0.4980193377, crossing the unchanged inclusive 0.50 endpoint threshold. The control corner error is 1.475970 px. The candidate coordinate would be 1.580228 px from the known reference if confidence were ignored, but it is not counted as returned or successful. This separates coordinate proximity from an accepted endpoint. The original pair is unavailable, so the current averaging procedure does not alter that prediction.

| Known individual corners | Gain 0.5 | Gain 1.0 |
| --- | ---: | ---: |
| Eligible | 1223 | 1223 |
| Returned | 1213 | 1211 |
| Original within 5 px | 1196 | 1195 |
| Original within 10 px | 1213 | 1210 |
| Two-view within 5 px | 1198 | 1199 |
| Two-view within 10 px | 1213 | 1211 |

The [miss ledger](misses-and-recoveries.json) and [corner changes](corner-changes.json) preserve both cases. Rejected known-point details in [the summary](summary.json) explicitly retain their failure reason without counting the unaccepted coordinate as a success.

## Complete-pair changes

| Front | Control two-view maximum error, px | Candidate, px | Change at 5 px |
| --- | ---: | ---: | --- |
| `new_000008/R006` | 5.293752 | 4.913307 | Gain |
| `new_000008/R028` | 5.008756 | 4.751261 | Gain |
| `new_000058/R001` | 5.467212 | 4.921779 | Gain |
| `new_000087/R054` | 5.166701 | 4.495470 | Gain |
| `new_000059/R001` | 4.981561 | 5.101392 | Loss |

The original view gains five-pixel success on `new_000008/R032` and `new_000058/R001`, loses it on `new_000056/R018`, and loses ten-pixel success on `new_000008/R010`, whose maximum error increases from 9.973389 to 10.355823 px. Its candidate two-view maximum is 8.363223 px.

Mean complete-pair maximum error changes from 2.277640 to 2.282329 px in the original view and from 2.155257 to 2.133194 px after averaging. The latter mean improves, while its median and 95th percentile increase slightly. These different summaries are preserved without reducing the result to a single overall rank. The [complete-front table](complete-corner-errors.csv) and [one-known-front table](partial-corner-errors.csv) include every eligible reference, not only changed cases.

## Unchanged duplicate count conceals changed owners

Both arms retain fourteen duplicates over twelve primary reference owners, but only ten owners are common. Control-only owners are `new_000010/R024` and `new_000011/R058`. Candidate-only owners are `new_000010/R029` and `new_000090/R050`. Each model has two duplicates on `new_000009/R050` and two on `new_000059/R018`. All other duplicate owners have one each.

Twelve duplicate outputs concern one-known-corner reference owners and two concern zero-known-corner owners. None concerns a complete-pair reference in this seed. Duplicate-to-matched-output IoU ranges from 0.535873 to 0.698824 in the control and from 0.492704 to 0.699938 in the candidate. These are overlaps between two predictions, distinct from either prediction's overlap with the reference. Both prediction boxes can match the same reference even when their mutual overlap is below 0.50.

The [duplicate ledger](duplicates.json) lists the owners, both prediction records, exact overlaps and corresponding-corner distances. Reference identity is stable across models. Prediction indices are not treated as tracked identities between separate training runs.

## Other extras and persistent groups

Both arms retain forty other extras. The control has 38 with positive reference overlap below 0.50 and two without positive overlap. The candidate has 37 and three respectively. Other-extra count equality is not equality of the output sets or their geometric error distributions.

Greatest-positive-overlap association links 33 control and 34 candidate other extras with one-known-corner references. Median width ratios are 1.948555 and 1.959251. Twenty-eight and 29 are wider than their associated reference. The opposite-side horizontal error is larger than the known-side error for 31 and 32 respectively. In each arm, 31 associated known corners remain within five pixels. These associations describe overlap and geometry, not proven physical ownership. The [other-extra ledger](other-extras.json) preserves every output and the [per-photo table](per-photo.csv) preserves local count changes.

Across both seed/runtime pairs, thirteen current-reference fronts are missed by all four models. Nine have one known corner and four have none. Eight reference owners have duplicates in all four models, representing ten duplicate outputs per model on those owners. These stable reference groups make useful prespecified cases for the next diagnostic. They do not prove a common training cause.

The [cross-seed comparison](cross-seed-comparison.json) records all eight reference/view comparisons as separate within-pair effects, exact gained/lost identities and persistent target groups. It does not pool the same twenty photographs into forty independent photographs or count the same 658 fronts as 1,316 distinct objects.

## Interpretation limits

Increasing global classification strength has not reduced the primary duplicate count in either pair. The small detection and corner effects change direction between pairs, and evaluation-reference choice also changes some conclusions. The current 658-front result loses a detection on a front whose reviewed box is five pixels narrower than in the earlier 654-front reference. That earlier reference retains the same candidate as a match and has unchanged miss count. Both references remain visible.

All fifteen and sixteen final misses lack an eligible box in the saved original-view pool. The cache starts after native suppression and confidence filtering above 0.25. It cannot separate unsaved low scores, raw geometry and native suppression. This cache cannot support low-floor AP or tracing proposals below 0.25. No confidence-threshold search is performed and no training mechanism is inferred from it.

The earlier QFL experiment used 142 training photographs. Its raw results cannot be used as a controlled loss comparison against this 137-photograph pair. Actual assignment targets, score derivatives and ownership for particular missed and extra outputs remain a focused diagnostic, rather than evidence that a globally larger classification coefficient is preferable. The separate [fixed-rule review](../classification-review-r89/README.md) applies the existing suppression rules equally without modifying these training results.

## Reproduce

Extract both exact evidence archives to separate directories, retain the prior published audit in the repository, and make the pinned source Git object available. Run:

```bash
python scripts/analyze_classification_gain_r89.py \
  --repo /absolute/path/to/dl \
  --archive /absolute/path/to/baomai-classification-gain-r85-seed47-results.zip \
  --pack /absolute/path/to/extracted-seed47 \
  --seed46-archive /absolute/path/to/baomai-classification-gain-r85-seed46-results.zip \
  --seed46-pack /absolute/path/to/extracted-seed46 \
  --output /absolute/path/to/replay-output
```

The audit uses the standard library and hash-verified archived scoring definitions. It never invokes training or inference. Its deterministic JSON and LF-delimited CSV outputs are bound to `verification.json`.

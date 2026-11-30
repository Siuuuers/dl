# R93 fixed cached head-fusion panel

## Decision

Keep QFL one-to-one with the existing post-clipping IoU 0.50 suppression as the simple current reference. None of the three declared fusion recipes improves misses, duplicates and other extras together on these twenty repeatedly inspected development photographs. The two unions each reduce corrected-reference misses from 21 to 16, but increase other extras from 27 to 44. Equal box averaging loses two useful fronts without recovering another. These are completed cached-output experiments, not new training or evidence of performance on independent captures.

## Files and provenance

- [preregistration.json](preregistration.json) records the fixed recipes and tie rules before candidate scoring. Its immutable SHA-256 is `e2b402d16be18527348368401562f5cc530862fde8d8674c0aed67a1c4074c42`.
- [summary.json](summary.json) contains the complete metric rows, gained and lost front identities, protection ledger, matching bounds and failure examples.
- [matrix.csv](matrix.csv) is the compact metric matrix.
- [cases.json.gz](cases.json.gz) contains every retained prediction, suppression trace, cross-head pair, per-image fresh score object, matching bound and native-grid diagnostic.
- [inventory.json](inventory.json) binds the three generated data files, preregistration and analysis driver by SHA-256. This explanatory README is bound by the report delivery validator.
- [analyze_head_fusion_r93.py](../../../../scripts/analyze_head_fusion_r93.py) reproduces the analysis from the verified PR165 return. The PR166 training-batch return is a separate experiment.

The source cache is PR165's QFL checkpoint `raw/assignment-qfl.npz`, SHA-256 `48d60490140d2f89ec5800d58c54827c83d3c7f898dcc38cfeef371b67735cc4`. The reader repeats the existing archive, wrapper, 214-file inventory and 147-source-file checks. The final per-head pools are the already published R91 `one2one_postclip_050` and `one2many_existing_050` selections. Their twenty-image scores are exactly replayed under both the historical r50 reference and corrected r73 reference: 80 complete baseline score objects agree, and 120 new candidate score objects are computed. There are zero model forwards and zero optimizer updates.

## Fixed runtime recipes

Both input pools use the existing strict confidence cutoff `p > 0.25` and within-head suppression at mutual IoU `> 0.50`. Output-to-reference evaluation uses IoU `>= 0.50`. References, native assignment labels and known corner labels do not enter any runtime fusion decision. A cross-head pair is only an image-space association hypothesis. It does not establish physical cassette identity.

| Recipe key | Exact operation |
| --- | --- |
| `score_union_nms050` | Concatenate both filtered pools. Sort by descending confidence, then one-to-one before one-to-many, then ascending native anchor. Apply greedy suppression for mutual IoU strictly above 0.50. Keep surviving scores, boxes and keypoints unchanged. |
| `one2one_priority_union050` | Retain all one-to-one rows in their original order. Visit one-to-many rows by descending score, then ascending anchor. Append a row only if its IoU with every already retained row is at most 0.50. Keep all prediction values unchanged. |
| `paired_box_average050` | Rank cross-head pairs with mutual IoU strictly above 0.50 by descending IoU, then ascending one-to-one and one-to-many anchors. Greedily form one-to-one associations without reusing a row. Replace each paired one-to-one box by the equal arithmetic mean of the two boxes. Preserve one-to-one confidence, keypoints, row order and unpaired outputs. Discard unpaired one-to-many outputs. Apply no further suppression. |

The third recipe is an explicit geometry-only paired-head adaptation. It is not Weighted Boxes Fusion (WBF), and it does not reproduce the score-weighted box voting of Gidaris and Komodakis. Those methods motivate the separation of coordinate refinement, score aggregation and selection policy, but their procedures must not be substituted for the recorded recipe. The heads share a checkpoint, so their scores are dependent and are not independent probability estimates. Equal coordinate weights avoid assuming comparable score calibration, but they do not guarantee that an average box is more accurate. Primary sources and the distinctions are discussed in the [R93 research note](../../research-fusion-r93.md).

## Complete count comparison

Other extras exclude duplicate extras. All predictions undergo fresh official matching after fusion. Maximum-cardinality matching on each resulting image pool gives the same matched count as the official greedy scorer in every case. The bound is a diagnostic check, not a replacement evaluator.

| Reference | Output | Predictions | Matched | Misses | Duplicates | Other extras | Total extras |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r50 | One-to-one reference | 665 | 636 | 18 | 1 | 28 | 29 |
| r50 | One-to-many comparison | 680 | 638 | 16 | 0 | 42 | 42 |
| r50 | Score-ordered union | 687 | 641 | 13 | 1 | 45 | 46 |
| r50 | One-to-one-priority union | 688 | 641 | 13 | 2 | 45 | 47 |
| r50 | Paired box mean | 665 | 634 | 20 | 1 | 30 | 31 |
| r73 | One-to-one reference | 665 | 637 | 21 | 1 | 27 | 28 |
| r73 | One-to-many comparison | 680 | 639 | 19 | 0 | 41 | 41 |
| r73 | Score-ordered union | 687 | 642 | 16 | 1 | 44 | 45 |
| r73 | One-to-one-priority union | 688 | 642 | 16 | 2 | 44 | 46 |
| r73 | Paired box mean | 665 | 635 | 23 | 1 | 29 | 30 |

The priority union appends 23 one-to-many outputs: six become matches and seventeen become other extras under r73. One existing one-to-one matched representative is replaced and becomes a duplicate. Thus six appended matches yield five net newly matched fronts, with one extra duplicate. Retaining all source rows is not a general guarantee of retaining the same matched front identities because matching can change when rows are added. The observed no-loss result here comes from recomputing the matches.

Known-corner scores are secondary. Corrected-reference known endpoints within 5 px are 1183 for the one-to-one reference, 1181 for score union, 1185 for priority union and 1181 for the paired mean. Their corresponding 10 px totals are 1206, 1206, 1209 and 1204. No missing or unknown corner is imputed, and no geometric mean is applied to keypoints.

## Exact front identities and protections

The following identity differences hold under both references. Front identities refer to annotated regions in individual images, not cross-frame physical tracks.

| Comparison with one-to-one reference | Gained fronts | Lost fronts |
| --- | --- | --- |
| One-to-many alone | `new_000008/R001`, `new_000010/R032`, `new_000011/R059`, `new_000055/R023`, `new_000056/R015`, `new_000090/R049` | `new_000009/R051`, `new_000010/R033`, `new_000089/R042`, `new_000089/R043` |
| Score-ordered union | All six fronts listed above | `new_000089/R043` |
| One-to-one-priority union | `new_000010/R032`, `new_000011/R059`, `new_000055/R023`, `new_000056/R015`, `new_000090/R049` | None |
| Paired box mean | None | `new_000009/R051`, `new_000056/R014` |

The two heads have 633 common matches under r73, four one-to-one-only and six one-to-many-only matches. The union of their matched-front identities is 643, and maximum matching of the full unsuppressed union pool also gives 643. Fifteen corrected-reference fronts are missed by both. Under r50 these counts are 632 common, 642 in the union and twelve common misses. These reference-conditioned complementarity counts describe available geometric support, not an executable oracle selection rule or measured fusion accuracy.

All three candidates retain matches for all eighteen R92 useful background-matched fronts under r73, including all twelve stronger-mixture-pressure cases. The historical r50 inventory has seventeen useful background-matched fronts, and all seventeen remain matched. This protects matched identities, not necessarily the same source rows. Full rows and replacements appear in `protections[reference][variant].useful_background`.

The original six QFL-recovered identities are explicitly tracked for every output:

| Original recovery | One-to-one reference | Score union | Priority union | Paired mean |
| --- | --- | --- | --- | --- |
| `new_000008/R001` | Miss | Match | Miss | Miss |
| `new_000010/R014` | Match | Match | Match | Match |
| `new_000010/R030` | Miss | Miss | Miss | Miss |
| `new_000010/R032` | Miss | Match | Match | Miss |
| `new_000011/R059` | Miss | Match | Match | Miss |
| `new_000089/R043` | Match | Miss | Match | Match |

Score union retains 162 of the 665 original one-to-one rows unchanged and changes 485 matched representatives. Priority union retains all 665 rows unchanged and changes one matched representative. Paired averaging retains all 665 row identities, changes 654 boxes and leaves eleven unpaired boxes unchanged. Its two lost matches demonstrate why row identity and matched-front identity are separate measurements.

## Association and native-grid audit

There are 660 eligible cross-head edges, from which the fixed greedy association selects 654 pairs. Eleven one-to-one rows and 26 one-to-many rows remain unpaired. Three rows from each head have more than one eligible partner. Six eligible edges are skipped because a row has already been consumed. There are no equal eligible IoUs and no equal scores across the pooled selected rows in these images, so the declared tie rules do not change these particular results.

Both heads have identical native grid centers and strides for every image. There are 646 same-anchor entries that are native foreground in both heads per reference, with no differing owners among those entries. Nevertheless, only 39 final selected anchor indices coincide across the two heads over the twenty images. A shared raw grid is therefore insufficient as a general selected-output correspondence rule.

Of the 654 geometry-associated pairs, 618 are native foreground in both heads and have the same native owner. Under r73, 631 pairs are independently matched by both baselines and have the same evaluated owner, twenty pair two other extras, and three pair a one-to-one match with a one-to-many other extra. Under r50 the corresponding category counts are 630, 21 and three. The two averaging losses below both arise in the matched/other-extra category. They do not demonstrate that averaging two independently correct matched boxes caused a loss. They show that high mutual IoU can attach a useful box to a poorer extra.

## Four concrete failures

The exact boxes, scores and source rows are in `summary.json` at `failure_examples[reference]`.

1. **A higher-scored overlapping extra removes an original recovery.** For `new_000089/R043`, the valid one-to-one anchor 9834 has reference IoU 0.778778 and score 0.250278. Score union suppresses it using one-to-many anchor 9835, whose score is 0.558663 but reference IoU is only 0.457870. Their mutual IoU is 0.514319. Source confidence is therefore not sufficient to choose the useful representative in this case. Priority preserves the valid one-to-one output.
2. **Primary-row priority also has a cost.** For `new_000008/R001`, valid one-to-many anchor 241 has reference IoU 0.669725 and score 0.488101. Priority rejects it because one-to-one anchor 14760 already exists with mutual IoU 0.519767, although that primary box has reference IoU 0.401551. The primary score is 0.609945. Score union recovers this front through its different suppression sequence, not because the valid one-to-many row outranks this primary row directly.
3. **Mean coordinates cross the eligibility boundary.** For `new_000009/R051`, one-to-one anchor 9836 has reference IoU 0.508241. Its paired one-to-many anchor 9836 is an other extra with reference IoU 0.467041, despite having the same native owner. Their mean has reference IoU 0.489573 and loses the front.
4. **The strongest geometric partner is not the most accurate partner.** For `new_000056/R014`, one-to-one anchor 18028 has reference IoU 0.556372. The selected one-to-many partner 13336 is native background and an other extra, with reference IoU 0.428392. The pair IoU is 0.754456, but the mean's reference IoU is 0.490562. Another one-to-many output, anchor 19215, is the actual baseline match for this front with reference IoU 0.688951. Its mutual IoU with the primary row is lower, 0.624490, so the reference-free maximum-overlap association does not choose it.

The paired mean also creates one final mutual-overlap pair above 0.50: `new_000090` one-to-one anchors 17157 and 9833 have IoU 0.540818. This is reported because the preregistered mean recipe does not apply another suppression pass. No post-result threshold or suppression modification is included in the reported panel.

## Reproduction and interpretation limits

From the repository root, with the verified multipart PR165 return staged in a directory containing `extracted/`:

```bash
python -B scripts/analyze_head_fusion_r93.py --return-dir /path/to/r91-return
```

The driver independently replays the scalar union, pairing and mean operations using a vectorized IoU matrix, a separate lexicographic ordering and blocked-row mask. All twenty images agree. Scalar and vectorized IoUs differ by at most `3.3306690738754696e-16`. Every final official match count equals its maximum-cardinality bound. The inventory binds the results and exact analysis source.

This bounded panel answers whether three simple fusion rules help the current cached heads. It does not validate WBF, Soft-NMS, trained score calibration, a learned selection model or temporal fusion. Additional runtime rules would require a separately declared experiment. The useful next design question is whether a cheap observable cue can discriminate the five recoverable fronts from the seventeen added other extras while preserving useful background matches and the original recovery ledger. Such a cue must be evaluated on held-out capture groups before promotion. Existing ordered consecutive-frame input makes a future temporal experiment possible, but these twenty photographs do not establish temporal persistence or tracking accuracy.

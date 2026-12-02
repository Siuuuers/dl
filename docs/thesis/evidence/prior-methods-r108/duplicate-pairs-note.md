# R108: why two formal duplicates survive current suppression

This is a retrospective description of the unchanged R104 primary outputs on all 20 R102 development photographs. The two supplied duplicate pairs had already been inspected before the [protocol](duplicate-pairs-protocol.json) was frozen. It is not an independent test, a threshold search, a new recognition evaluation or a candidate filter.

## Different comparisons explain the surviving pairs

A formal duplicate is an unmatched output whose box overlaps an already matched reference by at least 0.50. Current additional NMS instead compares prediction boxes with one another and suppresses only above 0.50. Those predicates can disagree.

| Reference owner | Duplicate / matched anchor | Duplicate-to-reference IoU | Prediction-pair IoU | Left / right point distances, px |
| --- | --- | ---: | ---: | ---: |
| new_000089/R049 | A9861 / A9863 | 0.510924 | 0.412061 | 26.043 / 1.562 |
| new_000089/R041 | A9195 / A16998 | 0.507476 | 0.476309 | 2.333 / 31.807 |

The R049 pair agrees closely at its confident right corner, and the R041 pair at its confident left corner. The other points have low confidence and disagree substantially. Both references contain only one known corner. Agreement at the known side does not validate the opposite box extent, hidden point or physical ownership. These measurements therefore do not justify a new one-corner removal rule.

The supplied arm contains **2 formal duplicate outputs**; the generic arm contains **0**. Both former owner references remain detected by the generic model. This audit includes the empty generic duplicate set rather than selecting only the supplied examples. It does not erase that initializer's worse miss and other-extra totals.

## The existing corner filter cannot act at this stage

Across the supplied arm's **678** retained outputs and the generic arm's **675**, the audit checks **15531** and **15254** unordered same-class pairs respectively, within each image. Every retained pair has IoU at most 0.50. Per-image denominators and maximum-overlap pair identities are retained in the [results](duplicate-pairs-results.json).

The historical R69 rule requires mutual prediction IoU strictly above 0.60, as well as two accepted corresponding corners. Appending it after the present 0.50 hard suppression is structurally inactive. The two remaining duplicates also fail its two-corner requirement. Replacing the existing suppression or lowering a threshold would be a different, untested intervention here.

## Other unmatched outputs remain a separate group

The supplied model's 26 other extras comprise 9 with zero reference overlap, 3 with overlap above zero but below 0.10, 2 from 0.10 to below 0.25, and 12 from 0.25 to below 0.50. All have positive area. Maximum reference overlap is a geometric descriptor; it does not certify background, a missed annotation or a particular object's physical ownership.

The generic model's 30 other extras and its two nonpositive-area outputs are also retained in the complete ledger. The already completed R105 validity check is a separate result, not silently applied here. All duplicate/other-extra identities, scores, boxes, reference owners, point confidences and point distances are available in the results.

## Verification and limits

The standalone runner binds the returned details and summary, the R102 manifest and all 20 labels, and the earlier extra ledger by SHA-256. It verifies source bytes before and after execution, every recorded extra and duplicate-owner set, and all retained-pair overlaps. A 60-digit Decimal calculation cross-checks those pair IoUs; this is an arithmetic check in the same runner, not a separate independent implementation. The [validation record](duplicate-pairs-validation.json) reports actual denominators and maximum numerical differences.

There are zero model loads, forwards, backwards, optimizer updates, recognition evaluations, annotation changes and prediction changes. No original-image figure was created because verified local original pixels were not available for this bounded audit. Coordinate records alone do not establish visual material ownership.

Reproduce after recovering the immutable PR181 return:

```bash
python3 -B scripts/audit_duplicate_pairs_r108.py \
  --return-root /path/to/verified-pr181-return \
  --output docs/thesis/evidence/prior-methods-r108
```

The committed retrospective protocol is already frozen. `--freeze` is for creating that protocol in a new empty output directory before the full descriptive calculation; it refuses to overwrite an existing protocol. No default model or inference rule changes.

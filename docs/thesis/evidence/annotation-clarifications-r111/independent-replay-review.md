# R111 replay evidence review

**Passed.** This separate standard-library implementation checks raw labels, saved assignments, output categories, corner outcomes and aggregate arithmetic without importing the replay runner or selecting assignments again. It performs **zero additional full image matching replays and zero model calls**.

The reviewer also authored the R111 wrapper. This is an independent implementation check, not a claim of independently authored full matching replication.

## Reference and output identity

- Exactly seven existing rows receive the approved box changes; three rows append: new_000009/R057, new_000058/R019, new_000058/R020.
- The other 656 existing rows remain byte-identical, including line endings. All 663 old corner-token sequences are unchanged.
- The revised reference contains 666 fronts, 1226 known corners, 583 complete pairs, and 23/60/583 fronts with zero/one/two known corners.
- All 2737 prediction records and native anchor IDs are exactly unchanged. Original-image hashes are unchanged.
- All six amended photographs are validation-only in both R104 arms according to the preserved byte-bound membership audit. No TRAIN-data change is present.

## Aggregate reconciliation

| Initializer / head | R110 miss / duplicate / other | R111 miss / duplicate / other | Existing gains / losses | New matches / misses |
| --- | --- | --- | --- | --- |
| Supplied / one2one | 6 / 2 / 19 | 11 / 1 / 22 | 0 / 2 | 0 / 3 |
| Supplied / one2many | 4 / 4 / 29 | 8 / 4 / 30 | 0 / 1 | 0 / 3 |
| Generic / one2one | 18 / 0 / 30 | 20 / 1 / 28 | 0 / 0 | 1 / 2 |
| Generic / one2many | 15 / 2 / 42 | 18 / 3 / 41 | 0 / 0 | 0 / 3 |

All 583 complete fronts remain detected in every output set. Complete-pair counts stay unchanged. All 2664 current cases, 2607 declared match geometries and 130 unmatched-output categories/owner sets pass the separate checks.

## Primary changes and returned-output geometry

The primary miss count is 6 old misses + 2 existing sliver losses + 3 added-reference misses = **11**. The two lost outputs remain present as other extras. Image 89/A9195 changes from duplicate to other without disappearing; the sole remaining formal duplicate is A9861, owned by R049. Therefore the duplicate count of one is not a removed-output gain.

| Current primary miss | Previous matching anchor | Current IoU of that old output | Maximum IoU among returned final outputs | Anchor with maximum final IoU |
| --- | --- | --- | --- | --- |
| new_000008/R001 | none | n/a | 0.46672096 | A14760 |
| new_000008/R007 | none | n/a | 0.00768490 | A14788 |
| new_000008/R033 | none | n/a | 0.05646648 | A17118 |
| new_000009/R057 | none | n/a | 0.45804375 | A10168 |
| new_000011/R055 | none | n/a | 0.35159956 | A16999 |
| new_000053/R022 | none | n/a | 0.30356942 | A246 |
| new_000058/R019 | none | n/a | 0.15465849 | A9527 |
| new_000058/R020 | none | n/a | 0.47022930 | A9527 |
| new_000086/R057 | A12384 | 0.32866852 | 0.32866852 | A12384 |
| new_000087/R048 | none | n/a | 0.42318653 | A17006 |
| new_000088/R057 | A12384 | 0.29527961 | 0.29527961 | A12384 |

These overlap measurements concern returned final outputs, not dense candidates. The earlier R110 six-miss score-gate conclusion must not be copied to all eleven current misses without the separate current-reference dense-stage review.

## Other changes retained

- Generic one-to-one detects the new image 58/R020 with A9687; the other two additions are missed. The other three output sets miss all three additions.
- Generic R048 stays detected but changes representative to A9543 in both heads. The old representative becomes a duplicate in each head.
- Generic one-to-one R048 known-corner error changes from approximately 2.53 to 4.31 px; both remain within 5 px.
- Generic one-to-many R048 known-corner error changes from approximately 6.34 to 3.58 px, restoring its 5 px endpoint outcome. This concerns one partial front, not a complete-pair change.

Machine-readable identities and every per-change outcome are in [current-primary-and-changes.json](current-primary-and-changes.json). The numerical receipt is [independent-replay-review.json](independent-replay-review.json), with [source](review-source/review_replay_evidence.py).

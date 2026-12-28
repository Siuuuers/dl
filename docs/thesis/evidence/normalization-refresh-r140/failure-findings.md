# R140 saved-output failure diagnostic

28 December 2026. This diagnostic executes **zero model forwards and zero optimizer updates**. It reconstructs the unchanged strict score > 0.25 pipeline from saved dense arrays, uses the R114 IoU calculation and R129/R75 mapping, and independently reproduces every saved final prediction and complete R116 matching result. Input and source hashes are in `failure-diagnostic.json`.

## Why the new front was lost

The new loss, `new_000009/R057`, is a **score-stage failure**. Its baseline-matched output position A10328 remains geometrically adequate and remains in the native top-300 pool after refresh:

| Same output position A10328 | Baseline | BN refresh |
| --- | ---: | ---: |
| Detector score | 0.2507157624 | 0.2376264483 |
| IoU with R057 | 0.5970920521 | 0.5725943886 |
| In native top-300 pool | Yes | Yes |
| Above strict 0.25 threshold | Yes | No |
| In final output | Yes | No |

Both arms have two IoU-eligible dense boxes for R057. The baseline has one eligible box above the fixed score threshold and retains it through final output; the candidate has none. Therefore neither missing dense geometry, top-300 truncation nor postclip suppression is the earliest cause of this loss. R057 has no annotated known corners, explaining why this front loss can coexist with increased endpoint availability elsewhere.

## Why none of the seven old misses recovered

Every old miss still has at least two IoU-eligible dense boxes after refresh. For all seven, the highest score among eligible boxes decreases and remains below 0.25. Consequently, eligible-above-score, eligible-above-score-in-pool and eligible-final counts are all zero in both arms.

| Reference | Eligible dense boxes, baseline → refresh | Best eligible score, baseline → refresh |
| --- | ---: | ---: |
| `new_000008/R033` | 22 → 23 | 0.239028 → 0.222365 |
| `new_000008/R036` | 15 → 14 | 0.170805 → 0.156595 |
| `new_000010/R034` | 11 → 12 | 0.220426 → 0.203670 |
| `new_000053/R022` | 2 → 2 | 0.003988 → 0.003932 |
| `new_000058/R019` | 2 → 3 | 0.094058 → 0.085556 |
| `new_000058/R020` | 6 → 6 | 0.244225 → 0.235740 |
| `new_000088/R057` | 2 → 2 | 0.231549 → 0.222732 |

The JSON retains best eligible anchor, exact score, IoU and box; highest-IoU output; all stage counts; and the new loss's baseline-matched output position in both arms. “Best eligible” means highest detector score subject to IoU ≥ 0.50. Its anchor can differ between arms, as it does for `new_000008/R036`.

## Extras: what the net reduction contains

By `(image, dense output anchor index)`, 17 positions remain extras in both arms, two leave the extra set, and one enters it. These positions are not persistent physical-object identities, and their boxes/scores change.

| Output position | Baseline status | Refresh status |
| --- | --- | --- |
| `new_000010/A18024` | Other extra, score 0.275493 | Below threshold, score 0.242082; absent from final output |
| `new_000086/A17008` | Other extra | Matched to `new_000086/R051` |
| `new_000086/A17088` | Matched to `new_000086/R051` | Duplicate extra |

Thus “two removed extras” would be incomplete without explaining the matching reassignment: A17008 stays in the final output and becomes R051's matched output, while A17088 stays but becomes a duplicate. The total changes from **one duplicate + 18 other extras** to **two duplicates + 16 other extras**. The original 7 misses / 19 extras becomes 8 / 18, with no recovered fronts.

## Interpretation boundary

This identifies the earliest failed stage of the fixed output pipeline. It does not identify which BN layer caused a score change, establish that data insufficiency is the cause, or validate a revised confidence threshold. No threshold sweep, model call or fitted remedy is included. The measured treatment fails its primary non-worsening criterion and provides no basis for promotion.

## Reproduction

```bash
python -B \
  docs/thesis/evidence/normalization-refresh-r140/diagnose_saved_failures.py \
  --repo . \
  --execution /path/to/r140-execution \
  --evidence /path/to/r127-evidence \
  --output /tmp/r140-failure-diagnostic
```

The CLI authenticates execution artifacts against the completed receipt, verifies unchanged evaluator source hashes against the sealed execution plan, authenticates the R116 manifest and individual label files, and refuses to replace a different existing diagnostic.

# Current QFL one-to-one residual-case audit

The fixed current recipe uses strict confidence above 0.25, one-class top-300 selection, and postclip suppression for mutual box IoU above 0.50. The saved scores have no above-cutoff ties and never reach the cap. All coordinates and corners come from the original view.

This new audit reuses the verified PR165 cache, replays the relevant R91 selection and evaluation records, and traces actual one-to-one assignments. It makes no model calls, changes no labels, and searches no new thresholds.

## Counts and candidate bounds

| Reference | Fronts | Misses | Duplicates | Other extras | All-raw matching bound | Above-cutoff bound | Final matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r50 | 654 | 18 | 1 | 28 | 652 | 636 | 636 |
| r73 | 658 | 21 | 1 | 27 | 656 | 638 | 637 |

The all-raw bound includes below-cutoff predictions and describes existing geometry only. Both above-cutoff and final maximum-cardinality bounds agree with fresh official matching. Changing evaluation matching cannot recover another front from the final pool.

Under r73, the 21 misses comprise 18 confidence-limited fronts, two fronts without any raw box reaching matching IoU 0.50, and one front removed by suppression. The r50 reference has sixteen confidence-limited and two geometry-limited misses, with no suppression loss.

## One-to-one assignment is a different population

The 27 final other extras contain **24 background and three foreground assignments**. All three foreground targets exceed 0.25. The sole duplicate is foreground. Among 637 useful matches, 619 are foreground and eighteen are background. The old one-to-many 19-background/22-foreground extra split does not transfer.

Every r73 front has exactly one foreground anchor after native assignment, as does every r50 front. The recorded constructor has topk=7 and topk2=1, with alpha=0.5 and beta=6. Rank decay among final same-owner secondary positives therefore has no secondary positive to act on in this branch.

The background-only equal BCE/QFL mixture strengthens downward direct logit pressure on 23 of 24 background other extras and weakens it on one. It strengthens pressure on twelve of eighteen background matches and weakens it on six. Eleven of those twelve stronger-pressure matches have no surviving replacement in the current final pool if that row alone is deleted. The twelfth is the duplicate pair detailed below. These are local derivatives and fixed-row counterfactuals, not predictions of trained recognition.

Native foreground/background flags here require reference labels. They are unavailable as a runtime rule for discarding background predictions.

## Missed fronts and their currently assigned positive

All eighteen confidence-limited misses have a sole assigned positive with q>0.25 and p<q. Four assigned boxes fail matching IoU despite another raw eligible box existing. Fourteen assigned boxes are themselves eligible. The highest-score eligible candidate is the assigned positive in ten cases and background in eight.

| r73 front | Mechanism | Known corners | Highest eligible score | Assigned p | Assigned q | Assigned box IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| new_000008/R001 | confidence | 1 | 0.11147692 | 0.609945 | 0.649765 | 0.401551 |
| new_000008/R033 | confidence | 1 | 0.06145095 | 0.061451 | 0.785578 | 0.826444 |
| new_000008/R034 | confidence | 1 | 0.12246286 | 0.122463 | 0.807963 | 0.851523 |
| new_000009/R054 | confidence | 0 | 0.24762061 | 0.122897 | 0.693841 | 0.695255 |
| new_000009/R055 | confidence | 1 | 0.00025796 | 0.129150 | 0.695935 | 0.439587 |
| new_000009/R056 | suppression | 1 | 0.44747376 | 0.447474 | 0.799922 | 0.612449 |
| new_000010/R030 | confidence | 1 | 0.17910685 | 0.179107 | 0.829191 | 0.675345 |
| new_000010/R031 | confidence | 0 | 0.17296235 | 0.172962 | 0.676648 | 0.682556 |
| new_000010/R032 | confidence | 0 | 0.04427620 | 0.044276 | 0.677150 | 0.678419 |
| new_000011/R055 | confidence | 1 | 0.11851797 | 0.118518 | 0.865407 | 0.742480 |
| new_000011/R056 | confidence | 1 | 0.20229161 | 0.202292 | 0.831697 | 0.675042 |
| new_000011/R057 | geometry | 1 | none | 0.455470 | 0.708259 | 0.480000 |
| new_000011/R059 | confidence | 1 | 0.14276965 | 0.142770 | 0.872229 | 0.751651 |
| new_000011/R060 | geometry | 0 | none | 0.068748 | 0.437315 | 0.445275 |
| new_000053/R022 | confidence | 1 | 0.00000395 | 0.141783 | 0.549349 | 0.361829 |
| new_000055/R023 | confidence | 1 | 0.18961696 | 0.094285 | 0.828504 | 0.870910 |
| new_000056/R015 | confidence | 1 | 0.23349606 | 0.175852 | 0.888922 | 0.791524 |
| new_000088/R051 | confidence | 1 | 0.18262140 | 0.182621 | 0.825617 | 0.662498 |
| new_000089/R048 | confidence | 1 | 0.04275915 | 0.664724 | 0.728710 | 0.493503 |
| new_000090/R039 | confidence | 1 | 0.10488557 | 0.104886 | 0.939764 | 0.880627 |
| new_000090/R049 | confidence | 0 | 0.14255868 | 0.052237 | 0.781915 | 0.782884 |

The one suppression loss is new_000009/R056. Its eligible assigned anchor is suppressed by a higher-score background output. The detailed ledger preserves both predictions, their overlap and their corner-acceptance conditions.

## Residual duplicate and fresh rematching

The duplicate concerns **new_000010/R033**. Assigned foreground anchor 11129 has p=0.260559, q=0.769732. The higher-score evaluation winner, anchor 10969, is background with p=0.269955. Their mutual box IoU is 0.441610, below the fixed 0.50 suppression threshold. Both accepted corner pairs are unavailable, so the existing two-corner agreement rule cannot qualify the pair.

If the background winner alone is deleted from the fixed final pool, the former duplicate becomes the useful match and the front remains detected. A loss change could alter both scores and boxes, so this establishes a protection relationship rather than a trained prediction. A rule that deletes a stale duplicate label could instead remove the trained positive.

## Three foreground other extras

All three have one known corner and actual owner equal to their greatest-overlap reference. Each currently has p<q, so its direct QFL term pushes upward despite inadequate original-view box overlap.

| Owner | Anchor | p | q | Original box IoU | Input clamped CIoU | Known-only OKS | Fixed-owner box q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| new_000008/R001 | 14760 | 0.609945 | 0.649765 | 0.401551 | 0.304270 | 0.995261 | 0.304269 |
| new_000011/R057 | 9676 | 0.455470 | 0.708259 | 0.480000 | 0.473389 | 0.943129 | 0.473389 |
| new_000089/R048 | 17090 | 0.664724 | 0.728710 | 0.493503 | 0.461317 | 0.996102 | 0.461317 |

All three box-quality counterfactual targets remain above 0.25. The one-to-many result where nine of eleven unwanted targets fell below 0.25 therefore does not transfer to these one-to-one residuals. This calculation retains owners and changes no assignment or output.

## Gains, losses and recoveries to protect

Against `qfl/one2many_existing_050`:

- Gains: new_000009/R051, new_000010/R033, new_000089/R042, new_000089/R043.
- Losses: new_000008/R001, new_000010/R032, new_000011/R059, new_000055/R023, new_000056/R015, new_000090/R049.

Against `native/one2many_existing_070`:

- Gains: new_000009/R051, new_000010/R014, new_000010/R033, new_000089/R043.
- Losses: new_000010/R031, new_000055/R023, new_000056/R015, new_000090/R049.

These identity differences are the same under r50 and r73. Only two original QFL recovery fronts remain matched in this recipe: new_000010/R014 and new_000089/R043. The other four, new_000008/R001, new_000010/R030, new_000010/R032 and new_000011/R059, are currently missed. The ledger retains all six instead of claiming the original recoveries survive the head change.

## Evidence and reproduction

- [summary.json](summary.json): source and data hashes, independent replay checks, assignment distributions, group counts, bounds and gain/loss identities.
- [cases.json.gz](cases.json.gz): every miss, extra, duplicate, matched-background protection case, removed-output pair and original-recovery state under both references.
- [inventory.json](inventory.json): hashes of generated deliverables.

```bash
python scripts/analyze_one2one_cases_r92.py \
  --return-dir /absolute/path/to/PR165_RETURN_DIR \
  --output /absolute/path/to/new-one2one-audit
```

The return directory contains the eight wrapped ZIPs, manifest, verification, reconstructed archive and extracted/ directory described in the [R91 instructions](../qfl-assignment-r91/README.md). NumPy and the existing repository helpers suffice. No checkpoint weights, Torch installation, new photographs or GPU are required.

The next mechanism test should use actual native training-mode batches, keep assignment-conditioned direct effects separate from parameter gradients, and retain both the low-score positives and the useful background matches as protection cases. This cached audit does not select a new runtime filter or establish trained improvement.

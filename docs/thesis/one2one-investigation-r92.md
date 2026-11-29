# What to investigate after the QFL one-to-one result

Updated 30 November 2026, Asia/Hong_Kong.

The QFL one-to-one head with the existing postclip IoU 0.50 suppression is a useful development candidate. The next experiment should investigate **where background score learning acts**, while retaining the simple full-image recognition program. The new [four-cell notebook](../../notebooks/baomai_training_batch_r92.ipynb) implements that bounded diagnostic. Its native training-mode model calculations are prepared, not yet executed.

## What the present result establishes

On the same twenty development photographs and corrected 658-front reference, the current recipes give:

| Recipe | Misses | Duplicate extras | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: |
| Native one-to-many, unchanged | 21 | 4 | 44 | 48 |
| QFL one-to-many, additional IoU 0.50 | 19 | 0 | 41 | 41 |
| QFL one-to-one, postclip IoU 0.50 | 21 | 1 | 27 | 28 |

Duplicates are included in total extras. Against the filtered QFL one-to-many recipe, the one-to-one recipe gains four fronts and loses six different fronts. Against unchanged native, it gains four and loses four. It retains two of the six original QFL recoveries. Those identities remain in the protection ledger, rather than being hidden by aggregate counts. Five-pixel coordinate accuracy remains secondary and supplies no veto.

The [one-to-one case audit](evidence/one2one-r92/README.md) reproduces 160 per-image score objects exactly and reconstructs forty reference-conditioned one-to-one assignments from the verified PR165 cache. It makes no new model calls. The older 654-front reference gives 18 misses, one duplicate and 28 other extras. Both references and all changed identities are retained.

## The remaining misses are mostly score-limited

The twenty-one corrected-reference misses consist of:

- **Eighteen confidence-limited fronts:** at least one raw box reaches the fixed reference-matching IoU of 0.50, but every such box has score at or below 0.25.
- **Two geometry-limited fronts:** no raw box reaches that matching threshold.
- **One suppression loss:** an eligible above-cutoff box is removed by a higher-scoring, ineligible neighbour.

All eighteen confidence-limited fronts have a sole assigned positive whose target exceeds 0.25 and whose score is below its target. Fourteen of those assigned positives themselves reach IoU 0.50. The remaining four do not, even though another raw eligible box exists. This separates a score-learning question from a disagreement between assigned quality and ordinary box overlap.

The raw candidate matching bound is 656 of 658 fronts, but it includes extremely low-score boxes. It is an existence bound, not achieved recognition. Above the confidence cutoff the bound is 638 before suppression and 637 afterward. The official scorer reaches both bounds, so changing evaluation matching does not recover additional fronts. Every miss has at most one known annotated corner: sixteen have one and five have none. This measures annotation availability, not physical occlusion severity.

## Useful matches can also be background assignments

The favored head has a different assignment composition from the previously analysed one-to-many head:

| Final outcome | Native foreground | Native background | Total |
| --- | ---: | ---: | ---: |
| Matched prediction | 619 | 18 | 637 |
| Duplicate extra | 1 | 0 | 1 |
| Other extra | 3 | 24 | 27 |

These flags are computed using reference labels. They are diagnostic information, not a runtime flag that lets the recognition program discard background predictions.

For the fixed equal BCE/QFL mixture on native background, the direct downward score derivative becomes stronger for 23 of the 24 background other extras. It also becomes stronger for twelve of the eighteen useful background matches. Eleven of those twelve useful rows have no surviving replacement if that row alone is removed from the current fixed final pool. This deletion check identifies protection cases. It does not predict eleven new misses after training.

The earlier one-to-many observation that all useful background matches receive weaker pressure therefore does **not** transfer to this head. That is why the next notebook compares applying the same mixture in the one-to-one head alone and in both heads.

## Two concrete pairs explain the ranking problem

For `new_000009/R056`, the removed foreground output has score 0.447474, target 0.799922 and reference IoU 0.612449. A background neighbour has the higher score 0.615197 but reference IoU only 0.427015. Their mutual IoU is 0.594456, so the current suppression keeps the less useful box. Improving the ordering could address this case without another output filter. The frozen derivative direction is not evidence that later training will reverse the ordering.

For the sole duplicate, `new_000010/R033`, the assigned foreground output scores 0.260559 against target 0.769732. The current evaluation winner is a background output scoring 0.269955. Their mutual IoU is only 0.441610, below the suppression threshold. The required two accepted corner pairs are unavailable, so the existing corner-agreement rule cannot qualify this pair. Removing only the background winner makes the former duplicate the useful match. This is why every changed output must be freshly matched before assigning an error label.

## The next notebook

The [run guide](experiments.md#next-diagnostic-frozen-training-mode-batch-gradients) provides the four-cell workflow. The notebook uses the original QFL training cohort of 142 photographs and 3,999 fronts, not the later 137-photo cohort or the twenty development photographs. It selects the first qualifying mixed-empty batch and first qualifying nonempty batch from one deterministic native-loader epoch, and reuses their exact consumed tensors at the original initializer and returned QFL checkpoint.

Each of the four native TRAIN-mode forward graphs supplies three objective comparisons:

1. Existing QFL in both heads.
2. The equal background-only BCE/QFL mixture in both heads.
3. The same mixture only in the one-to-one head.

Foreground classification terms, native assignments, target normalization and box/pose terms remain fixed within each graph. Eight measured component gradients per graph support the combined objective norms through stored per-parameter Gram matrices. Direct logit derivatives are checked separately. No optimizer, scheduler, EMA or clipping step runs, and model state, buffers and random state are restored after measurement.

Native TRAIN-mode one-to-one features are detached from the shared feature extractor. This makes the third objective a focused test of the one-to-one classification parameters. Native training also clips the global gradient norm, so a later changed total norm could alter the common clipping factor even without a direct shared-feature gradient. The diagnostic records that distinction. It cannot establish that the eighteen useful development matches survive a future trained model.

## Which earlier ideas remain worth revisiting?

The [primary-source research note](research-one2one-r92.md) explains three relevant limitations. First, rank decay among same-owner positives has no secondary positive to reduce in the current one-to-one assignment: every reference already has exactly one positive. Second, all three foreground other extras retain a fixed-owner box-only quality target above 0.25. The older one-to-many nine-of-eleven target-drop result cannot be reused here. Third, the one-to-one construction does not guarantee unique outputs in this implementation and checkpoint, as the measured duplicate pair demonstrates.

Retain score-ordering and assigned-box quality as the next mechanisms to inspect. Keep box-quality target changes as a separate conditional intervention if the returned gradients motivate it. Do not combine new assignment rules, foreground targets, augmentation settings and suppression thresholds in one training run. A favorable local gradient result would justify a small paired training comparison followed by fresh matching and the full protection ledger. It would not itself establish a recognition improvement.

The thesis adds Section 7.23 and Table 25, preserving all previous table bodies, six equations, the figure and thirty-nine references. The [preparation evidence](evidence/training-batch-r92/README.md) distinguishes local algebra and source checks from the unexecuted native model calculations. All essential papers used in this investigation are accessible through their primary sources.

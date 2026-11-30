# Frozen training-batch return and fixed head-fusion results

30 November 2026, Asia/Hong_Kong.

**PR166's frozen gradient diagnostic is complete and its saved evidence passes the independent audit. Three fixed cached head-fusion recipes are also complete. None improves misses, duplicates and other extras together. Keep QFL one-to-one with existing IoU 0.50 suppression as the simple reference for the next experiment.** The narrower next hypothesis changes the background classification loss only in that head. It remains a proposed training comparison, not a prepared notebook or a trained result.

The current reference is not an unconditional winner over the one-to-many head. It has two more misses and one more duplicate, with fourteen fewer other extras. No numerical exchange rate between these errors is assumed. The live deployment model and defaults are unchanged.

## What PR166 establishes

[PR166](https://github.com/Siuuuers/dl/pull/166), at exact head `490c29a9d42ca915126baa658d0a6ad9d31ce625`, returns the published R92 notebook's four frozen TRAIN-mode graphs. Two actual augmented training batches are consumed at the original initializer and at the trained QFL snapshot. There are four forwards, 32 parameter-component gradient calls, sixteen direct-logit gradient calls and **zero optimizer updates**. No new recognition accuracy is measured.

The independent [audit and reproduction guide](evidence/training-batch-r93/README.md) checks the exact committed files, wrapped parts, inner archive, all 260 inventory entries and 100 embedded source files against their immutable source objects. It recalculates direct-logit derivatives and complete/group gradient arithmetic using NumPy. The largest absolute scalar-derivative discrepancy is approximately 2.74 × 10⁻⁹. [The complete audit](evidence/training-batch-r93/audit.json) passed.

The return contains logits, targets, native foreground/owner masks, consumed tensors and per-parameter Gram matrices. It does not contain full parameter-gradient tensors, checkpoints or before/after model states. Their native calculation and complete state restoration therefore remain producer receipts checked for consistency and against the pinned implementation. A second native forward or backward execution is not claimed.

### The treatment and the measured effect

Let `Q` be the existing exponent-two QFL elementwise term and `B` the native BCE term. Both keep the detached native quality target. The proposed candidate uses `Q` on actual assigned foreground and `0.5 × (B + Q)` on actual unassigned background in the one-to-one head. A zero quality target alone does not define background. The mask returned by the native assigner defines the intervention.

The two batches contain 95 and 103 retained targets, with four images in each. The first includes one empty image. All 198 targets receive a one-to-one foreground assignment at both snapshots. This assignment census does not mean that all fronts are successfully detected at inference.

| Snapshot | Batch | Complete QFL gradient norm | One-to-one mixture norm | Cosine with QFL | Added-gradient norm / QFL norm |
| --- | --- | ---: | ---: | ---: | ---: |
| Initializer | Mixed | 53.87577 | 53.88851 | 0.999914 | 1.31% |
| Initializer | Nonempty | 56.86970 | 56.88373 | 0.999930 | 1.18% |
| Trained QFL | Mixed | 28.08314 | 30.98143 | 0.935369 | 39.15% |
| Trained QFL | Nonempty | 28.40317 | 29.08288 | 0.974782 | 22.85% |

Within the trained snapshot's one-to-one classification component, the norm changes from **6.930 to 16.105** in the mixed batch and **2.857 to 7.510** in the nonempty batch. Its direction cosines are **0.709 and 0.293**. A fairly high complete-objective cosine can conceal a substantial classification intervention because other terms contribute to the full gradient.

The additional one-to-one term has no direct gradient through the detached shared features. Applying the mixture to both heads adds a shared-feature change, even when the two complete treated gradients are nearly parallel. This makes the one-to-one-only variant the more focused first training hypothesis. It does not establish that it will be better after training.

The initializer and trained snapshot also use different native branch weights, 0.8/0.2 and 0.1/0.9. The two selected batches differ in content and targets. These comparisons cannot isolate learning from schedule or establish a causal empty-image effect. Prospective clipping factors describe each selected graph, while actual training accumulates gradients and maintains optimizer state. They do not predict a percentage change in an actual training update.

## Completed fusion experiment

The [fixed panel](evidence/head-fusion-r93/README.md) reuses PR165's verified original-view QFL outputs. Recipes and tie rules were recorded before candidate scoring. Both heads retain the existing strict confidence cutoff above 0.25 and their existing IoU 0.50 suppression. No new images, model calls, optimizer updates or threshold search are involved.

The three comparisons separate different effects:

1. **Score-ordered union:** pool both filtered heads and apply the existing suppression rule in descending confidence order.
2. **One-to-one-priority union:** retain every one-to-one output, then add a one-to-many output only when it does not overlap any retained output above IoU 0.50.
3. **Paired box average:** form one-to-one cross-head associations by descending mutual IoU above 0.50, average paired box coordinates, retain the one-to-one score and keypoints, and add no new rows or suppression pass.

The third operation is a declared geometry-only adaptation, not standard Weighted Boxes Fusion. References and native assignment labels never choose runtime predictions. Every candidate output set is freshly matched against each reference after the intervention.

### Primary detection results

| Corrected 658-front reference | Misses | Duplicate extras | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: |
| QFL one-to-one, IoU 0.50 | 21 | 1 | 27 | 28 |
| QFL one-to-many, IoU 0.50 | 19 | 0 | 41 | 41 |
| Score-ordered union | 16 | 1 | 44 | 45 |
| One-to-one-priority union | 16 | 2 | 44 | 46 |
| Paired box average | 23 | 1 | 29 | 30 |

Duplicates are included in total extras and excluded from other extras. The unions each give five net fewer misses and seventeen more other extras. The priority union also adds one duplicate. Averaging loses two matches and produces two more other extras, with no recovery.

Under the earlier 654-front reference, the same rows give miss/duplicate/other vectors **18/1/28, 16/0/42, 13/1/45, 13/2/45 and 20/1/30**. The direction of each comparison is unchanged. The [complete matrix](evidence/head-fusion-r93/matrix.csv) also retains known-corner measurements as secondary outcomes.

### What the aggregate counts conceal

The heads share 633 matches, with six one-to-many-only and four one-to-one-only matches. The unfiltered union of the two already prepared input pools supports at most **643 matches**, leaving fifteen misses. This reference-conditioned bound identifies available support. It is not an executable policy with access to unseen annotations.

The score union gains all six one-to-many-only fronts but loses `new_000089/R043`, an original QFL recovery. Its valid one-to-one box has reference IoU 0.7788 and confidence 0.2503. A one-to-many extra with confidence 0.5587 and reference IoU 0.4579 suppresses it because their mutual IoU is 0.5143. The higher source score selects the poorer rectangle in this case. In total, 485 retained matched fronts switch their representing prediction.

The priority union empirically preserves all 637 detected fronts and gains five. It appends 23 outputs. Six appended outputs become matches and seventeen become other extras. One original matched representative becomes a duplicate, explaining why six appended matches yield only five newly detected fronts. Its blocked recovery, `new_000008/R001`, has a valid one-to-many box overlapping an already retained ineligible one-to-one box. Preserving every original row does not guarantee the optimal choice of front representation.

The paired mean loses `new_000009/R051` and `new_000056/R014`. Both pair a matched one-to-one box with a one-to-many other extra:

| Front | One-to-one reference IoU | Paired one-to-many reference IoU | Mean-box reference IoU |
| --- | ---: | ---: | ---: |
| `new_000009/R051` | 0.508241 | 0.467041 | 0.489573 |
| `new_000056/R014` | 0.556372 | 0.428392 | 0.490562 |

For the second front, a different one-to-many prediction correctly matches it with IoU 0.688951. The maximum-overlap pairing chooses the extra instead. Among all 654 pairs, the 631 with two independently matched predictions agree on reference owner, but that does not validate the remaining associations. These two failures are not evidence that averaging two independently correct detections caused a miss.

All three candidate recipes retain matches for the eighteen useful background-assigned fronts from the preceding one-to-one audit. Preservation concerns detected front identities, not necessarily their original prediction rows. The original six QFL recovery identities, every gain/loss, suppression conflict and pairing appear in the [case evidence](evidence/head-fusion-r93/summary.json).

## What to investigate next

The [primary-source research note](research-fusion-r93.md) explains WBF's score rescaling, box voting's geometry refinement, the prior Soft-NMS finding, and why shared-head scores should not be multiplied as independent probabilities. All essential papers were accessible.

The next proposed experiment is a paired **fresh QFL control versus one-to-one-only background half-mixture**, using the original 142 photographs, common initializer, seed 46, thirty epochs and unchanged native schedule, accumulation and clipping. Both heads retain QFL in the control. Only actual one-to-one background terms change in the candidate. Both arms use the same fixed output rules. A new loss and fusion are not combined in the first comparison.

The evaluation must retain per-front gains and losses, the original six QFL recoveries, eighteen useful background matches, all partial-front misses, duplicate owners and other extras. Five-pixel precision remains secondary. A candidate improves the primary vector only if misses, duplicate extras and other extras do not worsen and at least one improves. A trade-off remains a trade-off unless the user supplies an application cost preference. A promising paired result would need confirmation, rather than automatic promotion.

The research note records implementation requirements and explains why the historical R61 training entry point cannot be reused unchanged: it has a native BCE reference and ordinary one-to-many evaluation. No new training notebook is delivered in this revision. **The returned R92 notebook is complete and requires no rerun.** The next implementation can use its verified foreground-mask routing and the original cohort utilities without modifying historical experiments.

## Thesis integration

The manuscript adds Section 7.24 and Table 26 for frozen gradients, and Section 7.25 and Table 27 for fusion. The previous 27 data-table bodies remain intact, with the two appendix tables renumbered to 28 and 29. Discussion and conclusion distinguish completed mechanism evidence, completed fusion outcomes and proposed training. WBF and box-voting references extend the bibliography to 41 entries. The six equations and existing figure are preserved. The previous manuscript, bibliography and delivery validation remain in the R92 history files.

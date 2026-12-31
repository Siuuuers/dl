# R155 — A prospective orientation-mixture comparison

Updated 31 December 2026, Asia/Hong_Kong.

## Preparation status and question

R155 prepares one fresh paired comparison: the existing full orientation dose against a reduced dose that replaces half the nonzero views with zero views. Both models start from the same R144 final initializer and receive 35 complete passes over F113. The question is whether that change improves original-view recognition while preserving the previously observed benefit on the dominant tilted photograph.

The [protocol](evidence/orientation-mixture-r155/protocol.json), [six-cell notebook](../../notebooks/baomai_orientation_mixture_r155.ipynb), [preparation evidence](evidence/orientation-mixture-r155/README.md) and [independent audit](evidence/orientation-mixture-r155/independent-audit.md) describe a prospective screen. Runtime source is fixed at `b53bde3c19ea8e852b00ce0bf0dbc342376201b5`, following the R154 reference publication `a9e0d2b34b08f98227ef017943ad63028cb245d5`. Preparation is static and synthetic only. No R155 native pilot, continuation proof, training arm or recognition result has run. The protocol's qualification status does not certify those pending native gates.

## Why this contrast follows the completed evidence

[R150/R151](research-orientation-return-r151.md) found a large gain on one tilted photograph alongside regressions elsewhere. [R154](research-reference-amendment-r154.md) then added one confirmed visible front to a separate evaluation-reference edition. Replaying the unchanged saved outputs on that 911-front edition gives:

| Primary subset | Fronts | Saved zero-only arm: misses / extras | Saved full-dose arm: misses / extras |
|---|---:|---:|---:|
| Dominant photograph | 60 | 58 / 2 | 3 / 4 |
| Other 29 photographs | 851 | 36 / 64 | 45 / 113 |
| All 30 photographs | 911 | 94 / 66 | 48 / 117 |

These are historical R150 outputs replayed by R154, not R155 outcomes. The added reference changes each primary miss count by one; existing matches, extras and corner records remain unchanged.

[R153](research-score-frontier-r153.md) identified the dose contrast after finding that no scalar cutoff repaired the other-29 regression within its verified fixed policy and original 910-front reference. Its attainable aggregate improvements and its subgroup obstruction remain attached to that reference edition. R154 did not recompute the score frontier. R155 changes the training mixture at the existing inference rule; it does not select a cutoff from the earlier diagnostic.

## The exact finite schedules

There are still three unique staged views per fitting source. The six-slot schedules determine their frequency:

| Property | Fresh full-dose reference | Fresh reduced-dose candidate |
|---|---|---|
| Slots | `[-20,0,+20,-20,0,+20]` | `[-20,0,0,0,0,+20]` |
| −20° presentations | 1,318 | 659 |
| Zero-view presentations | 1,319 | 2,637 |
| +20° presentations | 1,318 | 659 |
| Total presentations | 3,955 | 3,955 |

For one-based epoch and the zero-based index in the immutable sorted F source order, both arms use `phase = (epoch - 1 + source_index % 6) % 6`. The full schedule equals R150's three-slot candidate at every source/epoch coordinate. Exactly 659 positive and 659 negative rotation slots become zero views. The remaining **2,637 presentations share their angle**, including 1,319 shared zero views and 659 at each nonzero angle.

Each source appears once per pass, including all ten empty photographs. The 339 rendered views remain private variants behind a native dataset of 113 source entries. Neither the view inventory nor the 3,955 repeated presentations is a count of independent photographs. Angle counts describe selection before horizontal flipping; the actual flip draws are retained for post-flip exposure summaries.

## Shared initialization, budget and targets

The [fixed recipe](evidence/orientation-mixture-r155/protocol.json) retains batch two, nominal accumulation size 64, seed 47, AdamW, `lr0=0.0001`, `lrf=0.1` and three warm-up passes. Each arm has 57 batches per pass, **1,995 batches and 76 optimizer updates**. The final update is at zero-based batch 1,994, leaving no pending accumulated gradient. Final-pass weights are fixed in advance; there is no best-epoch selection or extended horizon.

The R144 final native EMA supplies the same initial model weights to both arms. Optimizer, scheduler, criterion and EMA tracking start fresh. The inherited head-loss schedule restarts its one-to-many/one-to-one weighting over the new 35-pass horizon. Thus the comparison measures a bounded fine-tuning recipe, not exact continuation of R144's optimizer trajectory.

Both arms use original pixel scale on the same centered 1472-square canvas. Native random affine transformations remain disabled; photometric transforms and horizontal flipping remain paired. The canvas avoids cutting off the rotated original image, but it does not make the box target exact. Each transformed box is the conservative axis-aligned enclosure of the source rectangle, which can include material outside the true visible silhouette.

[R148](research-rotation-targets-r148.md) and [R149](research-rotation-visual-r149.md) provide mechanical and sampled visual qualification. The eight-photo visual review is not certification of every transformed F view. [Kalra et al.][rotation] motivate caution about ambiguity introduced by rotating box labels; R155 neither implements their ellipse formulation nor reproduces their uncertainty loss. Its treatment jointly changes rotated-image frequency, interpolation, spatial positions and approximate enclosure exposure.

Known endpoint coordinates transform with the view. Unknown slots remain unknown, and a horizontal flip swaps the complete endpoint records. No occluded corner is inferred. Native full-resolution checks must establish retention of every source target and known/unknown visibility slot actually consumed.

## One source split, a separate scoring reference

The immutable R144 role assignment still contains F113 and the original C30/910 reference. F membership, fitting labels and source hashes remain unchanged. Evaluation explicitly loads the separate **R154-C30-911** capsule: 30 photographs, 911 fronts, 1,659 known endpoints and 772 complete corner pairs. Its added front has two unknown corner slots, so the endpoint and complete-pair denominators do not increase.

The loader authenticates the capsule, the original reference bytes and the permitted append before any pilot or training run. The original 910-front census authenticates source staging; the 911-front census authenticates scoring. These are distinct roles, not interchangeable totals. Both new arms use the same sealed scoring edition, and neither C nor DEV contributes fitting or structural-validation inputs.

## Outcomes fixed before new execution

Both measured arms must finish before original-view C30 evaluation. Each final model receives 30 CPU FP32 forwards on the established unresized input with top/bottom padding. The same forward retains both heads and their complete numeric decoder arrays. Confidence remains 0.25, matching IoU 0.5 and point confidence 0.5; clipping, suppression and matching ownership retain their existing rules.

The **primary all-30 criterion** compares the reduced candidate with the fresh full-dose reference: candidate misses and total extras must each be no greater, with at least one strict decrease. Every photograph remains in that vector.

A **separate prospective preservation flag** requires joint improvement on the other 29 photographs, again with neither count increasing and at least one decreasing, **and** no increase in dominant-photo misses. This flag is reported separately from primary success. An improved all-30 aggregate alone does not establish preservation elsewhere, and no acceptable-loss margin is invented after the result.

The saved R150 zero-only arm provides an additional historical check: are the candidate's other-29 misses and extras each no greater than **36 / 64** on this same sealed reference? The saved full-dose output is also retained as historical context. Neither is the new paired reference, and neither establishes numerical parity across runtimes. The unreplayed R144 79/49 vector supplies no amended-reference superiority flag.

Secondary reporting includes alternate-head results, gained/lost reference identities, endpoint and complete-pair availability, continuous errors, and changes on commonly available references. Availability gains are distinguished from accuracy on that common population. Five- and ten-pixel bins remain descriptive; five pixels is neither an operational tolerance nor a promotion veto. Prediction-anchor identities are local to each model and head.

## Why train a fresh full-dose control?

Reusing the saved R150 candidate is scientifically conceivable because the proposed full schedule is coordinate-identical. Such reuse would require an explicit provenance bridge: authenticated initialization, source/target bytes, actual nuisance sequence, compatible numerical training conditions and the same scoring reference. Re-exporting old weights could align inference conditions without establishing training-runtime equivalence.

The old trace also records the final image tensor for a whole batch, rather than each image. Mixed batches therefore need further evidence to establish final-input equality for their shared slots. A fresh pair supports that check directly under one source contract and recorded runtime. It preserves the established gates without treating an old execution identity as new evidence. The extra full-dose run is preferred for that controlled contrast; a third zero-only training arm is unnecessary.

## Pending execution and interpretation

The runner checks realized nuisance draws and RNG progression. At every shared-angle slot it additionally requires identical final per-image inputs and label descriptors. Synthetic fixtures and source inspection test those requirements; the 2,637 native shared presentations do not yet exist.

Each arm still needs a CPU320 pilot, a full-resolution GPU pilot and independent-process continuation proofs from passes one and three against a four-pass prefix under the 35-pass horizon. A100 is preferred; L4 is accepted only if the actual fixed-batch gate passes. Verified FP32 epoch states preserve model, EMA, optimizer, gradients, accumulation, loader, criterion and RNG state. Changed execution identities stop continuation and preserve evidence.

A fresh execution plans 70 measured full-resolution passes plus 14 GPU gate pass equivalents and two CPU320 pilots. Those are planned costs, not completed work. Failed attempts and retries add physical work and remain in the ledger.

The private **38,302-byte** `cassette-evaluation-reference-r154.zip` is saved in Library. Automatic approval review blocked its transfer to Drive; that transfer remains pending explicit user authorization. The notebook and source are prepared, while this private-input handoff and all native execution remain pending.

This is one seed and one prospectively fixed ratio on reused related-footage development data. [Cawley and Talbot][selection] explain why selection on finite evaluation data can overfit; fixing a follow-up protocol does not make previously consulted C30 independent. The study cannot establish an optimal ratio, broad generalization or the causal contribution of zero-view exposure alone. No model is adopted, no inference output group changes, and no further arm, ratio, threshold or horizon follows automatically from its outcome.

[rotation]: https://arxiv.org/abs/2109.13488
[selection]: https://www.jmlr.org/papers/v11/cawley10a.html

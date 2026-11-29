# Prepared current-checkpoint score diagnostic

29 November 2026, Asia/Hong_Kong.

**Current status:** the later saved Word report records this diagnostic as completed, with 628 frozen image calls and no optimizer update. Its Section 7.18 has been recovered into [the manuscript source](report.md). The final raw return and independent replay files are absent from the published tree. The [recovery note](research-next-step-r86.md#recovered-progress-and-evidence-status) distinguishes manuscript findings from independently available numerical evidence.

The remaining sections preserve the original preparation protocol. The [four-cell CPU notebook](../../notebooks/baomai_classification_gradients_r84.ipynb) records native supervision and fixed classification derivatives for four checkpoints. It runs no training and adds no inference component. Its published executable source is pinned.

## Why this is the next bounded measurement

The recorded current proposal-stage trace finds 44 confidence-stage losses among 65 missed-front/checkpoint observations. The committed [selectors](evidence/classification-gradients-r84/selectors.json) retain those cases, and their counts reconcile with archived predictions. The final raw trace and its independent-validation file were not recovered. These are repeated observations on the same twenty development photographs, not 65 distinct captures or independent failures. Geometry, suppression and confidence remain separate mechanisms.

The [older cached weighting replay](research-classification-gradients-r83.md) uses a different checkpoint. It shows that varifocal-style weighting can preserve more positive logit pressure than QFL while weakening score reduction at existing unmatched outputs. That trade-off does not select another training objective. Current native logits, ownership and targets are the missing evidence.

## Exact fixed scope

| Item | Prespecified value |
| --- | --- |
| Checkpoints | Seeds 46 and 47, native-decay and constant-one-to-many schedules |
| Training per checkpoint | 137 original photographs, 3,784 fronts, 13 empty photographs |
| Development per checkpoint | 20 original photographs, 658 fronts, 3 empty photographs |
| Model calls | 4 × 157 = 628, with both raw branches returned by each call |
| Branch/image records | 1,256 |
| Reference/branch records | 35,536 |
| Input | Original pixels, full image, native 736 × 1280 letterboxed tensor |
| Model mode | Unfused evaluation, CPU FP32, frozen parameters, no augmentation |
| Optimizer updates | 0 |
| Objectives | Native BCE, existing QFL exponent 2, varifocal-style alpha 0.75 / gamma 2 |

The exact coefficients, masks, derivatives, normalization and source bindings are in the [protocol](evidence/classification-gradients-r84/protocol.json). The objective calculation imports the already verified R83 functions. The native assignment measurement imports the R74 observer instead of reimplementing the assigner.

Targets and assignment are detached. For every objective, retain the original native target sum and classification gain. Differentiate the probability-dependent QFL and negative varifocal weights. Audit actual foreground assignment independently from the condition that a target is positive. Preserve zero/one/two-known-corner groups, above/below-target directions, per-image and per-target results, all unassigned anchors, and empty images. Keep both branches separate and record branch-schedule multipliers as context.

## Development cases and numerical continuity

The [fixed selectors](evidence/classification-gradients-r84/selectors.json) bind to final R82 source `1c186ac100ea43c9d0b1c758df2659d670c1b653` and its independently verified compact archive. They contain 315 available roles: 112 missed-front candidate roles and all 203 unmatched outputs. Eighteen highest-eligible-score roles are explicitly unavailable because their reference has no eligible decoded box.

Exact original-image, input-tensor and anchor identities are required. An unfused assignment snapshot can differ numerically from the fused inference trace. The diagnostic records box, score and corner differences and whether confidence or reference-overlap status changes. Both sides of the coordinate comparison use the same original-image clipping. Raw unfused coordinates remain stored separately. It does not silently transfer a fused failure stage to a changed candidate.

For an unmatched output, its descriptive reference is determined from the frozen R82 box solely for explanation. The actual native owner and target remain the supervision used in every loss calculation. Development targets reconstructed from development labels are a diagnostic snapshot, not historical training signals.

## Notebook use and interpretation

Run all four code cells in order. The first verifies immutable published source. The second checks runtime, synthetic assignment/empty-image fixtures, analytic/autograd derivatives, source hashes, images, labels and checkpoint bytes without image inference. The third performs the 628 frozen forwards and the cached calculations. The fourth replays and packages the results without another model call.

Keep the compact result ZIP and all four external assignment NPZ files. The raw numeric caches may occupy a few hundred megabytes. No model weights are included in the returned diagnostic files. Existing changed source or partial outputs are preserved and require a fresh run directory.

## Pre-execution implementation review

The recovered authoring version compared unbounded unfused corner coordinates with clipped R82 corner coordinates. This could report clipping as numerical drift. The correction applies the same inverse-letterbox mapping and image clipping to both values, and checks the boundary behavior in a zero-forward fixture. It does not change selected cases, thresholds, objectives, model outputs or the 628-forward scope.

Replay verification also now requires exact native FP32 classification numerators, target-sum denominators and probabilities from the stored logits. It checks every expected image/branch record, fixed case ownership, and replayed coordinate differences. The mathematical objective comparison still uses the predeclared FP64 derivatives. These implementation corrections precede all R84 model calls and are recorded in the [pre-execution review](evidence/classification-gradients-r84/preexecution-review.json).

At the time of preparation, the full run had not executed. The later manuscript reports the completed diagnostic, as recorded in the current-status note above. Preparation and synthetic checks themselves are not recognition results. A large sum of negative logit derivatives does not demonstrate cancellation in neural-network parameter gradients. Useful current targets and relative weighting motivate the separately prepared classification-strength comparison, while wrong-owner or wrong-direction cases remain relevant. No loss is selected automatically.

## Expected practical cost

The older 157-image R74 snapshot recorded 103.56 seconds for its frozen pass on two CPU threads, including 68.42 seconds of image forwards. Multiplying that observed workload by four gives about 6.9 minutes on a comparable CPU before additional staging and serialization. This is an estimate, not a measured R84 runtime. The notebook records actual time and actual forward counts.

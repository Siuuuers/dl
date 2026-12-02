# R111 mechanism static scientific review

**Result: passed, with no execution blocker.** A separate reviewing agent inspected the frozen runner, exact native loss/assigner/head sources, executed QFL wrapper, cohort and protocol before model execution. No model, derivative or full-scorer call was made by this review.

## Binding

- Runner: `8908a5fcbd401a70b313c112ec3c78216cd6b887d57d5252b3230f17d0ce89bc`
- Protocol: `eb6cee51855b47d3ebf4400f1cb5b77ffa7c95dd8a41856aa0a3eccd4f41c6d9`
- Cohort: `da2315128b1197bfbb7e3817d80ec55e0ff803b5211f63b004513cc56c6b5fd4`
- Freeze: `869d91731863e03d782cb12c5e209964b2dda26b9020a59042afb1aa9b4be633`

## Reviewed properties

### Native objective

Pinned native PoseLoss26 maps classification to loss[3], multiplies by class gain 0.5 and batch size 1; final E2ELoss schedule at updates=199/epochs=200 supplies one-to-one coefficient 0.9. The measured objective declares these values and is a fresh per-image diagnostic.

### Qfl and target

Executed R104 quality_focal_r61.quality_focal_terms supplies BCE(z,q)*(sigmoid(z)-q)^2. Native assignment is no_grad and receives detached predictions; its unchanged target-score sum is clamped below at 1. The analytic derivative delta*(delta^2+2*p*(1-p)*BCE) times the shared scale is correct for fixed q.

### Label transform

Original-image boxes and visible keypoints are transformed into the exact 8-pixel-padded tensor frame. Visibility flags are unchanged. Native PoseTaskAlignedAssigner masks unknown keypoints and falls back to box overlap if none are visible.

### Partition

Target foreground, other foreground, background geometrically owned by target, background owned by another reference, and remaining background partition every single-class anchor. Native foreground ownership and geometric ownership are separate. Greatest-IoU ties use the first row, which is the stable R ID order.

### Native gradient and closure

Five component gradients are separately differentiated for each of 28 unique reference groups and checked against the single native classifier gradient computed for the same image. Individual scalar derivatives, native owners, gradient closure envelopes, and FP64 projection bounds are retained.

### Inference correspondence

Before gradients, exact original image/input hashes and saved 19320-anchor coordinate/probability tolerances are checked. All score-gate identities and selected-probe IoU/top300 memberships must agree. This is bounded CPU/GPU correspondence, not bitwise identity or a reconstructed recognition evaluation.

### Classifier graph and state

Only the 42 one-to-one classifier parameter tensors require gradients. All modules use inference statistics, feature inputs and the other branch retain no graph, and parameter gradient fields stay empty. Finally restores parameters, all named buffers including nonpersistent buffers, modes, flags, RNG and head caches; explicit comparisons guard restoration.

### Prospective suppression pairs

The two added competitor anchors are bound to saved suppression evidence and fixed before model execution: new_000009/R057 A10328 versus A10168, and new_000086/R057 A12383 versus A12384. Each pair reuses the same reference component group, reports native ownership/individual requests for both probes, and computes -(J_eligible-J_competitor) dot G. This concerns first-order logit ranking, not a finite ranking reversal or detection recovery.

### Budget and failure

32 retained probes include one without eligible dense geometry, so 31 Jacobians are measured. 9 images yield 9 shared forwards, 9 native parameter gradients and 9 direct-logit gradients; 28 reference groups yield 140 component gradients. Counters increment before attempted derivative calls, existing execution is protected, tolerances are not relaxed, and the 300-second inter-image guard is explicit.

### Controls and limits

All 8 complete controls whose selection subject has an eligible anchor are on another classifier level. The ninth has an undefined level match because the subject has no eligible geometry. They are descriptive controls, not evidence of within-level partial-versus-complete causation. Per-level support/projections should accompany interpretation.

## Interpretation boundary

This is a fresh diagnostic loss on current development labels, evaluated with inference statistics at one fixed model state. It does not reconstruct historical accumulated training updates or AdamW response. A positive selected-logit or paired-margin direction cannot establish recovered recognition. Runtime parity, numerical closure and saved-vector review remain required.

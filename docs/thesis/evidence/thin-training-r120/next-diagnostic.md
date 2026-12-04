# R120 next decision: stop this assignment escalation

**Keep the current assignment rule, beta-2 QFL, model and output thresholds. Do not launch CIoU-only training or another model diagnostic merely to extend this sequence.** R120 closes the specific thin-source coverage gap that remained after R116. It supplies no assignment-eligibility recovery on the prescribed eight surviving thin fronts and no learned-score or recognition evidence. This is a bounded stopping decision for the tested intervention, not a claim that thin fronts or ranking cannot be improved. [R120 summary](summary.json), [fixed R117 interpretation rules](../recording-validation-r117/thin-protocol/protocol.json).

This note was prepared after the successful R120 producer execution. It proposes no new model, criterion, assignment, gradient or optimizer call. The separate [carry-forward audit](assignment-carryforward.md) resolves the unchanged Image 8 and Image 58 evidence using existing arrays and complete reference-file byte identity.

## What the thin study resolves

All eight primary thin targets already receive native positives at box IoU at least 0.50 in each checkpoint. The candidate changes one thin anchor; the reference changes none. Candidate `new_000020/train-line15` changes A430 to A589: IoU 0.736571 to 0.789746, q 0.860981 to 0.789482, and the selected anchor's existing score 0.302792 to 0.166252. This is a preference for a different, somewhat better existing box. No raw score is updated, and no missing assignment becomes eligible. [All eight rows for both roles](summary.json).

Across the entire prescribed cohort, every one of 907 targets per role has an assigned box above 0.50 under both conditions. Candidate changes ten one-known anchors and reference seven, all toward higher IoU, without an eligibility gain or loss. The 26 zero-known and 769 two-known targets retain their owners and q values. The one2many branch retains exactly equal captured arrays and losses. These controls establish the actual local scope of the intervention; they do not establish that its training trajectory would be harmless. [Results and state checks](results.json).

The candidate's eight thin mean q values decrease from 0.881157 to 0.788619; reference decreases from 0.882468 to 0.783639. Candidate thin selected anchors with existing p>0.25 change from six to five; reference stays at five. These counts change only through anchor selection. They are not final recall measurements, and the lower count is not an observed trained regression. The native candidate's two below-gate thin selected anchors already have useful box geometry and q above their p. Replacing their quality formula does not supply missing raw geometry or evidence that their learned scores will increase. [Summary](summary.json).

## Keep three quantities separate

| Question | What R120 measures | What it does not establish |
|---|---|---|
| Which prediction receives positive ownership? | Native and alternative foreground, owners, selected anchors and IoUs, with all competitors present. | A changed prediction after training or a recovered final detection. |
| What q and shared normalization would the current loss use? | Actual target vectors, per-batch Torch sums, native component losses and exact final branch aggregation. | A pure geometry change, a uniform increase in foreground learning, or an unchanged contribution for other groups. |
| Does the useful prediction outrank its competitor? | Existing p at unchanged anchors and the separately retained development ranking cases. | The shared-parameter update, AdamW response, future logits, or final missed/extras counts. |

Changing pair quality affects selection and q together. Changed q alters the batch-wide classification and box denominator even where ownership is unchanged; pose and RLE use their own native masks and normalization. A lower loss with a lower target is not, by itself, better prediction. Conversely, an isolated target above a score does not guarantee a positive combined model update. [R120 retained arrays](array-manifest.json), [R116 normalization discussion](../training-assignment-r116/README.md), [R108 classifier decomposition](../prior-methods-r108/classifier-note.md).

If a future manuscript needs to attribute a classification scalar difference, the existing arrays suffice: with fixed logits, let F denote the unnormalized QFL numerator and D=max(sum(q),1). The exact arithmetic decomposition is

\[
F_A/D_A-F_N/D_N=(F_A-F_N)/D_N+F_A(1/D_A-1/D_N).
\]

Multiply by the unchanged class, batch and branch gains. The first term still combines ownership changes with target-amplitude changes; the second isolates the chosen denominator change. This is accounting, not a new training method or a measure of learned score ranking. It does not justify an additional model execution, and no such extra calculation is required for the present stopping decision.

## Earlier studies that should not be repeated by default

| Completed work | Relevant finding | Consequence now |
|---|---|---|
| [R108 classifier balance](../prior-methods-r108/classifier-note.md) | Factor-2 partial-foreground weighting rescues none of the selected direction signs; all six selected partial probes already move upward. Equal-norm complete/background tradeoffs remain. | Do not propose generic partial upweighting as an untested remedy. |
| [R111 current-case derivatives](../annotation-clarifications-r111/mechanism/mechanism-findings.md) | Eight of ten geometry-eligible missed probes have upward combined directions; both eligible-minus-suppressor margins improve locally. These are not finite ranking or recognition changes. | Another isolated QFL sign audit would not close the learning gap. |
| [R112 stored versus batch statistics](../../research-normalization-r112.md) | Four selected miss scores rise and six fall; a detected control crosses below the gate and two misses lose geometric eligibility. | The previously prospective R111 normalization contrast has already been executed. New checkpoint weights alone do not select a repeat. |
| [R115 development assignment](../model-diagnostics-r115/assignment/README.md) | Some selected extents improve, many q targets decrease, and the observed surviving competitor is not simply rewarded with a larger q. | Preserve its per-image evidence where byte identity permits; do not repeat the whole assignment study or silently apply historical aggregate claims to amended labels. |
| [R116 actual TRAIN assignment](../training-assignment-r116/README.md) | One switch per checkpoint among nineteen one-known targets, with all nineteen already geometrically eligible; shared normalization changes. | R120 now covers its absent thin-source regime. Another convenience cohort would not answer a newly identified question. |
| [R100 actual optimizer observations](../../research-r98-return-r100.md) | Nine of sixteen positive own-logit requests accompany a decrease after the observed actual optimizer update at fixed classifier features. | Positive pointwise requests and ordinary-gradient projections are insufficient evidence about a real optimizer trajectory. |

The checkpoints, references and input modes differ across those studies. Their numbers are not pooled into a single population estimate. They establish which methodological questions are already answered and which measurement distinctions must be retained.

## The current named ranking evidence remains usable

The [carry-forward audit](assignment-carryforward.json) checks all 57 competing references in Images 8 and 58, both prior roles and both prior conditions, against the exact original raw-prediction archive. All 228 assignment records remain applicable to those unchanged R116 image labels. It also verifies the five named R119 proposals' scores, boxes and keypoints. This makes a new assignment replay for those two images unnecessary.

For Image 58 R020, useful A9687 already has q=0.505247 at p=0.168612. Higher-score suppressor A9527 has q=0 at p=0.238139. R020 has zero known corners, and its pair qualities, owner and q do not change under the exactly-one-known treatment. Its shared image normalizer changes only because other targets change. For Image 8 R001, the native positive is the low-score, better-fitting A238; both the useful A239 and stronger incorrect A14759 are background assignments. [Named assignment values and limits](assignment-carryforward.md).

These observations leave an unresolved question about how current training and representation produce useful relative scores. They do not select a new rank loss, broad background multiplier, suppression rule or architecture. The current criterion's hypothetical assignment on a development image is not a record of what its historical augmented TRAIN batches requested.

## What would justify reopening model experimentation

A further experiment should begin with a distinct, written learning hypothesis and one observable that separates it from the completed work. For example, a proposed rank-aware treatment would need a TRAIN-defined method of identifying same-front competitors, explicit handling of zero-known fronts, and a prospective comparison that measures both actual score margins and changed geometry while retaining neighboring-front and extra controls. Development GT-conditioned ownership cannot become an inference filter, and a one-known gate cannot be described as covering Image 58's zero-known front. No such treatment has been selected by R120.

If a specific treatment is later selected, use a paired control and declare optimizer state, consumed batches, stopping budget, all recognition outcomes and reference provenance before execution. A fixed-state classifier perturbation would answer only a local classifier question; a newly initialized optimizer is not a replay of historical AdamW. These conditions describe what new evidence would be needed, not a request to run another unchanged 200-epoch notebook.

For the present result, the smallest justified action is to publish the successful bounded diagnostic, its limited geometric preference and its negative eligibility result, then keep the simpler existing pipeline. No new GPU notebook is needed to finish or substantiate this decision.

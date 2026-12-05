# Bounded follow-up from the saved seed-47 evaluation

6 December 2026, Asia/Hong_Kong.

## The forty-forward evaluation is complete

PR203 now contains the descriptive report and aggregate JSON. Do not rerun the models or recover the original training artifacts again for this follow-up. Keep the failed training-pairing status, unchanged output rules and private raw evidence.

The primary candidate has four more misses and one more total extra than its reference. Two losses are complete-corner fronts, `new_000007/R050` and `new_000059/R009`, while the same candidate's one-to-many head detects all 583 complete fronts. That new observation justifies one small saved-array inspection.

## Optional zero-forward case inspection

Use the exact private arrays identified in `r121-seed47-descriptive-summary.json`. Verify their hashes before reading. The source R116 reference and existing mapping/suppression/matcher remain fixed. Retain every competing reference and proposal when computing each selected case's disposition.

For both named fronts, both checkpoints and both heads, return:

1. Best dense box IoU and the highest score among boxes with reference IoU at least 0.50, or an explicit absence if none qualifies. Include anchor identity, mapped box and keypoint/visibility records.
2. Whether each relevant proposal reaches the native pool, exceeds the strict 0.25 gate, survives clipping with positive area, survives the existing suppression and becomes the final matched output.
3. For a suppressed relevant proposal, retain its suppressor identity, both scores, mutual prediction IoU and each prediction's IoU with the named reference. Do not infer physical ownership from maximum overlap.
4. The first failed stage according to the actual unchanged pipeline. Include the final output/match identity for the branch where the front is detected.

These eight case/head/checkpoint records are selected because of the published return, not before training. Label them post-hoc diagnostics. They cannot prove why historical learning produced the outcome. Do not substitute the seed-46 failure-stage profile, combine heads into a new detector, lower thresholds or add a deskew transform.

From the same saved detailed matching records, report common-endpoint comparisons separately for each head. Intersect the exact reference/slot identities available in both models, give that denominator, compute each model's median/p95/mean on that identical set, and retain availability gains/losses and the fixed 583 complete-pair outcomes. R116 is primary. Any R111 sensitivity uses the same predictions. This completes an interpretation gap in the public summary, not a new recognition experiment.

Return a compact JSON and explanation with the actual extraction/scorer source hash, input evidence hashes and zero-forward/update counts. Raw arrays, weights and images can stay private. If those retained arrays are unavailable, report the missing input and stop this optional inspection without rerunning training or inference.

## Training remains a separate decision

The [R125 rotation design](../training-recovery-return-r125/rotation-ablation-design.json) remains the first proposed new training setting comparison. It changes added rotation from degrees 5 to 0, keeps corrected labels in both arms and leaves inference unchanged. Source-image tilt remains present. The R126 angle census is descriptive and does not choose a new range.

This design has no validated new runner/notebook yet. If implemented, preserve the fixed initializer, seed, 200-epoch schedule, final-checkpoint rule and non-rotation transformation controls. Validate GPU restoration if that execution path will be used. A clean original-versus-corrected label repetition answers a different question and must not be combined with the rotation treatment.

The optional saved-array inspection above is not a prerequisite for that training comparison. No automatic training, new seed, threshold search, head switch or promotion follows from this handoff.

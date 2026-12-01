# Prospective supplied-versus-generic initialization comparison

**Status: proposed design, not a runnable or runtime-validated training experiment.** No new model has been constructed or trained. The completed R103 work is the source/data-lineage audit and the saved-output target-padding probe. This document fixes the scientific question and identifies the remaining construction and schedule decisions explicitly.

## Question and arms

Does a fresh adaptation from generic COCO pose weights improve the current cassette recognition recipe relative to a fresh adaptation from the supplied cassette checkpoint, with the final architecture, training supervision and evaluation task fixed?

| Arm | Initialization policy | Required source identity |
| --- | --- | --- |
| A, supplied control | Load the supplied cassette epoch-173 model, start fresh optimizer/scheduler/EMA state | SHA-256 `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e` |
| B, generic candidate | Rebuild the same final cassette architecture and transfer compatible generic pose tensors, initializing unmatched tensors under the recorded seed | Declared original SHA-256 `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646`, subject to byte verification |

The pinned source supports the official route <https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt>. Its currently served weight bytes have not been verified in R103. If they differ from the declared original hash, stop the original-initializer claim and record the actual source as a different candidate. Do not weaken the hash guard or silently substitute a model scale.

This is an **initialization-policy comparison**, including compatible-head transfer differences. It is not a backbone-only causal study. A random-weight arm would test a distinct hypothesis and needs a separately declared schedule. Neither A nor B is random training from scratch.

## Fixed task and supervision

- Final model: the repository's scale-s YOLO26 Pose26 target architecture, one `cassette_front` class, `kpt_shape=[2,3]`, RGB, existing one-to-one and one-to-many branches.
- Training: the verified reviewed 142-photo, 3999-front cohort bound by returned R98 staging SHA-256 `e99320d759cebea32d7be25b5efe07fb3b4c9b91012dbbec72cc10272d00f959`. Its 137 shared label hashes equal the frozen reviewed-137 manifest. Use original source images and the exact effective reviewed labels.
- Meaning: visible-front box, actual locatable lower corners, unavailable corners encoded as `0 0 0`. No rack padding, inferred hidden corners, deleted partial fronts or new crop pipeline.
- Development evaluation: frozen R102, 20 photographs, 658 fronts, 1224 known corners and 583 complete pairs. Do not put these development images into training or treat them as independent final-test scenes.
- Objective: identical beta-two QFL policy and native branch/regression objectives in both arms. No simultaneous background-exponent or classification-strength intervention.
- Inference: common pinned runtime, full-image size and precision, score strictly above 0.25, existing one-to-one output recipe and post-clipping NMS IoU 0.50. Match at box IoU at least 0.50 using the established whole-image assignment.
- Corner evaluation: predicted point confidence at least 0.50, with 5- and 10-pixel errors measured in original-image coordinates. Missed fronts and unusable predicted pairs remain in the denominator of all 583 complete reference pairs. Do not report success only among matched or usable pairs.

## Construction receipt before a full run

Use the pinned Ultralytics 8.4.182 implementation. The [lineage audit](training-lineage.md) verifies its native source and explains the 17-human-keypoint to two-cassette-corner rebuild. The generic source and rebuilt target require different shape checks. List every transferred tensor and every newly initialized tensor, including parameters and buffers. Record the final module/shape signature and both initial-state hashes. Different initial-state hashes are expected here.

Seed model construction before any unmatched target tensors are created. Keep the data-generator/augmentation stream independent of how many random values each initializer consumes. Preserve sample order and verify consumed augmented-tensor hashes throughout the pair. Equal integer seeds alone are insufficient evidence of paired inputs.

Adapt the R94 staging, loader, training receipt, artifact packaging and evaluator components under a new explicit initializer contract. Do not bypass its current epoch-173 and equal-initial-state assertions. The R98 optimizer observer is unnecessary for this question. Before full training, verify actual model construction, target shape, class semantics, trainable tensors, finite loss/gradient and one finite optimizer update in each arm on the same consumed training batch. Reset from the verified source states before the measured experiment.

These checks are still prospective. R103's audit environment has neither Torch nor Ultralytics installed, and did not materialize both model files or validate a new training runner.

## Budget and checkpoint rule still to declare

Choose the estimand explicitly before training: equal target-training budget, or performance under a longer convergence-oriented recipe. The current 30-epoch fine-tuning schedule gives only 80 optimizer updates on 142 photos, with 1080 batches and 4260 presentations. It may be retained only if the claim is explicitly limited to that short budget. It must not be presented as a scratch or generic-initialization convergence test.

Before publishing a runnable experiment, record a numerical learning-rate/optimizer schedule, accumulation policy, warmup, actual expected updates, image presentations, epochs, seed and resource limit. Use the same declared schedule within the initial pair, and a fixed terminal checkpoint rule. If further schedules are planned, declare them before inspecting recognition results. If each arm is tuned separately, report comparable search budgets and describe the comparison as tuned recipes.

Use the native supplied-664 validation monitor only with that identity stated. Do not select a new best epoch from the repeatedly inspected R102 recognition outcomes. A newly assigned validation split of photographs already seen by the supplied initializer is not an untouched test. Independent generalization requires capture groups outside the entire inherited cassette-training history.

## Analysis and decision

Report misses, duplicate extras and other extras together, with matched identities, gained/lost fronts, empty-scene outputs, partial-front strata and 5/10-pixel corner outcomes. Report actual updates, runtime, memory and source/initial/terminal hashes. Separate current target-training compute from inherited pretraining and cassette adaptation.

A promising first pair is exploratory. Repeat it with a second paired seed before calling the direction stable. A gain in one error type with deterioration in another remains a trade-off, with no invented exchange rate. Retain unfavorable outcomes. Keep the current inference default until measured evidence supports a concrete change.

No expected accuracy, sufficient epoch count, winning initializer or universal data-size threshold is asserted by this protocol.

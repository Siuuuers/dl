# Next bounded diagnostic: stored versus batch normalization statistics

3 December 2026, Asia/Hong_Kong. **Prospective design only. No additional model call, normalization treatment, notebook validation or trained result is claimed.** The completed R111 study remains exactly nine inference-statistics graphs.

## Question and why it follows

The current classifier direction is upward at eight of ten eligible missed candidates, and the relative ranking direction improves in both suppression pairs. These measurements cannot explain why the historical model retained its current errors. Stored normalization statistics, native batch statistics, feature evolution and optimizer history are different possible routes. The final EMA does not retain historical optimizer state. A mode-only diagnostic is a small next step that can test one route without a long new trajectory.

## Proposed bounded comparison

1. Keep the exact R104 supplied checkpoint, R111 reference, original source pixels and all 32 cohort rows (31 measured anchors plus the no-eligible-geometry case). Keep the two suppression pairs and duplicate identities fixed. Do not select probes after observing a mode response.
2. Declare image-batch membership before execution. One simple reproducible option is the existing nine source images in stable order, grouped as four, four and one. Record that the last batch and the chosen compositions differ; these are not historical training minibatches and do not reproduce its augmentation.
3. Evaluate each declared batch with stored BatchNorm statistics first. Require correspondence with the saved inference arrays under bounds fixed before execution, including relevant eligibility and selection identities. A new batch dimension can alter floating-point arithmetic; it does not permit changing tolerances after a failed gate.
4. At identical parameters and inputs, switch only BatchNorm layers to batch-statistics behavior, leaving other evaluation behavior fixed. Save and restore all persistent/nonpersistent buffers, modes, caches and RNG. Decode the same anchors and record logits, box extents, corner predictions, both suppression logit margins and the duplicate pair. This isolates one declared normalization-mode contrast, not every difference between native TRAIN and inference.
5. Keep predictions and reference identities from the original inference as the accepted recognition result. Report any geometry-eligibility or ownership changes separately. Do not call favorable batch-statistics outputs a deployed accuracy gain. If assignment targets are recomputed, label that as a separate native-assignment comparison; a later derivative comparison with frozen targets would answer another question.

A concrete executable protocol would bind the source files, final batch tensors, tolerances, restoration checks and exact budget before any new call. For the proposed three batches, one stored-statistics and one batch-statistics pass per batch would mean six forwards and no optimizer update. This document is not that executable freeze and does not promise a runtime until the implementation is reviewed.

## Interpretation and decision

A repeatable mode-related score or ranking change would establish local sensitivity to the declared batch statistics. It would justify investigating normalization calibration using TRAIN data before a new loss or architecture, while preserving a genuine evaluation distinction. A negligible or inconsistent response would lower the priority of that explanation and direct attention to feature changes during real training or concrete supervision differences. Neither outcome alone proves a historical cause.

Do not infer a visibility effect from the present complete-control contrast: all nine complete controls use classifier level 1, while nine of ten eligible miss probes use level 0. Keep the measured parameter-support distinction explicit.

## Separate TRAIN-label decision

The user-marked R111 photographs are validation-only in R104. Review the previously recorded actual-TRAIN ownership questions, new_000041/R009 and new_000114/R007, under the same visible-front definition, and retain unresolved physical questions. If a versioned consumed-TRAIN release actually changes, a paired labels-only training comparison becomes meaningful. This does not move the repeatedly inspected R111 images into TRAIN or turn them into an independent test.

No new GPU notebook or 200-epoch run is required to use today's completed R111 results. Future training must declare the treatment, paired control, epochs, actual update count, anticipated per-arm duration and total cost before execution.

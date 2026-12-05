# R125: successful CPU continuation and the next useful recognition experiment

6 December 2026, Asia/Hong_Kong.

## Decision

The new [PR203 receipt](evidence/training-recovery-r124/R124-epoch2-receipt.md) reports a successful actual-model CPU continuation comparison after the seed-marker repair. It is evidence that the repaired helper preserves this short training trajectory in the recorded runtime. It contains no recognition evaluation, so it cannot show that the label treatment failed to improve detection. The existing verified seed-46 result remains **10 misses / 0 duplicate extras / 15 other extras**.

Do not automatically repeat both 200-epoch arms merely to investigate this now-supported repair. First obtain a separately identified descriptive evaluation of the already completed seed-47 final checkpoints, if those exact files remain in the private recovery environment. This requires **40 image forwards and zero training updates**. It extracts the missing recognition information without claiming that the old failed input pairing has been repaired retrospectively.

For a genuinely new training treatment, prioritize the previously motivated but unexecuted **rotation-range comparison, degrees 5 versus 0**, using corrected labels in both arms and the existing model, loss and inference. The historical user clarification says the rack stays nearly level. That supports this bounded hypothesis, although it does not guarantee zero roll or establish a numeric operating range. Wider required roll coverage would change this choice. A clean second label pair remains a separate option when confirmation of that specific treatment is the scientific priority.

The [execution handoff](evidence/training-recovery-return-r125/next-run.md) separates these questions. No new model inference, training, notebook execution or live-default change occurred in this analysis. The source-bound R100 Word manuscript is unchanged.

## 1. What the new return establishes

The public return at commit `385d5565cf814e620127f9784a79b63a89368971` adds a Markdown receipt and a 7,472-byte ZIP. The ZIP SHA-256 is `708e0cbe14a9f9286c7abdf69075a12056b2c4d130fa2058877ec6c54867057d`. It contains the receipt, aggregate comparison JSON, the repair diff and a supplemental native-wrapper control. The [public receipt audit](evidence/training-recovery-return-r125/public-audit/README.md) checks the exact public bytes and their internal agreement.

The underlying traces, per-phase numerical state digests, checkpoint and complete execution harness remain private. Therefore the actual-model equalities below are producer-recorded findings, not independently rerun training in this workspace. The public consistency audit and source-diff inspection are independently completed here.

| Recorded observation | Interpretation |
| --- | --- |
| 72 matching consumed-input records | 36 common first-epoch records and 36 independently processed second-epoch comparisons. They are not 72 independent continuation tests. |
| No first-call reseeding on uninterrupted or repaired continuation | The native wrapper did not overwrite restored augmentation streams at the tested boundary. |
| Exact original-dtype state equality at all 11 recorded phases | Parameters, buffers, pending gradients, optimizer, criterion, scheduler, EMA, generator positions and sharing relationships agree at the observed checkpoints. |
| Epoch-2 optimizer indices 41, 49, 58, 68 on both paths | Actual reported update cadence agrees with the configured 200-epoch recipe. |
| 498 non-None pending-gradient tensors at the epoch-1 boundary | The saved boundary includes accumulated gradients, rather than only model weights. |
| 108 training batches in the comparison | One common epoch of 36 batches plus two independently executed second epochs of 36 batches each. |
| A separate initial instrumentation attempt processed 36 batches | The known total training work is 144 batches, including that attempt, excluding setup and validation. |

The common checkpoint was captured in `on_fit_epoch_end` after first-epoch validation and native saving. The repaired branch restored it in a fresh process. The recipe retained 200 configured epochs, seed 47, the original reference labels, the supplied epoch-173 initializer, image size 1280, batch 4, workers 0 and FP32. Stopping after epoch 2 preserved the schedule that the short test was intended to exercise.

The runtime was CPU, with Torch 2.10.0+cpu, Ultralytics 8.4.182, Albumentations 2.0.8, albucore 0.0.24, NumPy 2.4.6 and OpenCV 5.0.0. CUDA was not exercised. The aggregate JSON's equal CUDA placeholder is not a GPU continuity result. The Markdown correctly marks CUDA as not applicable. PyTorch explicitly limits reproducibility claims across platforms and releases [1]. A future GPU continuation gate must compare uninterrupted and restored execution on the same recorded GPU runtime, not demand that GPU tensors equal these CPU tensors.

### The negative control has an informative limit

A separate one-image native-wrapper control reports one first-call reseed with the legacy helper and none with the repaired helper. Its legacy generator positions differ from uninterrupted execution, whereas the repaired positions agree. Nevertheless, **all three first-call pixel arrays are identical**. This is consistent with the fact that changed random state need not change every image. It supports checking both state and sufficiently long input traces.

That wrapper control uses process seed 530102781, while the actual training comparison uses 47. They are separate controls. The earlier source-guard fixture also remains separate from these actual-wrapper and actual-model observations.

### The repair is useful even without a new accuracy score

The repair restores the intended continuation behavior. It is not a new recognition loss, feature extractor or postprocessing policy. Under exact continuation, a restarted path should follow its uninterrupted counterpart. There is no expectation that the repair should outperform that counterpart.

Consequently, the new result supports closing the CPU restoration question at its tested boundary. It does not prove historical T4 parity, replay every old restart, certify 200-epoch continuity or convert the previously unequal seed-47 pair into a controlled label-only comparison. Those limits do not require another general source-recovery exercise. The private recovery and this bounded test have already supplied useful evidence.

## 2. Which experiment should run next?

| Question | Smallest useful next work | What it would establish |
| --- | --- | --- |
| How well do the already trained seed-47 checkpoints recognize fronts? | Freeze both recovered final checkpoints and run 20 identical evaluation images per model. | Descriptive miss, extra and corner outcomes for those two final models. |
| Does the corrected-label advantage repeat under a second controlled seed? | After a GPU continuation check if interruption will be used, run a clean original-label versus corrected-label seed-47 pair. | A second valid paired realization, conditional on the same initializer and reused development cohort. |
| Can a simpler augmentation policy improve the model? | A new corrected-label pair with degrees 5 versus 0 and every other planned factor held fixed. | The effect of that rotation-policy change in the tested setting. |

The first row is the immediate recommendation. Use the unchanged R116 primary reference and R111 replication reference on the same predictions. Keep the same original-view FP32 preprocessing, native pools, strict score > 0.25, mapping, clipping, postclip suppression and matching. Both heads can be decoded from each shared forward. Forty forwards produce 80 head-level trace records, not 80 independently executed model inputs.

Publish its result under a separate `descriptive-unpaired-seed47` identity. Verify each checkpoint against its recovered final receipt, record the evaluation environment, retain per-image predictions and report all reference gains, losses, extras and corner tradeoffs. If the checkpoint bytes cannot be authenticated, report that missing input and stop. Do not silently substitute an intermediate checkpoint or retrain it.

The public `run_training_labels_r113.py` correctly rejects this old return in both `evaluate()` and `verify_evaluation()` because both call `verify_pair()`. Keep those gates intact. A separate evaluation entry point in the recovered environment must retain the failed-pair status instead of presenting the result as a valid R121 paired return. The [evaluation-only protocol](evidence/training-recovery-return-r125/descriptive-evaluation-protocol.json) specifies this distinction before the missing recognition results are seen.

A favorable descriptive result does not isolate the correction from the different augmentation streams. An unfavorable result does not establish that the correction caused harm. It can identify persistent failures and show how the completed models behave, but it does not decide whether the original label correction is physically valid. Bouthillier and colleagues distinguish controlled variation from broader evidence across training realizations and sampled data [2].

If only one additional long pair is affordable, choose its question before running it. A label replication strengthens the existing thesis claim. A rotation ablation explores a new improvement. Neither substitutes for the other, and the old failed run remains disclosed if the project moves on.

## 3. The remaining errors favor a simple training hypothesis

The verified corrected-label candidate detects 656 of 666 fronts, including every one of the 583 fronts with two known corners. Its ten misses comprise eight score-cutoff failures, one postclip-suppression failure and one reference without qualifying dense geometry. All ten have fewer than two known corners. The fifteen extras are not all proven background or separate objects. An unmatched box can describe a misplaced or incomplete extent of annotated material [3].

These distinctions constrain simple filters. Raising confidence can remove extras while losing valid low-score fronts. Lowering it cannot create absent geometry. A size filter or a two-known-corners requirement can remove the genuine partial fronts that the task explicitly includes. Stronger suppression cannot correct all eight low-score failures. For the suppression case, the higher-scored ineligible box removes an eligible lower-scored proposal, so score ordering and extent matter together.

Prior measured results should guide the next investment:

| Completed option | Measured candidate outcome in that study's reference | Decision |
| --- | --- | --- |
| Lower cutoff to 0.10, with positive-area outputs | 4 misses / 7 duplicates / 125 other extras, against 10/0/15 | Large recall/extra tradeoff. Not selected. |
| Gaussian Soft-NMS, sigma 0.5, R111 | 12/0/10, against 10/0/15 | Fewer extras with two extra misses. |
| DIoU-NMS, epsilon 0.50, R111 | 10/2/16, against 10/0/15 | Additional extras with no recovered front. |
| Frozen local temporal support, R116 | 10/2/21, against 10/0/15 | No recovered front and eight additional extras. |
| One-known-corner CIoU assignment on thin TRAIN sources | One of eight retained thin candidate selections improves geometrically. All eight already have IoU-eligible native assignments. | No demonstrated recognition or learning improvement. |

These are separate studies, not an interchangeable common-runtime benchmark. The sources retain their own protocols and references [4–7]. Earlier brightness, CLAHE, crop, fusion, background-strength, partial-upweighting and normalization experiments also have mixed or adverse findings [8]. A new architecture or ranking loss is possible, but another generic catalogue of mechanisms would not resolve which change helps this dataset.

## 4. Leading new treatment: less training rotation

The current R121 recipe still sets `degrees=5.0`, `scale=0.15` and `translate=0.05`. R80 identified a concrete geometric consequence: rotating a thin rectangle and taking its axis-aligned enclosing box can substantially enlarge the box. For width w, height h and rotation theta, the enclosure-area ratio before clipping, with uniform scale cancelled, is

\[
\rho=1+\left(\frac{w}{h}+\frac{h}{w}\right)|\sin\theta\cos\theta|.
\]

A 10:1 rectangle at five degrees has ratio approximately 1.877. This is a geometric calculation, not an accuracy prediction or evidence that 87.7% of its image is background. A rectangular object genuinely needs a larger axis-aligned envelope when tilted. For irregular visible material, its true transformed extent is not recoverable from the original bounding box alone. Kalra and colleagues study precisely this bounding-box rotation ambiguity [9]. Their ellipse prior and rotation-uncertainty loss are not automatically suitable cassette replacements.

The historical near-level clarification is preserved in [R86](research-next-step-r86.md#what-to-keep-simple). It makes a degrees 5 versus 0 experiment more directly motivated than a larger backbone. Zero added rotation still retains the orientations already present in the original photographs. It does not make the trained detector mathematically incapable of recognizing tilt. However, it reduces deliberately supplied roll variation and may worsen robustness outside the observed views.

### Current source checks avoid an obsolete example

R80 used 137 TRAIN photographs. The current corrected release uses 142. The [new metadata review](evidence/training-recovery-return-r125/rotation-source-review.json) verifies identical image hashes for all 137 shared photographs, identical labels for 135, and changed labels only for `new_000041` and `new_000114`. Five `frame_*` images account for the added photographs.

R80's most extreme zero-known example was the thin `new_000114` cap that the later human review assigned to its existing owner. Do not use that deleted independent target to justify a current model change. Two other thin examples, `new_000001` and `new_000027`, have identical source image and label bytes in the current cohort. The geometric motivation survives without transferring the old cohort-wide exposure statistics to the new release. This is a metadata comparison, not a new augmented-image or model experiment.

### A clean comparison changes one planned factor

The [prospective rotation design](evidence/training-recovery-return-r125/rotation-ablation-design.json) fixes both arms to the same corrected 3,998-front labels, supplied initializer, seed 47, existing Pose26 architecture, beta-two QFL, batch 4, workers 0, FP32 and 200-epoch recipe. Its only recipe difference is degrees 5 versus 0. Use the fixed final epoch checkpoint, not whichever checkpoint looks best on the twenty photographs. It is a design, not an executed or GPU-validated notebook.

The native affine source draws one rotation value even when the interval is zero. Therefore setting degrees to zero need not shift the following affine random draws. This source fact does not prove end-to-end pairing. Verify realized source order, non-rotation draws and transform decisions, including private generators. Changed images, transformed boxes, visible keypoints, clipping and retained-target counts are intended downstream consequences of the rotation policy. They cannot satisfy R121's labels-only equal-image gate, which remains unchanged for its own experiment.

Compare the primary vector of misses and total extras, with duplicate and other extras retained separately. A candidate dominates this vector only if neither component increases and at least one decreases. Report mixed outcomes directly. Retain every gained and lost identity, all 583 complete-pair opportunities, common-endpoint distances, empty-image outputs and invalid outputs. The five-pixel corner measure remains secondary, not an automatic veto. Do not tune a new angle or threshold around the observed failures in the same experiment.

## 5. Other improvement directions and their priority

**Data quality and coverage remain important.** The two accepted TRAIN corrections already have one valid paired detection improvement, with a corner-distance tradeoff. Further review should follow a predeclared coverage rule and human physical-ownership decisions, including matched controls, rather than deleting whatever the model misses. Model-based label-quality scores can prioritize review, as ObjectLab demonstrates, but cannot certify ownership [10]. Training exposure must be disclosed when predictions assist review.

**Targeted sampling is a separate future treatment.** Repeating difficult partial-front images also repeats their neighbors and background. It can increase extras, reduce the effective variety of training examples and alter the number of updates. Current counts do not establish data insufficiency as the sole cause. If sampling is later tested, define selection from TRAIN alone, cap repetition, keep a matched update budget and retain background/complete-front outcomes. Do not add it to the rotation pair.

**Architecture changes are lower priority.** A finer feature level, larger backbone or new quality head could change representation and score ordering, but the current detector already has qualifying geometry for nine of ten misses. That observation does not rule out a representation benefit. It makes a single training-setting ablation a more economical first choice. A segmentation or amodal target would additionally require a different annotation/output contract, which is not selected here.

**New recordings would improve the strength of the eventual thesis claim.** All twenty development photographs and 106 TRAIN photographs belong to one confirmed video, with unknown trimmed gaps. The initializer was already selected using those development photographs. More seeds do not create independent recordings, and random frame splitting does not remove that relationship. Existing work can continue on this collection, but should remain described as development evidence. New acquisition is not made a prerequisite for the bounded next experiment.

## Evidence and sources

Project findings are supported by the immutable [PR203 return](https://github.com/Siuuuers/dl/commit/385d5565cf814e620127f9784a79b63a89368971), the [R125 evidence index](evidence/training-recovery-return-r125/README.md), and the specific studies below. External papers motivate mechanisms and interpretation. None establishes a cassette-specific gain from the proposed rotation treatment.

[1] PyTorch, “Reproducibility,” version 2.10 documentation. https://docs.pytorch.org/docs/2.10/notes/randomness.html

[2] X. Bouthillier et al., “Accounting for Variance in Machine Learning Benchmarks,” MLSys, 2021. https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf

[3] [R114 verified training return and complete residual analysis](research-training-label-return-r114.md), with [R116 current-reference carryforward](research-annotation-assignment-r116.md).

[4] [R118 fixed cutoff experiment](research-temporal-support-r118.md).

[5] [R115 fixed Soft-NMS and DIoU-NMS comparisons](research-model-diagnostics-r115.md).

[6] [R119 local temporal support result](research-local-support-r119.md).

[7] [R120 thin-source TRAIN assignment result](research-thin-training-r120.md).

[8] [Completed experiments](experiments.md), [R108 prior-method review](research-prior-methods-r108.md), and [R81 image-enhancement results](research-local-enhancement-r81.md).

[9] A. Kalra, G. Stoppi, B. Brown, R. Agarwal and A. Kadambi, “Towards Rotation Invariance in Object Detection,” ICCV, 2021, pp. 3530–3540. https://arxiv.org/abs/2109.13488v2. The project's earlier [R80 geometric analysis](research-current-augmentation-r80.md) remains historical evidence with its original cohort.

[10] U. Tkachenko, A. Thyagarajan and J. Mueller, “ObjectLab: Automated Diagnosis of Mislabeled Images in Object Detection Data,” ICML Workshop on Data-centric Machine Learning Research, 2023. https://arxiv.org/abs/2309.00832v1

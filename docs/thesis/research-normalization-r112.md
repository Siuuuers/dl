# R112: normalization changes scores, geometry and competing outputs

3 December 2026, Asia/Hong_Kong.

**The completed six-forward comparison finds mixed normalization sensitivity. It supplies no measured recognition improvement and does not support replacing stored inference statistics with statistics of the current image batch. Keep the current architecture, loss and inference behavior.** The [evidence index](evidence/normalization-r112/README.md) retains the prospective protocol, unchanged source identities, all selected candidates, full dense arrays and independent arithmetic review.

The paused R111 handoff is now published in [draft PR #188](https://github.com/Siuuuers/dl/pull/188). Its corrected reference and accepted supplied-start primary result remain **666 fronts, 11 misses, 1 duplicate and 22 other unmatched outputs**. All 583 complete-corner fronts are detected. The remaining 83 fronts have fewer than two annotated lower corners, and 72 are detected. These are development measurements, not independent test performance. The source-bound R100 Word edition remains a separate historical manuscript.

## 1. The question tested

R111's fixed-inference classifier directions point upward at eight of ten selected geometry-eligible missed candidates. A local derivative alone does not explain a past training trajectory. Normalization is one possible difference between a training calculation and ordinary inference that can be tested without another training run.

BatchNorm applies the transformation

\[
y=\gamma\frac{x-\mu}{\sqrt{v+\epsilon}}+\beta.
\]

The affine parameters gamma and beta are learned. Ordinary evaluation uses the checkpoint's stored mean and variance. A batch-statistics calculation instead derives moments from the current input at each layer. Changing those moments can change features, scores, box coordinates and corners even when every learned parameter stays fixed. The original BatchNorm paper and [PyTorch 2.14 documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.modules.batchnorm.BatchNorm2d.html) establish this computational distinction. They do not establish that the cassette checkpoint's stored statistics are inaccurate.

The [frozen protocol](evidence/normalization-r112/protocol.json) keeps the exact R104 supplied final checkpoint, R111 labels, source pixels, preprocessing and selected anchor identities. It groups the existing nine source photographs in stable order as four, four and one. Each batch receives one stored-statistics pass and one batch-statistics pass, for six forwards total. All other module behavior remains in evaluation mode. The 126 unfused BatchNorm modules retain their affine parameters and epsilon, and no running buffer is updated. There is no loss calculation or optimizer step.

All 32 existing cohort rows remain. They include ten selected eligible missed candidates, the eleventh miss with no qualifying dense box, two suppression competitors, both duplicate survivors and the fixed controls. The no-geometry miss receives no substituted anchor. This is a contrast using predetermined development-image batches, not reconstruction of historical augmented training batches or a deployment policy.

## 2. The useful and adverse responses

The [complete fixed-anchor table](evidence/normalization-r112/README.md#all-eligible-missed-candidates) retains all ten eligible missed candidates. Four scores rise and six fall. Only one of the eight previously score-gated probes crosses upward through the unchanged strict cutoff of 0.25.

| Case | Stored statistics | Fixed-batch statistics | What the measurement establishes |
| --- | --- | --- | --- |
| Missed image-87 R048 | Score 0.238186, IoU 0.884868 | Score 0.359839, IoU 0.869501 | The fixed candidate crosses the score cutoff while retaining box eligibility |
| Detected-partial control image-8 R036 | Score 0.281282, IoU 0.583600 | Score 0.236479, IoU 0.599371 | A previously detected representative crosses downward through the cutoff |
| Missed image-58 R020 | Score 0.182423, IoU 0.510228 | Score 0.144270, IoU 0.464750 | The fixed candidate loses the required box overlap |
| Suppression miss image-86 R057 | Score 0.259713, IoU 0.541166 | Score 0.342581, IoU 0.472489 | Its higher score accompanies a loss of box eligibility |
| No-geometry miss image-88 R057 | Maximum dense IoU 0.358516 | Maximum dense IoU 0.341229 | No dense box reaches IoU 0.50 in either mode |

The table concerns unchanged candidate identities. It is not a new final matching result. Other anchors can change too. In image 9, for example, the original suppressor's reference IoU changes from 0.458044 to 0.519303, so it becomes geometrically eligible even though it remains the higher-scored member of that fixed pair. This prevents interpreting the pair's original labels as permanent roles after the intervention.

### Ranking and box fit must be read together

For each suppression pair, define the measured margin as the selected eligible candidate's logit minus the original suppressor's logit. A positive value reverses their score ordering because sigmoid is monotonic. Image-9 R057 changes from -0.156992 to -0.182429, retaining the unfavorable ordering. Image-86 R057 changes from -0.064358 to +0.173289, reversing the ordering, but the selected candidate's box now fails the overlap requirement.

For the sole original duplicate pair, the matched-minus-extra logit margin increases from 0.556142 to 0.909418. The extra's score falls from 0.329088 to 0.241462 and its reference IoU from 0.510923 to 0.478299. These observations do not establish duplicate removal without another loss. No new suppression, output matching or recognition-rate calculation is performed.

All nine complete-control anchors remain above the score cutoff and geometrically eligible. That is not proof that every complete-front detection or corner outcome would survive a full output comparison. The full decoded box and corner values are retained. The complete controls also occupy a different classifier level from most missed probes, so their aggregate contrast cannot isolate partial visibility as a cause.

## 3. What this changes in the improvement plan

**Retain stored-statistics inference.** The tested normalization contrast changes the current failure candidates substantially, but the responses are mixed. It does not establish a deployable gain, and it does not prove that all possible normalization calibration procedures fail. Batch-statistics inference also makes an image's output depend on the other images in its batch. The TTN paper documents sensitivity to batch size and batch composition in test-time adaptation. Its method is not adopted here.

**Keep the three current failure mechanisms separate.** The saved R111 audit still identifies eight score-gated misses, two suppression misses and one miss without qualifying dense geometry. A score-only treatment with boxes held fixed cannot recover the last case under the declared matcher. The two suppression cases require examining both candidates and their current geometry. Global score increases can also raise duplicate and other unmatched candidates. These distinctions favor a concrete intervention over another architecture change or broad loss sweep.

**Resolve actual TRAIN-label questions before a labels-only run.** The recent user-marked photographs are all outside the consumed 142-photo TRAIN split. Their corrected evaluation labels alter measurement, not training supervision. The earlier [bounded TRAIN review](evidence/initialization-r104/training-label-review.md) leaves two ownership questions: new_000041/R009 near the gripper and new_000114/R007 at the upper image boundary. The current conversation presents both original crops and existing overlays for adjudication. No response is assumed, and no row is deleted or changed in R112.

If supported TRAIN corrections are accepted, freeze that label release and compare it with the prior release under equal image membership, initializer, recipe and update budget. Both arms must use the same frozen development reference. If the TRAIN labels remain unchanged, a labels-only retraining claim would be unsupported. No unchanged 200-epoch run follows from the completed evaluation amendments.

A separate TRAIN-only normalization calibration is a possible later bounded test. It would estimate statistics from a predetermined training cohort, freeze them, then evaluate all 20 development photographs with the complete existing output pipeline. It needs no new architecture, but it is not the experiment completed here and is not presented as a ready notebook or proven improvement. The present mixed response does not justify an open-ended search over layer subsets, blend coefficients or batch groupings.

## 4. Verification and practical limits

The comparison executes once with one checkpoint load, six forwards, no backwards and no optimizer or EMA updates. The forward/output loop takes 25.443 seconds on the recorded CPU runtime, excluding preparation, imports and loading. Stored-output correspondence passes in all nine images under the prospectively fixed bounds, with maximum coordinate difference 0.000580 pixels and probability difference 0.00002122. All saved score masks, fixed-probe eligibility and pool membership agree. The complete top-300 orders also agree.

Learned parameters and all buffers remain equal before restoration. Module modes, parameter flags, head caches, RNG and temporary forward methods are restored after every pass. The six compressed array files preserve both modes' 19,320 dense anchors per image and total 16,859,329 bytes. The [independent review](evidence/normalization-r112/independent-review.md) recomputes the reported fixed-candidate arithmetic without a model call.

Changing all BN layers together changes later layers' inputs too. Per-layer moment differences therefore describe the coupled contrast and do not identify one causal layer. The fixed 4/4/1 composition is not an observed temporal sequence. The reused development photographs do not establish performance on unseen rack arrangements. Several hundred correlated fronts are not several hundred independent capture conditions.

No new GPU notebook is required to use this completed result. For the concise manuscript, the useful finding is that normalization affects confidence, localization and candidate ordering jointly, so a confidence increase alone is insufficient evidence of better recognition. Detailed anchor identities and execution records belong in this companion evidence.

## Primary sources and their specific roles

1. S. Ioffe and C. Szegedy, ["Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift,"](https://arxiv.org/html/1502.03167v3) ICML, 2015. Computational definition and the distinction between batch statistics and fixed inference statistics. The title's proposed mechanism is not treated as a demonstrated cause of this project's failures.
2. PyTorch, ["BatchNorm2d," version 2.14 documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.modules.batchnorm.BatchNorm2d.html). The installed release's normalization behavior, affine parameters and biased forward-variance convention.
3. Y. Li, N. Wang, J. Shi, J. Liu and X. Hou, ["Revisiting Batch Normalization for Practical Domain Adaptation,"](https://arxiv.org/abs/1603.04779) arXiv:1603.04779, 2016. Motivation for testing statistics adaptation, not evidence that the cassette study has the same domain shift or will improve.
4. H. Lim, B. Kim, J. Choo and S. Choi, ["TTN: A Domain-Shift Aware Batch Normalization in Test-Time Adaptation,"](https://arxiv.org/abs/2302.05155) ICLR, 2023. Batch-size and composition limitations of directly using current test-batch moments.
5. G. C. Cawley and N. L. C. Talbot, ["On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,"](https://www.jmlr.org/beta/papers/v11/cawley10a.html) JMLR, vol. 11, pp. 2079-2107, 2010. Why repeatedly used development results are not independent confirmation.

These sources were checked on 3 December 2026, Asia/Hong_Kong. The cassette-specific values and decisions come from the retained experiment, not from the cited papers.

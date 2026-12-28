# R139: a fixed-budget real-photograph experiment

28 December 2026, Asia/Hong_Kong.

## Decision and execution scope

The next learning experiment is now executable: substitute the sole complete R138 photograph, `frame_0127`, into one of 142 training-image slots per pass, and compare it with a fresh control at the same optimizer budget. The model architecture, loss, initialization, zero-added-rotation recipe, final-checkpoint selection and inference rules stay fixed.

The actual CPU coverage pilot has passed in both arms. The returned [PR217 Colab evidence](evidence/training-real-r139/colab-results/README.md) now also contains successful paired CPU and full-resolution Tesla T4 GPU pilots. The [independent return audit](evidence/training-real-r139/colab-results/INDEPENDENT_AUDIT.md) verifies complete traces and target geometry. **Neither full arm nor the new fixed-operating-point recognition evaluation has completed. R139 therefore supplies no new miss/extra result.**

The current recognition context remains the bare R127 output at seven misses/nineteen extras and the optional R133 rejection helper at seven/eighteen. R134–R136 did not improve on the latter without a detection penalty. These historical results motivate the data question; they do not replace R139's freshly trained control. The current application and historical R100 manuscript are not promoted or silently rewritten.

## 1. The hypothesis and its limits

The test asks whether a small, fixed addition of reviewed real supervision improves the joint miss/extra outcome. It does not assume that insufficient data is the only cause of the remaining errors.

R138 reviewed six whole source photographs and all 251 source rows. Five photographs retain unresolved occupied-material ownership and remain excluded. The selected image contains 43 visible fronts: 33 with both lower corners known and ten with one known corner. Its exact image, candidate labels and review ledger are bound in [the bank manifest](evidence/training-real-r139/bank-manifest.json). It is an assistant-reviewed experimental candidate, not human adjudication or an accepted global TRAIN release.

The [descriptive size audit](evidence/training-real-r139/bank-descriptive-sizes.json) adds an important qualification: all ten new one-known fronts have a shorter source-box side above twelve pixels; the minimum is fifteen. There are no new zero-known fronts. The existing seven development misses include both thin and zero-known cases. This addition therefore cannot be described as a comprehensive missed-appearance or severe-occlusion curriculum. No improvement would show no measured benefit for this fixed contrast under the tested seed and reused development collection; it would not establish the absence of an underlying effect or reject every data intervention.

The bank was fixed before new detector training and final development evaluation. It is not expanded, relabeled or given a different threshold after an outcome is seen. The raw source bytes and all whole-photo holds remain available.

## 2. What the comparison controls

Both roles stage the same 143-image union: the 142 previously accepted TRAIN photographs plus the new candidate. The native cache, geometry checks and dataset construction therefore see identical inventories. A separate identity-based sampler determines what is actually consumed:

| Contract | Control | Treatment |
| --- | --- | --- |
| Consumed slots per pass | 142 | 142 |
| Old photograph replaced | None | One declared nonempty identity |
| New photograph per pass | Zero | One |
| Existing empty photographs | All thirteen | All thirteen |
| Full virtual passes | 200 | 200 |
| Minibatches | 7,200 | 7,200 |
| Image presentations | 28,400 | 28,400 |
| Expected native optimizer updates | 463 | 463 |

Each pass contains 35 batches of four and one batch of two. The sampler does not sample the expanded inventory and truncate it. It maps the explicit 142-slot plan to actual native dataset indices. An isolated deterministic permutation generator leaves the training RNG state untouched. The base ordering is new and common to both arms; it is not a claim to reproduce historical R127 image order.

The treatment's 200 omissions are balanced across the 129 old nonempty photographs. Seventy-one receive 198 presentations and 58 receive 199; the control presents each 200 times. Every empty photograph remains at 200. The new photograph receives 200 presentations, so its allocation is one out of 142 image slots, approximately 0.704%.

This is intentionally a fixed-budget reallocation. It does reduce some old-image exposure. Equal epochs on a longer dataset would otherwise change the work budget as well as the data.

Equal image slots also do not mean equal object exposure. The independently recomputed [prospective source-row counts](evidence/training-real-r139/source-target-exposure.json) are:

| Source-label presentations over 200 passes | Control | Treatment |
| --- | ---: | ---: |
| All fronts | 799,600 | 801,966 |
| Two known corners | 679,400 | 680,659 |
| One known corner | 93,000 | 94,316 |
| No known corners | 27,200 | 26,991 |

These are repeated source-label presentations, not independent physical objects or targets surviving augmentation. The decrease of 209 zero-known presentations is a consequence of the declared reallocation and belongs in interpretation of any later tradeoff.

The shared recipe uses seed 47, the authenticated epoch-173 initializer, the current Pose26-s two-keypoint model, beta-two QFL, FP32, batch four and zero added rotation. No new helper, threshold, image filter, architecture or target-assignment treatment is combined with the data change. See [the protocol](evidence/training-real-r139/protocol.json) for exact values and hashes.

## 3. Actual native coverage and paired-input evidence

The release pilot uses the exact published source `ecac5cb40ffa6524807f665dabad4ed68c555c91`. Its measured results are:

| Observed quantity per arm | Control | Treatment |
| --- | ---: | ---: |
| CPU input size / batch | 320 / 4 | 320 / 4 |
| Complete passes | 1 | 1 |
| Consumed image slots | 142 | 142 |
| Training batches / instrumented forwards | 36 | 36 |
| Native EMA validation forward calls | 3 | 3 |
| Actual optimizer updates | 13 | 13 |
| Empty photographs consumed | 13 | 13 |
| Recorded seconds, including local epoch backup | 40.93 | 33.90 |

These are local CPU timings, not a GPU or full-run estimate. The [independent audit](evidence/training-real-r139/native-pilot-v2-audit.json) retains the source and receipt hashes. The earlier engineering pair is also preserved: it used the same inputs and recipe before persistence hardening. Both complete traces match their final-version counterparts byte-for-byte. This repeat is not an independent seed replication. Across the two engineering pairs there are 144 instrumented training forwards, twelve native EMA validation forwards and 52 optimizer updates; no final recognition evaluation. These counters describe the instrumented training/validation phase, not model-construction probes.

The pilot keeps the configured 200-pass horizon while stopping after the first native validation and checkpoint save. This preserves the native warmup schedule. Thirteen updates in 36 batches are expected because native gradient accumulation changes during warmup; minibatches and optimizer updates are different units.

The new photograph appears at zero-based global slot 115, in batch 28, replacing `old_000038`. Its 43 source rows are all consumed and retained in this pass. All 76 known corners remain available and the ten unknown corner slots stay unknown. The control consumes 3,998 source rows and retains 3,962; the candidate consumes 4,031 and retains 3,995. Both drop 36 old source rows through the actual native retention mask. Dropped rows remain recorded; they are not silently counted as trained targets.

Every one of the 141 shared image slots has identical source bytes, actual augmentation decisions, individual augmented pixels and supervision in both arms. This includes the three shared images in the changed batch. All 142 slots retain matching native draws, global/private RNG boundaries and actual private-transform parameters. At the declared substitution, image identity and source supervision differ as intended. Requiring the entire changed batch to have identical pixels would incorrectly prohibit the experiment itself.

The observer records actual source-row retention and lower-corner slot permutations. Canonical source unknown points are `0 0 0`. Native transforms may move the coordinates of an unknown point; its visibility must remain zero. The independent audit binds all 284 consumed visibility maps to staged TXT row order, rehashes all three final target arrays and independently reconstructs the new photograph's keypoint coordinates. It also reproduces that consumed image tensor from the authenticated JPEG and recorded transforms, without a model forward.

The CPU runtime records Torch 2.9.1+cpu, Torchvision 0.24.1+cpu and Ultralytics 8.4.182, alongside pinned native source and augmentation package hashes. A separate real `InfiniteDataLoader` fixture verifies two consecutive passes using synthetic tensors. That fixture is not cassette training evidence. The full cassette pilots provide that evidence.

Native epoch monitoring uses the inherited 20-image/664-row validation dataset. The final fixed research evaluation uses the established R116 666-front reference, with R111 scored from the same predictions. The 320-pixel pilot monitor values are not substituted for that final result and do not select a new operating point or final checkpoint.

## 4. Notebook and persistence

The [Colab notebook](../../notebooks/baomai_training_real_r139.ipynb) pins an immutable published code commit and its local dependency hashes. It verifies source, source images, initializer, labels, native cache coordinates and the slot plan before training. Its actual sparse-checkout source path was exercised locally. PR217 subsequently returned completed Colab CPU/GPU pilots and reported a mounted Drive session. Archived backup indices bind the consumed traces and source bytes; actual Drive checkpoint/generation bytes are absent from that ZIP, so their current contents are not independently reverified.

Default Run all performs the paired full CPU coverage passes and then the paired full-resolution GPU passes at input size 1280. The GPU gate checks the same actual pairing and update conditions. It prints a rough time estimate from the complete first passes, including setup, native validation, checkpoint saving and the configured backup copy. CPU timing is not used to promise GPU duration.

After those gates pass, the single full-training checkbox starts the fresh matched 200-pass arms. The user can do this directly after reviewing the estimate; another approval round is unnecessary. The pilot checkpoints are not used as measured initializers. Partial or incompatible runs are preserved and cause a stop.

The notebook writes the latest completed native checkpoint and per-epoch evidence to its session folder in Drive. Trace chunks are retained, and checkpoint replacement occurs only after the next generation is verified. This preserves useful evidence across a runtime loss. It is not an implemented optimizer-continuation or completed-arm-restoration workflow. The final complete package uses the actual final checkpoints and fixed evaluation, while pilot and failure packages clearly identify their narrower scope.

The finalized backup path ran during both real CPU pilots. Its [independent local audit](evidence/training-real-r139/epoch-backup-v2-audit.json) checks actual checkpoint bytes, complete 36-row trace chunks, generation manifests, the latest index, source/staging copies and completed receipts. Both backups pass. The [version comparison](evidence/training-real-r139/pilot-v1-v2-numerical-comparison.json) confirms identical full consumed traces, initial tensor hashes and optimizer update indices before and after hardening. It does not claim final weight-tensor equality. These are the original local persistence findings. PR217 subsequently adds actual GPU pilot receipts and archived Drive backup-index bindings, with the checkpoint-byte limitation above. Interrupted optimizer restoration remains unimplemented and untested.

## 5. How the eventual recognition result will be judged

The primary outcome is the vector of misses and total extras at the existing fixed operating point. Improvement requires reducing at least one without increasing the other. Preserve duplicates as a subset, every gained/lost reference identity, complete and partial groups, empty-image outputs, endpoint availability, all 583 complete-pair opportunities and common-endpoint errors. A change in corner error is a secondary tradeoff of a new trained model; exact unchanged-coordinate preservation was specific to a rejection-only helper.

Evaluate the fixed final-epoch EMA checkpoints. The same 40 original-image model forwards support the R116 and R111 references and both existing output heads. A mixed or adverse result remains in the record. Do not tune the score cutoff, relabel the answer key or change the bank to rescue it.

One paired seed and one extra photograph are an exploratory contrast. If the joint detection outcome improves, replicate the same frozen treatment before broadening it. If it does not, retain the measured failure and reconsider a distinct mechanism. The current development collection shares a source recording with part of TRAIN; initializer selection and repeated development use remain additional limitations. Fixing a new protocol cannot retrospectively turn this collection into an independent test.

## 6. Research interpretation and the next distinct hypothesis

The completed helper studies already narrow the search. An additional runtime verifier has supplied only a small precision benefit, and several plausible extensions were null or adverse. The real-data comparison tests a different cause while keeping inference simple.

If the fixed real addition is unhelpful and further reviewed real appearances remain unavailable, a separate TRAIN-only visible-occlusion treatment remains a reasonable hypothesis. Copy-Paste supplies primary evidence that compositing can improve instance-segmentation training in its own experiments [1]. It does not establish a cassette-specific effect. For this project's visible-front target, supervision must follow the remaining owned material; a hidden physical lower corner becomes unknown and does not move to the occluder boundary. Existing synthetic artifacts and held ownership cases cannot be admitted as if those questions had been resolved.

Repeatedly choosing methods against a finite development set can itself overfit the selection process. Cawley and Talbot study that distinction and its evaluation bias [2]. The practical response here is to keep this contrast fixed, preserve negative outcomes and qualify claims to the reused development material. Neither more experimental identifiers nor another component is required to make the thesis coherent.

The thesis already has a substantive progression: target definition, corrected annotation, controlled training, stage-specific failure analysis and bounded negative results. R139 adds an executed native data-treatment path and a reviewable next learning experiment. It does not yet add a recognition gain or unseen-recording reliability result.

## References

1. G. Ghiasi et al., “Simple Copy-Paste Is a Strong Data Augmentation Method for Instance Segmentation,” CVPR, 2021. [Primary manuscript](https://arxiv.org/abs/2012.07177). Supports a separate augmentation hypothesis, not this real-photo treatment's effectiveness.
2. G. C. Cawley and N. L. C. Talbot, “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,” JMLR, 11:2079–2107, 2010. [Primary publication](https://www.jmlr.org/papers/v11/cawley10a.html). Supports distinguishing development selection from independent confirmation.

## Returned Colab pilot audit, 28 December 2026

The independent archive audit and native NumPy geometry replay reproduce all retained/dropped rows and final corner visibility. The full-resolution GPU reference retains 3,955 of 3,998 source rows; the candidate retains 3,988 of 4,031. Both drop the same 43 old source rows. All 43 new rows, 76 known corners and ten unknown slots survive. CPU pilots instead drop 36 old rows per arm. The audit identifies 31 shared drops, five CPU-only failures of the fixed two-pixel dimension gate, and twelve GPU-only drops caused by the different padded-canvas boundary. A fixed geometry-only canvas intervention reproduces that distinction. This explains target filtering, without measuring recognition harm or authorizing a recipe change.

GPU elapsed times are 56.869863696 and 56.080161159 seconds per first pass. Repeating these times over 200 passes gives the notebook's rough 6.275-hour pair estimate. Setup and warmup make this an extrapolation rather than a steady-state measurement or bound. Peak allocated CUDA memory is 5,325,292,544 bytes per role.

The [source-level continuation review](evidence/training-real-r139/colab-results/continuation-review.md) independently reproduces all 463 planned updates and confirms that normal epoch boundaries retain pending gradients. All 200 planned presentations of the new photograph fall within an optimizer-update window. Exact partial continuation remains a separate implementation question; it is not a new prerequisite for the existing fresh full comparison. Enable the existing notebook's full-training checkbox after its gates to execute the declared contrast.

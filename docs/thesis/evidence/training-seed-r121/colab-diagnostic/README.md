# R121 seed-47 Colab run: diagnostic record

**Both training arms completed 200 epochs and 463 optimizer updates each. The paired-input check failed, so this is not a verified result for the label-only comparison.** The training driver stopped before recognition evaluation and before generating the standard return ZIP. No model was selected or promoted.

An offline comparison of the two saved batch traces reproduced the failure. The trace files matched their respective completed-backup manifests. The recorded image IDs appeared in identical order and the image tensors had identical shape and dtype in all 7,200 paired batches. The image tensor hashes differed in 1,050 batches (14.6%), including 1,001 batches containing neither edited TRAIN image. The first difference was in epoch 2 at global batch index 52 (zero-based), after the reference restored its epoch-1 checkpoint on the same T4 and before the first replacement-runtime resume. The chronology does not establish that restoration caused the mismatch. Recorded supervision differences were confined to the two intended TRAIN images.

The logs establish that the arms saw different augmented pixel tensors. They do not identify which transform caused the divergence or establish an effect of the label changes on detection. No R116 or R111 recognition counts are available for this run.

The archive contains the original diagnostic note, the aggregate audit and per-epoch mismatch counts. The original phrase “before the first resume” should read “before the first replacement-runtime resume.” The ZIP remains unchanged so its published checksum and the downstream audit in #201 still apply. It does not contain private backups, weights, raw traces, images, account information or Drive links.

[Download diagnostic ZIP](r121-seed47-colab-diagnostic.zip) · SHA-256: `598cf72a739e3cdd3fbe46638b82f0cb67d9d47ea4699a2cdb84b625f92e62eb`

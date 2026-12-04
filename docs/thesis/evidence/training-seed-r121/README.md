# R121 preparation: one additional paired training seed

4 December 2026, Asia/Hong_Kong.

**Ready to run: source, input preparation, paired CPU execution and saved-output scoring checks passed. Full seed-47 training has not run and no new recognition result is available.** The [protocol](protocol.json) fixes one additional pair for the accepted TRAIN-label correction. The runnable notebook pins source commit `f53abf01aa9e5576f658cd9d859f674e9fa54455`. See the [validation record](validation.md), [profile/scorer review](profile-review.json) and [CPU execution receipts](cpu-validation/README.md). Existing seed-46 results remain the baseline.

## Run and return

Open [baomai_training_seed_r121.ipynb](../../../../notebooks/baomai_training_seed_r121.ipynb), select one GPU runtime, and execute its four code cells in order. The notebook verifies immutable source, prepares the exact inputs, checks disposable CPU/GPU prefixes, trains both arms, evaluates the two final EMA checkpoints and creates `baomai-training-seed-r121-upload.zip`.

[Open the branch notebook in Colab](https://colab.research.google.com/github/Siuuuers/dl/blob/codex/recording-seed-r121-20261204/notebooks/baomai_training_seed_r121.ipynb). The notebook itself verifies the immutable execution source regardless of the branch link used to open it.

The prior L4 training pair took approximately 3 hours 39 minutes, before setup, execution checks, evaluation and packaging. Keep a suitable runtime available for the complete pair. Google Drive retains verified completed-arm backups; it does not prevent runtime termination. An interrupted partial arm is preserved rather than silently resumed. A separate execution requires fresh base and backup names.

Extract only the outer upload ZIP and return **all enclosed manifests and wrapped part ZIP files unchanged**. No manual binary splitting is needed. Both models, both frozen references, predictions, full consumed-input traces, provenance and verification records are required to audit the result. The runner does not promote either model.

## Fixed comparison

The explicit profile is `r121-seed47`. It retains the same supplied epoch-173 initializer, 142 TRAIN images, architecture, beta-two QFL, augmentation, optimizer schedule, 200 epochs, batch 4, FP32 and 1280 input size. The only control/candidate treatment is the existing accepted overlay on `new_000041` and `new_000114`, giving 3999 versus 3998 fronts. Each measured arm consumes 7200 minibatches and 28,400 images and makes 463 optimizer updates.

Both arms use seed 47. The previously completed pair used seed 46. The change varies the training realization conditional on the same initializer; it is not independent random model initialization. Actual augmented pixels, image order and unaffected-image label tensors must match within the new pair. The fixed final-epoch native EMA is evaluated; no best-development checkpoint is chosen.

Current **R116** is the primary reporting reference. Frozen **R111** preserves the replication comparison. Both contain 666 fronts and 583 complete corner pairs, and both are scored from the same 40 final evaluation forwards. This does not double the number of independent examples. Native supplied664 monitoring remains separate and unchanged. No additional trajectory inference or threshold sweep is added.

## Reading the result

Compare each candidate with its same-seed control. Primary outcomes are misses and **total extras**, with duplicate and other extras also retained. Report gained/lost fixed reference identities, per-image extras, complete-pair success and common-endpoint distances. Preserve null, mixed and adverse results. The preferred outcome reduces both primary counts; no exchange rate is invented for a tradeoff.

All 20 development images and 106 TRAIN images share one source video with unknown trimmed time gaps. The other 36 TRAIN origins are unresolved. Two paired seeds give a small descriptive repeatability check on reused development material. They do not establish unseen-recording performance, precise significance or a seed-win probability. No seed 48 is automatically scheduled after observing this return.

## Implementation boundary

The reused [driver](../../../../scripts/run_training_labels_r113.py) keeps the legacy `r113` profile as default and preserves its canonical protocol. The new profile is selected before source verification and propagated into child processes, staging, receipts, evaluation and packaging. The [new builder](../../../../scripts/build_training_seed_r121_notebook.py) has its own notebook and work/cache/backup names. Original R113 notebook, builder and archived source copies are unchanged.

The [research companion](../../research-recording-seed-r121.md) explains the choice of experiment, literature, provenance census and deferred alternatives. The separate [source audit](../recording-sequence-r121/README.md) is completed CPU evidence. Preparation checks and disposable prefixes must remain distinguishable from the pending 200-epoch pair.

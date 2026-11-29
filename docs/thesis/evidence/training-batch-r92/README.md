# Frozen native training-batch diagnostic

This is a prepared experiment, not a completed training or recognition result. The [four-cell notebook](../../../../notebooks/baomai_training_batch_r92.ipynb) compares three objectives on identical native training-mode forward values:

1. Existing QFL in both heads.
2. An equal BCE/QFL mixture on native background assignments in both heads.
3. The same background mixture only in the one-to-one head.

All assigned foreground terms stay unchanged at the fixed targets, including foreground with zero quality target. The one-to-one-only objective reuses an already measured gradient component and adds no forward or backward call. This proposal is motivated by the preferred one-to-one recipe's own case audit. Its background membership is different from the earlier one-to-many subgroup.

## What the notebook will do

The original paired QFL training cohort contains 142 photographs, 3,999 fronts and thirteen source-empty images. The notebook uses the exact supplied initializer and QFL return. The existing native seed-46 recipe, 1280-pixel setting, batch size four, zero workers, image augmentation and preprocessing remain in use.

Selection traverses one native loader epoch, without inspecting predictions or losses. It takes the first augmented mixed empty/nonempty batch containing a one-known-corner target, and the first nonempty-only batch with such a target. Both require four images. A missing category produces `selection_unavailable`, with no seed retry and zero model forwards. Actual selected identities are determined by the native loader when the notebook runs, not by authoring-time guesses.

The exact consumed tensors are saved once and reused for both snapshots. The two snapshots times two batches give **four model forwards**, **32 parameter-component gradient calls**, **16 direct-logit gradient calls**, and **zero optimizer updates**. Training mode retains native BatchNorm and the training-only detached feature route to the one-to-one head. The declared branch contexts are the native initial 0.8/0.2 weights and terminal 0.1/0.9 weights. These are diagnostic contexts, not reconstructed historical optimizer state.

The native criterion supplies targets, foreground flags, owners and unchanged box/pose/RLE loss terms. Classification preserves the native batch target-sum denominator, gain and batch-size multiplier. Eight actual component gradients supply per-parameter Gram matrices. Their linear combinations give the three complete objectives' norms, dot products and cosines. A connection mask distinguishes an unused parameter from a connected numerical-zero gradient. The one-to-one classification and background delta must be disconnected from shared features.

All model parameters, registered buffers (including nonpersistent buffers), module modes, gradient flags and Python/NumPy/Torch CPU/CUDA RNG state are restored after gradient collection. Temporary BatchNorm changes are recorded. The experiment applies no optimizer, EMA, scheduler or clipping step. Where the installed Torch helper confirms its denominator convention, the report gives an algebraic prospective global clip factor at norm ten. Global clipping in a future training run can change the scale of otherwise unchanged shared gradients. That is distinct from a direct gradient path or cross-parameter AdamW moment coupling.

## Preparation evidence

| File | Meaning |
| --- | --- |
| [protocol.json](protocol.json) | Fixed data, selection, objectives, graph budget, native semantics and limits |
| [preexecution-validation.json](preexecution-validation.json) | Actual local compile, scalar derivative, Gram arithmetic, batch-selection and multipart-return checks, with source hashes |
| [notebook-delivery-validation.json](notebook-delivery-validation.json) | Executed exact first-cell fresh download, clean reuse and preservation checks against the published source pin |

The preparation machine has no Torch installation. Native batch selection and the four forward/backward graphs have **not run locally**. The preparation receipt records this explicitly. Primary implementation review used the exact Ultralytics 8.4.182 loss, head, loader and trainer sources. Runtime source hashes and native guards will be checked again in the notebook before model execution.

The delivered notebook is pinned to public source `346e989b2be7971fc8e46c3bfb33bfdf8bd436f6`. Its exact first cell passed a fresh remote fetch and clean reuse, and rejected edited sources, nonempty unversioned sources and nested cache paths while preserving existing content. All four cells compiled. Only cell one executed during delivery.

## Run and return

Select a Colab GPU runtime and run the four code cells in order. A compatible CPU runtime is also supported. The notebook downloads exact inputs and saves all output files outside its pinned source checkout. Source, work and cache folders must remain separate. Existing changed sources, incomplete measurements and incompatible output files are preserved.

The last cell verifies the saved direct-logit derivatives with independent NumPy equations and replays gradient summaries from the stored Gram matrices. It packages selected input tensors, RNG and selection records, raw logits/targets/masks/owners, direct derivatives, parameter Gram matrices, state checks, source files and verification. Model weights and unselected image rasters are excluded.

For a download ending in `-results.zip`, return that ZIP directly. For `-upload.zip`, extract only the outer ZIP and return all ordered wrapped part ZIPs plus the manifest and verification JSON. Each part stays within 20 MiB. Keep the complete download. The established lossless multipart helper is reused with the new experiment's filenames.

## Interpretation

These are local derivatives on two deliberately selected augmented training batches. Component Gram arithmetic is not another native total-loss backward, and verification does not repeat the model computation. A stronger background penalty can also affect useful background-assigned detections. Gradient magnitude or alignment cannot establish improved misses, duplicates or other extras after training. No recognition default is promoted automatically.

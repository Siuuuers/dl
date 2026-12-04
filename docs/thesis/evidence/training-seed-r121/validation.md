# R121 preparation validation

Completed 4 December 2026, Asia/Hong_Kong.

**The runnable notebook is prepared and its bounded CPU checks pass. Full seed-47 GPU training, full-resolution GPU execution checks and new recognition outcomes remain pending.** The existing candidate remains **10 misses / 0 duplicate extras / 15 other extras**.

## Immutable source and notebook

- Execution source: `f53abf01aa9e5576f658cd9d859f674e9fa54455`.
- Driver SHA-256: `93c21fe0da79cc5430cd969ff5612928f584fcd59baedb0b818f5d94bee49d24`.
- Runnable notebook SHA-256: `1528ba5f796da7082e1df0c1c20715b8a4b392fe4091dc1d68d0bc24d30ee3a6`.
- Profile: `r121-seed47`; four code cells; 113 Python dependency hashes.

The builder verifies every dependency against the immutable commit, validates the driver hash and compiles each code cell. The authoring template stops before external imports, downloads or training. The runnable notebook is generated only after the execution source is published. Its metadata explicitly records that the full experiment has not executed.

## Source, scoring and packaging review

The [review helper](review_profile.py) and [retained receipt](profile-review.json) verify exact legacy protocol bytes against parent `38c11f1f581649523dd9f0cee2c19727180aa8ec`, including SHA-256 `f9ce84092e6bc07d88ee72a9cad21c9fbde84f742a8db7665f6724a02fd465a3`. Only seed 46 to 47 differs in the training recipe. The 7200-batch, 28,400-image, 463-update budget and optimizer-step indices remain exact. AST comparison confirms that the Trainer and paired-input checking functions are unchanged.

Both reference releases validate at 666 fronts and 583 complete pairs. Archived seed-46 predictions replay exactly under the legacy R111 path and under both new-profile references, including agreement with the retained R116 rescore. Reference choice does not change the predictions. These checks add no detector forward. Synthetic return wrapping passes and rejects missing parts, reordered parts and an incorrect model hash; this is a packaging check, not a completed model return.

An independent scientific review checked the source census, common-endpoint medians, reference hierarchy, limited seed interpretation and local links. It also confirmed the exact pinned native loader allows shuffled rectangular batches when all batch shapes agree; the archived seed-46 order differs across epochs. No scientific correction was needed.

## Actual input and CPU execution checks

The [CPU evidence](cpu-validation/README.md) retains full receipts, consumed-batch traces, source/preparation logs and paired verification. Each arm uses the exact initializer with SHA-256 `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e`. The staged and actual native-loader inventories contain the same 142 TRAIN images and 20 development images. Control/candidate labels contain 3999/3998 TRAIN fronts, with the expected two-file treatment and unchanged development monitor.

| Measured prefix scope | Control | Candidate |
|---|---:|---:|
| Input size setting | 320 | 320 |
| Batch size | 2 | 2 |
| Consumed minibatches | 2 | 2 |
| Image presentations | 4 | 4 |
| Real optimizer updates | 2 | 2 |
| Full 200-epoch training completed | No | No |

Both prefixes start at identical model states, complete finite training updates and pass actual augmented-image and unaffected-label pairing. They consume `new_000051`, `new_000124`, `frame_0371` and `old_000097`. Neither amended image occurs in this short prefix. The full run therefore retains its separate complete-trace checks for all exposures of `new_000041` and `new_000114`.

The CPU environment uses Torch 2.14.1+cpu, Ultralytics 8.4.182, NumPy 2.4.6, OpenCV 5.0.0.93 and Pillow 11.3.0. The notebook pins Pillow 13.0.0 and repeats preparation/CPU checks in the user's runtime, followed by the full-resolution GPU prefix at input size 1280 and batch 4. Local CPU success is not represented as verification of that unexecuted GPU environment or as an accuracy result.

The first source check stopped because the recovered sparse checkout omitted tracked overlay, model YAML and metadata files. Its failure log is retained. Materializing the notebook's already prescribed source paths restored the exact expected bytes; the unchanged check then passed at the same commit. No source condition, numerical tolerance or training parameter was relaxed. The initial failed check made no model call.

Disposable prefix weights and the complete staged image collection are not duplicated in this evidence package. The notebook constructs its own checked inputs and prefixes from the fixed source and initializer before the measured run. No prefix checkpoint is used as a measured training initializer.

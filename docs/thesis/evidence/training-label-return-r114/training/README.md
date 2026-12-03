# R114 independent audit of the completed R113 paired training return

**Disposition: passed.** This audit inspected the recovered return bytes and the frozen source. It performed no Torch import, neural model construction, model forward, backward, optimizer update, native loader call, or augmentation replay. It does not determine whether the candidate should be adopted; that requires the separate fixed-reference outcome audit.

## What was independently checked

The returned source commit is `c9390e0f4f03ec1fce69006091f5bdade5ac085f`. The runner hash is `c1f48363cd61258f4cdd616a29b2a9f17ce627522ddeff2fa6aab2fb1bd24402`. All **111 runtime source snapshots** match their declared hashes and the reviewed repository bytes. This runtime dependency closure is distinct from the notebook's larger setup/source inventory. The protocol, training overlay, and R111 reference hashes match the frozen R113 pins.

The two full traces each contain **7,200 training batches**, **28,400 image presentations**, and **200 presentations of every one of the 142 TRAIN images**. Epoch membership and batch indices were recomputed from every trace row. Each arm records the complete expected sequence of **463 optimizer update indices**. Both CSVs contain exactly epochs 1 through 200.

All 7,200 paired records have identical image order and image tensor shapes, dtypes, and SHA-256 values. All **28,000 paired presentations of the 140 untreated images** have identical class, bbox, and keypoint tensor descriptions. Only the two declared TRAIN label files differ. The saved initialization inventories agree across both full runs and all four prefixes: all 879 tensors transferred from the same supplied epoch173 checkpoint, with no historical optimizer or scheduler state loaded. The construction and actual start-of-training state hashes agree with each other and with the frozen initial state.

Both arms have matching resolved settings except their dataset and output paths. They retain the 200-epoch AdamW recipe, seed46, batch4, FP32 training, beta2 QFL, native normalization behavior, and fixed final-epoch selection. The saved gate hashes point to the actual returned two-batch CPU and four-batch GPU prefix receipts for both roles. The source and reported native trainer/augmentation hashes also match existing native source bytes.

## Counts and reference separation

Counts were recalculated from every returned label file, with each file checked against its staged hash. The actual native-loader receipts bind the same inventory and report cached-coordinate agreement within absolute tolerance `1e-7`.

| Dataset | Images | Fronts | Known corner slots | Unknown corner slots | Empty images |
|---|---:|---:|---:|---:|---:|
| Control TRAIN | 142 | 3,999 | 7,259 | 739 | 13 |
| Candidate TRAIN | 142 | 3,998 | 7,259 | 737 | 13 |
| Native VAL, both arms | 20 | 664 | 1,227 | 101 | 3 |
| Offline R111 reference | 20 | 666 | 1,226 | 106 | 3 |

The offline reference has 583 complete corner pairs. Its 666 fronts are used for the primary returned recognition comparison; the native training CSV validation metrics use the unchanged 664-front label set. They are different label references over the same development photographs. Neither is an independent unseen-scene test.

## Why image114 differs in 189 rather than 200 presentations

Image114 was consumed in **all 200 epochs**. Its post-augmentation bbox tensor differs between arms in 189 presentations; its class and keypoint tensor descriptions differ in 122. The full trace decomposes as follows:

| Consumed supervision relationship | Presentations |
|---|---:|
| Candidate has one fewer row; bbox/class/keypoint descriptions differ | 122 |
| Equal row counts; only bbox descriptions differ | 67 |
| Bbox, class, and keypoint descriptions all agree | 11 |

The 11 equal-supervision presentations occur in epochs **1, 17, 24, 26, 29, 48, 56, 124, 153, 164, and 196**. They still contain 20 rows in three presentations, 21 rows in six, and 22 rows in two. They are not skipped or empty training presentations. Image41's bbox tensor differs in all 200 presentations, while its class and keypoint descriptions agree between arms throughout.

The actual image114 labels put both affected boxes at the top image boundary. The deleted old R007 cap is approximately `[590.79, 0, 768.55, 4.43]` pixels and has no known corners. Old R008 is approximately `[596.00009, 0, 765.57, 43.99990]`; the candidate changes its xmin to 595 while preserving both corner annotations. The pinned native `RandomPerspective.apply_instances` transforms boxes, clips them to the image, and filters instances using width/height greater than two pixels, area retention greater than 0.10, and aspect ratio below 100. The recipe includes rotation, translation and scale augmentation.

**What is proven:** 11 presentations yield equal consumed label tensor descriptions, despite both input images being present; the two immutable source label files were correctly applied; all other supervised-image tensors match between arms.

**What is inferred:** native clipping/filtering near the top boundary plausibly removes the amendment's effect in those presentations. The return does not store the affine matrices, transformed per-object coordinates, or source-row retention masks. It therefore does not establish which original rows survived each presentation, or prove that both amended objects were completely cropped out in every one of the 11 cases. No augmentation setting was changed in response to these observations.

## Final checkpoint identity

Each final model is 21,740,718 bytes. The reference hash is `43bbe3e276a91aa55e0ad7ceb88b268df324fa05971e605006b3519c5a77d8ff`; the candidate hash is `8f80e4ed6746f1dd2e7d23b524954f04c548c98cd8a999e6015861ab3b23222f`. These match the training receipts and the evaluation model identities.

An inert pickle reader replaces model classes and tensor reconstruction calls with local data containers. It reads ZIP storage bytes without importing Torch or executing model code. Both files contain 498 parameter tensors and 381 buffer tensors; all floating values are finite. Converting the serialized floating storage to FP32 and hashing state names, dtypes, shapes and bytes independently reproduces the exact evaluation before/after state hashes for both arms.

The native trainer saves EMA-derived checkpoints and then strips optimizer metadata. Accordingly, the returned files have `epoch=-1` and empty optimizer/EMA/update fields. Their complete embedded training CSVs exactly match the separate 200-epoch CSVs. Fixed final-epoch provenance is established by these receipts/CSVs plus the pinned save/finalization path, rather than by interpreting `epoch=-1` as an incomplete run. Their 126 integer BatchNorm counters remain zero because native EMA updates floating state; those integers are not a training-exposure counter for the saved EMA model.

## Actual measured cost

The returned runtime was **NVIDIA L4**, Python3.13.16, Torch2.14.1+cu130, CUDA13.0, and Ultralytics8.4.182. Both arms report the same runtime and source fingerprints.

| Run | Elapsed seconds | Minutes | Peak CUDA allocation |
|---|---:|---:|---:|
| Full control | 6,561.952645793 | 109.365877 | 7,354,432,512 bytes |
| Full candidate | 6,572.771011683 | 109.546184 | 7,354,432,512 bytes |
| Full pair | 13,134.723657476 | 218.912061 | Per-arm peaks above |

The pair took approximately **3h38m55s** in the runner's measured full-run scope. That scope includes the trainer setup and native training/finalization work; it does not measure notebook installation, asset download, staging, final offline evaluation, or packaging time. The four discarded CPU/GPU prefixes add 55.261450362 measured seconds, 12 training batches/updates, and 40 image presentations. The completed pair itself has 14,400 training batches, 56,800 image presentations, and 926 optimizer updates. The return separately records 40 final offline image forwards, 20 per model, with zero evaluation backwards/updates and equal before/after state hashes.

## Reproduction and audit-development notes

Run `audit_training_r114.py` with `--bundle`, `--models`, `--repo`, `--native`, and `--out` paths. It writes `training-audit.json` and `image114-treatment.json`; `inspect_checkpoint_r114.py` is its small inert checkpoint reader. The script accepts no training or inference action.

Two initial audit-script assertions were corrected after inspecting the source schemas: the evaluation summary embeds the whole protocol, and native checkpoint stripping omits the non-default `save_dir` argument. Their original failure logs are retained as `audit-first.txt` and `audit-checkpoint-schema.txt`. These were audit schema assumptions, not failures of the frozen R113 experiment contract. The experiment source, returned data, thresholds, and training requirements were not altered. The final exact-schema audit passes.

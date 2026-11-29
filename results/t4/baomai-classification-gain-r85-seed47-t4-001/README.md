# Classification-gain-r85 seed47 T4 results

Provenance for the returned classification-gain-r85 seed-47 pack. Facts below are transcribed from the returned files and the official Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only. Nothing is automatically promoted.

- Official seed-47 run on an authorized Tesla T4 after A100 was unavailable. Hostname `d98731235cc2`, UUID `GPU-0784f1a6-aee5-f449-4353-cdaeaaee543b`, 15360 MiB, driver 580.82.07, CUDA 13.0, about 12.67 GiB RAM (not High-RAM). The authorized T4 was kept. Nothing purchased.
- Drive copy https://colab.research.google.com/drive/13kViIt160vH5LhcLxOSTl98utSnzOfEF?authuser=1, account gloriawingyin@gmail.com, unchanged notebook.
- Notebook pin `00c75e766804864316faf01822e4145ec4b421e4`. Verified `SOURCE_COMMIT` `efc690a470b234c0e6acffaa2c7f986b53408dcb` (also `source.json` `commit`). Driver SHA-256 `54970c5823db11ecaa92446624141ac81dcd6fda9113a138a8636ea934d266e4` (`source.json` `driver_sha256`). `plan_sha256` `a8796ae9f891c99a7438d0a00688d88a7aa7ea26fad5daf4ed911d34b4363167`.
- Runtime, transcribed from `summary.json` `runtime` and both arm receipts: Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130, Ultralytics 8.4.182, Pillow 13.0.0, numpy 2.4.6, opencv-python 5.0.0.93. GPU Tesla T4, CUDA 13.0, cuDNN 92800.
- Result schema `classification-gain-r85-result-v1`, `status` completed, `training` true, `training_seed` 47, `automatic_promotion` false, `development_only` true, transcribed from `summary.json`. Both arm receipts `status` complete (30 epochs, 1050 batches, 78 steps, 4110 images, `classification_gain` 0.5 / 1.0, seed 47, equal `initial_state_sha256` `5268194c14264aed09912980a0f9678c4705836c8cf864c5db9d28953fc00011`). `cpu-guard.json` `status` passed. Official verification record: `status` passed, `training_seed` 47, `models` 2, `outputs_per_model` 2, `references` 4, `all_saved_scores_replayed` true, `native_classification_gain_treatment_verified` true, `equal_initial_state_sample_order_augmented_inputs` true. Primary reference r73; sensitivity references supplied664, frozen666, r50, transcribed from `summary.json` `measurement.protocol`.
- Outer upload ZIP `baomai-classification-gain-r85-seed47-upload.zip`, 43435291 bytes, SHA-256 `e4bdfbe3a14c92d4676cd3acac07c2e895e04e3597a91b6425160d5de4c79b6d`. That wrapper is not committed here. This pack follows the notebook return layout: extract only the outer upload ZIP and commit its evidence ZIP, `return-manifest.json`, and the wrapped checkpoint parts. Schema `paired-model-return-r61-v1`, `status` completed.
- Evidence ZIP `baomai-classification-gain-r85-seed47-results.zip`, 3811065 bytes, SHA-256 `c8ec3304a941269bd9503ea35e98d08647b0e592d4c06bc495c38e1905b58cd8`.
- Complete models, transcribed from `return-manifest.json` (do not unwrap the part ZIPs in this repository): `cls_0p5-last.pt` 21704814 bytes, SHA-256 `551e0fd5450ab457a7afaf9cb7f5d0d05d6dd6319dc269d19a6ef36130973974`; `cls_1p0-last.pt` 21704814 bytes, SHA-256 `add42e17aec0a5ffd1cc8032bf07218cefebc19f9632f32b9ff743cb25a84d34`.
- This pull request is based on current `main` `b4df76935178de5a122119aea48e85d2d661effc`. This results pack does not merge, close, or edit earlier PRs, including results PR 163 (https://github.com/Siuuuers/dl/pull/163), results PR 161 (https://github.com/Siuuuers/dl/pull/161), results PR 160 (https://github.com/Siuuuers/dl/pull/160), results PR 159 (https://github.com/Siuuuers/dl/pull/159), results PR 158 (https://github.com/Siuuuers/dl/pull/158), results PR 157 (https://github.com/Siuuuers/dl/pull/157), source PR 156 (https://github.com/Siuuuers/dl/pull/156), and draft PR 151 (https://github.com/Siuuuers/dl/pull/151), which are left untouched.

Printed evaluation table, transcribed from `summary.json` `measurement.references` (`detection.fn` / `detection.fp` as misses / extras, `detection.duplicate_fp` as duplicates, and `pairs` within 5 px / within 10 px over eligible). These are transcribed only and are not a selection or promotion:

| Reference | arm | output | misses | extras | duplicates | pair5 | pair10 |
|---|---|---|---|---|---|---|---|
| frozen666 | cls_0p5 | original | 36 | 67 | 12 | 526/584 | 577/584 |
| frozen666 | cls_0p5 | two_view | 36 | 67 | 12 | 525/584 | 576/584 |
| frozen666 | cls_1p0 | original | 38 | 68 | 13 | 518/584 | 576/584 |
| frozen666 | cls_1p0 | two_view | 38 | 68 | 13 | 520/584 | 575/584 |
| r50 | cls_0p5 | original | 12 | 55 | 14 | 570/583 | 583/583 |
| r50 | cls_0p5 | two_view | 12 | 55 | 14 | 571/583 | 583/583 |
| r50 | cls_1p0 | original | 12 | 54 | 14 | 571/583 | 582/583 |
| r50 | cls_1p0 | two_view | 12 | 54 | 14 | 574/583 | 583/583 |
| r73 | cls_0p5 | original | 15 | 54 | 14 | 570/583 | 583/583 |
| r73 | cls_0p5 | two_view | 15 | 54 | 14 | 571/583 | 583/583 |
| r73 | cls_1p0 | original | 16 | 54 | 14 | 571/583 | 582/583 |
| r73 | cls_1p0 | two_view | 16 | 54 | 14 | 574/583 | 583/583 |
| supplied664 | cls_0p5 | original | 44 | 77 | 10 | 517/584 | 569/584 |
| supplied664 | cls_0p5 | two_view | 44 | 77 | 10 | 516/584 | 568/584 |
| supplied664 | cls_1p0 | original | 46 | 78 | 10 | 509/584 | 568/584 |
| supplied664 | cls_1p0 | two_view | 46 | 78 | 10 | 511/584 | 567/584 |

r73 diagnostics, transcribed from `summary.json` `measurement.r73_diagnostics` and `measurement.r73_detection_changes`: both arms had 0 invalid outputs and 0 empty-scene outputs. Partial-front groups were 18 fronts with 0 visible corners (13 matched on both arms) and 57 with 1 visible corner (47 matched for cls_0p5, 46 for cls_1p0); all 583 fronts with 2 visible corners matched. Relative to the control, the candidate gained none and lost detection `new_000090/R039` on both original and two_view.

The notebook caveats, transcribed verbatim:

This is a prepared experiment. No GPU training or recognition improvement is claimed. Run seed 46 first. Seed 47 is fixed in advance for a separate confirmation if the first comparison is useful.

The change tests classification strength relative to box and corner losses. It doubles foreground and background classification terms together in both native branches. It changes no target assignment, label, geometry loss, architecture, branch-decay schedule, confidence threshold, or checkpoint-selection rule. It is not a new loss and does not correct foreground/background imbalance.

A score is pushed toward its assigned soft target. Doubling this term can strengthen useful corrections and unsuitable corrections, so inspect both misses and extras, with corner quality, before drawing a conclusion.

Training may change future geometry through shared features even though the geometry loss formulas are unchanged.

The training contrast uses the established inference path. The separate corner-qualified suppression experiment is not mixed into this treatment. These are reused development images, so neither one nor two seeds proves generalization to new captures. No model is promoted automatically.

`summary.json` `interpretation`, transcribed verbatim: A paired native gain ablation, not a new loss or a guaranteed duplicate/miss remedy. Global gain preserves foreground/background balance and amplifies both correct and incorrect directions. Shared-feature updates can change future boxes, corners and assignments. Two seeds on reused development images do not establish generalization.

How to reassemble the models from the wrapped parts (do not unwrap the parts in this repository). From `return-manifest.json`: for each of `cls_0p5-last.pt` and `cls_1p0-last.pt`, read the listed `part00.zip` then `part01.zip` in that order; verify each wrapper SHA-256 and size; extract and verify each listed member SHA-256 and size; concatenate the member bytes in that same order; verify each complete model is 21704814 bytes with the SHA-256 below.

Wrapper hashes transcribed from `return-manifest.json`:

- `cls_0p5-last.pt.part00.zip`, 15375016 bytes, SHA-256 `1a15a59e1539247689059d4171c3d5c617813cb4e73d90bd7c3aa19e9b367cde`, member `cls_0p5-last.pt.part00` 16777216 bytes, member SHA-256 `80eb4b845b941aee09dd287bc30f43c9b3c53897d4e805cb1388ae3ba681f974`
- `cls_0p5-last.pt.part01.zip`, 4435696 bytes, SHA-256 `050fb2f5afa02d96b78528642a3fde589f227b1dfc8805c9807fe3ea64c4966c`, member `cls_0p5-last.pt.part01` 4927598 bytes, member SHA-256 `50ae1bd937f460c2c22dd7ec09c272e0247cedf2f9c6e36a9a65775ff203b446`
- `cls_1p0-last.pt.part00.zip`, 15374830 bytes, SHA-256 `ee00462155c88c97849eb93cd0bbdd583c6a3905cc6b610621f95676aab09bb9`, member `cls_1p0-last.pt.part00` 16777216 bytes, member SHA-256 `daf355812bcb7e576c8e82114e324e6c7bb89119b05b04ae270f4b4039c6d2a8`
- `cls_1p0-last.pt.part01.zip`, 4435577 bytes, SHA-256 `db6e743267a712547f30d0d5f4e84e44d5c2f1348f0f6728f729d476ca84cb83`, member `cls_1p0-last.pt.part01` 4927598 bytes, member SHA-256 `3ffc43f36d5ff1387f16a152da6d9e2ab2e9a404835c499830f813cf671cb18d`

Complete model hashes: `cls_0p5-last.pt` SHA-256 `551e0fd5450ab457a7afaf9cb7f5d0d05d6dd6319dc269d19a6ef36130973974`; `cls_1p0-last.pt` SHA-256 `add42e17aec0a5ffd1cc8032bf07218cefebc19f9632f32b9ff743cb25a84d34`.

All pack files are ordinary git `100644` blobs, not Git LFS, and the full outer upload ZIP is not committed.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion.

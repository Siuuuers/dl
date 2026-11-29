# Classification-gain-r85 seed46 L4 results

Provenance for the returned classification-gain-r85 seed-46 pack. Facts below are transcribed from the returned files and the Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only. Nothing is automatically promoted.

- Official seed-46 run on an authorized NVIDIA L4 after A100 was unavailable. Hostname `f35892b0029a`, UUID `GPU-d44eadd3-5573-e515-0f14-040267d2480d`, 23034 MiB, driver 580.82.07, CUDA 13.0, about 52 GiB RAM. Colab forced High-RAM on for L4; nothing purchased.
- Drive copy https://colab.research.google.com/drive/1T_r2lY5yZ1fREKPYNZNjT6wMaxFUsnPY?authuser=1, account gloriawingyin@gmail.com.
- Notebook pin `00c75e766804864316faf01822e4145ec4b421e4`. Verified `SOURCE_COMMIT` `efc690a470b234c0e6acffaa2c7f986b53408dcb` (also `source.json` `commit`). Driver SHA-256 `54970c5823db11ecaa92446624141ac81dcd6fda9113a138a8636ea934d266e4` (`source.json` `driver_sha256`). `plan_sha256` `f8558024e78af32b9204a908415887f7d5bc2e8223496ec69064075a4824b634`.
- Runtime, transcribed from `summary.json` `runtime` and both arm receipts: Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130, Ultralytics 8.4.182, Pillow 13.0.0, numpy 2.4.6, opencv-python 5.0.0.93. GPU NVIDIA L4, CUDA 13.0, cuDNN 92800.
- Result schema `classification-gain-r85-result-v1`, `status` completed, `training` true, `training_seed` 46, `automatic_promotion` false, `development_only` true, transcribed from `summary.json`. Both arm receipts `status` complete (30 epochs, 1050 batches, 78 steps, 4110 images, equal `initial_state_sha256` `5268194c14264aed09912980a0f9678c4705836c8cf864c5db9d28953fc00011`). `cpu-guard.json` `status` passed. Primary reference r73; sensitivity references supplied664, frozen666, r50, transcribed from `summary.json` `measurement.protocol`.
- Outer upload ZIP `baomai-classification-gain-r85-seed46-upload.zip`, 43431703 bytes, SHA-256 `01a3798899ce6088fe097e7b03c04c9c3264ebba317a565d063dfd398106f840`. That wrapper is not committed here. This pack follows the notebook return layout: extract only the outer upload ZIP and commit its evidence ZIP, `return-manifest.json`, and the wrapped checkpoint parts. Schema `paired-model-return-r61-v1`, `status` completed.
- Evidence ZIP `baomai-classification-gain-r85-seed46-results.zip`, 3805529 bytes, SHA-256 `d0562da2c2b55135db5a21e72a44749d3b418f02c901ec08e5eab011325ba151`.
- Complete models, transcribed from `return-manifest.json` (do not unwrap the part ZIPs in this repository): `cls_0p5-last.pt` 21704814 bytes, SHA-256 `d0cb25da4a5d29bcd038e8922c6e6aeaf26e2e938ddac827cd49a9282b3ebcd5`; `cls_1p0-last.pt` 21704814 bytes, SHA-256 `e10857f7158f46779cb6209b466253d22c4f4480791da61f3d85cb9eb3796318`.
- This pull request is based on current `main` `b4df76935178de5a122119aea48e85d2d661effc`. This results pack does not merge, close, or edit earlier PRs, including results PR 161 (https://github.com/Siuuuers/dl/pull/161), results PR 160 (https://github.com/Siuuuers/dl/pull/160), results PR 159 (https://github.com/Siuuuers/dl/pull/159), results PR 158 (https://github.com/Siuuuers/dl/pull/158), results PR 157 (https://github.com/Siuuuers/dl/pull/157), source PR 156 (https://github.com/Siuuuers/dl/pull/156), and draft PR 151 (https://github.com/Siuuuers/dl/pull/151), which are left untouched.

Printed evaluation table, transcribed from `summary.json` `measurement.references` (`detection.fn` / `detection.fp` as misses / extras, `detection.duplicate_fp` as duplicates, and `pairs` within 5 px / within 10 px over eligible). These are transcribed only and are not a selection or promotion:

| Reference | arm | output | misses | extras | duplicates | pair5 | pair10 |
|---|---|---|---|---|---|---|---|
| frozen666 | cls_0p5 | original | 38 | 62 | 14 | 517/584 | 573/584 |
| frozen666 | cls_0p5 | two_view | 38 | 62 | 14 | 523/584 | 575/584 |
| frozen666 | cls_1p0 | original | 35 | 58 | 14 | 515/584 | 576/584 |
| frozen666 | cls_1p0 | two_view | 35 | 58 | 14 | 523/584 | 577/584 |
| r50 | cls_0p5 | original | 15 | 51 | 13 | 570/583 | 582/583 |
| r50 | cls_0p5 | two_view | 15 | 51 | 13 | 572/583 | 583/583 |
| r50 | cls_1p0 | original | 14 | 49 | 13 | 569/583 | 582/583 |
| r50 | cls_1p0 | two_view | 14 | 49 | 13 | 570/583 | 583/583 |
| r73 | cls_0p5 | original | 18 | 50 | 13 | 570/583 | 582/583 |
| r73 | cls_0p5 | two_view | 18 | 50 | 13 | 572/583 | 583/583 |
| r73 | cls_1p0 | original | 17 | 48 | 13 | 569/583 | 582/583 |
| r73 | cls_1p0 | two_view | 17 | 48 | 13 | 570/583 | 583/583 |
| supplied664 | cls_0p5 | original | 50 | 76 | 12 | 506/584 | 564/584 |
| supplied664 | cls_0p5 | two_view | 50 | 76 | 12 | 513/584 | 566/584 |
| supplied664 | cls_1p0 | original | 47 | 72 | 12 | 504/584 | 567/584 |
| supplied664 | cls_1p0 | two_view | 47 | 72 | 12 | 513/584 | 568/584 |

r73 diagnostics, transcribed from `summary.json` `measurement.r73_diagnostics` and `measurement.r73_detection_changes`: both arms had 0 invalid outputs and 0 empty-scene outputs. Partial-front groups were 18 fronts with 0 visible corners (13 matched on both arms) and 57 with 1 visible corner (44 matched for cls_0p5, 45 for cls_1p0); all 583 fronts with 2 visible corners matched. Relative to the control, the candidate gained detection `new_000008/R007` and lost none.

The notebook caveats, transcribed verbatim:

This is a prepared experiment. No GPU training or recognition improvement is claimed. Run seed 46 first. Seed 47 is fixed in advance for a separate confirmation if the first comparison is useful.

The change tests classification strength relative to box and corner losses. It doubles foreground and background classification terms together in both native branches. It changes no target assignment, label, geometry loss, architecture, branch-decay schedule, confidence threshold, or checkpoint-selection rule. It is not a new loss and does not correct foreground/background imbalance.

A score is pushed toward its assigned soft target. Doubling this term can strengthen useful corrections and unsuitable corrections, so inspect both misses and extras, with corner quality, before drawing a conclusion.

Training may change future geometry through shared features even though the geometry loss formulas are unchanged.

The training contrast uses the established inference path. The separate corner-qualified suppression experiment is not mixed into this treatment. These are reused development images, so neither one nor two seeds proves generalization to new captures. No model is promoted automatically.

`summary.json` `interpretation`, transcribed verbatim: A paired native gain ablation, not a new loss or a guaranteed duplicate/miss remedy. Global gain preserves foreground/background balance and amplifies both correct and incorrect directions. Shared-feature updates can change future boxes, corners and assignments. Two seeds on reused development images do not establish generalization.

How to reassemble the models from the wrapped parts (do not unwrap the parts in this repository). From `return-manifest.json`: for each of `cls_0p5-last.pt` and `cls_1p0-last.pt`, read the listed `part00.zip` then `part01.zip` in that order; verify each wrapper SHA-256 and size; extract and verify each listed member SHA-256 and size; concatenate the member bytes in that same order; verify each complete model is 21704814 bytes with the SHA-256 below.

Wrapper hashes transcribed from `return-manifest.json`:

- `cls_0p5-last.pt.part00.zip`, 15375502 bytes, SHA-256 `25bef91dcfc604cfce34bbde8c4e03333659f8ccfbb34d9f58b16d5064f11d2f`, member `cls_0p5-last.pt.part00` 16777216 bytes, member SHA-256 `3b129002a5b779a9ed48af0c88b802588d54cc24d2e3860b06e094e1f4af5fa0`
- `cls_0p5-last.pt.part01.zip`, 4436125 bytes, SHA-256 `211b94c0bea2a36ac3a6c6e938ee59e9ed56693b5fe72816bcc82f609456bc64`, member `cls_0p5-last.pt.part01` 4927598 bytes, member SHA-256 `b975e96da68fa079041c16bac63a289ab8f2c1159da282bcb1c4409cd7419ed5`
- `cls_1p0-last.pt.part00.zip`, 15375462 bytes, SHA-256 `139b2c93b971d9445e366217abac97c844375a9edab885f3c880ce1f03230895`, member `cls_1p0-last.pt.part00` 16777216 bytes, member SHA-256 `0f532ecb02fc4b9a8d5ad9f2a9071d4814806beb2a161213ef9dc6d1a898699c`
- `cls_1p0-last.pt.part01.zip`, 4435978 bytes, SHA-256 `9cb995fa403e067f99c7e40ca321d362d26e297b3140798a8ee6c3defb27cafd`, member `cls_1p0-last.pt.part01` 4927598 bytes, member SHA-256 `7ab2d4c539354ca203457a3c106ed69feee334e4a9914777f88eb4ce05bbb302`

Complete model hashes: `cls_0p5-last.pt` SHA-256 `d0cb25da4a5d29bcd038e8922c6e6aeaf26e2e938ddac827cd49a9282b3ebcd5`; `cls_1p0-last.pt` SHA-256 `e10857f7158f46779cb6209b466253d22c4f4480791da61f3d85cb9eb3796318`.

All pack files are ordinary git `100644` blobs, not Git LFS, and the full outer upload ZIP is not committed.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion.

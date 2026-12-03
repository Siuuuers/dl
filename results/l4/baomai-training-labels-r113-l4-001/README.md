# training-labels-r113 L4 results

Provenance for the returned training-labels-r113 official High-RAM NVIDIA L4 pack. Facts below are transcribed from the returned files and the official Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only. Nothing is automatically promoted. PR35 remains selected for training comparisons. Official evaluation uses the current 666-front R111 reference as primary, and one-to-one as the primary head, unless a later pack names otherwise.

- Official r113 training, evaluation and packaging on NVIDIA L4. High-RAM ON (~52 GiB System RAM), 23034 MiB GPU, driver 580.82.07, CUDA 13.0, hostname `d4a4162700f6`, UUID `GPU-5c4f44b5-856b-04dd-f609-f693c3b15285`. Receipts and `evaluation/summary.json` also record GPU `NVIDIA L4`, CUDA 13.0, Python 3.13.16, torch 2.14.1+cu130, and Ultralytics 8.4.182. The official training logs print `CUDA:0 (NVIDIA L4, 22563MiB)`.
- Official Drive copy: https://colab.research.google.com/drive/1qgyoLjtFVziayw1KG4fVKjTHaEiwYOq9?authuser=1 (file ID `1qgyoLjtFVziayw1KG4fVKjTHaEiwYOq9`), title Copy of baomai_training_labels_r113.ipynb, account GloriaWingyin@gmail.com authuser=1. Launcher pin was notebook-publish commit `a15ddaf8b2f40b4d98cd358b0d15520f96d80a68` (`notebooks/baomai_training_labels_r113.ipynb`). Executable `SOURCE_COMMIT` / verified immutable source `c9390e0f4f03ec1fce69006091f5bdade5ac085f` (distinct from the pin). Driver `scripts/run_training_labels_r113.py` SHA-256 `c1f48363cd61258f4cdd616a29b2a9f17ce627522ddeff2fa6aab2fb1bd24402`, also confirmed from the returned evidence source copy (`source/scripts/run_training_labels_r113.py`, 69298 bytes, same SHA-256) and from `staging.json` `source_files_sha256`. Results path `/content/baomai-training-labels-r113/work`. This results pack does not merge, close, or edit any source pull request.
- The official notebook packaged the outer upload ZIP `baomai-training-labels-r113-upload.zip` from that completed run. The collected file is 139408711 bytes. The upload ZIP appeared in the work folder at 09:36:12 Asia/Hong_Kong on 3 Dec 2026. The official runtime was left connected after collection; release is a later step, not part of this results pack.
- Returned work logs record `R113 source and fixed protocol verified: c9390e0f4f03ec1fce69006091f5bdade5ac085f`. `logs/candidate.txt` records a full fixed-budget train on this official session: “200 epochs completed in 1.822 hours” and “candidate train verified 463 updates” (candidate receipt `elapsed_seconds` 6572.771011683). `logs/reference.txt` records “200 epochs completed in 1.819 hours” and “reference train verified 463 updates” (reference receipt `elapsed_seconds` 6561.952645793). CPU-prefix receipts are present with `status` prefix-complete (2 batches / 2 steps / 4 images per arm). Trial / GPU-prefix receipts are present with `status` prefix-complete (4 batches / 4 steps / 16 images per arm). CPU and GPU prefixes are separate execution checks, not recognition-accuracy results.
- Both completed training arms have receipt `status` complete, schema `training-labels-r113-training-receipt-v1`, executable source `c9390e0f4f03ec1fce69006091f5bdade5ac085f`, epochs 1–200, 463 updates, 28400 image presentations, 7200 batches, and `focal_beta` 2 on both arms. Shared receipt `initial_state_sha256` and `construction_state_sha256` `5268194c14264aed09912980a0f9678c4705836c8cf864c5db9d28953fc00011`, and shared `staging_sha256` `4d1fb4b206838047eb4d8e15a43676a1d8035d477d563140b928ba14770c438a`. Candidate `consumed_batches_sha256` `847e78322d2d8e9e4f902333840e6ce740585f2fe6021e444240f1d012d8c399`; reference `consumed_batches_sha256` `1b6ae8b5b430d2aa39289a4017846cde59800b5ba5f907aed2480638149739aa`. Both arms use the same supplied cassette epoch 173 initializer `cassette_lower_epoch173.pt` SHA-256 `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e`, policy `supplied_cassette`. The loader records a 142-photo training set including 13 empty photographs, with `exact_image_and_label_bytes` true, and a shared 20-photo / 664-front native validation set (`entries_sha256` `0f7a19a38d51132521399f8b0a1686c995a27577e0ed90d0383fe79fb5f66fa4`). Candidate training counts are `[142, 3998, 7259, 737, 13]`; reference training counts are `[142, 3999, 7259, 739, 13]`. Returned `paired-training-trace.json` records `same_augmented_image_tensors` true, `unamended_image_labels_equal` true, amended-image exposures 200 for both `new_000041` and `new_000114`, and amended-image label-different batches 200 for `new_000041` and 189 for `new_000114`. Protocol question: “Effect of the two frozen R113 TRAIN corrections under the established R104 recipe.” Checkpoint selection is the fixed final epoch-200 native EMA `last.pt`. Peak CUDA memory allocated is 7354432512 bytes on both completed arms.
- Return-manifest schema `training-labels-r113-return-v1`, `status` completed, 4853 bytes, SHA-256 `1fdb42a7a8010cd60d2b04b8557c300f20265b2eed92fb5f98e2cefa0e93cb00`. Manifest instructions: "Upload every extracted member of the outer ZIP together. Use manifest part order. No manual splitting is needed."
- Outer upload ZIP `baomai-training-labels-r113-upload.zip`, 139408711 bytes, SHA-256 `e4c23217327e6597cd6caa8a3f2ece0dbb7d6c36dba8ab683c05ac70cec24ef0`, MD5 `47274ec4fc34924b539ccb7bc19538b3`, `unzip -t` OK, 11 entries. That wrapper is not committed here. Extract only the outer upload ZIP and commit its evidence-part wrapper ZIPs, both complete checkpoint model-part ZIPs, and `return-manifest.json`. Leave the part ZIPs wrapped. Do not unwrap, concatenate, or commit the inner `baomai-training-labels-r113-results.zip` or raw `.pt` files.
- Outer upload ZIP members, in archive order: `baomai-training-labels-r113-results.part000001.zip` through `baomai-training-labels-r113-results.part000006.zip`, `candidate-last.pt.part00.zip`, `candidate-last.pt.part01.zip`, `reference-last.pt.part00.zip`, `reference-last.pt.part01.zip`, and `return-manifest.json`.
- Evidence archive recorded in the manifest, not committed here: `baomai-training-labels-r113-results.zip`, 99762390 bytes, SHA-256 `4058794c17ac7fc75cdc23bf2b5d3051fb0c9fa849c22de8da896de21d2c14d1`. The committed pack keeps that archive as six wrapped part ZIPs. That inner archive was reassembled only to transcribe metrics and was not added to this branch.
- Complete models, transcribed from `return-manifest.json` (do not unwrap the part ZIPs in this repository): `candidate-last.pt` 21740718 bytes, SHA-256 `8f80e4ed6746f1dd2e7d23b524954f04c548c98cd8a999e6015861ab3b23222f`; `reference-last.pt` 21740718 bytes, SHA-256 `43bbe3e276a91aa55e0ad7ceb88b268df324fa05971e605006b3519c5a77d8ff`. Those SHA-256 values also match `evaluation/summary.json` `model_sha256` and the completed-arm receipt `fit/weights/last.pt` artifacts.
- Official r113 evaluation uses R111 as `primary_reference` and one-to-one as `primary_head`, with one-to-many secondary, on the same raw outputs. This is a 666-front / 20-photograph development evaluation. Protocol `native_validation_reference` is `supplied664` for native training validation, which is distinct from the R111 evaluation reference. Arms are “R113 two-file TRAIN overlay” versus “actual R104 TRAIN labels”, with frozen TRAIN corrections only on `new_000041` and `new_000114`. Training overlay manifest `data/reviews/training-fronts-2026-12-03-r113/manifest.json`, SHA-256 `ddfce8ed6c9d0cae43648739cbc5f19a25ff2280bbc0a58fed7bc513f16dfa97`. Protocol SHA-256 `f9ce84092e6bc07d88ee72a9cad21c9fbde84f742a8db7665f6724a02fd465a3`, schema `training-labels-r113-protocol-v1`. Results schema `training-labels-r113-results-v1`.
- This pull request is based on current `main` `b4df76935178de5a122119aea48e85d2d661effc`. This results pack does not merge, close, or edit earlier PRs, including official results PR 181 (https://github.com/Siuuuers/dl/pull/181), results PR 175 (https://github.com/Siuuuers/dl/pull/175), results PR 172 (https://github.com/Siuuuers/dl/pull/172), results PR 168 (https://github.com/Siuuuers/dl/pull/168), source PR 167 (https://github.com/Siuuuers/dl/pull/167), and draft PRs 151 (https://github.com/Siuuuers/dl/pull/151) and 180 (https://github.com/Siuuuers/dl/pull/180), which are left untouched.

Printed evaluation metrics, transcribed from `evaluation/summary.json` in the returned evidence (`detection.fn` as misses, `detection.duplicate_fp` as duplicates, `detection.other_fp` as other extras, and `pairs`), with no promotion claim. Official r113 evaluation uses R111 as primary reference and one-to-one as primary head; one-to-many is secondary, on the same raw outputs.

| Reference | arm | output | misses | duplicates | other extras | eligible | returned_pairs | missed_box | matched_pair_unavailable | within5 | within10 | over5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r111 | reference | one2one | 11 | 3 | 18 | 583 | 583 | 0 | 0 | 567 | 582 | 16 |
| r111 | reference | one2many | 8 | 3 | 28 | 583 | 583 | 0 | 0 | 570 | 582 | 13 |
| r111 | candidate | one2one | 10 | 0 | 15 | 583 | 583 | 0 | 0 | 570 | 583 | 13 |
| r111 | candidate | one2many | 7 | 1 | 24 | 583 | 583 | 0 | 0 | 571 | 583 | 12 |

The same `evaluation/summary.json` `measurement.paired_changes` records under r111:

- one2one `gained_reference_ids`: `new_000008/R036`, `new_000010/R034`. `lost_reference_ids`: `new_000008/R033`. Complete-pair within10 gained `new_000008/R017` and lost none. Complete-pair within5 gained `new_000008/R019`, `new_000008/R028`, `new_000010/R010`, `new_000010/R012`, `new_000010/R027`, `new_000056/R009`, `new_000056/R017`, `new_000059/R001` and lost `new_000008/R003`, `new_000008/R004`, `new_000008/R010`, `new_000008/R015`, `new_000053/R021`.
- one2many `gained_reference_ids`: `new_000008/R036`, `new_000009/R057`. `lost_reference_ids`: `new_000008/R001`. Complete-pair within10 gained `new_000008/R017` and lost none. Complete-pair within5 gained `new_000008/R019`, `new_000010/R027`, `new_000055/R021`, `new_000059/R001` and lost `new_000008/R004`, `new_000053/R021`, `new_000059/R006`.

These identities are recorded only. They are not a claim of improvement or a promotion decision.

Transcribed compact print from those `evaluation/summary.json` fields:

```
Annotation reference: r111
reference one2one misses 11 duplicates 3 other extras 18 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 16, 'returned_pairs': 583, 'within10': 582, 'within5': 567}
reference one2many misses 8 duplicates 3 other extras 28 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 13, 'returned_pairs': 583, 'within10': 582, 'within5': 570}
candidate one2one misses 10 duplicates 0 other extras 15 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 13, 'returned_pairs': 583, 'within10': 583, 'within5': 570}
candidate one2many misses 7 duplicates 1 other extras 24 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 12, 'returned_pairs': 583, 'within10': 583, 'within5': 571}
```

Protocol caveats, with no accuracy or promotion claim, following the official notebook and the returned `README.txt`:

This is a prepared experiment, not evidence of improvement.

Verbatim returned `README.txt`:

```
Actual R104 TRAIN labels versus the frozen two-file R113 amendment. Same142images and beta2QFL.
Fixed200epochs,463updates,28400image presentations perarm. Identical initial states and consumed image pixels.
R111666-front development evaluation. One-to-one primary, one-to-many secondary. No automatic model promotion.
CPU/GPU prefixes are separate execution checks. Final metrics do not prove independent-scene generalization or convergence.
```

The schedule preserves the completed R104 200-epoch recipe. Fresh optimization from the same supplied checkpoint in both arms, not random initialization or historical optimizer continuation. Protocol `convergence_or_random_initialization_claim` is false.

CPU and GPU prefixes are separate execution checks, not full-resolution or recognition-accuracy results. Protocol `cpu_prefix.not_a_full_resolution_or_recognition_result` is true.

Main outcomes are missed fronts, duplicates and other extras; five-pixel corner accuracy is secondary.

The twenty evaluation photographs are development images. Protocol `development_only` is true.

No model is automatically promoted. Protocol `automatic_promotion` is false.

PR35 remains selected for training comparisons.

Official r113 evaluation uses R111 as primary reference and one-to-one as primary head; one-to-many is secondary, on the same raw outputs.

How to reassemble the evidence archive and models from the wrapped parts (do not unwrap the parts in this repository). From `return-manifest.json`: use the manifest list in strict ascending index; verify each wrapper and member, then concatenated bytes. Evidence and models are already wrapped. No manual splitting is needed.

Wrapper hashes transcribed from `return-manifest.json`:

- `baomai-training-labels-r113-results.part000001.zip`, 16777414 bytes, SHA-256 `72e2255165d999f9c38be12bbfff702cb61b08226eeca64068485d094cd8fe55`, member `baomai-training-labels-r113-results.zip.part000001` 16777216 bytes, member SHA-256 `c7059025605bb4aa5a0485484e2ffd2ceca2fdf8bc852826bbcfa58089297ec2`
- `baomai-training-labels-r113-results.part000002.zip`, 16777414 bytes, SHA-256 `cbd28716d1c14c723d4b23c67565be6fe838715624f4566d5da8493f68da9c35`, member `baomai-training-labels-r113-results.zip.part000002` 16777216 bytes, member SHA-256 `8ac220bd0eca2f653680188c395c34de47900a0b81f48602441cc177bdb9f9de`
- `baomai-training-labels-r113-results.part000003.zip`, 16777414 bytes, SHA-256 `dff1b08f173b292bef0b68fe45d2b705e9822b274aca5cf99c3fb2563b9a4439`, member `baomai-training-labels-r113-results.zip.part000003` 16777216 bytes, member SHA-256 `18c2631e79af71492e49183e0c79aaef8ea84740296400d11953ab6fcafc2edb`
- `baomai-training-labels-r113-results.part000004.zip`, 16777414 bytes, SHA-256 `7302a8e5d656ab5f640f80aa26b04f44497fb076f6fa5b3a0317b310b309d50b`, member `baomai-training-labels-r113-results.zip.part000004` 16777216 bytes, member SHA-256 `51af41a8688e56b09737d2867d85c508c832e1a95954733728a9a2ea57e1034b`
- `baomai-training-labels-r113-results.part000005.zip`, 16777414 bytes, SHA-256 `462ae15b95f7017a08f16a55c8e745c19573e05076d50fdadd3356e4b940836a`, member `baomai-training-labels-r113-results.zip.part000005` 16777216 bytes, member SHA-256 `c7d07994e2c05ab537591b81ea2a918653f6b8ea2936f5d4ee699bb3dafcd175`
- `baomai-training-labels-r113-results.part000006.zip`, 15876508 bytes, SHA-256 `587259d0a813f50f5d0f54d025608447cc7292352b4b8f5adaf89d7830319f9b`, member `baomai-training-labels-r113-results.zip.part000006` 15876310 bytes, member SHA-256 `f225b7833ce8b8db4336d12c79927f782cfa9f2f2ac3546428a80c11a93ddde5`
- `candidate-last.pt.part00.zip`, 15349703 bytes, SHA-256 `757d4a116c183190a795c284784809db10e7bbe1978c27d50651c20b5583448c`, member `candidate-last.pt.part00` 16777216 bytes, member SHA-256 `dc850ae1a163346bbec48184e9317d41abc8f8472c360773aa5df5dcef9194df`
- `candidate-last.pt.part01.zip`, 4469644 bytes, SHA-256 `687cddac6303f3d97f9240330170bfc94e36a42128ec20aacfd2e0d03be7535b`, member `candidate-last.pt.part01` 4963502 bytes, member SHA-256 `bff261e7a36dce6f7c8775e66e97d83ac850210ab6931373dd3682662b717339`
- `reference-last.pt.part00.zip`, 15349202 bytes, SHA-256 `83ee827959546a0484a9f28afd0c08b1546c6a4d7486fa9df49f4ed0ab3758a5`, member `reference-last.pt.part00` 16777216 bytes, member SHA-256 `b656f0770737de725b6ed6a414dff02c8800e0e3d011fd9aefdc34c3e0936e05`
- `reference-last.pt.part01.zip`, 4470009 bytes, SHA-256 `81e80fbb1e359c56ac8f89119e6c6f106d221a54c93fc58a03a9d46881a1355b`, member `reference-last.pt.part01` 4963502 bytes, member SHA-256 `2375fc5280df78c0036c31a9c32488f523c823d9705f82dad84be1ecf84d5a79`

Complete hashes: evidence `baomai-training-labels-r113-results.zip` SHA-256 `4058794c17ac7fc75cdc23bf2b5d3051fb0c9fa849c22de8da896de21d2c14d1`; `candidate-last.pt` SHA-256 `8f80e4ed6746f1dd2e7d23b524954f04c548c98cd8a999e6015861ab3b23222f`; `reference-last.pt` SHA-256 `43bbe3e276a91aa55e0ad7ceb88b268df324fa05971e605006b3519c5a77d8ff`.

All pack files are ordinary git `100644` blobs, not Git LFS, and the full outer upload ZIP is not committed.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion.

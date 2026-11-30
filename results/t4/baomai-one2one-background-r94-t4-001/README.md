# one2one-background-r94 T4 results

Provenance for the returned one2one-background-r94 official T4 pack. Facts below are transcribed from the returned files and the official Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only. Nothing is automatically promoted. PR35 remains selected for training comparisons.

- Official r94 evaluation and packaging on Tesla T4, hostname `9860273abc5b`, UUID `GPU-3584dac5-7938-0236-2757-eedd37cc3fb7`, driver 580.82.07, CUDA 13.0, High-RAM off (12.7 GB class), at evaluate/download 15:09–15:17 HKT (Asia/Hong_Kong) on 30 Nov 2026. Official Run all finished on this T4. All four official code cells had green checks and no errors.
- Drive copy https://colab.research.google.com/drive/1MW5Ckj-TTkW5XHlvl3Zj0Kgc1fBMIv0q?authuser=1, title Copy of baomai_one2one_background_r94.ipynb, account gloriawingyin@gmail.com authuser=1. The official notebook ran from the Drive-backup source change on unmerged PR 167 (https://github.com/Siuuuers/dl/pull/167), branch `cursor/r94-drive-backup-1e82`. Executable `SOURCE_COMMIT` verified in cell 1: `e480f316ce85b950a07a073444db7b5cbf93d01d`. This results pack does not merge PR 167 and is not that source pull request.
- Cell 1: Mounted at `/content/drive`. Verified source: `e480f316ce85b950a07a073444db7b5cbf93d01d`. Results: `/content/baomai-one2one-background-r94/work`. Completed-arm backup: `/content/drive/MyDrive/baomai-one2one-background-r94/one2one-background-r94`.
- Cell 2: Verified identical 142-photo / 3999-front training sets, including 13 empty photographs. Native criterion and CPU loader gates passed. No training accuracy has been measured.
- Cell 3 completed in 1m because it resumed already-complete arms from the Drive backup. An earlier official L4 run had finished training both arms but never evaluated or downloaded; those `/content` checkpoints were lost when that VM died. This T4 host did not train 30 epochs from scratch, and this T4 session ran evaluate/package/download rather than a from-scratch 30-epoch train on `9860273abc5b`. Evaluation used verified completed arms restored from the Drive backup. Cell 3 printed: reference complete epochs 30 updates 80 presentations 4260; candidate complete epochs 30 updates 80 presentations 4260. Both completed arms passed paired initializer, sample-order and consumed-tensor checks.
- Return-manifest schema `one2one-background-r94-return-v1`, `status` completed, 5018 bytes, SHA-256 `014a3a88d9091bacb8783ff67fb7cf15ae75f5dd18a545d95b914f2951f57e2f`.
- Outer upload ZIP `baomai-one2one-background-r94-upload.zip`, 134142118 bytes, SHA-256 `2fc5815ff9a31d3ebbf02ad331c58da6e53d5195c607be62ee55f98a224ae359`. That wrapper is not committed here. Extract only the outer upload ZIP and commit its evidence-part wrapper ZIPs, both complete checkpoint model-part ZIPs, and `return-manifest.json`. Leave the part ZIPs wrapped. Do not unwrap, concatenate, or commit the inner `baomai-one2one-background-r94-results.zip` or raw `.pt` files.
- Evidence archive recorded in the manifest, not committed here: `baomai-one2one-background-r94-results.zip`, 94512603 bytes, SHA-256 `7d8307692c465b147f3eede30e8ff501dffbbe7a36d7b852e4c8c618e7f52f22`. The committed pack keeps that archive as six wrapped part ZIPs.
- Complete models, transcribed from `return-manifest.json` (do not unwrap the part ZIPs in this repository): `candidate-last.pt` 21704750 bytes, SHA-256 `6b9924247aa911ee667a9795ac173dbc242d3f872aeac8be3fbd8c313807ab3d`; `reference-last.pt` 21704750 bytes, SHA-256 `d4cba433d2089e87b002a31025285bde1d167bf0848db8711d6f7244cd4567a0`.
- Official r94 evaluation uses R73 as primary and R50 as sensitivity on the same raw outputs.
- This pull request is based on current `main` `b4df76935178de5a122119aea48e85d2d661effc`. This results pack does not merge, close, or edit earlier PRs, including source PR 167 (https://github.com/Siuuuers/dl/pull/167), results PR 166 (https://github.com/Siuuuers/dl/pull/166), results PR 165 (https://github.com/Siuuuers/dl/pull/165), results PR 164 (https://github.com/Siuuuers/dl/pull/164), results PR 163 (https://github.com/Siuuuers/dl/pull/163), results PR 161 (https://github.com/Siuuuers/dl/pull/161), results PR 160 (https://github.com/Siuuuers/dl/pull/160), results PR 159 (https://github.com/Siuuuers/dl/pull/159), results PR 158 (https://github.com/Siuuuers/dl/pull/158), results PR 157 (https://github.com/Siuuuers/dl/pull/157), and draft PR 151 (https://github.com/Siuuuers/dl/pull/151), which are left untouched.

Printed evaluation metrics, transcribed from cell 4 visible `print()` output. These are transcribed only and are not a selection or promotion. R73 is primary; R50 is sensitivity, on the same raw outputs.

| Reference | arm | output | misses | duplicates | other extras | eligible | returned_pairs | missed_box | matched_pair_unavailable | within5 | within10 | over5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r73 | reference | one2one | 24 | 1 | 27 | 583 | 582 | 1 | 0 | 567 | 581 | 15 |
| r73 | reference | one2many | 20 | 0 | 42 | 583 | 583 | 0 | 0 | 567 | 582 | 16 |
| r73 | candidate | one2one | 33 | 0 | 20 | 583 | 582 | 1 | 0 | 567 | 581 | 15 |
| r73 | candidate | one2many | 21 | 0 | 41 | 583 | 583 | 0 | 0 | 567 | 582 | 16 |
| r50 | reference | one2one | 21 | 1 | 28 | 583 | 582 | 1 | 0 | 567 | 581 | 15 |
| r50 | reference | one2many | 17 | 0 | 43 | 583 | 583 | 0 | 0 | 567 | 582 | 16 |
| r50 | candidate | one2one | 30 | 0 | 21 | 583 | 582 | 1 | 0 | 567 | 581 | 15 |
| r50 | candidate | one2many | 18 | 0 | 42 | 583 | 583 | 0 | 0 | 567 | 582 | 16 |

Verbatim cell 4 print:

```
Annotation reference: r73
reference one2one misses 24 duplicates 1 other extras 27 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 1, 'over5': 15, 'returned_pairs': 582, 'within10': 581, 'within5': 567}
reference one2many misses 20 duplicates 0 other extras 42 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 16, 'returned_pairs': 583, 'within10': 582, 'within5': 567}
candidate one2one misses 33 duplicates 0 other extras 20 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 1, 'over5': 15, 'returned_pairs': 582, 'within10': 581, 'within5': 567}
candidate one2many misses 21 duplicates 0 other extras 41 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 16, 'returned_pairs': 583, 'within10': 582, 'within5': 567}

Annotation reference: r50
reference one2one misses 21 duplicates 1 other extras 28 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 1, 'over5': 15, 'returned_pairs': 582, 'within10': 581, 'within5': 567}
reference one2many misses 17 duplicates 0 other extras 43 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 16, 'returned_pairs': 583, 'within10': 582, 'within5': 567}
candidate one2one misses 30 duplicates 0 other extras 21 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 1, 'over5': 15, 'returned_pairs': 582, 'within10': 581, 'within5': 567}
candidate one2many misses 18 duplicates 0 other extras 42 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 16, 'returned_pairs': 583, 'within10': 582, 'within5': 567}
```

Protocol caveats, with no accuracy or promotion claim:

This is a prepared experiment, not evidence of improvement.

Main outcomes are missed fronts, duplicates and other extras; five-pixel corner accuracy is secondary.

The twenty evaluation photographs are development images.

No model is automatically promoted.

PR35 remains selected for training comparisons.

Official r94 evaluation uses R73 as primary and R50 as sensitivity on the same raw outputs.

Assignments can evolve differently after optimization.

Global gradient clipping remains active and may couple effective updates across parameter groups.

How to reassemble the evidence archive and models from the wrapped parts (do not unwrap the parts in this repository). From `return-manifest.json`: use the manifest list in strict ascending index; verify each wrapper and member, then concatenated bytes. Evidence and models are already wrapped. No manual splitting is needed.

Wrapper hashes transcribed from `return-manifest.json`:

- `baomai-one2one-background-r94-results.part000001.zip`, 16777418 bytes, SHA-256 `5ac27474c411c49c916da1f78f1f5051689610c7a5f544707a62dac5851a0484`, member `baomai-one2one-background-r94-results.zip.part000001` 16777216 bytes, member SHA-256 `6d92ea332633ac44cfd4b6b1d1f16bc4f700fed462ae83a14abb97b9052d546d`
- `baomai-one2one-background-r94-results.part000002.zip`, 16777418 bytes, SHA-256 `725ae576efbd59623741c978f03c7574cc173b7877bf6ec5e90b421178d9c0f5`, member `baomai-one2one-background-r94-results.zip.part000002` 16777216 bytes, member SHA-256 `3e3d8298e50b4cf702e3fd971b34b50ce01334b62646ba6872d1d97740dabed9`
- `baomai-one2one-background-r94-results.part000003.zip`, 16777418 bytes, SHA-256 `7281adf380d8897fa55e6bf245a061a3fcc40fe3c6204fc77eaeaef92e753ba7`, member `baomai-one2one-background-r94-results.zip.part000003` 16777216 bytes, member SHA-256 `c79388f33fbd60c7d6b1e02aaa283d25208c01ebc236742be958f246241d542c`
- `baomai-one2one-background-r94-results.part000004.zip`, 16777418 bytes, SHA-256 `6d573150585caa3523bd48eec22ed09c932eeb9383e9c335d3ee2c38f8761be9`, member `baomai-one2one-background-r94-results.zip.part000004` 16777216 bytes, member SHA-256 `91037800a85f99b012141ebd7a9affd78e67c60992f06bb4c6178c793cf6c3dd`
- `baomai-one2one-background-r94-results.part000005.zip`, 16777418 bytes, SHA-256 `fd25309d424c050e7fa74363bf186418c6998f801009296cd5eb63ae721a517b`, member `baomai-one2one-background-r94-results.zip.part000005` 16777216 bytes, member SHA-256 `d616efd9f7a3b231d56f920cb2e3b4ebaaf7b8a35b0b9f7a828856be8a4d6192`
- `baomai-one2one-background-r94-results.part000006.zip`, 10626725 bytes, SHA-256 `99c574ceaa7aee73e44c1f23dc26fbd2e7fa4fa11af10737fca5f59d736ea51d`, member `baomai-one2one-background-r94-results.zip.part000006` 10626523 bytes, member SHA-256 `1174c2c2fbbdffd888828db44eb54aca14a23c48bf0ad187b4fc4fc6c9a44714`
- `candidate-last.pt.part00.zip`, 15374855 bytes, SHA-256 `23ca69faef9243eaaa77b7b58d70f26fd171079a4a4e43fad124ed9fd36fe2cd`, member `candidate-last.pt.part00` 16777216 bytes, member SHA-256 `69bc8a434215f38a97137b946da8aebaf009f14ca3b8aa854f3a09459e48b64e`
- `candidate-last.pt.part01.zip`, 4435958 bytes, SHA-256 `3b4bbef4b280a663d10874a684b237ec8daabb4d35114d0cc51d2ddf4d6c3e71`, member `candidate-last.pt.part01` 4927534 bytes, member SHA-256 `a77f42ddffe3a79dc2a34c039d9ce797374d834f7e05951991e8c9899a317fb5`
- `reference-last.pt.part00.zip`, 15374898 bytes, SHA-256 `e3e1df0c9d4618a4701dc4580373f87f37851ff3ca59b1244c1a9077d6c09cbb`, member `reference-last.pt.part00` 16777216 bytes, member SHA-256 `3b62d45dbdc976714d69cd3fb91c19cdd30de71c51d2328c4ab04f70cc4fe976`
- `reference-last.pt.part01.zip`, 4435828 bytes, SHA-256 `3487931f730159058a8d91e11658005f72d76dc9f9a69896bacc3f41d91daff1`, member `reference-last.pt.part01` 4927534 bytes, member SHA-256 `3661fb74f0227f5f6a6f75dbe935d6045b615421b0e5fd76842e0677df6694fb`

Complete hashes: evidence `baomai-one2one-background-r94-results.zip` SHA-256 `7d8307692c465b147f3eede30e8ff501dffbbe7a36d7b852e4c8c618e7f52f22`; `candidate-last.pt` SHA-256 `6b9924247aa911ee667a9795ac173dbc242d3f872aeac8be3fbd8c313807ab3d`; `reference-last.pt` SHA-256 `d4cba433d2089e87b002a31025285bde1d167bf0848db8711d6f7244cd4567a0`.

All pack files are ordinary git `100644` blobs, not Git LFS, and the full outer upload ZIP is not committed.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion.

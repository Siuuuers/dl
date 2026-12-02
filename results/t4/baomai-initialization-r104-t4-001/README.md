# initialization-r104 T4 results

Provenance for the returned initialization-r104 official High-RAM Tesla T4 pack. Facts below are transcribed from the returned files and the official Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only. Nothing is automatically promoted. PR35 remains selected for training comparisons.

- Official r104 training, evaluation and packaging on NVIDIA Tesla T4. High-RAM ON (~50 GiB System RAM), 15360 MiB GPU, compute cap 7.5, driver 580.82.07, CUDA 13.0, hostname `338c50c3e5dd`, UUID `GPU-ed56fd18-480b-51ba-4dd0-e2f96010ccea`. Receipts and `evaluation/summary.json` also record GPU `Tesla T4`, CUDA 13.0, Python 3.13.16, torch 2.14.1+cu130, and Ultralytics 8.4.182. Official cells were not edited.
- Official Drive copy: https://colab.research.google.com/drive/12xC2H__vnA5krTKd3Tx49Xqres2Ss2WR?authuser=1 (file ID `12xC2H__vnA5krTKd3Tx49Xqres2Ss2WR`), title Copy of baomai_initialization_r104.ipynb, account gloriawingyin@gmail.com authuser=1. Launcher pin was notebook-publish commit `79caf3bbce9ba6c698a259523ad237e412e4b3cd`. Executable `SOURCE_COMMIT` / cell 1 verified immutable source `007cecb6e3918b1a1299c31a647648915aa2f0e0` (distinct from the pin). Driver `scripts/run_initialization_r104.py` SHA-256 `86132486c11682b0ccab22765c5e83bd00bb708fd6a7ba81f527266bb69beb34`, also confirmed from the returned evidence source copy. Results path `/content/baomai-initialization-r104/work`. This results pack does not merge, close, or edit any source pull request.
- Persistent Drive backup path: `/content/drive/MyDrive/baomai-initialization-r104`. A first attempt on this same still-live High-RAM T4 VM, around 07:04 Asia/Hong_Kong on 2 Dec 2026, never finished mounting. Official Run all retry started around 09:54 Asia/Hong_Kong on 2 Dec 2026 after an earlier `Drive.mount` `ValueError` on that same VM. Cell 1 printed `Mounted at /content/drive`; `Verified immutable source 007cecb6e3918b1a1299c31a647648915aa2f0e0`; Work `/content/baomai-initialization-r104/work`; Completed-arm backup `/content/drive/MyDrive/baomai-initialization-r104`. The official notebook packaged the outer upload ZIP `baomai-initialization-r104-upload.zip` from that completed run (cell 5/evaluate printed `Verified return: /content/baomai-initialization-r104/work/baomai-initialization-r104-upload.zip`, mtime 2026-12-02 03:53:08 UTC = 11:53:08 Asia/Hong_Kong). Size on Colab Files was 127.47M; the collected file is 133657562 bytes. The Drive `candidate/` backup appeared with `receipt.json` at 11:51:35 Asia/Hong_Kong. The official runtime was left connected after collection; release is a later step, not part of this results pack.
- The official run-pair printed: “Both fixed-budget training arms and their completed backups passed verification.” Returned work logs record `Reusing verified completed reference`, `Reusing verified completed trial-candidate`, and `Reusing verified completed trial-reference`. `logs/candidate.txt` records a full fixed-budget train on this official session: “200 epochs completed in 1.887 hours” and “candidate train verified 463 updates” (candidate receipt `elapsed_seconds` 6813.401071519002). There is no cpu-prefix log in the returned evidence archive; cpu-prefix receipts are present with `status` prefix-complete. Interrupted partial candidates from dead earlier VMs were not continued as completed arms.
- Both completed training arms have receipt `status` complete, schema `initialization-r104-training-receipt-v1`, executable source `007cecb6e3918b1a1299c31a647648915aa2f0e0`, epochs 1–200, 463 updates, 28400 image presentations, 7200 batches, shared `consumed_batches_sha256` `53310504b4cf9250736c4be32da5e570f5d4ad40813ca86e6d0892250727c3c3`, and `focal_beta` 2 on both arms. Candidate initializer is original generic COCO pose `yolo26s-pose.pt` SHA-256 `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646`, receipt `initial_state_sha256` `42cafc2fa8d9acc2724eb455abf6ca79b906ccc6013791abfe12af7e5fa90b3a`. Reference initializer is supplied cassette epoch 173 `cassette_lower_epoch173.pt` SHA-256 `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e`, receipt `initial_state_sha256` `5268194c14264aed09912980a0f9678c4705836c8cf864c5db9d28953fc00011`. The loader records identical 142-photo / 3999-front training sets, including 13 empty photographs, with `exact_image_and_label_bytes` true. CPU and GPU prefixes are separate execution checks, not recognition-accuracy results. Protocol question: “Equal-budget usefulness of supplied cassette versus original generic COCO initialization.” Checkpoint selection is the fixed final epoch-200 native EMA `last.pt`.
- Return-manifest schema `initialization-r104-return-v1`, `status` completed, 4839 bytes, SHA-256 `3f71859626957f6a9391d5282e053b694b362a3fe085ed68f4efad3d6fdf0bbc`. Manifest instructions: "Upload every extracted member of the outer ZIP together. Use manifest part order. No manual splitting is needed."
- Outer upload ZIP `baomai-initialization-r104-upload.zip`, 133657562 bytes, SHA-256 `e0f71a4f1b44173f463c055821907182ef2a47815207484db5d902d4e9b6d1f1`, MD5 `477a5243cef86c74e4931f2c2668556c`, `unzip -t` OK, 11 entries. That wrapper is not committed here. Extract only the outer upload ZIP and commit its evidence-part wrapper ZIPs, both complete checkpoint model-part ZIPs, and `return-manifest.json`. Leave the part ZIPs wrapped. Do not unwrap, concatenate, or commit the inner `baomai-initialization-r104-results.zip` or raw `.pt` files.
- Outer upload ZIP members, in archive order: `baomai-initialization-r104-results.part000001.zip` through `baomai-initialization-r104-results.part000006.zip`, `candidate-last.pt.part00.zip`, `candidate-last.pt.part01.zip`, `reference-last.pt.part00.zip`, `reference-last.pt.part01.zip`, and `return-manifest.json`.
- Evidence archive recorded in the manifest, not committed here: `baomai-initialization-r104-results.zip`, 94002584 bytes, SHA-256 `8e2c825bd0d67627ceeeec2cdb764dfac2a334ceb2ed309d1079b921fe8986d8`. The committed pack keeps that archive as six wrapped part ZIPs.
- Complete models, transcribed from `return-manifest.json` (do not unwrap the part ZIPs in this repository): `candidate-last.pt` 21740718 bytes, SHA-256 `55e072fd0ca985c5437e66a5a61d68889514a202510af735fcee02574b127b2a`; `reference-last.pt` 21740718 bytes, SHA-256 `532faf2b091a9dcd24859c5819bf5a9e5fe1776d311296a95d08eb3204c629b3`.
- Official r104 evaluation uses R102 as `primary_reference` and one-to-one as `primary_head`, with one-to-many secondary, on the same raw outputs. This is a 658-front / 20-photograph development evaluation. Frozen 666 is historical and is not the official r104 primary. Protocol `native_validation_reference` is `supplied664` for native training validation, which is distinct from the R102 evaluation reference.
- This pull request is based on current `main` `b4df76935178de5a122119aea48e85d2d661effc`. This results pack does not merge, close, or edit earlier PRs, including draft source PR 180 (https://github.com/Siuuuers/dl/pull/180), draft PR 179 (https://github.com/Siuuuers/dl/pull/179), results PR 175 (https://github.com/Siuuuers/dl/pull/175), results PR 172 (https://github.com/Siuuuers/dl/pull/172), draft PR 170 (https://github.com/Siuuuers/dl/pull/170), results PR 168 (https://github.com/Siuuuers/dl/pull/168), source PR 167 (https://github.com/Siuuuers/dl/pull/167), results PR 166 (https://github.com/Siuuuers/dl/pull/166), and results PR 165 (https://github.com/Siuuuers/dl/pull/165), which are left untouched.

Printed evaluation metrics, transcribed from `evaluation/summary.json` in the returned evidence (`detection.fn` as misses, `detection.duplicate_fp` as duplicates, `detection.other_fp` as other extras, and `pairs`), with no promotion claim. Official r104 evaluation uses R102 as primary reference and one-to-one as primary head; one-to-many is secondary, on the same raw outputs.

| Reference | arm | output | misses | duplicates | other extras | eligible | returned_pairs | missed_box | matched_pair_unavailable | within5 | within10 | over5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r102 | reference | one2one | 8 | 2 | 26 | 583 | 583 | 0 | 0 | 573 | 582 | 10 |
| r102 | reference | one2many | 4 | 5 | 33 | 583 | 583 | 0 | 0 | 569 | 582 | 14 |
| r102 | candidate | one2one | 13 | 0 | 30 | 583 | 583 | 0 | 0 | 560 | 583 | 23 |
| r102 | candidate | one2many | 11 | 2 | 43 | 583 | 583 | 0 | 0 | 569 | 582 | 14 |

The same `evaluation/summary.json` `measurement.paired_changes` records under r102:

- one2one `gained_reference_ids`: `new_000008/R007`, `new_000087/R048`, `new_000089/R048`. `lost_reference_ids`: `new_000008/R034`, `new_000009/R049`, `new_000009/R055`, `new_000010/R032`, `new_000010/R033`, `new_000010/R034`, `new_000011/R058`, `new_000089/R042`. Complete-pair within10 gained `new_000008/R017` and lost none. Complete-pair within5 gained `new_000008/R017`, `new_000008/R018`, `new_000056/R010`, `new_000056/R017`, `new_000056/R018` and lost `new_000007/R007`, `new_000008/R004`, `new_000008/R005`, `new_000008/R011`, `new_000008/R024`, `new_000008/R025`, `new_000008/R028`, `new_000010/R015`, `new_000010/R027`, `new_000053/R002`, `new_000054/R022`, `new_000055/R021`, `new_000056/R001`, `new_000056/R009`, `new_000056/R019`, `new_000058/R001`, `new_000059/R001`, `new_000089/R026`.
- one2many `gained_reference_ids`: `new_000008/R007`, `new_000011/R060`. `lost_reference_ids`: `new_000008/R033`, `new_000008/R034`, `new_000009/R049`, `new_000009/R055`, `new_000010/R032`, `new_000010/R033`, `new_000011/R055`, `new_000011/R056`, `new_000089/R042`. Complete-pair within10 gained `new_000008/R017` and lost `new_000008/R011`. Complete-pair within5 gained `new_000008/R004`, `new_000008/R010`, `new_000008/R017`, `new_000008/R018`, `new_000055/R020`, `new_000056/R018`, `new_000087/R054` and lost `new_000008/R005`, `new_000008/R024`, `new_000008/R025`, `new_000055/R021`, `new_000056/R009`, `new_000056/R019`, `new_000058/R001`.

These identities are recorded only. They are not a claim of improvement or a promotion decision.

Transcribed compact print from those `evaluation/summary.json` fields:

```
Annotation reference: r102
reference one2one misses 8 duplicates 2 other extras 26 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 10, 'returned_pairs': 583, 'within10': 582, 'within5': 573}
reference one2many misses 4 duplicates 5 other extras 33 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 14, 'returned_pairs': 583, 'within10': 582, 'within5': 569}
candidate one2one misses 13 duplicates 0 other extras 30 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 23, 'returned_pairs': 583, 'within10': 583, 'within5': 560}
candidate one2many misses 11 duplicates 2 other extras 43 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 14, 'returned_pairs': 583, 'within10': 582, 'within5': 569}
```

Protocol caveats, with no accuracy or promotion claim, following the official notebook and the returned `README.txt`:

This is a prepared experiment, not evidence of improvement.

Verbatim returned `README.txt`:

```
Supplied cassette versus original generic COCO initialization. Same reviewed142 training cohort and beta2 QFL.
Fixed200epochs,463updates,28400image presentations perarm. Distinct initial states and identical consumed tensors.
R102658-front development evaluation. One-to-one primary, one-to-many secondary. No automatic model promotion.
CPU/GPU prefixes are separate execution checks. Final metrics do not prove independent-scene generalization or convergence.
```

The schedule is a declared longer equal-budget engineering comparison, not a proven optimum or convergence test. Protocol `convergence_or_random_initialization_claim` is false.

CPU and GPU prefixes are separate execution checks, not full-resolution or recognition-accuracy results.

Main outcomes are missed fronts, duplicates and other extras; five-pixel corner accuracy is secondary.

The twenty evaluation photographs are development images.

No model is automatically promoted.

PR35 remains selected for training comparisons.

Official r104 evaluation uses R102 as primary reference and one-to-one as primary head; one-to-many is secondary, on the same raw outputs.

How to reassemble the evidence archive and models from the wrapped parts (do not unwrap the parts in this repository). From `return-manifest.json`: use the manifest list in strict ascending index; verify each wrapper and member, then concatenated bytes. Evidence and models are already wrapped. No manual splitting is needed.

Wrapper hashes transcribed from `return-manifest.json`:

- `baomai-initialization-r104-results.part000001.zip`, 16777412 bytes, SHA-256 `722de41e4645e78d137be8013a69d5dfa8ac63e823f311d97d767822ea10bbdf`, member `baomai-initialization-r104-results.zip.part000001` 16777216 bytes, member SHA-256 `8035aed66cd203026e0ae7af61daf9ace454b1f902111d2bf6d8b0c9b4e06149`
- `baomai-initialization-r104-results.part000002.zip`, 16777412 bytes, SHA-256 `e69778e39ff7be7a725ca92cf17bc588de98393b0ca09e65dfc23971cf12af49`, member `baomai-initialization-r104-results.zip.part000002` 16777216 bytes, member SHA-256 `5962925c2d8a4ce88d75f1a5703bc61ecaf08ab9ef5a69958877a657f88b9608`
- `baomai-initialization-r104-results.part000003.zip`, 16777412 bytes, SHA-256 `b8fe38e1ee5d3823bf2a12b099131c8b7148890ea766decb4a8a06f83f5977b5`, member `baomai-initialization-r104-results.zip.part000003` 16777216 bytes, member SHA-256 `6ec0bacabd041288e313fd93d6d1fd69b1ff4ed5ca6e4ee682880e363751c654`
- `baomai-initialization-r104-results.part000004.zip`, 16777412 bytes, SHA-256 `1875def04c65ae2eac60a2493a475b75f1070dcea9f1ff1511f4655fd8672833`, member `baomai-initialization-r104-results.zip.part000004` 16777216 bytes, member SHA-256 `3640805d26573d1762503726005e74691730934ae0c71209cad73d5244cbcca7`
- `baomai-initialization-r104-results.part000005.zip`, 16777412 bytes, SHA-256 `08f53326a4ec8185ce814d1cfa0207fedbbfb737ff451c5dfa85c69b468a6fd6`, member `baomai-initialization-r104-results.zip.part000005` 16777216 bytes, member SHA-256 `508613a8a1c798ea25ef1b1aead1a650165f27ab12fbee9eeb7852591ad42b93`
- `baomai-initialization-r104-results.part000006.zip`, 10116700 bytes, SHA-256 `95d4e667ea28dba927c6107ae6f043743c0c0cdf5769faff6acb82bfa360c418`, member `baomai-initialization-r104-results.zip.part000006` 10116504 bytes, member SHA-256 `d38908934b505d8fd7d360f53387d713b529bbb38a0fa77264646d2b0bc2738a`
- `candidate-last.pt.part00.zip`, 15358184 bytes, SHA-256 `371c2652b2167043b1fa466cf99c2dbd35717cbe8a12eabb8865d6417ed14e17`, member `candidate-last.pt.part00` 16777216 bytes, member SHA-256 `266daea672fbc690144ab77abef57a69146d7248e6d0c20d51654de4ed23bc13`
- `candidate-last.pt.part01.zip`, 4469752 bytes, SHA-256 `77bef8c2f26603f61223df62e5e71759f800c938e30747e4efb164891434c342`, member `candidate-last.pt.part01` 4963502 bytes, member SHA-256 `f944757a5760900bf2ee3fc7d5bbee8193081aa7bf565ef5272c74b2931a8631`
- `reference-last.pt.part00.zip`, 15349153 bytes, SHA-256 `96ab45f35d6ab6d3e96ee76c2dd60aa9c38d10a8a66b1d19975f95e67b9438c2`, member `reference-last.pt.part00` 16777216 bytes, member SHA-256 `5ee2d010f9e6b9f11fa3e83a2b4f815b3eaac8a781c61723fac13fa3278fba6e`
- `reference-last.pt.part01.zip`, 4470164 bytes, SHA-256 `7bcef12166ced221c5548dbf93d61fccaa51a3b4c46eea59f7902942175b66cf`, member `reference-last.pt.part01` 4963502 bytes, member SHA-256 `27e180e3347f62e779a22a00a2e7ac555290a18ffd8fd74047d7cd43e4b547ad`

Complete hashes: evidence `baomai-initialization-r104-results.zip` SHA-256 `8e2c825bd0d67627ceeeec2cdb764dfac2a334ceb2ed309d1079b921fe8986d8`; `candidate-last.pt` SHA-256 `55e072fd0ca985c5437e66a5a61d68889514a202510af735fcee02574b127b2a`; `reference-last.pt` SHA-256 `532faf2b091a9dcd24859c5819bf5a9e5fe1776d311296a95d08eb3204c629b3`.

All pack files are ordinary git `100644` blobs, not Git LFS, and the full outer upload ZIP is not committed.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion.

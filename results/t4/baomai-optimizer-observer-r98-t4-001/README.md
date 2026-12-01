# optimizer-observer-r98 T4 results

Provenance for the returned optimizer-observer-r98 official High-RAM Tesla T4 pack. Facts below are transcribed from the returned files and the official Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only. Nothing is automatically promoted.

- Official r98 training, observation, evaluation and packaging on NVIDIA Tesla T4. Colab fell back after A100 / High-RAM A100 were unavailable; the authorized High-RAM T4 was kept. High-RAM ON (~50.99–51.0 GB System RAM), 15360 MiB GPU, compute cap 7.5, driver 580.82.07, CUDA 13.0, hostname `50a114deedf5`, UUID `de5e2416-f12e-0a48-10bd-9f06a5782408`, region asia-southeast1 (`gpu-t4-hm-ass1a0-3mzwzlzun25uc`). Receipts and `evaluation/summary.json` also record GPU `Tesla T4`, CUDA 13.0, Python 3.13.16, torch 2.14.1+cu130, and Ultralytics 8.4.182. Official cells were not edited.
- Official Drive copy: https://colab.research.google.com/drive/17ozi7F4sU8_6IkACD7aUXvpQ1gpVqSaz?authuser=1 (file ID `17ozi7F4sU8_6IkACD7aUXvpQ1gpVqSaz`), account gloriawingyin@gmail.com authuser=1. Launcher pin `d9aac18b7080c89c83d3a772d51ebf706c2f197e`. Executable `SOURCE_COMMIT` / cell 1 verified immutable source `c8046572228878e283380a2a0467898769ea1cf9`. Driver `scripts/run_optimizer_observer_r98.py` SHA-256 `27fea58c8a5842a7f77e7f58ebe1237b95f00ae6b02fbe874c5576568ea29593`, also confirmed from the returned evidence source copy. Results path `/content/baomai-optimizer-observer-r98/work`. This results pack does not merge, close, or edit any source pull request.
- Persistent Drive backup path: `/content/drive/MyDrive/baomai-optimizer-observer-r98`. A first High-RAM T4 session (hostname `b1bb9e207ef2`) died after a Drive mount timeout before training. This published pack is from the later official Run all on hostname `50a114deedf5`, where Drive mounted and train-pair plus evaluate/package completed. The official notebook packaged the outer upload ZIP `baomai-optimizer-observer-r98-upload.zip` from that completed run (mtime 03:36:31 HKT on 1 Dec 2026, Asia/Hong_Kong).
- Both completed arms passed the CPU loader preflight (`status` passed) on identical 142-photo / 3999-front training sets, including 13 empty photographs. CPU passivity (`schema` `optimizer-observer-r98-passivity-v1`, `status` passed) confirmed bitwise state and loss passivity for both arms at reduced resolution; that guard and the GPU resource trial are separate disposable runs, not recognition-accuracy results. Receipts record both arms `status` complete, schema `optimizer-observer-r98-training-v1`, epochs 1–30, updates 80, presentations 4260, batches 1080, shared `initial_state_sha256` `7b85864fa27958d5cf639111ac228c4e61290f188ecbd20b996fa8a40d72447d`, observation enabled, and executable source `c8046572228878e283380a2a0467898769ea1cf9`. Candidate `one2one_background_focal_beta` is 1; reference `one2one_background_focal_beta` is 2. Both branches of the baseline, all assigned foreground, and the candidate one-to-many branch keep QFL beta 2. Independent observer-arithmetic verification (`schema` `independent-optimizer-arithmetic-r98-v1`) passed for both arms on the three prespecified captures (updates 5, 40 and 80).
- Return-manifest schema `optimizer-observer-r98-return-v1`, `status` completed, 15539 bytes, SHA-256 `a671f1822d4211e5c8b1936ce1beb5e7a20a650d2b50b20bff238d6ec8f94b21`. Manifest instructions: "Extract only the outer ZIP and return every enclosed manifest and wrapped part together."
- Outer upload ZIP `baomai-optimizer-observer-r98-upload.zip`, 547048411 bytes, SHA-256 `1f44efa68f4aa3ff6b8e1ee0c4f32e339d5e1765ae6edf647b4a6bb183c9750d`, MD5 `f6357ad5cbe5830d126caa7d39fde633`, `unzip -t` OK, 36 entries. That wrapper is not committed here. Extract only the outer upload ZIP and commit its evidence-part wrapper ZIPs, both complete checkpoint model-part ZIPs, and `return-manifest.json`. Leave the part ZIPs wrapped. Do not unwrap, concatenate, or commit the inner `baomai-optimizer-observer-r98-results.zip` or raw `.pt` files.
- Outer upload ZIP members, in archive order: `baomai-optimizer-observer-r98-results.part000001.zip` through `baomai-optimizer-observer-r98-results.part000031.zip`, `candidate-last.pt.part00.zip`, `candidate-last.pt.part01.zip`, `reference-last.pt.part00.zip`, `reference-last.pt.part01.zip`, and `return-manifest.json`.
- Evidence archive recorded in the manifest, not committed here: `baomai-optimizer-observer-r98-results.zip`, 503610280 bytes, SHA-256 `0bb552b7d53d16baf95ff676ab918507e45143b049b4b20aef489aa8b3a146e0`. The committed pack keeps that archive as 31 wrapped part ZIPs.
- Complete models, recorded only, not unwrapped here: `candidate-last.pt` 21704750 bytes, SHA-256 `386bea0f453cd7cf1dc2cc8570bf637ee7f83eb48a8b8aa9691e98ee1699e7c3`; `reference-last.pt` 21704750 bytes, SHA-256 `f79c435cf51cc4e041d5e952b3e413fe2d14686fc2da1836dfd0f32aeaa2c4da`. Official r98 evaluation uses R73 as primary and R50 as sensitivity on the same raw outputs.

Fresh instrumented repeat of the fixed QFL/background pair. No new loss treatment. Raw optimizer captures are classifier-only, fixed-feature observations. They are not historical R95 updates. This does not resume or reconstruct the historical R95 trajectory and is not a new claim of improved recognition. CPU passivity and the GPU resource trial are separate disposable runs. Read observer records and verification receipts. Final native EMA endpoint evaluation remains development-only. No automatic promotion.

Evaluation: both unfused final checkpoints process the same twenty original images; each shared forward records both native heads; one-to-one uses native top-300 selection, strict score above 0.25 and postclip suppression above IoU 0.50; one-to-many comparator retains native IoU 0.70 NMS and the established postclip 0.70 then 0.50 sequence; outputs freshly matched under the R73 primary reference and R50 sensitivity reference. No accuracy or promotion claims.

Printed evaluation metrics, transcribed from `evaluation/summary.json` in the returned evidence (`detection.fn` as misses, `detection.duplicate_fp` as duplicates, `detection.other_fp` as other extras, and `pairs`), with no promotion claim. R73 is primary; R50 is sensitivity, on the same raw outputs.

| Reference | arm | output | misses | duplicates | other extras | eligible | returned_pairs | missed_box | matched_pair_unavailable | within5 | within10 | over5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r73 | reference | one2one | 24 | 1 | 27 | 583 | 582 | 1 | 0 | 567 | 581 | 15 |
| r73 | reference | one2many | 20 | 0 | 42 | 583 | 583 | 0 | 0 | 567 | 582 | 16 |
| r73 | candidate | one2one | 29 | 0 | 23 | 583 | 582 | 1 | 0 | 567 | 581 | 15 |
| r73 | candidate | one2many | 21 | 0 | 42 | 583 | 583 | 0 | 0 | 567 | 582 | 16 |
| r50 | reference | one2one | 21 | 1 | 28 | 583 | 582 | 1 | 0 | 567 | 581 | 15 |
| r50 | reference | one2many | 17 | 0 | 43 | 583 | 583 | 0 | 0 | 567 | 582 | 16 |
| r50 | candidate | one2one | 26 | 0 | 24 | 583 | 582 | 1 | 0 | 567 | 581 | 15 |
| r50 | candidate | one2many | 18 | 0 | 43 | 583 | 583 | 0 | 0 | 567 | 582 | 16 |

The same `evaluation/summary.json` `measurement.paired_changes` records, identically under r73 and r50:

- one2many `gained_reference_ids`: none. `lost_reference_ids`: `new_000056/R014`. Complete-pair within10 and within5 gained/lost: none.
- one2one `gained_reference_ids`: none. `lost_reference_ids`: `new_000008/R007`, `new_000010/R014`, `new_000010/R033`, `new_000011/R058`, `new_000087/R048`. Complete-pair within10 and within5 gained/lost: none.

These identities are recorded only. They are not a claim of improvement or a promotion decision.

Transcribed compact print from those `evaluation/summary.json` fields:

```
Annotation reference: r73
reference one2one misses 24 duplicates 1 other extras 27 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 1, 'over5': 15, 'returned_pairs': 582, 'within10': 581, 'within5': 567}
reference one2many misses 20 duplicates 0 other extras 42 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 16, 'returned_pairs': 583, 'within10': 582, 'within5': 567}
candidate one2one misses 29 duplicates 0 other extras 23 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 1, 'over5': 15, 'returned_pairs': 582, 'within10': 581, 'within5': 567}
candidate one2many misses 21 duplicates 0 other extras 42 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 16, 'returned_pairs': 583, 'within10': 582, 'within5': 567}

Annotation reference: r50
reference one2one misses 21 duplicates 1 other extras 28 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 1, 'over5': 15, 'returned_pairs': 582, 'within10': 581, 'within5': 567}
reference one2many misses 17 duplicates 0 other extras 43 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 16, 'returned_pairs': 583, 'within10': 582, 'within5': 567}
candidate one2one misses 26 duplicates 0 other extras 24 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 1, 'over5': 15, 'returned_pairs': 582, 'within10': 581, 'within5': 567}
candidate one2many misses 18 duplicates 0 other extras 43 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 16, 'returned_pairs': 583, 'within10': 582, 'within5': 567}
```

Protocol caveats, with no accuracy or promotion claim, following the official notebook and the returned `README.txt`:

This is a prepared experiment, not evidence of improvement.

This is a fresh paired instrumentation experiment. It does not resume or reconstruct the historical R95 trajectory and is not a new claim of improved recognition.

Fresh instrumented repeat of the fixed QFL/background pair. No new loss treatment.

Raw optimizer captures are classifier-only, fixed-feature observations. They are not historical R95 updates. Their classifier Jacobian projections describe a local first-order effect of the actual update with features held fixed. They are not exact full-model logit changes.

CPU passivity and the GPU resource trial are separate disposable runs. Read observer records and verification receipts.

Final native EMA endpoint evaluation remains development-only. Final outcomes are fresh development evidence, not a historical replay or a model promotion decision. No model is automatically promoted.

Main outcomes are missed fronts, duplicates and other extras; five-pixel corner accuracy is secondary.

The twenty evaluation photographs are development images.

Official r98 evaluation uses R73 as primary and R50 as sensitivity on the same raw outputs.

Native assignment, accumulation, global gradient clipping, branch scheduling and EMA remain active.

Committed wrapped members and hashes:

- `baomai-optimizer-observer-r98-results.part000001.zip`, 16777418 bytes, SHA-256 `833dec12760171fc9a2ed36fea7c767aac4c3fccc34e4205692a78daec416dd8`, member `baomai-optimizer-observer-r98-results.zip.part000001` 16777216 bytes, member SHA-256 `ef1586a5db91be1cd37d709ac8e56cbbe1ee76b7c19c115b95750fd4110c9e6b`
- `baomai-optimizer-observer-r98-results.part000002.zip`, 16777418 bytes, SHA-256 `8e2d36cd2b203fe4c9cc8254c262c8c3f1cadb8e882f65722235d2e72d522c96`, member `baomai-optimizer-observer-r98-results.zip.part000002` 16777216 bytes, member SHA-256 `828adb6ed370c22ed9bbcedd76a71192de95ca5bac8631d9cc8fd5a1d0159f12`
- `baomai-optimizer-observer-r98-results.part000003.zip`, 16777418 bytes, SHA-256 `59414eb5efdcfcd95cdb208b38d193f8d4e614d49a412d29ed4418235da7e03c`, member `baomai-optimizer-observer-r98-results.zip.part000003` 16777216 bytes, member SHA-256 `9b3b4bd6a07f5901158e9e194cc9d761924151e834e9a0eb7a8950ccdcf9b66d`
- `baomai-optimizer-observer-r98-results.part000004.zip`, 16777418 bytes, SHA-256 `a041e8db29a2cfea726aeb2bc2339e1898bd97c0c8989d66d5cebeb937615258`, member `baomai-optimizer-observer-r98-results.zip.part000004` 16777216 bytes, member SHA-256 `a6eaf4ea719c4ba9d8c1ae322402640a8cc497bd82510ff9e260f2546e386fb2`
- `baomai-optimizer-observer-r98-results.part000005.zip`, 16777418 bytes, SHA-256 `02770beab0a0c88f40f2885f738786c2c5a342bbf2d5eb3a6490f3bda60f3f17`, member `baomai-optimizer-observer-r98-results.zip.part000005` 16777216 bytes, member SHA-256 `ecbda41d1590377b6ba0e375b31406271e0abcbb45a9b1726e26d2c7a675f860`
- `baomai-optimizer-observer-r98-results.part000006.zip`, 16777418 bytes, SHA-256 `e2aba062d80656fd8aa8341cc451366af9dcb64012af77b42a7fac27aac1a49c`, member `baomai-optimizer-observer-r98-results.zip.part000006` 16777216 bytes, member SHA-256 `33af4e0ebbb8b51b1670890ba2b81786c0dfc4ce810afffde15d1616aaabde08`
- `baomai-optimizer-observer-r98-results.part000007.zip`, 16777418 bytes, SHA-256 `e2769f7307ea1a94dbcf398524806ae83dcf2606a3cc17e03f99c351b83e4f69`, member `baomai-optimizer-observer-r98-results.zip.part000007` 16777216 bytes, member SHA-256 `0547c663c43f6bd11c39049418a55d1df3e3a5eb23a4e640564100c374c9dbc6`
- `baomai-optimizer-observer-r98-results.part000008.zip`, 16777418 bytes, SHA-256 `7229e1ed4f1bded1bb287fbd8cb7f268862041e7f4e050aa68a6c546a5a0c94b`, member `baomai-optimizer-observer-r98-results.zip.part000008` 16777216 bytes, member SHA-256 `e48a48f51501656abc6e9cda9f835e0712abbfb2446fdf18a93f78900dc0b893`
- `baomai-optimizer-observer-r98-results.part000009.zip`, 16777418 bytes, SHA-256 `4e25c31cfb0d2a46c95bc23625329a30038765869e06a579a2d20a214fea3048`, member `baomai-optimizer-observer-r98-results.zip.part000009` 16777216 bytes, member SHA-256 `e0df290f461049a268e20bd13d94d1d390f69b29c5adf7a07b988993f17a20af`
- `baomai-optimizer-observer-r98-results.part000010.zip`, 16777418 bytes, SHA-256 `1590cbee09182b0e5296bd97e96d495aee9194a37b06a7cf7e62476dfa89321b`, member `baomai-optimizer-observer-r98-results.zip.part000010` 16777216 bytes, member SHA-256 `9699f072dd7430991f9098106f66d91394c07210a48a167e5e1cabcd02d55f34`
- `baomai-optimizer-observer-r98-results.part000011.zip`, 16777418 bytes, SHA-256 `64df93d2bc58e8dcd190e878b68ac0c47b17d8a29a0f35451f46d793c9b04d3e`, member `baomai-optimizer-observer-r98-results.zip.part000011` 16777216 bytes, member SHA-256 `2683469eab0d6df357556edda01d92e6addd707f43a860315f1eba874be747c5`
- `baomai-optimizer-observer-r98-results.part000012.zip`, 16777418 bytes, SHA-256 `603ac018661d8f408378db2791670146b4e01c6ac7e3b17ac1203751ecf34548`, member `baomai-optimizer-observer-r98-results.zip.part000012` 16777216 bytes, member SHA-256 `027a10681c7c1957e3032d35ef7bcacc79afcbd7abf1399db269c09b3e9d80c7`
- `baomai-optimizer-observer-r98-results.part000013.zip`, 16777418 bytes, SHA-256 `b229acead9bdc7fd229824997a14c2a821e9e6a2352fba510830190a46d15453`, member `baomai-optimizer-observer-r98-results.zip.part000013` 16777216 bytes, member SHA-256 `aa1afceec505a1acfc3272a9dfeb8abff56b417c1395af20ad9b5dcfd4cb044f`
- `baomai-optimizer-observer-r98-results.part000014.zip`, 16777418 bytes, SHA-256 `588ce79b805ab29ef96bc08228ffca96b3d707f2c989d5fd56be7cc0268e8c2d`, member `baomai-optimizer-observer-r98-results.zip.part000014` 16777216 bytes, member SHA-256 `26cc560de937227612591b1c0ae1c5dc1d15894572acc7bae25df9d6fdf8d56b`
- `baomai-optimizer-observer-r98-results.part000015.zip`, 16777418 bytes, SHA-256 `d20a7810735c69a2ab3f4275acfde008628f362ddd9be6c5447af26bf9cee52b`, member `baomai-optimizer-observer-r98-results.zip.part000015` 16777216 bytes, member SHA-256 `71d2a689164896ce913bd254ab0aadca644fb474c79cb782c5aa0263f45bab54`
- `baomai-optimizer-observer-r98-results.part000016.zip`, 16777418 bytes, SHA-256 `da51d5487e565153cb1e05829946ca2a48f2079b986a5175f15d7cb3af4db756`, member `baomai-optimizer-observer-r98-results.zip.part000016` 16777216 bytes, member SHA-256 `33eb90741dd6df26c096a08588e800ce8913d68a3347792ee57f3db0e6cd2b27`
- `baomai-optimizer-observer-r98-results.part000017.zip`, 16777418 bytes, SHA-256 `a51f136eb66d01c22903f265d7b9dc24b2ae320bf4285000bed8bc19c9afbba3`, member `baomai-optimizer-observer-r98-results.zip.part000017` 16777216 bytes, member SHA-256 `2240c00255605cd44502b03218ffeced129705547977244eef4de79bdd97fbae`
- `baomai-optimizer-observer-r98-results.part000018.zip`, 16777418 bytes, SHA-256 `ab9088f741a204325f517561ce39aaa6538a71dce703a23bd794c37509455834`, member `baomai-optimizer-observer-r98-results.zip.part000018` 16777216 bytes, member SHA-256 `1e09ff14a545f611c77e369e57dea7067478ee61fafd39a855d61d07ee62db77`
- `baomai-optimizer-observer-r98-results.part000019.zip`, 16777418 bytes, SHA-256 `fb7bc49d62ef47dc64ed64fc191e7e0fffed0b5cccc75230fd6fd8a995d6666d`, member `baomai-optimizer-observer-r98-results.zip.part000019` 16777216 bytes, member SHA-256 `b4842c82c73ff6f69ec14bd9bbd380c3dd30dba9f46b7950328a06acf9d28eb5`
- `baomai-optimizer-observer-r98-results.part000020.zip`, 16777418 bytes, SHA-256 `05071ab4a3bad8dee53f52240a548afd13456af321181fea5e93eb999ca12b14`, member `baomai-optimizer-observer-r98-results.zip.part000020` 16777216 bytes, member SHA-256 `05b225d1eb96306c4c4889ae5cf8a746a8d11400cdcd9aa70322150ba93c459a`
- `baomai-optimizer-observer-r98-results.part000021.zip`, 16777418 bytes, SHA-256 `6db7c18cbc19420d96d390dc67012fd8d3170e7960437dc9d6fec80668158708`, member `baomai-optimizer-observer-r98-results.zip.part000021` 16777216 bytes, member SHA-256 `19d2dfa96f052180fe96564c7864350500be8f23803b7f8bf24840a4003bd063`
- `baomai-optimizer-observer-r98-results.part000022.zip`, 16777418 bytes, SHA-256 `c4f1c27b255ec04b4f437d55d63149b79ede37cea015fd39c5dae944dc5d287c`, member `baomai-optimizer-observer-r98-results.zip.part000022` 16777216 bytes, member SHA-256 `9466f0089a0b8b4ebe01a640aa18350ab49efae8cfbae0a038c58c3db5de2aad`
- `baomai-optimizer-observer-r98-results.part000023.zip`, 16777418 bytes, SHA-256 `3cb48711646f9df53a8c5ac02bf7da7b974e526ae6bab995b1ff2c1d37355be1`, member `baomai-optimizer-observer-r98-results.zip.part000023` 16777216 bytes, member SHA-256 `01118ecdedbe455420ed3a9722621d0c19698e580c80ba326ca6231d086ef667`
- `baomai-optimizer-observer-r98-results.part000024.zip`, 16777418 bytes, SHA-256 `53d87ea35eafd6550f0ddb37c195a3eda9ee66a3bae2ee84377ac560c9008001`, member `baomai-optimizer-observer-r98-results.zip.part000024` 16777216 bytes, member SHA-256 `4c1d683a75f5a0f6ada79d87b25acd70fab4fdb4fc1ff1dc9ef95d2d6977afe0`
- `baomai-optimizer-observer-r98-results.part000025.zip`, 16777418 bytes, SHA-256 `af6db35edd34601bcf8ba23b93df8f8e6e2053220ca3167b5e521326bd6973f3`, member `baomai-optimizer-observer-r98-results.zip.part000025` 16777216 bytes, member SHA-256 `f0a8cb35bf5ccc8d07c023d28d919e5712345660cc59bf72e283ad9682ee4dcc`
- `baomai-optimizer-observer-r98-results.part000026.zip`, 16777418 bytes, SHA-256 `42b3952f3ac84aece957d5dc4f8c65e6e86a744bdc23b692dd928e82cd03c6be`, member `baomai-optimizer-observer-r98-results.zip.part000026` 16777216 bytes, member SHA-256 `41990d5c023dd40b12f79413984551558b85933ef889ace5091f89a60742cde6`
- `baomai-optimizer-observer-r98-results.part000027.zip`, 16777418 bytes, SHA-256 `221469632edb1e491a461709fc4d9c74c5cbae68179a34ea2e894be1de8ed2d6`, member `baomai-optimizer-observer-r98-results.zip.part000027` 16777216 bytes, member SHA-256 `14debe8da43b458b1df75f6f76aa3113d9ab5e03d8f9109fc3283bfb71738441`
- `baomai-optimizer-observer-r98-results.part000028.zip`, 16777418 bytes, SHA-256 `e83a49a7e6e70ef272151ba706e9846045938bb2878bbae5dbb4aa54e40ad4f7`, member `baomai-optimizer-observer-r98-results.zip.part000028` 16777216 bytes, member SHA-256 `9737b1a9a23094c2f3bbaab51466057263601c64d9d752665ad0ba5ce94598b8`
- `baomai-optimizer-observer-r98-results.part000029.zip`, 16777418 bytes, SHA-256 `e913b6a0e25a2a031c96347684d7a28a1414972b34adc84b47dc44b5966395c5`, member `baomai-optimizer-observer-r98-results.zip.part000029` 16777216 bytes, member SHA-256 `c89fe7a5c7a9e56e367efdca694b8f2320e40c21053112e11a1ddb0af1b941b3`
- `baomai-optimizer-observer-r98-results.part000030.zip`, 16777418 bytes, SHA-256 `c36484c6fbffcc66a92971293b3c204a03ecd64d74a709f2a1abd98a2fd4e90a`, member `baomai-optimizer-observer-r98-results.zip.part000030` 16777216 bytes, member SHA-256 `970d52798dfdc0c85997a6c237f06193d28c190a71c77ed269ce8f8a091d9a66`
- `baomai-optimizer-observer-r98-results.part000031.zip`, 294002 bytes, SHA-256 `5d8ce7b4548cd48e5674f0c6be1f9048ea2010fdd6939cda602aff2acc9ea0cd`, member `baomai-optimizer-observer-r98-results.zip.part000031` 293800 bytes, member SHA-256 `745ef2d8bf28ff1993d81f2e9fa6947a07805998cbc44b3c7f5e3eea1a2af33a`
- `candidate-last.pt.part00.zip`, 16777362 bytes, SHA-256 `6cff3fc5802fc7a82e59fffe33303765de1b185ce0bcf7353647d93af8e62dc3`, member `candidate-last.pt.part00` 16777216 bytes, member SHA-256 `4071b8f46c3560e6550ae1e48c91d02cb510f66d446f2f396bf844a7e1e1ec8d`
- `candidate-last.pt.part01.zip`, 4927680 bytes, SHA-256 `863119778660ffefe589de4023eac9622a7d7d90512579a8700b3b616c21fbf8`, member `candidate-last.pt.part01` 4927534 bytes, member SHA-256 `906a1f72bf45da1f89723dbf06cf993376258b6eda2a997a004d32dcc9d4307e`
- `reference-last.pt.part00.zip`, 16777362 bytes, SHA-256 `923c30e0b930fffbfcba4c751db46b2496894550200b44510c1b2cf8c28b9c66`, member `reference-last.pt.part00` 16777216 bytes, member SHA-256 `4d2f33f00050932e65611e90e6185fa35e2fed1586d11d5ab39bef416a654a1a`
- `reference-last.pt.part01.zip`, 4927680 bytes, SHA-256 `0647e39e78430bee81a91efda30b7c0a1799431d77ca7e31930a1ff4bbff02bc`, member `reference-last.pt.part01` 4927534 bytes, member SHA-256 `83c5a9bbaf3f63e09a35f1a04feafcdbc5d3f7cd2f981cb095638aa36578691a`

Complete hashes: evidence `baomai-optimizer-observer-r98-results.zip` SHA-256 `0bb552b7d53d16baf95ff676ab918507e45143b049b4b20aef489aa8b3a146e0`; `candidate-last.pt` SHA-256 `386bea0f453cd7cf1dc2cc8570bf637ee7f83eb48a8b8aa9691e98ee1699e7c3`; `reference-last.pt` SHA-256 `f79c435cf51cc4e041d5e952b3e413fe2d14686fc2da1836dfd0f32aeaa2c4da`.

All pack files are ordinary git `100644` blobs, not Git LFS, and the full outer upload ZIP is not committed.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion.

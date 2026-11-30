# one2one-background-r95 L4 results

Provenance for the returned one2one-background-r95 official High-RAM L4 pack. Facts below are transcribed from the returned files and the official Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only. Nothing is automatically promoted. PR35 remains selected for training comparisons.

- Official r95 training, evaluation and packaging on NVIDIA L4, High-RAM ON (~53 GB), hostname `c4fb9f9e4ea3` (asia-southeast1), UUID `GPU-da2c36e2-aaa4-8c00-1ff3-71e3a6fa0970`, 23034 MiB, compute cap 8.9, driver 580.82.07, CUDA 13.0. Receipts and `evaluation/summary.json` also record GPU `NVIDIA L4`, CUDA 13.0, Python 3.13.16, torch 2.14.1+cu130, and Ultralytics 8.4.182. Official cells were not edited.
- Drive copy https://colab.research.google.com/drive/1DKkH0uWIgLCO2fIX2bQC5F0p-UibHNbz?authuser=1, title Copy of baomai_one2one_background_r95.ipynb. Notebook pin `41b72c5e094bd5b90f40cef0fdbe03b2b2349178`. Executable `SOURCE_COMMIT` / cell 1 verified source `537426e081c0f793507c1fcfc5dbc7c1a42bfe88`. Driver `scripts/run_one2one_background_r95.py` SHA-256 `34630cda07bae421b7fc1bb85bd38c07be8d84a9be6eeccbfd95300a204b2f26`, also confirmed from the returned evidence source copy. This results pack does not merge, close, or edit any source pull request.
- Drive backup path: `/content/drive/MyDrive/baomai-one2one-background-r95/one2one-background-r95`. The first `drive.mount` hit `ValueError: mount failed (drive-timeout)`. One unchanged official Run all retry on the same live L4 succeeded and completed the run. The official notebook packaged the outer upload ZIP `baomai-one2one-background-r95-upload.zip` from that completed run.
- Both completed arms passed the CPU loader preflight (`status` passed) on identical 142-photo / 3999-front training sets, including 13 empty photographs. Receipts record both arms `status` complete, epochs 1–30, updates 80, presentations 4260, batches 1080, shared `initial_state_sha256` `5268194c14264aed09912980a0f9678c4705836c8cf864c5db9d28953fc00011`, and executable source `537426e081c0f793507c1fcfc5dbc7c1a42bfe88`. Candidate `one2one_background_focal_beta` is 1; reference `one2one_background_focal_beta` is 2. Both branches of the baseline, all assigned foreground, and the candidate one-to-many branch keep QFL beta 2.
- Return-manifest schema `one2one-background-r95-return-v1`, `status` completed, 5018 bytes, SHA-256 `a27db1960a1bb155d2548a9d64d857ed38730663ae1bc9fe2464dfe6460174ac`.
- Outer upload ZIP `baomai-one2one-background-r95-upload.zip`, 134264623 bytes, SHA-256 `a1ede124dd575d7c6494689cea2f5a98deb6e8f6af68d9c33bf4a3594da522f4`, MD5 `14185b85cf029f83ace93c0b807aab54`, `unzip -t` OK, 11 entries. That wrapper is not committed here. Extract only the outer upload ZIP and commit its evidence-part wrapper ZIPs, both complete checkpoint model-part ZIPs, and `return-manifest.json`. Leave the part ZIPs wrapped. Do not unwrap, concatenate, or commit the inner `baomai-one2one-background-r95-results.zip` or raw `.pt` files.
- Outer upload ZIP members, in archive order: `baomai-one2one-background-r95-results.part000001.zip` through `baomai-one2one-background-r95-results.part000006.zip`, `candidate-last.pt.part00.zip`, `candidate-last.pt.part01.zip`, `reference-last.pt.part00.zip`, `reference-last.pt.part01.zip`, and `return-manifest.json`.
- Evidence archive recorded in the manifest, not committed here: `baomai-one2one-background-r95-results.zip`, 94634944 bytes, SHA-256 `9c2331e898c84802358616babdf76d605a4d47d2e94c4b2e4ef1658a17060973`. The committed pack keeps that archive as six wrapped part ZIPs.
- Complete models, transcribed from `return-manifest.json` (do not unwrap the part ZIPs in this repository): `candidate-last.pt` 21704750 bytes, SHA-256 `5385f9ddd50d66c78b0e5884e7e046b5426d73d8c7cf974c72d70da4e35e6114`; `reference-last.pt` 21704750 bytes, SHA-256 `7e7f542cf371785bd6217389545c18f77c926a2a424535316a77b103c178df61`.
- Evaluation: both unfused final checkpoints process the same twenty original images; each shared forward records both native heads; one-to-one uses native top-300 selection, strict score above 0.25 and postclip suppression above IoU 0.50; one-to-many comparator retains native IoU 0.70 NMS and the established postclip 0.70 then 0.50 sequence; outputs freshly matched under the R73 primary reference and R50 sensitivity reference. PR35 remains selected. No accuracy or promotion claims.
- Experiment context only, not a claim of improvement: this tests whether less pressure on very low-score background assignments (focal exponent one on actual background assignments in the one-to-one branch) preserves useful partial fronts after a preceding half-BCE experiment reduced extras but lost nine previously detected fronts at the fixed cutoff.
- Official r95 evaluation uses R73 as primary and R50 as sensitivity on the same raw outputs.
- This pull request is based on current `main` `b4df76935178de5a122119aea48e85d2d661effc`. This results pack does not merge, close, or edit earlier PRs, including official r94 PR 168 (https://github.com/Siuuuers/dl/pull/168), official r92 PR 166 (https://github.com/Siuuuers/dl/pull/166), official r90 PR 165 (https://github.com/Siuuuers/dl/pull/165), official r85 PRs 163–164 (https://github.com/Siuuuers/dl/pull/163, https://github.com/Siuuuers/dl/pull/164), official r78–r61 PRs, source PR 167 (https://github.com/Siuuuers/dl/pull/167), source PR 156 (https://github.com/Siuuuers/dl/pull/156), draft PR 170 (https://github.com/Siuuuers/dl/pull/170), draft PR 169 (https://github.com/Siuuuers/dl/pull/169), draft PR 171 (https://github.com/Siuuuers/dl/pull/171), and draft PR 151 (https://github.com/Siuuuers/dl/pull/151), which are left untouched.

Printed evaluation metrics, transcribed from `evaluation/summary.json` in the returned evidence (`detection.fn` as misses, `detection.duplicate_fp` as duplicates, `detection.other_fp` as other extras, and `pairs`). These are transcribed only and are not a selection or promotion. R73 is primary; R50 is sensitivity, on the same raw outputs.

| Reference | arm | output | misses | duplicates | other extras | eligible | returned_pairs | missed_box | matched_pair_unavailable | within5 | within10 | over5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r73 | reference | one2one | 21 | 1 | 28 | 583 | 583 | 0 | 0 | 568 | 581 | 15 |
| r73 | reference | one2many | 21 | 0 | 45 | 583 | 583 | 0 | 0 | 568 | 582 | 15 |
| r73 | candidate | one2one | 28 | 0 | 20 | 583 | 583 | 0 | 0 | 568 | 582 | 15 |
| r73 | candidate | one2many | 20 | 0 | 44 | 583 | 583 | 0 | 0 | 568 | 582 | 15 |
| r50 | reference | one2one | 18 | 1 | 29 | 583 | 583 | 0 | 0 | 568 | 581 | 15 |
| r50 | reference | one2many | 18 | 0 | 46 | 583 | 583 | 0 | 0 | 568 | 582 | 15 |
| r50 | candidate | one2one | 25 | 0 | 21 | 583 | 583 | 0 | 0 | 568 | 582 | 15 |
| r50 | candidate | one2many | 17 | 0 | 45 | 583 | 583 | 0 | 0 | 568 | 582 | 15 |

The same `evaluation/summary.json` `measurement.paired_changes` records, identically under r73 and r50:

- one2many `gained_reference_ids`: `new_000008/R001`. `lost_reference_ids`: none. Complete-pair within10 and within5 gained/lost: none.
- one2one `gained_reference_ids`: none. `lost_reference_ids`: `new_000008/R007`, `new_000010/R014`, `new_000010/R033`, `new_000011/R058`, `new_000087/R048`, `new_000089/R043`, `new_000089/R049`. Complete-pair within10 gained: `new_000008/R010`; lost: none. Complete-pair within5 gained: `new_000058/R001`; lost: `new_000008/R025`.

These identities are recorded only. They are not a claim of improvement or a promotion decision.

Transcribed compact print from those `evaluation/summary.json` fields:

```
Annotation reference: r73
reference one2one misses 21 duplicates 1 other extras 28 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 15, 'returned_pairs': 583, 'within10': 581, 'within5': 568}
reference one2many misses 21 duplicates 0 other extras 45 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 15, 'returned_pairs': 583, 'within10': 582, 'within5': 568}
candidate one2one misses 28 duplicates 0 other extras 20 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 15, 'returned_pairs': 583, 'within10': 582, 'within5': 568}
candidate one2many misses 20 duplicates 0 other extras 44 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 15, 'returned_pairs': 583, 'within10': 582, 'within5': 568}

Annotation reference: r50
reference one2one misses 18 duplicates 1 other extras 29 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 15, 'returned_pairs': 583, 'within10': 581, 'within5': 568}
reference one2many misses 18 duplicates 0 other extras 46 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 15, 'returned_pairs': 583, 'within10': 582, 'within5': 568}
candidate one2one misses 25 duplicates 0 other extras 21 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 15, 'returned_pairs': 583, 'within10': 582, 'within5': 568}
candidate one2many misses 17 duplicates 0 other extras 45 complete-pair result {'eligible': 583, 'matched_pair_unavailable': 0, 'missed_box': 0, 'over5': 15, 'returned_pairs': 583, 'within10': 582, 'within5': 568}
```

Protocol caveats, with no accuracy or promotion claim:

This is a prepared experiment, not evidence of improvement.

Main outcomes are missed fronts, duplicates and other extras; five-pixel corner accuracy is secondary.

The twenty evaluation photographs are development images.

No model is automatically promoted.

PR35 remains selected for training comparisons.

Official r95 evaluation uses R73 as primary and R50 as sensitivity on the same raw outputs.

Assignments can evolve differently after optimization.

Global gradient clipping remains active and may couple effective updates across parameter groups.

How to reassemble the evidence archive and models from the wrapped parts (do not unwrap the parts in this repository). From `return-manifest.json`: use the manifest list in strict ascending index; verify each wrapper and member, then concatenated bytes. Evidence and models are already wrapped. No manual splitting is needed.

Wrapper hashes transcribed from `return-manifest.json`:

- `baomai-one2one-background-r95-results.part000001.zip`, 16777418 bytes, SHA-256 `c15ece11112c4a9be82209c0b1bc846501b407049a55e1a3b9ed7810249eb883`, member `baomai-one2one-background-r95-results.zip.part000001` 16777216 bytes, member SHA-256 `b4cced6e5882b8b6e22357f80b5312b2c2865aeb29aeb5617a45f96a654b2698`
- `baomai-one2one-background-r95-results.part000002.zip`, 16777418 bytes, SHA-256 `40e1f109735bc84096c21ac6f469e2c1c118227d18b103635410da89c90fe004`, member `baomai-one2one-background-r95-results.zip.part000002` 16777216 bytes, member SHA-256 `4359feb3c218dc1c69c969a7777d39b72b5e2d6b8dd14443ab5c0027b830205b`
- `baomai-one2one-background-r95-results.part000003.zip`, 16777418 bytes, SHA-256 `953bdaebec0bb2b523ad19536b4bc64850f63f4a016fd366aaf2d100fbf96dc8`, member `baomai-one2one-background-r95-results.zip.part000003` 16777216 bytes, member SHA-256 `768eb896a2d0ad807b14abf062a0a0e15cdff3b4ce51dba1cda643da580dadef`
- `baomai-one2one-background-r95-results.part000004.zip`, 16777418 bytes, SHA-256 `95d0eba6b1f895c83d86e36ead00d29d29caa2b72bcfee9bc171b3e8ac026ecf`, member `baomai-one2one-background-r95-results.zip.part000004` 16777216 bytes, member SHA-256 `b813e1ac0eaeffd3bac49286ccf1f61521cc48dce9901e81af68e3a4f3c88b56`
- `baomai-one2one-background-r95-results.part000005.zip`, 16777418 bytes, SHA-256 `e7e61b622e87a87df4fc45760b75da2426843995fbfd16d27a810fef6fb2cc45`, member `baomai-one2one-background-r95-results.zip.part000005` 16777216 bytes, member SHA-256 `24006ba11b9e7140c0dbceadfb34e931686ba7672e4910f479cf65acca38a27c`
- `baomai-one2one-background-r95-results.part000006.zip`, 10749066 bytes, SHA-256 `ee92911fedac14488989cef1cdf1eb9faa6f9c176c04b786d560412000d7b0bf`, member `baomai-one2one-background-r95-results.zip.part000006` 10748864 bytes, member SHA-256 `f010c50afd7506c47088fa1ae850e0aa0c4195d595240361493d6341f96c766a`
- `candidate-last.pt.part00.zip`, 15374897 bytes, SHA-256 `9436fa2666ac05efced88989be76a90af1cf46b3957e269f3dabd51088a5f8c5`, member `candidate-last.pt.part00` 16777216 bytes, member SHA-256 `213596bd6ad68fee9e17b6d2b221e3a3445817aa744088cafac6f8f44330a4e0`
- `candidate-last.pt.part01.zip`, 4436144 bytes, SHA-256 `7c466a4ab19a9d979baec8c009fe88f1f60866745066a8554399c82c3639772d`, member `candidate-last.pt.part01` 4927534 bytes, member SHA-256 `7c4e7fb9b7decdb59ce6746439d65328424837a885ee1df9ad0e41b8df47bc1c`
- `reference-last.pt.part00.zip`, 15374951 bytes, SHA-256 `79d17f9c103f9059cd427619a725df939ca8d5493daa2fbbe0608034c10bb30f`, member `reference-last.pt.part00` 16777216 bytes, member SHA-256 `1611a51d4e34707fa3a2c4866e4c815d9465820d7e8f6438a1facbb929119f9f`
- `reference-last.pt.part01.zip`, 4435711 bytes, SHA-256 `f2c248873e11d54905fc48cdea1c09f649db5e17dda2e9ef3ad9ddfee567c4db`, member `reference-last.pt.part01` 4927534 bytes, member SHA-256 `17dc03bc2adca40900e3c90ac798f834831be52a62aafdbdb81205e89eba2ad8`

Complete hashes: evidence `baomai-one2one-background-r95-results.zip` SHA-256 `9c2331e898c84802358616babdf76d605a4d47d2e94c4b2e4ef1658a17060973`; `candidate-last.pt` SHA-256 `5385f9ddd50d66c78b0e5884e7e046b5426d73d8c7cf974c72d70da4e35e6114`; `reference-last.pt` SHA-256 `7e7f542cf371785bd6217389545c18f77c926a2a424535316a77b103c178df61`.

All pack files are ordinary git `100644` blobs, not Git LFS, and the full outer upload ZIP is not committed.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion.

# Branch-schedule-r77 T4 results

Provenance for the returned official r77 branch-schedule T4 pack. Facts below are transcribed from the returned files and the Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only. PR35 remains the selected deployment model. Nothing is automatically promoted.

These are reused development photographs. This adds only one paired seed to R76. Two paired seeds do not establish seed stability or generalization to new captures. No model is promoted automatically.

- Official r77 branch-schedule run of `notebooks/baomai_branch_schedule_r77.ipynb` from notebook-publish commit `fb19fa16499f0eabefe54e187342b14f15e0f454` (notebook SHA-256 `badac46a63c41e5a2905ad18166b9f6fe40c0bf048c6b48801cb893b85037b2c`). Official Drive copy `1W4ncL6AY17RyC8G5uZaUBd8hfADuL5m2`, authuser=1; that copy has been released and must not be reused.
- `SOURCE_COMMIT` / `source` `4587a24b1b94d8668f2665a6a26a73e29b57d293`. `DRIVER_SHA256` `07a15c6aaa2455c0960eebe634c39679eef601f6e094798796b2ad07de3e7191`. Experiment `paired_branch_schedule_r77`. Seed 47. `plan_sha256` `3e3c5f061e711c2d5096b7728061128c16c32c8a6d388019d92c7626de15af7d`.
- Hardware: Tesla T4. Start-of-run hostname `5deaf01ed9d1`, GPU UUID `GPU-3878d9ee-1527-5790-2a7d-8b9c523305f0`, Driver 580.82.07, CUDA 13.0, torch 2.14.1+cu130, Python 3.13.16, Ultralytics 8.4.182, High-RAM no. The T4 runtime was released and Manage Sessions was confirmed empty before this publish.
- Both arms 30 epochs / 1050 batches / 4110 images / 78 steps. `native_decay` ended at one-to-many weight 0.1; `constant_many` stayed at 0.8. Receipts: `native_decay` complete, `constant_many` complete, resource-trial trial-complete.
- Outer upload ZIP `baomai-branch-schedule-r77-upload.zip`, 43431768 bytes, SHA-256 `2af1c03979fbf4a60c08f94cae16022cdeb5521a650c5c0efac65a56045a4729`. That wrapper is not committed here. This pack follows the notebook return layout: the compact evidence ZIP, `return-manifest.json`, and the wrapped checkpoint parts extracted from the outer ZIP. Schema `paired-model-return-r61-v1`, `status` completed.
- Evidence ZIP `baomai-branch-schedule-r77-results.zip`, 3806365 bytes, SHA-256 `40b48566cb148213c651718b3545e1323f23e98cd4c099b222f856add801c7b9`.
- Complete models, transcribed from `return-manifest.json` and verified by concatenating listed members (unwrapped `.pt` files are not committed): `constant_many-last.pt` 21704750 bytes, SHA-256 `995f7571bdce91056bb7c93a6148bf82c7f3fc82f802b1c6b89c768b19516d25`; `native_decay-last.pt` 21704750 bytes, SHA-256 `f489b50c8754efa689c43ff3516d542df811d5684c2b701ede622cd131e9f976`.
- This pull request is based on current `main` `b4df76935178de5a122119aea48e85d2d661effc`. This results pack does not merge, close, or edit earlier PRs, including official r76 results PR 159 (https://github.com/Siuuuers/dl/pull/159), training-label results PR 158 (https://github.com/Siuuuers/dl/pull/158), quality-focal results PR 157 (https://github.com/Siuuuers/dl/pull/157), source PR 156 (https://github.com/Siuuuers/dl/pull/156), and draft PR 151 (https://github.com/Siuuuers/dl/pull/151).

Pack contents under `results/t4/baomai-branch-schedule-r77-t4-001/`:

- `README.md`
- `baomai-branch-schedule-r77-results.zip`
- `return-manifest.json` (2338 bytes)
- `constant_many-last.pt.part00.zip`, `constant_many-last.pt.part01.zip`, `native_decay-last.pt.part00.zip`, and `native_decay-last.pt.part01.zip` (wrapped 16 MiB checkpoint parts; left wrapped)

How to reassemble the models from the wrapped parts (do not unwrap the parts in this repository). From `return-manifest.json`: for each of `constant_many-last.pt` and `native_decay-last.pt`, read the listed `part00.zip` then `part01.zip` in that order; verify each wrapper SHA-256 and size; extract and verify each listed member SHA-256 and size; concatenate the member bytes in that same order; verify each complete model is 21704750 bytes with the SHA-256 above.

Wrapper hashes transcribed from `return-manifest.json`:

- `constant_many-last.pt.part00.zip`, 15375658 bytes, SHA-256 `c9e830c845c5fd3f12c4a2cfad2123793064cbee415a061bebc6ba99eaba1138`, member `constant_many-last.pt.part00` 16777216 bytes, member SHA-256 `b13dadcf11b6488b3e5b04f522712feb008fd3bddc81717716143792587b4692`
- `constant_many-last.pt.part01.zip`, 4435895 bytes, SHA-256 `24ea9fbc07ff28dfb93beb001f119ebe8fd14282f4da9621c8c95c8de7202ac5`, member `constant_many-last.pt.part01` 4927534 bytes, member SHA-256 `573341e5662f4309fdc48ebf9e96f3b54ea3b3910086452e48dfd6ddd42dbd9b`
- `native_decay-last.pt.part00.zip`, 15375056 bytes, SHA-256 `d622b28c4dddeb1f34a6152a3dc679db36715bb40ee065739f70f3132d96900e`, member `native_decay-last.pt.part00` 16777216 bytes, member SHA-256 `78975e23801ba0f462a5c24a13aa367cb1cd9c8ddee6be04f6ec799409ddbb39`
- `native_decay-last.pt.part01.zip`, 4435610 bytes, SHA-256 `4b0cb3003cef378ada4e95b35c479d897015b56b4d6d655d893e5d858c1170bc`, member `native_decay-last.pt.part01` 4927534 bytes, member SHA-256 `8dd2c09063c6066497e1695bdedabc2c97fce8d40eada2fc0876dd02524cd6e3`

All pack files are ordinary git `100644` blobs, not Git LFS, and the full outer upload ZIP is not committed.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion. PR35 remains the selected deployment model.

# Intensity-probe-r78 T4 results

Provenance for the returned official r78 intensity-probe T4 pack. Facts below are transcribed from the returned files and the Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only.

This is a digital appearance intervention, not a measurement of physical illumination. It changes no training, deployed model, threshold or production path. This repeatedly reused development set cannot establish new-capture generalization. A completed sensitivity probe does not select a brightness enhancer or prove why the unmodified photographs fail. Sensitivity of existing models to digital pixel values, not a measurement of physical illumination or proof of the cause of natural misses. No gain, checkpoint, threshold or deployment policy is selected by this probe.

- Official Colab run of `notebooks/baomai_intensity_probe_r78.ipynb` at notebook-publish pin `2e93963fd997a29477bcf8647b18bd08f266b7f6`. `SOURCE_COMMIT` actually checked out: `b5e4ab659c66a6632acf7d7ff1b7fece14e3c289` (confirmed by first-cell print and `source.json`). Notebook SHA-256 `09d73d70ec61be7ce9981413567a74c3bfffc39ac45022e797505cee8108ec3e`. Driver `scripts/run_intensity_probe_r78.py` SHA-256 `bccd12db8366e97d17fad42cf9bd7e49761a5b8a7461e8c5d3c545aec5f29c88`.
- Official Drive copy `1YPYKv4FcIDK84vV_gw4kFzqWsDG7RfLN`, authuser=1, gloriawingyin@gmail.com. That copy must not be reused.
- Experiment `intensity-probe-r78`: no training. Four fixed checkpoints from official r76 PR 159 (https://github.com/Siuuuers/dl/pull/159, commit `31cad55b89772ac4ca4ad46e63b0c1655b6ce022`) and official r77 PR 160 (https://github.com/Siuuuers/dl/pull/160, commit `f81fa28d41b189cb961467558190c193ca5cf72c`), gains 0.8, 1.0, 1.2, original and two_view. Primary reference r73; sensitivity supplied664, frozen666, r50. Model SHA-256: `r76_constant_many` `72b092c07b5b51e254d75b2b5d0eb53167dacf23cf99e031b5eb880d887c0478`; `r76_native_decay` `5dffc0b58d186c528fd353c3c29abbe89be04ab5372afe5f7fbfd2f459ce8ad7`; `r77_constant_many` `995f7571bdce91056bb7c93a6148bf82c7f3fc82f802b1c6b89c768b19516d25`; `r77_native_decay` `f489b50c8754efa689c43ff3516d542df811d5684c2b701ede622cd131e9f976`.
- A100 was selected first but unavailable (CreateAssignment HTTP 400; Colab connected a T4). Authorized Tesla T4 kept: hostname `80641dda7ee1`, UUID `GPU-d5d64ae8-22e9-cfea-fa71-50db240ef97e`, 15360 MiB, Driver 580.82.07, CUDA 13.0, High-RAM off, torch 2.14.1+cu130, Python 3.13.16, Ultralytics 8.4.182, torchvision 0.29.1+cu130. `BAOMAI_INTENSITY_BASE` and `BAOMAI_INTENSITY_DEVICE` were left unset (device default 0). Runtime later confirmed gone; Manage Sessions empty.
- Results ZIP `baomai-intensity-probe-r78-results.zip`, 9736438 bytes, SHA-256 `c58e484b114f1792b4c5cbde19523d9c0043ac7461de73d60997c8436ee23038`. Schema `intensity-probe-r78-result-v1`, `status` completed, `interpretation_allowed` true, `training` false, `fresh_inference` true, `automatic_promotion` false, `development_only` true, `inference_calls` 480. All four identity gates passed (`exact_json_equal` true, maximum drift 0). The ZIP already omits model weights and photographs. No `return-manifest.json`, wrapped checkpoint parts, or outer upload ZIP is included.
- ZIP mtime on the Colab work file was 3:41:29 PM HKT 29 Nov 2026; local browser copy 3:42:26 PM HKT.
- The full scored table lives in `summary.json` inside the ZIP.
- This pull request is based on current `main` `b4df76935178de5a122119aea48e85d2d661effc`. This results pack does not merge, close, or edit earlier PRs, including official r77 results PR 160 (https://github.com/Siuuuers/dl/pull/160), official r76 results PR 159 (https://github.com/Siuuuers/dl/pull/159), training-label results PR 158 (https://github.com/Siuuuers/dl/pull/158), quality-focal results PR 157 (https://github.com/Siuuuers/dl/pull/157), source PR 156 (https://github.com/Siuuuers/dl/pull/156), and draft PR 151 (https://github.com/Siuuuers/dl/pull/151).

Pack contents under `results/t4/baomai-intensity-probe-r78-t4-001/`:

- `README.md`
- `baomai-intensity-probe-r78-results.zip`

All pack files are ordinary git `100644` blobs, not Git LFS.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion.

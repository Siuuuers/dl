# R140: completed TRAIN-only BatchNorm experiment

**Decision: retain the existing model.** The single fixed refresh changes the bare R127 baseline from **7 misses / 19 extras to 8 / 18**, with no recovered front and one new loss. The learned weights and output policy stay fixed. The complete explanation is in the [research note](../../research-normalization-refresh-r140.md).

## Start here

- [Measured results](results.json): both complete 20-image measurements, every gained/lost identity and common-endpoint summaries.
- [Independent audit](INDEPENDENT_AUDIT.md) and [machine-readable checks](independent-audit.json): complete input, pooled-statistics and output replay, without another model call.
- [Failure diagnosis](failure-findings.md): the newly lost 10-by-14-pixel front still has adequate geometry but crosses below the fixed score cutoff; all seven earlier misses remain score limited.
- [Frozen protocol](protocol.json), [execution plan](plan.json), [receipt](receipt.json), [pre-DEV candidate seal](candidate-seal.json) and [baseline numerical parity](baseline-parity.json).
- [Calibration summary](calibration-summary.json), [input summary](input-summary.json), [synthetic-check results](synthetic-checks.json) and [standalone report checks](report-verification.json).

The source and protocol were published at [`88ff5f2c3df5a8a236be558d48700dcacebc3c60`](https://github.com/Siuuuers/dl/commit/88ff5f2c3df5a8a236be558d48700dcacebc3c60) before the first new model forward. All 116 imported project source files remain bound by the execution plan. This experiment is separate from R139's pending full real-data training comparison.

## Public and private evidence

This directory retains the compact execution records, final prediction records, per-reference evaluation details, endpoint changes and original/candidate BN statistics. The main `receipt.json` authenticates every original execution output, including three larger files supplied in the private raw bundle:

| Private raw file | Purpose |
|---|---|
| `baseline-arrays.npz` | Every original dense decoded output and native stage record |
| `candidate-arrays.npz` | The same full arrays after the fixed refresh |
| `calibration.json.gz` | Every batch/layer mean, unbiased variance, element count and complete numerical ledger |

The user's saved **cassette-bn-refresh-r140-evidence.zip** contains those three files, an exact manifest and reproduction notes. Its [public identity record](private-bundle.json) gives size and SHA-256 without publishing private storage identifiers. Combine those three files with the public execution files in one working directory for the full independent replay. Original R127 evidence, checkpoint bytes and authenticated image pixels are additional inputs to the audit; it hashes the checkpoint without loading it.

The standalone **cassette-bn-refresh-r140.html** report is saved separately. It embeds byte-identical originals with switchable SVG overlays, all outcome tables and every changed identity. Its source and JavaScript controls were checked; native desktop/mobile browser rendering was unavailable. The report artifact identity is in `report-verification.json`.

## Rerun the fixed model experiment

Use a separate checkout of the frozen source, preserving any current work:

```bash
git worktree add --detach /tmp/dl-r140-source 88ff5f2c3df5a8a236be558d48700dcacebc3c60
```

The recorded CPU environment is Python 3.12.16, Torch 2.14.1+cpu, TorchVision 0.29.1+cpu, Ultralytics 8.4.182, NumPy 2.5.5, Pillow 13.0.0 and opencv-python 5.0.0.93. `plan.json` retains the full runtime and native source hashes. The runner checks the declared runtime and inherited source hashes; it does not silently widen numerical parity bounds.

Stage the authenticated original data using the unchanged `stage_proposal_verifier_r133.py` and the recovered R127 evidence. Supply the exact candidate checkpoint SHA-256 `d229d6fc8fca7e2686d7783132e46481f300628087a67230b171d5592e81ed01`. The staged directory contains `images/train` and `images/val`. From the frozen checkout:

```bash
python -B scripts/run_bn_refresh_r140.py \
  --weights /path/to/candidate-last.pt \
  --evidence /path/to/r127-evidence \
  --images /path/to/staged/images \
  --output /path/to/new-r140-execution
```

An existing execution directory is preserved. The complete run performs twenty baseline parity forwards, 36 TRAIN calibration forwards and twenty candidate DEV forwards. No labels enter calibration and there are zero gradient or optimizer updates. The candidate is sealed before DEV export and reference-label reads. The first measured result is retained even when adverse.

The source of the sixteen synthetic tests is [check_bn_refresh_r140.py](../../../../scripts/check_bn_refresh_r140.py). From the final publication checkout:

```bash
python -B scripts/check_bn_refresh_r140.py --output /tmp/r140-synthetic-checks.json
```

Follow [the independent audit instructions](INDEPENDENT_AUDIT.md#reproduction) to recompute the statistics and all outcomes with no model forwards. The public auditor lives in this directory and can be executed against the frozen source checkout using its `--repo` argument.

To regenerate the standalone report from the completed execution and staged originals:

```bash
python3 scripts/report_bn_refresh_r140.py \
  --execution /path/to/completed/r140-execution \
  --staged /path/to/authenticated/staged \
  --output cassette-bn-refresh-r140.html
```

## Limits and next step

This is one simultaneous, batch-four normalization procedure on the old checkpoint. Deeper-layer moments are measured under upstream current-batch normalization; the procedure is not an exact frozen-network population fixed point. The reused DEV collection and recording overlap limit generalization. Correct numerical implementation does not establish improved recognition: this variant fails the fixed joint miss/extra criterion.

The [R139 Colab return audit](../training-real-r139/colab-results/INDEPENDENT_AUDIT.md) confirms successful pilots. Finish that already fixed fresh full training pair using the existing source-pinned notebook. Do not add the adverse R140 statistics or retune a threshold inside the data contrast.

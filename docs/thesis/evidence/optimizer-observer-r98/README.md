# Native optimizer observation evidence

**Status update, 1 December 2026 (R100):** the full-resolution resource trial, both 30-epoch arms and evaluation completed in [PR #175](https://github.com/Siuuuers/dl/pull/175). The [independent return evidence](../optimizer-return-r100/README.md) records the completed audit. The notebook is now optional reproduction. The preparation record below is preserved unchanged.

This follow-up prepares a fresh instrumented repeat of the fixed QFL/background pair. It measures the actual accumulated AdamW step and a bounded classifier-only score change at fixed detached features. It introduces no new loss treatment or model promotion.

`protocol.json` prespecifies capture updates 5, 40 and 80, the annotation-only target rule and native accumulation behavior. The original R95 experiment, source pins and returned scientific records remain intact.

The tiny optimizer fixture validates passive hooks and independent arithmetic. The packaging fixture uses opaque synthetic bytes. Neither fixture measures cassette recognition. The four-run native CPU passivity check must pass before a full-size GPU trial and paired training.

## Completed implementation check

The corrected immutable source is `c8046572228878e283380a2a0467898769ea1cf9`. The four-prefix native CPU passivity check passed at input setting 320. Each loss variant's observed and unobserved runs had identical losses, inputs, model state, optimizer, scaler, EMA, gradients and random state.

- [Passivity receipt](native-cpu/cpu-passivity.json): 24 training batches, 20 native updates, six existing-graph Jacobian calls and six classifier-scale forwards.
- [Reference capture](native-cpu/cpu-guard/reference-on/observer/update-005/record.json) and [candidate capture](native-cpu/cpu-guard/candidate-on/observer/update-005/record.json): retained raw NPZ siblings contain classifier parameters, gradients, moments, Jacobians and complete cached features.
- [Reference arithmetic verification](native-cpu/cpu-guard/reference-on/observer/verification.json) and [candidate arithmetic verification](native-cpu/cpu-guard/candidate-on/observer/verification.json): both pass for 42 classifier tensors and three selected targets.
- [Notebook source verification](notebook-source/c80465722288/receipt.json): exact first cell, real Git fetch/hash checks, all 118 dependencies and four compiled code cells. The Drive mount used an explicitly documented local stub.
- [Delivery validation](delivery-validation.json): final artifact identities, execution accounting and remaining GPU gates.

Native construction contributes 20 additional setup forwards across the four accepted runs: four stride calculations and 16 THOP FLOP-profile proxies. The total accepted guard count is 44 head-reaching model passes. These setup passes are not training minibatches or recognition evaluations.

## Preserved checker correction

The first native observed prefix stopped at the independent arithmetic gate because NumPy direct division differed by one FP32 unit from PyTorch's reciprocal-then-multiply expression. The [regression](verifier-clip-order-regression.json) fixes that operation order without changing tolerance values. The [original failed receipt](superseded-checker-attempt/original-failed-verification.json), [original capture record](superseded-checker-attempt/original-capture-record.json) and [separate execution accounting](superseded-checker-attempt/accounting.json) remain preserved.

The original raw reference NPZ is byte-identical to the accepted reference NPZ linked above, so it is stored once. That first attempt consumed 12 training batches, ten updates, three Jacobian calls and three classifier-scale forwards, plus ten native setup passes. It is not added to the accepted guard's four-run budget.

## Prepared next run

Open [the four-cell notebook](../../../../notebooks/baomai_optimizer_observer_r98.ipynb), select one GPU runtime and run the cells in order. It repeats CPU passivity in that environment, then runs a separate six-batch full-size resource trial before the two fresh 30-epoch arms. It retains the same recipe, captures updates 5/40/80 and keeps the native unstepped tail.

The notebook is source-pinned and ready for that gated run. The full-size GPU resource trial, full paired training and new development evaluation have **not executed** here. CPU passivity is not a claim of exact fused-CUDA replay or improved detection. Completed-run backups include all nested captures, and evidence/model return wrappers are each bounded to 20 MiB.

The compact thesis and application default remain unchanged. Interpretation and follow-up decision rules are in [the research note](../../research-optimizer-observer-r98.md).

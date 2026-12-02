# R107 optimizer-mechanism evidence

Prepared 2 December 2026, Asia/Hong_Kong. Start with the [research synthesis](../../research-optimizer-mechanisms-r107.md).

## Finding and decision

At the recorded second-moment denominator, removing inherited first-moment history changes six upward first-order classifier responses to downward and changes no downward response to upward. Five of the six upward responses agree with their individual foreground term's request for a higher score. One does not. The result does not support removing momentum as a general remedy for the selected low-score behavior.

All nine observations whose own foreground term asks for an increase but whose actual classifier response decreases already have a negative current-gradient contribution. Their inherited contribution is also negative. The next useful question concerns the competing classification contributions and full-model feature changes. This study does not identify which historical update caused a development miss.

## Records

| Record | Purpose |
| --- | --- |
| [Fixed protocol](protocol.json) and [SHA-256](protocol.sha256) | Six production captures, all 18 retained partial-training probes, one conditional first-moment ablation, unchanged numerical gates |
| [Detailed note](note.md) | All 18 component projections and saved actual finite responses |
| [Results](results.json) | Per-group and per-probe values, identities, bounds, closures and subgroup summaries |
| [Validation](validation.json) | Final execution, runtime cost, artifact hashes and zero-model-operation accounting |
| [Reference verifier](reference-inherited-verifier.json) and [candidate verifier](candidate-inherited-verifier.json) | The unchanged R98 independent arithmetic checks on all six captures |
| [Arithmetic edge cases](synthetic-arithmetic-checks.json) | Maximize, AMSGrad, absent/zero gradients and zero learning rate semantics, without native optimizer execution |
| [Independent review](independent-review.md), [calculated components](independent-components.json), [comparison receipt](independent-comparison.json) and [native source inventory](native-dataflow-sources.json) | Separate raw-array implementation, code review, interpretation and source-path checks |
| [Literature note](literature-note.md) | QFL, AdamW and state-restoration primary sources, with project-specific inferences labelled |
| [R104 export policy](checkpoint-policy.json) | Immutable source inspection explaining why its final model cannot reconstruct historical optimizer state |
| [Correction record](output-semantics-correction.json), [first generation](superseded-first-run/) and [generation accounting](generation-accounting.json) | Preserve the initial output and explain the comparator-bound presentation correction |
| [Delivery validation](delivery-validation.json) | Repository checks and complete deliverable identities |

## Provenance and numerical meaning

The original return is [PR175](https://github.com/Siuuuers/dl/pull/175), commit `7cff91176c761a871b3221ce5bd8f9057505a14a`, produced with executable source `c8046572228878e283380a2a0467898769ea1cf9`. The [R100 audit](../optimizer-return-r100/README.md) retains the original optimizer observations. R107 uses updates 5, 40 and 80 in both arms. It excludes the separate resource-trial capture and reduced-resolution CPU-prefix captures.

The recovery helper verifies the original wrapped parts and evidence archive. Its expected archive SHA-256 is `0bb552b7d53d16baf95ff676ab918507e45143b049b4b20aef489aa8b3a146e0`. The fixed R107 protocol additionally pins every raw array archive and record, the prior audits and the inherited verifier. Models need not be downloaded.

The original canonical verifier passes before each new calculation. Its FP32 bounds remain unchanged. The new formula conditions on observed updated second moments, and explicitly bridges to the original formula's reconstructed moments. A conservative native-update sensitivity envelope is applied only to vectors in parameter-update units. Gradient comparators use their FP64 reduction bounds. A sign within an uncertainty interval is not forced positive or negative.

The classifier block is nonlinear. Its Jacobian projection is first order. The actual finite response comes from the previously saved fixed-feature classifier replay. The ablation has no finite replay, new model forward, training trajectory or recognition result. It retains second-moment history and the recorded bias-correction step, so it is not a whole optimizer reset.

The first completed generation incorrectly attached the native-update sensitivity envelope to differently scaled gradient comparator vectors. That output is preserved, and the final generation limits the envelope to applicable vectors. All numerical projection values and algebraic signs remain identical. There are two complete production calculation generations: 12 inherited capture checks and 36 probe calculations, over the same six unique captures and 18 unique observations. Neither generation runs a model, autograd or a native optimizer.

## Optional CPU reproduction

From a complete repository checkout with Python and NumPy, recover the immutable evidence to a new directory:

```bash
python3 scripts/recover_optimizer_return_r100.py \
  --output /path/to/new-r98-recovery
```

The helper downloads about 504 MB of evidence, excluding models, and uses about 1.5 GB for wrapped parts, the assembled archive and extracted data. Keep enough temporary disk space available. Then run:

```bash
python3 -B scripts/audit_optimizer_mechanisms_r107.py \
  --return-root /path/to/new-r98-recovery/return \
  --output /path/to/new-r107-audit
```

The final local arithmetic execution took about 8.3 seconds after recovery, with approximately 230 MiB peak process memory. These are observations from the recorded CPU runtime, not time guarantees for another machine. Download and recovery time are separate. Use a new output directory, because existing audit records are not overwritten.

There is no new GPU notebook to run. No labels, checkpoint defaults or inference rules are changed. The repeatedly used photographs remain development material. The source-bound R100 Word manuscript and page-validation records remain unchanged.

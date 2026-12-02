# R111 retained-vector arithmetic review

**Result: passed.** A separate implementation recomputed the retained QFL derivatives, partition membership, component closure, selected-logit projections and both suppression-pair margins. It imported no production runner and made no model, derivative, optimizer or recognition-evaluation call.

The review covers 173,880 direct logit coordinates across nine images, 28 reference groups and 140 component vectors, 31 measured probes, and two paired-margin rows. The unmeasured no-geometry case remains in the 32-probe cohort.

## Classifier-level support

Every selected-logit Jacobian is exactly zero outside its selected classifier level. Each of the 42 parameter tensors is mapped to level 0, 1 or 2 from its retained native name and shape. The JSON gives native and five-component projections and gradient norms within each level for every probe and pair.

All eight complete controls with defined subject levels are cross-level; the ninth subject has no eligible geometry. A direction difference between these complete controls and partial cases therefore does not isolate visibility. Full-classifier gradient norms also include levels outside a selected logit's support; use the supplied per-level values when comparing alignment.

## Paired ranking directions

| Reference | Eligible / suppressor anchors | Current logit margin | First-order native margin direction | Closure envelope |
|---|---|---:|---:|---:|
| new_000009/R057 | A10328 / A10168 | -0.156991780 | 0.689064274 | 0.005871150 |
| new_000086/R057 | A12383 / A12384 | -0.064357877 | 2.238871256 | 0.007812504 |

These are eligible-minus-suppressor logit derivatives along the negative diagnostic gradient. A positive direction does not establish a finite ranking reversal, an optimizer response, or recovered detection.

## Reproduction

Run this review source with --evidence pointing to the mechanism evidence directory. The adjacent JSON binds every retained array and image record by SHA256, preserves all probe/component/per-level values, and lists the numerical discrepancies against the production report.

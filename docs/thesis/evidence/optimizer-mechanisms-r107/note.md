# R107 — recorded optimizer mechanisms at fixed classifier features

Prepared 2 December 2026, Asia/Hong_Kong. This saved-array audit uses every one of the 18 prespecified partial-training probes from the six full-resolution R98 captures. The reference arm is the paired control; no complete-front probes were captured. It performs **0 model loads, forwards, autograd calls, or optimizer updates**.

## Fixed question and result

The audit decomposes the recorded update into the current clipped-gradient contribution, inherited first-moment contribution and decoupled decay, while conditioning all terms on the recorded updated second moment. Its only counterfactual removes the inherited first moment. Second-moment history remains present. This is a conditional first-order calculation, not a fresh optimizer, a new training trajectory, or a recognition result.

All 6 captures passed the unchanged R98 NumPy verifier before new scoring. The current foreground term requests an increase in 16/18 probes; the archived actual finite classifier response decreases in 9 of those. The new analysis preserves those prior observations.

Removing the inherited first moment changes the modelled projection from positive to negative in 6 probes and from negative to positive in 0 probes under the declared conservative bridge-envelope sign screen. Counts include all retained probes, including cases whose pointwise foreground term requests a decrease.

Among the 16 probes whose own foreground term requests a score increase, the actual finite response increases in 7, while the history-ablated first-order projection is positive in 2. The ablation changes 5 actual-positive projections to negative and 0 actual-negative projections to positive in that group. Thus the six overall reversals must not all be described as helpful: the candidate update-80 new_000125 probe is already above its target, and its pointwise foreground term requests a decrease.

The ordinary clipped gradient, LR-weighted gradient, bias-factor-weighted gradient and current adaptive component have the same algebraic sign in all 18 probes. There is no observed sign reversal at those scaling stages in this retained cohort. This does not prove a general claim about adaptive preconditioning or other training states.

## All retained observations

Values below are classifier-logit first-order projections. `C` is the current-gradient contribution after the recorded adaptive denominator, `H` is the inherited first moment, and `W` is decay. The ablation is C+W. `Actual linear` uses the recorded FP32 parameter difference. `Actual finite` is the previously measured nonlinear classifier response on the same retained features. These are different quantities; the counterfactual has no finite model replay.

| Arm | Update / image / local target | Ordinary clipped | LR-weighted | C | H | W | C+H+W | C+W | Actual linear | Actual finite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 5 / new_000042 / 0 | -0.912476 | -4.31027e-06 | -0.000622175 | -0.0066702 | -1.87127e-08 | -0.00729239 | -0.000622193 | -0.00729259 | -0.00729036 |
| reference | 5 / new_000038 / 0 | +2.36182 | +1.11164e-05 | +0.00404765 | +0.00646949 | -1.39227e-09 | +0.0105171 | +0.00404765 | +0.0105174 | +0.0105162 |
| reference | 5 / new_000045 / 1 | -0.134814 | -6.56777e-07 | -0.000512415 | -0.0070365 | -2.035e-08 | -0.00754894 | -0.000512436 | -0.00754904 | -0.00754738 |
| reference | 40 / new_000030 / 6 | -1.6074 | -0.000102391 | -0.00512962 | +0.0237814 | -2.86043e-07 | +0.0186515 | -0.00512991 | +0.0186511 | +0.0185742 |
| reference | 40 / new_000044 / 1 | -2.61685 | -0.000166694 | -0.00429606 | +0.0241437 | -2.54257e-07 | +0.0198474 | -0.00429632 | +0.0198468 | +0.0191422 |
| reference | 40 / new_000017 / 51 | -0.723472 | -4.60851e-05 | -0.00397282 | -0.00608955 | -2.64669e-07 | -0.0100626 | -0.00397308 | -0.0100627 | -0.010181 |
| reference | 80 / new_000125 / 40 | -2.20346 | -9.47486e-06 | -0.000311019 | -0.000435997 | -1.95568e-08 | -0.000747036 | -0.000311039 | -0.000746967 | -0.000747204 |
| reference | 80 / new_000103 / 3 | -5.00949 | -2.15408e-05 | -0.00054288 | -0.00224577 | -1.86921e-08 | -0.00278867 | -0.000542899 | -0.00278906 | -0.00278711 |
| reference | 80 / new_000028 / 54 | -1.9081 | -8.20482e-06 | -0.000173193 | +0.000311676 | -2.11012e-08 | +0.000138462 | -0.000173214 | +0.000138237 | +0.000138283 |
| candidate | 5 / new_000042 / 0 | -1.31095 | -6.1949e-06 | -0.000716805 | -0.0071624 | -1.87102e-08 | -0.00787923 | -0.000716823 | -0.00787926 | -0.00788116 |
| candidate | 5 / new_000038 / 0 | +2.32065 | +1.09207e-05 | +0.00412624 | +0.00611096 | -1.39053e-09 | +0.0102372 | +0.00412624 | +0.0102373 | +0.0102372 |
| candidate | 5 / new_000045 / 1 | -0.376893 | -1.80019e-06 | -0.000915075 | -0.00958501 | -2.03396e-08 | -0.0105001 | -0.000915096 | -0.0105003 | -0.0105042 |
| candidate | 40 / new_000030 / 6 | -2.81503 | -0.000179317 | -0.00640663 | +0.0200579 | -2.88699e-07 | +0.013651 | -0.00640692 | +0.0136512 | +0.0135617 |
| candidate | 40 / new_000044 / 1 | -17.3683 | -0.00110636 | -0.0103799 | -0.0995271 | -1.58257e-07 | -0.109907 | -0.01038 | -0.109908 | -0.11938 |
| candidate | 40 / new_000017 / 51 | -1.83323 | -0.000116777 | -0.00449139 | -0.00117193 | -2.67237e-07 | -0.00566359 | -0.00449165 | -0.00566343 | -0.00574255 |
| candidate | 80 / new_000125 / 40 | -1.12146 | -4.82228e-06 | -0.00016094 | +0.000528656 | -1.98297e-08 | +0.000367697 | -0.00016096 | +0.000367788 | +0.000366688 |
| candidate | 80 / new_000103 / 3 | -3.60291 | -1.54925e-05 | -0.000389841 | -0.002008 | -1.75002e-08 | -0.00239786 | -0.000389858 | -0.00239773 | -0.00239992 |
| candidate | 80 / new_000028 / 54 | -1.71439 | -7.37187e-06 | -0.000184925 | +0.000592031 | -2.07728e-08 | +0.000407086 | -0.000184945 | +0.000407489 | +0.000405312 |

Target indices are augmented-batch annotation indices, not original-image R identifiers. Every selected target has fewer than two known corners; this is not a measured visible-area fraction.

## What the numerical checks mean

The original canonical FP64 AdamW reconstruction and its original FP32 parameter/moment bounds are unchanged. The new decomposition instead uses the observed updated second moment. The audit retains both reconstructions and explicitly reports their bridge. The derived comparison bound is the original parameter bound plus the elementwise absolute bridge, projected through the absolute Jacobian. This translation never substitutes for the inherited gate.

Every projection has an algebraic sign with the original FP64 reduction bound. Update-unit projections additionally have a separate sign under a shared conservative bridge-envelope sensitivity screen. Gradient-direction comparators use only their FP64 reduction bounds; a native parameter-update discrepancy envelope is not an error model for their differently scaled units. An interval crossing zero is indeterminate. That shared screen is not a statistical confidence interval and does not claim a component-specific native rounding theorem. The machine-readable results preserve all bounds, per-group projections, sum closure, actual-versus-modelled residuals, and the actual finite-versus-first-order residual.

The ordinary gradient, group-learning-rate-weighted gradient, and bias-factor-weighted gradient are all retained before adaptive division. At update 5 the bias group has a different learning rate from weight and batch-normalization groups. Thus a sign change between an ordinary gradient and C must not automatically be attributed solely to adaptive preconditioning. Per-group evidence and the intermediate comparators identify which algebraic transformation changes direction.

## Limits and next use

These are the older R98 training states. They do not reconstruct R104 training history or prove why a final R104 development front is missed. The two R98 arms have evolved different weights, features, assignments and moments; comparing their projections is descriptive, not a same-state causal effect of the background loss variant.

A score-raising pointwise foreground signal does not determine the combined shared-parameter gradient or actual optimizer update. Conversely, an adverse local update does not prove that the optimizer rule is unsuitable or that changing it would improve recognition. The ablation is retained as a mechanistic calculation, not a recommendation to reset momentum.

The R104 final last.pt is stripped EMA and cannot supply historical raw weights and Adam moments. A future observer on that checkpoint would begin a newly declared trajectory. No GPU notebook, new long training run, label change, inference change or model promotion is adopted here.

## Reproduction

```bash
python3 -B scripts/audit_optimizer_mechanisms_r107.py \
  --return-root /path/to/recovered-r98-return \
  --output /path/to/new-r107-audit
```

Fixed protocol SHA-256: `26095d8f5116af24a51c4463a6366d91778d12efb2dcba9560aaeeb138a4e190`. The protocol was written and communicated before new scoring. The results bind the script, exact captures and inherited verifier. See `results.json`, `validation.json`, `synthetic-arithmetic-checks.json`, and the two unchanged-verifier receipts.

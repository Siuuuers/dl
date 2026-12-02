# R108 independent review after resuming the saved work

Prepared 2 December 2026, Asia/Hong_Kong. This supplements the [earlier independent review](independent-review.md). It does not repeat either model graph.

The separate [verifier](../../../../scripts/verify_classifier_balance_r108.py) imports no project analysis function and uses `np.longdouble` products and accumulation for its dot comparisons. It reads the original arrays, initial and repaired sources, frozen protocols and artifact manifests directly. The complete [result](independent-resumption-review.json) retains all 12 probes, directions, level supports and limitations.

| Verification | Result |
| --- | --- |
| Sealed classifier and edge artifacts | All 24 identities match |
| Initial, continuation and edge protocol/executable hashes | Match |
| Initial executable repair | Exactly the documented single conversion from NumPy Boolean to Python Boolean |
| Selected probes | 12/12 retained and verified |
| Classifier scalar comparisons | 168; maximum absolute difference 2.8422e-14 |
| Edge scalar comparisons | 52; maximum absolute difference 3.5527e-15 |
| Mixed native-gradient closure | Maximum difference 1.2522e-5; at most 0.284408 of the declared coordinate envelope |
| Nonempty native-gradient closure | Maximum difference 3.5026e-6; at most 0.250433 of the declared coordinate envelope |
| Analytic QFL derivative | Within the original gates in both batches |
| Candidate direction sign changes | 0/12 |

The five under-target partial probes already point upward. The two under-target adverse probes are complete controls. The edge terms contribute 15.5423% and 15.6857% of their respective partial/background dot products; the remaining partial contributions stay negative. Each edge gradient has support only on classifier level 0, with 36,225 nonzero coordinates. Complete-foreground gradients and complete-control Jacobians in the same batches have disjoint support, explaining their exact zero edge projections.

The numerical envelopes test stored arithmetic and baseline native consistency. They are not statistical intervals or a finite-update certificate. These remain ordinary-gradient directions; no historical AdamW state or full-model step is reconstructed. The edge residual is algebraic subtraction, not a tested label-removal or ignore policy. Exact original-photo identities of the two augmented strips remain unresolved.

This review uses zero model loads, forwards, autograd calls, optimizer updates or recognition evaluations. The classifier artifacts sealed by the earlier validation remain byte-identical. New interpretation appears in separate notes and the final delivery manifest.

Optional reproduction, writing a new result:

```bash
python3 -B scripts/verify_classifier_balance_r108.py \
  --evidence docs/thesis/evidence/prior-methods-r108 \
  --out /path/to/new-independent-r108-review.json
```

# R108: completed attribution of two retained edge terms

Prepared 2 December 2026, Asia/Hong_Kong. This is a post hoc attribution of existing vectors, not a new fragment-removal treatment.

## Question and inputs

The completed classifier study selected six targets per batch using augmented labels alone. Two selected partial targets were thin edge strips: mixed-batch `new_000101`, retained local row 3, is 3.695770 pixels high; nonempty-batch `new_000069`, retained local row 0, is 2.746460 pixels high. Their source-photo annotation rows and whether augmentation newly created these shapes are not established.

The [protocol](edge-protocol.json) was written and [hashed](edge-freeze.json) before this arithmetic, after the strips and original classifier results had been inspected. It therefore remains explicitly post hoc. It fixes the two existing selected terms and all 12 original probes, preserves their native scaling and target normalization, and permits zero new model loads, forwards, derivatives, optimizer updates or recognition evaluations. The [runner](../../../../scripts/attribute_edge_terms_r108.py) uses NumPy only.

For each specified term, its saved direct logit derivative is $a_i$ and its classifier Jacobian is $J_i$. The calculation forms $G_E=a_iJ_i$ and the residual $G_R=G_P-G_E$. For every existing probe $j$, it checks $-J_j^\top G_E-J_j^\top G_R=-J_j^\top G_P$. The residual is algebraic subtraction, not a separately backpropagated loss.

## Completed result

| Batch | $G_B^\top G_P$ | $G_B^\top G_E$ | $G_B^\top G_R$ | Edge share of total |
| --- | ---: | ---: | ---: | ---: |
| Mixed | −3.050784698 | −0.474160828 | −2.576623870 | 15.5423% |
| Nonempty | −0.677661243 | −0.106296052 | −0.571365191 | 15.6857% |

A negative dot means the added partial-gradient direction opposes descent of the background objective to first order. It does not measure an extra-output count. Approximately 84.46% and 84.31% of these respective interactions remain in the other partial terms. These two strips are therefore a minority contributor, not an explanation of the entire interaction.

Both edge gradients occupy only classifier level 0, with 36,225 nonzero coordinates. The complete-foreground gradient occupies level 1 in mixed and levels 1–2 in nonempty. Each edge gradient has exactly zero dot with the complete-foreground gradient and zero projection onto all three complete-control Jacobians in its batch. These zeros follow from disjoint parameter support, not cancellation. They do not establish an absence of interaction through other model parameters or future updates.

The full [result](edge-results.json) retains every probe, own/residual closure, aggregate interaction and signed contribution fraction. The [validation](edge-validation.json) verifies all input identities, finite arrays, own-term identity and the declared floating-point closure bounds. The original classifier files remain unchanged.

## Independent verification and interpretation

The [resumption review](independent-resumption-review.md) independently reconstructs these numbers with wider-precision products and accumulation, checks all 12 probes and identifies the disjoint-level support. Its 52 edge comparisons have maximum absolute discrepancy $3.55\times10^{-15}$.

This study does not remove labels, renormalize the objective, reassign anchors, reinterpret a foreground as background, measure finite updates or evaluate a new detector. A future omission or ignore policy would need its own defined semantics and paired recognition test. The present evidence does not justify deleting identifiable partial fronts or increasing a minimum target height after inspecting these two examples.

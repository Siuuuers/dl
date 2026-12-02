# R107: what contributes to a recorded classifier update?

Prepared 2 December 2026, Asia/Hong_Kong.

## Decision and completed scope

The completed calculation does **not support removing inherited first-moment momentum as a general remedy for low scores**. At the recorded second-moment scaling, removing that contribution turns six upward first-order logit changes downward and turns no downward change upward. Five of those six targets have an individual foreground term requesting an increase. The sixth requests a decrease, so upward movement must not automatically be called beneficial.

The useful next question is why the **current combined classification gradient** already points downward for many selected positives. The result narrows that question without changing the model or launching another long training run.

This study reuses **six real R98 training captures and all 18 retained partial-front probes**. It makes no new model calls, backward passes or optimizer updates. It is a mechanism investigation on recorded training states, not another detector-training result. The [fixed protocol](evidence/optimizer-mechanisms-r107/protocol.json) was written and hashed before the new decomposition was evaluated.

The [evidence index](evidence/optimizer-mechanisms-r107/README.md) links the arithmetic, independent review and reproduction command. The [literature note](evidence/optimizer-mechanisms-r107/literature-note.md) explains the QFL derivative and AdamW equations with primary sources. Detailed numerical records remain outside the R100 Word manuscript.

## Why this question follows from the current detector

The [R106 study](research-quality-extent-r106.md) found that every current R104 miss has a native positive whose score is below its quality target. That rules out an absent positive assignment as an explanation of those current reference-conditioned observations. It does not tell us which historical updates created the scores, nor whether extending training would improve them.

For the foreground QFL term used here, a score below a fixed target requests a higher scalar logit. A logit is the classifier value before the sigmoid converts it into a score. The classifier parameters also receive contributions from other predictions and accumulated batches. AdamW combines that accumulated gradient with stored optimizer moments and applies different coordinate scaling. The individual request, aggregate gradient and actual update are distinct measurements. This audit does not isolate other foreground contributions from background contributions, and it does not measure gradients throughout the whole network.

The newer R104 return is unsuitable for reconstructing its historical optimizer trajectory. Its pinned export path replaces the stored model with its final exponential moving average, converts it to FP16 and removes optimizer state. The [source-policy receipt](evidence/optimizer-mechanisms-r107/checkpoint-policy.json) verifies that source path. This receipt is source inspection, not another binary checkpoint inventory. Starting a fresh optimizer from those weights would be a new trajectory.

R98 retained the needed parameters, gradients, moments and probe Jacobians around actual updates. It therefore supports the present calculation. Its findings stay attached to R98. They are not assigned to the eight remaining R104 misses.

## What was compared

The cohort is fixed: updates 5, 40 and 80 in each R98 arm, with three preselected training probes per update. The probes were chosen before predictions by image and annotation order, with fewer than two known corners. They comprise nine selected augmented training targets observed in both arms. There is no complete-front probe cohort in these captures, and these local training target indices must not be interpreted as original-photo reference identifiers.

The reference arm uses foreground and background QFL exponent 2. The candidate changes only the native one-to-one background exponent to 1. Both arms have exponent-2 foreground QFL. Their parameters and optimizer histories evolve separately, so their later differences do not isolate the effect of changing the loss at an identical state.

First, the unchanged R98 NumPy verifier checks every capture using its original numerical limits. Only after all six pass does R107 calculate the new decomposition. The study uses each parameter's actual learning rate, betas, epsilon, decay, step and gradient-presence status.

At the recorded updated second-moment denominator, the ideal AdamW parameter change separates into:

1. **Current-gradient contribution:** the present clipped accumulated gradient, after the recorded group factors and adaptive scaling.
2. **Inherited first-moment contribution:** the contribution carried forward from earlier gradients.
3. **Weight-decay contribution:** the separate shrinkage of the parameter under the recorded decay setting.

The denominator is held at its recorded value throughout this attribution. It still contains second-moment history. The single counterfactual removes only contribution 2. It keeps the current gradient, denominator, step count, bias corrections, learning rates and decay unchanged. This is not a reset of all optimizer state, SGD, or a simulated alternative training history.

The script projects each parameter vector through the saved classifier Jacobian. This gives a first-order predicted change of the selected logit. It also retains the projection of the **observed parameter movement** and the **already recorded finite classifier replay with fixed input features**. The entire classifier block is nonlinear, so these two actual-update measurements need not have identical magnitudes. No finite counterfactual classifier replay is performed.

The ordinary negative-gradient direction and learning-rate-weighted direction are reported separately. At the early captured update, bias and other parameter groups have different learning rates. Their scaling must be separated from adaptive denominator scaling before interpreting a sign change.

## Results and interpretation

The [complete ledger](evidence/optimizer-mechanisms-r107/note.md) retains all 18 observations, including both arms and adverse cases. The principal counts are:

| Quantity | Upward | Downward | Meaning |
| --- | ---: | ---: | --- |
| Observed actual parameter-step projection | 8 | 10 | First-order response to the saved native parameter movement |
| Saved actual finite classifier replay | 8 | 10 | Nonlinear response with the retained input features |
| Current-gradient contribution | 2 | 16 | Current clipped gradient with the recorded AdamW scaling |
| Inherited-first-moment ablation | 2 | 16 | Current-gradient and decay terms, with the recorded second moment fixed |

The first-order and finite actual responses agree in sign in all 18 observations. This agreement is measured on these captures, not assumed from linearity.

Among the **16 observations whose foreground term asks for an increase**, the actual step has an upward projection in 7 and a downward projection in 9. All nine downward cases have both a negative current-gradient contribution and a negative inherited contribution. The history-ablated projection is upward in 2 and downward in 14. The five additional downward directions are not measured detector failures, but they contradict the idea that removing this history uniformly resolves the selected score-raising requests. The sixth upward-to-downward reversal is candidate update 80, `new_000125`, augmented local target 40. Its foreground derivative asks for a decrease, so that local direction has a different interpretation.

The ordinary negative-gradient, group-learning-rate-weighted, group-scalar-weighted and adaptively scaled current-gradient projections have the same sign in **all 18** observations. The six upward reversals appear when the inherited first-moment contribution is added. No sign reversal caused by the intermediate scaling stages is observed in this cohort. That does not establish that adaptive scaling can never reverse a projection in another state.

The previously striking candidate example at update 40, `new_000044`, augmented local target 1, remains informative:

| Contribution or measurement | Logit change |
| --- | ---: |
| Current-gradient contribution | -0.0103799 |
| Inherited first-moment contribution | -0.0995271 |
| Weight-decay contribution | -0.0000001583 |
| Sum of the three modelled contributions | -0.1099071 |
| First-order projection of observed parameter movement | -0.1099080 |
| Saved actual finite classifier response | -0.1193795 |
| History-ablated first-order response | -0.0103800 |

Here, inherited history substantially enlarges a downward movement. Removing it reduces the calculated magnitude but leaves the direction downward. In the reference arm at this selection, inherited history instead changes the current downward projection into an upward total. The arms are at different evolved states, so this difference is not a same-state causal estimate of the background-exponent treatment.

The maximum absolute calculated weight-decay projection across the cohort is approximately 2.89e-7, and decay does not change any current-component sign here. Its individual sign is unresolved by the broad native-update sensitivity envelope. The saved arithmetic magnitude can still be reported without claiming a separately measured native decay effect.

The numerical analysis distinguishes signs of the saved-array arithmetic from a conservative sensitivity screen based on the original native-optimizer comparison bounds. The screen is neither a statistical confidence interval nor a componentwise error theorem. The canonical calculation uses a reconstructed second moment, while the new decomposition conditions on the recorded second moment. Their difference is explicitly included in the comparison bridge. The original verifier gates are unchanged.

A positive projected logit change is not a detection success. Recognition also depends on feature changes, geometry, score filtering, selection and suppression. In the earlier R106 output experiment, some scores stayed above the cutoff but their predictions fell outside the top-300 pool. That is one reason a classifier-only calculation cannot replace the established recognition evaluation.

## Research decision and next useful experiment

Keep the current optimizer policy. The study gives no trained evidence for resetting momentum, switching optimizers or increasing the epoch budget. The simple history-removal hypothesis did not rescue any downward projection, while it removed five upward responses that agreed with their individual foreground requests.

The next diagnostic should use a **single fixed model state and fixed training inputs** to separate the classifier gradient from the selected foreground term, other foreground predictions and background predictions. Then compare the resulting classifier response at fixed features with a full-model response around one actual update. This would distinguish interference within the classifier objective from feature changes elsewhere in the network.

The [independent source review](evidence/optimizer-mechanisms-r107/independent-review.md) verifies an important architectural boundary. The captured one-to-one classifier has separate parameters from the box, corner and one-to-many heads. Assignment inputs are detached, and the one-to-one branch receives detached backbone features. Consequently, box, corner and one-to-many objectives do not directly supply this classifier block's gradient. Training gradients can affect the common clipping factor, while backbone features change through the non-detached one-to-many route. Geometry also changes future detached assignment targets. The next study must measure those routes separately rather than assuming that every objective directly competes in the captured parameters.

The original R98 captures contain partial probes only. A new diagnostic should also preselect complete-front controls from the training set, without selecting them by their eventual response. Its purpose would be to test whether the mechanism differs between those groups. It would not turn a small selected probe set into a population estimate.

Any continuation related to the latest detector must retain a complete state around the measured update and clearly declare a fresh optimizer if that is how it starts. The observer must distinguish held-feature classifier changes from full-model changes, preserve buffers and random state, and demonstrate a passive zero-update check. The budget and expected per-arm and total time must be visible before a GPU run.

The available repository photographs remain useful development material. They do not become an independent test through a new split after repeated inspection or through this additional analysis. No new images are required to perform the bounded investigation here, and no independent-capture generalization claim is made.

Visible-front labels, unknown-corner policy, model defaults and inference rules remain unchanged. The established thesis format and source-bound R100 Word edition are preserved. A future coherent manuscript revision can summarize the supported mechanism in its discussion without adding this full audit to the main methods chapter.

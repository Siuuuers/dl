# R108: classifier balance at the current supplied-start checkpoint

## Finding and decision

The two frozen current-checkpoint graphs identify a real background contribution that opposes two preselected complete-front classifier logits. They do **not** establish that multiplying partial-front foreground terms by 2 rescues an adverse partial-front direction. Every selected partial-front logit already has an upward baseline direction, and the factor-2 sensitivity changes none of the 12 selected direction signs.

The intervention also has a cost. In the nonempty batch, it changes the background objective's local directional response from decrease to increase. At equal classifier-gradient norm, it gives less decrease of the complete-foreground objective in both batches. These observations support retaining the current training default and investigating where the adverse background contribution originates before proposing another long training run. They do not measure duplicate counts, missed fronts, or a trained model's accuracy.

All numerical statements below come from [the combined results](classifier-results.json), the two saved raw-vector archives, and the [independent review](independent-review.md). The records preserve the initial serialization failure and the bounded continuation that completed the second graph without repeating the first.

## What was held fixed

The model is the **R104 supplied-start final stripped EMA** returned in PR181, SHA-256 `532faf2b091a9dcd24859c5819bf5a9e5fe1776d311296a95d08eb3204c629b3`. Its historical AdamW state is unavailable. The two inputs are the exact already saved R93 augmented batches, each with shape 4 × 3 × 736 × 1280. All 142 image and label identities in the saved-batch cohort match the R104 supplied-start training cohort. These are familiar training examples, not a new evaluation set or an exact replay of an R104 training step. See [input validation](classifier-input-validation.json).

The native model remains in TRAIN mode, including BatchNorm, for each graph. The final branch schedule is set explicitly: epochs 200, updates 199, one-to-many gain 0.1, and one-to-one gain 0.9. A fresh criterion would otherwise start with different gains. The original class gain 0.5, batch multiplier 4, and **unweighted** native target-score sum clamped at one are unchanged.

Only the 42 `model.23.one2one_cv3.*` parameter tensors are differentiated: 179,843 scalar parameters. Other model gradient flags are temporarily disabled. Native one-to-one features and the assignment inputs are detached. Owners, actual foreground masks, and soft quality targets are captured once and reused for every component. An assigned foreground with quality target zero would remain foreground; none occurred in these two graphs. Native head separation and detached assignment explain why other losses do not directly contribute to this classifier block. This is not a measurement of the full-model gradient, its clipping factor, or later feature changes.

The [original protocol](classifier-protocol.json) and [freeze receipt](classifier-protocol-freeze.json) were written before model import. It selected three partial and three complete targets per batch, separately taking the earliest eligible target from each image in ascending image-index order and revisiting images until three were selected. Selection used labels alone. “Partial” means fewer than two nonzero corner visibilities in the consumed augmented target; it is not a measured visible-area percentage. No unassigned target would be replaced. All 12 selected targets had native foreground owners.

| Batch | Actual partial foreground anchors | Actual complete foreground anchors | Background anchors | Preselected partials: known corner counts |
|---|---:|---:|---:|---|
| Mixed | 19 | 76 | 77,185 | 1, 1, 1 |
| Nonempty | 15 | 88 | 77,177 | 1, 0, 0 |

The controls span available images, but are not matched for size, image content, or every visual property. Differences between these six partial and six complete probes cannot establish a population-level partial-versus-complete effect. The saved augmented local row numbers below are **not** original-photo `Rxxx` annotation identifiers.

## What the derivatives mean

For a fixed logit \(z_i\), let \(p_i=\sigma(z_i)\), let \(q_i\) be the native detached quality target, and let \(s\) contain the unchanged normalization and gains. The differentiated classification term is

\[
\ell_i=s(p_i-q_i)^2\operatorname{BCE}(z_i,q_i).
\]

Its direct derivative, checked analytically against autograd, is

\[
a_i=\frac{\partial\ell_i}{\partial z_i}
=s(p_i-q_i)\left[(p_i-q_i)^2+2p_i(1-p_i)\operatorname{BCE}(z_i,q_i)\right].
\]

With classifier Jacobian \(J_i=\nabla_\theta z_i\), the selected term contributes \(a_iJ_i\). Its own negative-gradient direction is \(-a_i\lVert J_i\rVert^2\). Other predictions contribute through the same classifier parameters, so the combined logit direction can differ from this own-term request.

We decompose the classifier gradient into actual partial foreground \(G_P\), complete foreground \(G_C\), and background \(G_B\):

\[
G_0=G_P+G_C+G_B,\qquad G_2=2G_P+G_C+G_B.
\]

The second expression is the **only** tested sensitivity. It doubles partial-foreground QFL terms in the one-to-one branch. There is no sweep, re-assignment, renormalization, or optimizer step.

For each selected logit, the report distinguishes the raw direction \(-J_i^TG\), its response per unit gradient norm \(-J_i^TG/\lVert G\rVert\), and the negative cosine \(-J_i^TG/(\lVert J_i\rVert\lVert G\rVert)\). The first is a unit-learning-rate convention, not a predicted finite training-step magnitude. The second removes the change in overall classifier-gradient length. None includes AdamW moments, the adaptive denominator, weight decay, a full-model clip factor, changing features, or a new assignment.

## What the 12 probes show

Nine selected probabilities are below their detached quality targets. Seven of those have upward baseline directions and two have downward directions. The same seven-versus-two split remains under factor 2. All three over-target probes have upward directions under both objectives, despite their own terms requesting a decrease. Thus neither positive movement nor a larger positive value is automatically beneficial.

All six partial probes move upward under both objectives. Five are under target; each of those has a larger upward response under factor 2, including after normalization by gradient norm. The remaining partial probe, mixed `new_000018/local13`, is already above target (0.962579 versus 0.929977) and moves farther upward. This selected cohort therefore does not demonstrate rescuing an adverse partial-front sign.

The two under-target downward cases are complete controls. Their own terms request an increase, while background contributions dominate their selected classifier-logit directions:

| Complete control | Own term | Other partial foreground | Other complete foreground | Background | Baseline total | Factor-2 total |
|---|---:|---:|---:|---:|---:|---:|
| Mixed `new_000018/local1` | +2.536941 | +21.130443 | +10.416626 | −96.686094 | −62.602083 | −41.471640 |
| Nonempty `old_000010/local0` | +0.063384 | 0 | +0.068747 | −9.312893 | −9.180762 | −9.180762 |

These are first-order logit directions in the frozen classifier block. They locate an opposing contribution at this state; they do not establish the cause of a historical missed detection or what an actual AdamW update would do.

A post hoc reduction of the already saved vectors explains the exact zero partial contribution in the second case. The selected-logit Jacobian has support only in classifier level 2, whereas the partial-foreground gradient has support only in levels 0 and 1. Their supports are disjoint, so doubling that partial gradient has no raw projected effect on this logit. This is specific to this batch and parameter state. It is recorded in [the level-support calculation](classifier-level-support.json), with no new graph, target selection, or gradient call.

## The aggregate trade-off

The aggregate foreground gradient has a positive dot product with both complete classifier gradients on both batches. Negative-gradient descent therefore decreases the aggregate foreground objective to first order, even while the two selected under-target complete logits move down. Aggregate objective progress and individual target agreement answer different questions.

To compare directions at equal classifier-gradient length, the next table reports \(G_K^TG/\lVert G\rVert\). **Positive** means that a step along the negative unit gradient decreases component objective \(L_K\) to first order; negative means it increases that component objective.

| Batch | Component objective | Baseline descent per unit gradient norm | Factor-2 descent per unit gradient norm |
|---|---|---:|---:|
| Mixed | Partial foreground | +0.265508 | +1.067495 |
| Mixed | Complete foreground | +1.075003 | +0.975460 |
| Mixed | Background | +2.363269 | +1.294506 |
| Nonempty | Partial foreground | +0.162325 | +0.468692 |
| Nonempty | Complete foreground | +2.237063 | +2.037981 |
| Nonempty | Background | +0.085647 | −0.165421 |

The corresponding unnormalized background dots in the nonempty batch are +0.212837 for baseline and −0.464825 for factor 2. The intervention trades some complete-foreground and background objective progress for greater partial-foreground progress. The negative background value is a local classifier-loss observation, **not an observed increase in duplicate predictions or other extras**.

One individual control also illustrates why comparing only raw magnitudes is inadequate. For nonempty `new_000069/local1`, the favorable raw upward direction rises from 148.791127 to 157.296853, but its response per unit gradient norm falls from 59.874859 to 55.978661. A bigger raw direction can result from a longer overall gradient without a better direction for that target.

## Numerical checks, resource use, and the preserved failure

The numerical bounds were fixed before either graph: scalar closure `atol=1e-5, rtol=3e-6`; native-gradient closure `2e-6 + 5e-5 × sum(abs(component gradients))` elementwise; analytic direct derivative `2e-8 + 1e-5 × abs(analytic derivative)`; and an FP64 dot-reduction envelope `1e-12 + 256 × eps64 × sum(abs(products))`.

Both native-gradient closures and analytic derivative checks passed. Maximum fractions of the gradient envelope were 0.284408 and 0.250433. All retained arrays are finite. The raw signed directions exceed the recorded arithmetic and baseline-reconstruction sensitivity thresholds. These are engineering consistency checks on saved FP32 derivatives, not confidence intervals or full-model error certificates. In particular, the candidate gradient is the exact algebraic combination of the stored component vectors; **no separate candidate native backward was budgeted**. The candidate record's reused `native_gradient_closure_envelope` is a baseline-reconstruction sensitivity threshold, not a certified bound on all candidate-autograd error.

After the mixed graph passed checks and state restoration, its raw archive was saved. JSON export then rejected a NumPy boolean. The failed runner, protocol, freeze, receipt, and raw archive remain preserved. The scientific runner's only repair is conversion of that field to a Python boolean. A separately reviewed and frozen [continuation protocol](classifier-continuation-protocol.json) recalculated mixed metrics from saved arrays and allowed **only the remaining nonempty graph**. Cumulative execution is two model loads, two completed model forwards, eight component-gradient calls, two direct-logit derivative calls, and 12 selected Jacobian calls. The mixed graph was never repeated.

The mixed record explicitly marks its NumPy-reconstructed scales and scalars. Its original native loss vector, exact native scalar rounding, timing, memory readings, parameter metadata, changed-buffer list, and before/after hashes were not recovered. Source control flow establishes that the checked restoration completed before the raw archive was saved; no missing state hashes were invented. For nonempty, all 378 temporarily changed buffers were restored, all parameter gradients remained `None`, and complete pre/post model hashes agree. Modes, gradient flags, and Python/NumPy/Torch RNG are restored in the checked paths.

The nonempty graph took 7.597 seconds and its process peak resident memory was 1,408,708,608 bytes (about 1.31 GiB). The mixed timing and peak are unavailable. Execution used Torch 2.14.1+cpu and the pinned native Ultralytics 8.4.182 checkout; headless OpenCV substitutes the GUI package, while the exact saved tensors bypass image loading and augmentation. The minimum available-memory guard was 4 GiB before each model load/graph. No GPU notebook was required. There were **zero optimizer updates, EMA updates, recognition evaluations, threshold sweeps, or model promotions**.

## What this justifies next

The useful new result is the separation of a target's own request, opposing background contributions, and the consequences of a proposed weighting change at the current model. The most defensible next mechanism question is which background contributions oppose already preselected adverse controls, and whether a narrowly defined change improves those directions while preserving the complete-foreground and background balance. Such an extension should predeclare its partitions and resource budget and keep the present evidence as its baseline.

A feature or representation change remains conditional on evidence that harmful shared-parameter interactions persist beyond these two familiar batches. The present calculation does not justify immediately changing the architecture or launching another 200-epoch experiment. Any later trained comparison should retain the physical visible-front annotation policy, report the same recognition outcomes and adverse cases, and distinguish actual optimizer-state measurements from these local classifier directions.

# R107 literature note: attributing a recorded AdamW update

Updated 2 December 2026, Asia/Hong_Kong.

## Question and evidence boundary

R107 uses the six saved, full-resolution R98 optimizer captures: updates 5, 40 and 80 in each of the two arms, covering all 18 saved probes. The [R100 return audit](../../research-r98-return-r100.md) establishes their provenance and previous verification. This follow-up performs saved-array arithmetic, with **no new model calls, backward calls or training updates**. It asks which terms contribute to the recorded classifier update; it does not test a new trained detector.

The returned R104 checkpoints contain stripped EMA weights without the historical optimizer state needed to reconstruct their late training updates. R98 observations must therefore remain R98 observations. They do not establish the mechanism behind the current R104 misses or attribute those misses to AdamW.

## What an under-target foreground score tells us

Quality Focal Loss (QFL) extends the classification target to continuous quality [1]. Its foreground exponent is 2 in both R98 arms. For a fixed, detached target $q$, probability $p=\sigma(z)$ and binary cross-entropy $B(p,q)$, write

$$L(p,q)=(p-q)^2B(p,q).$$

Our derivative of this expression is

$$\frac{\partial L}{\partial z}=(p-q)\left[(p-q)^2+2p(1-p)B(p,q)\right].$$

For interior probabilities away from the minimum, the bracket is positive. Thus $p<q$ means that this individual foreground term requests a higher logit under scalar gradient descent. This derivation assumes the target is held fixed; it does not differentiate through assignment or target construction.

The captured classifier's parameter gradient combines classification contributions from many predictions and accumulated batches. Its projection onto one probe's Jacobian can consequently have a different sign. The [pinned source review](independent-review.md) verifies that box, corner and one-to-many objectives do not directly supply this separate one-to-one classifier block's gradient. Shared clipping and later feature changes are distinct routes. Moreover, the project's pose-aware, assignment-normalized target is its own adaptation: the original QFL paper does not establish that this particular quality construction is optimal for embedding cassettes.

## The chosen arithmetic decomposition

AdamW combines the current gradient with inherited first and second moments, bias correction and adaptive scaling, while applying weight decay separately [2,3]. Let $g_t$ be the **recorded clipped accumulated gradient**, $m_{t-1}$ the recorded pre-update first moment, and $D_t$ the recorded second-moment denominator after bias correction, including epsilon. Use each parameter's recorded group settings and step count. For a parameter with a present gradient, the ideal arithmetic separates as

$$\Delta\theta_{\mathrm{current}}=-\frac{\eta_t(1-\beta_1)g_t}{(1-\beta_1^t)D_t},\qquad
\Delta\theta_{\mathrm{inherited}}=-\frac{\eta_t\beta_1m_{t-1}}{(1-\beta_1^t)D_t},\qquad
\Delta\theta_{\mathrm{decay}}=-\eta_t\lambda\theta_{t-1}.$$

All divisions by $D_t$ are elementwise. Parameters with absent gradients require the optimizer's skip semantics; an absent gradient is not a present zero gradient. The analysis must preserve this distinction and the actual per-group decay settings.

For saved pre-update probe Jacobian $J$, report $J^\top\Delta\theta$ for each term alongside $J^\top(\theta_{\mathrm{after}}-\theta_{\mathrm{before}})$. The latter uses the observed parameter movement. Report arithmetic/reconstruction residuals rather than claiming exact equality between ideal formulas and finite-precision native execution.

The single fixed counterfactual removes only the inherited first-moment numerator:

$$\Delta\theta_{\mathrm{cf}}=\Delta\theta_{\mathrm{current}}+\Delta\theta_{\mathrm{decay}}.$$

It keeps the recorded $D_t$, step count, learning rates, clipped gradient and decay unchanged. This is a conditional arithmetic attribution. **It is neither a whole optimizer reset nor fresh SGD**: inherited second-moment information remains in $D_t$, and the original bias-correction step is retained. It also does not simulate a trajectory whose moments evolved under a different policy. A favourable counterfactual projection is not evidence of improved trained recognition.

A common positive global-norm clipping factor cannot reverse the ordinary aggregate gradient direction or its nonzero projection onto a fixed Jacobian. Coordinate-dependent adaptive factors and inherited first moments can change a probe's projected response. Their contribution must be measured in these captures, not assumed from the optimizer's name.

## Projection, replay and recognition are different measurements

The captured classifier block is nonlinear. Its $J^\top\Delta\theta$ is a **first-order approximation**, including when $\Delta\theta$ is the actual parameter movement. The saved finite classifier replay is a separate observed quantity at held input features; its magnitude need not equal that projection. R107 does not perform a new finite replay for the counterfactual. The exact held-feature formula for a single linear layer must not be applied to this entire block.

Neither measurement includes a fresh full-model feature computation. Neither alone measures survival through score filtering, top-300 selection, suppression or reference matching. Comparisons between the two evolved R98 arms do not isolate a same-state effect of switching their background exponent. These bounded probes are selected augmented training targets, not identified causes of particular development misses.

## Conditional next measurement

If a robust sign or magnitude pattern survives this decomposition, the next question can be narrowed before spending training time. Evidence concentrated in the inherited numerator would motivate a same-state finite classifier contrast; a gap between projected and finite actual change would instead prioritize the nonlinear replay. Connecting either result to the current detector requires a newly captured, explicitly bounded R104-related continuation with its optimizer state retained. A fresh optimizer would make that a new trajectory, not historical replay. No such run is promised or performed here.

Any future observer must preserve model buffers, per-module modes, gradients, optimizer/scaler state and relevant random state around probes. PyTorch's `state_dict()` contains references through a shallow copy, so a restoration snapshot needs cloned tensors; mode and RNG state require separate handling [4]. A zero-update restoration check should establish observer passivity. The existing photographs remain development evidence, without an independent-capture performance claim.

## Primary sources

1. Li et al. (2020). *Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection*. NeurIPS. Equation 2 supplies the QFL precedent; the derivative above is our derivation. [Paper](https://proceedings.neurips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf).
2. Loshchilov and Hutter (2019). *Decoupled Weight Decay Regularization*. ICLR. Supports separating decay from the adaptive loss-gradient update, not a claim about cassette errors. [Paper](https://arxiv.org/abs/1711.05101).
3. PyTorch. *AdamW*, version 2.14 documentation. Specifies moment accumulation, bias correction, adaptive denominator and decoupled decay. Actual saved runtime/group settings and the independent verifier govern the numerical audit. [Documentation](https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html).
4. PyTorch. *Module*, version 2.14 documentation. Specifies parameter/buffer state, shallow `state_dict()` references and training/evaluation mode behavior. Supports restoration requirements, not proof that the project observer is passive. [Documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Module.html).

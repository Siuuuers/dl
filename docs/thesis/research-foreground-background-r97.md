# R97: how background gradients can lower a positive logit

## Decision-relevant finding

The four frozen graphs demonstrate a local shared-classifier mechanism worth measuring before another loss comparison: increasing background pressure can lower an assigned positive's logit even while that positive's own foreground term asks for a higher logit. This does **not** establish that the background treatment caused the seven R95 development losses or harmed training overall.

The probe used the two exact saved R93 training batches at both verified R95 final checkpoints. Six batch targets were selected before predictions, giving **12 target/checkpoint observations**, not 12 distinct fronts. Replacing background beta two with beta one lowered the ordinary gradient-descent logit direction in all 12 observations and changed its sign from upward to downward in four observations. Those four sign changes involve three distinct saved target identities; one target changes sign at both checkpoints.

The aggregate foreground result is an essential qualification: **the foreground gradient has a positive dot product with the complete gradient in all eight graph/objective comparisons**. Ordinary infinitesimal descent therefore decreases the aggregate foreground loss to first order in these graphs. Some selected logits can move downward while the aggregate foreground objective improves. Negative foreground/background cosine alone is not evidence of a harmful training update.

Results and execution are recorded in [summary.json](evidence/foreground-background-r97/summary.json), [gradient-summary.csv](evidence/foreground-background-r97/gradient-summary.csv), [selected-target-directions.csv](evidence/foreground-background-r97/selected-target-directions.csv) and the [independent arithmetic verification](evidence/foreground-background-r97/arithmetic-verification.json). This diagnostic remains outside the lean report and changes no training loss, selected model or inference setting.

## Fixed inputs and execution

The saved batches come from [PR166](https://github.com/Siuuuers/dl/pull/166), immutable return `490c29a9d42ca915126baa658d0a6ad9d31ce625`. Their consumed image tensors are FP32 with shape `[4, 3, 736, 1280]`. The original native loader selection was made before predictions; this probe reuses its exact saved tensors and does not traverse a new loader epoch.

| Saved batch | Image IDs in batch order | Retained targets | One-known-corner targets |
|---|---|---:|---:|
| Mixed | `new_000018`, `old_000065`, `new_000101`, `new_000144` | 95, distributed 34/8/53/0 | 14 |
| Nonempty | `new_000030`, `old_000010`, `new_000069`, `new_000129` | 103, distributed 29/9/15/50 | 10 |

The two snapshots are the final native EMA checkpoints from [PR172](https://github.com/Siuuuers/dl/pull/172), return `df1b8f5578b1ea421815753ce8c5099a19feb0a3`: its QFL control and its background-exponent-one candidate. Each checkpoint is examined on both batches, giving exactly four native TRAIN-mode forwards. The graphs are current checkpoint-conditioned measurements, not historical gradients from the training run.

The protocol was written before the first forward. No preflight forward was used. The graph times were 22.03, 10.83, 10.09 and 9.41 seconds. Sequential execution fitted the available CPU memory; workspace-level observations during computation showed about 6.3–6.6 GiB used and 3.2–3.4 GiB available. These are system memory observations, not a measured process peak.

Execution used four forwards, sixteen parameter-component gradient calls, eight direct-logit gradient calls and twelve selected-logit parameter-Jacobian calls. There were **zero optimizer updates, zero EMA updates and zero new recognition evaluations**. Native BatchNorm was active temporarily; 378 registered buffers changed in each graph. Parameters, persistent and nonpersistent buffers, module modes, gradient flags and Python/NumPy/Torch RNG were restored and checked exactly after all requested derivatives. Parameter `.grad` fields remained empty because the driver used `autograd.grad`.

## What was differentiated

Within each graph, the native assigner runs once per head. Its actual foreground mask, owners and detached continuous quality targets are held fixed while comparing the two objective formulas. Foreground means the native mask, including any assigned foreground with a zero quality target. No such zero-target foreground happened to occur in these four graphs; the route still uses mask membership, not `q > 0`, for the loss partition.

Write $B(p,q)$ for native binary cross-entropy and $p=\sigma(z)$. The weighted one-to-one classification components are

\[
L_{\mathrm{FG}}=s\sum_{i\in\mathrm{FG}}(p_i-q_i)^2B(p_i,q_i),\qquad
L_{\mathrm{BG},\gamma}=s\sum_{i\in\mathrm{BG}}p_i^\gamma B(p_i,0),
\]

with

\[
s=\frac{0.9\times 0.5\times4}{\max(\sum_iq_i,1)}.
\]

The factors retain the final native one-to-one branch weight, classification gain and batch-size multiplier. The target-score sum is the original unweighted native sum. The other branch keeps weight 0.1. No assignment, target, gain, class weight, geometry term or branch schedule changes between beta-two and beta-one calculations in the same graph.

The fourth component, $L_U$, contains the complete unchanged one-to-many objective and all one-to-one box, pose, visibility and RLE terms. The two complete gradients are reconstructed from actual component derivatives:

\[
g_2=g_U+g_{\mathrm{FG}}+g_{\mathrm{BG},2},\qquad
g_1=g_U+g_{\mathrm{FG}}+g_{\mathrm{BG},1}.
\]

The native scalar decomposition is checked before differentiating. Every component is differentiated with respect to every model parameter. The resulting per-parameter Gram matrices support full-gradient norms and dot products. The complete classifier gradient vectors and selected logit Jacobians are also saved, allowing their dot products to be recomputed independently.

| Snapshot / batch | Native target-score sum and normalizer | Weighted one-to-one class scale |
|---|---:|---:|
| Control / mixed | 87.95993041992188 | 0.020463863387703896 |
| Control / nonempty | 94.8046646118164 | 0.018986405804753304 |
| Candidate / mixed | 87.938232421875 | 0.02046891301870346 |
| Candidate / nonempty | 94.75117492675781 | 0.018997125327587128 |

Both mixed graphs have 95 one-to-one foreground and 77,185 background anchors; both nonempty graphs have 103 foreground and 77,177 background anchors. The native one-to-one feature tensors are detached. Actual autograd connectivity confirms that all three one-to-one foreground/background classification components have **no direct backbone gradient**. Their effects are measured in `model.23.one2one_cv3.*`, the 42 classifier parameter tensors shared across spatial predictions in their respective layers. The unchanged component's gradient on this classifier block is zero in all four graphs.

## Aggregate gradients: conflict depends on the checkpoint

All quantities below include the native weighting and normalization. Norms are Euclidean parameter-gradient norms. The dot products therefore retain their magnitude as well as their angle; they are not normalized similarity scores.

| Snapshot / batch | FG norm | BG beta2 norm | BG beta1 norm | FG·BG beta2 | FG·BG beta1 | Cosine beta2 | Cosine beta1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control / mixed | 7.289587 | 9.432958 | 13.898014 | 6.744664 | 6.202740 | 0.098087 | 0.061225 |
| Control / nonempty | 13.259370 | 4.302684 | 8.633979 | 40.048927 | 78.221835 | 0.701986 | 0.683273 |
| Candidate / mixed | 5.257542 | 5.446263 | 8.077670 | −6.671744 | −11.774592 | −0.233001 | −0.277253 |
| Candidate / nonempty | 2.251302 | 6.082483 | 9.088583 | −0.457471 | −0.695487 | −0.033408 | −0.033991 |

There is aggregate foreground/background opposition at the candidate checkpoint, but not at the control checkpoint. This does not mean that changing the loss is necessarily harmful. The complete direction includes the foreground gradient itself:

| Snapshot / batch | FG·complete beta2 | FG·complete beta1 | FG/complete cosine beta2 | FG/complete cosine beta1 |
|---|---:|---:|---:|---:|
| Control / mixed | 59.882739 | 59.340816 | 0.658541 | 0.506120 |
| Control / nonempty | 215.859819 | 254.032727 | 0.982742 | 0.949896 |
| Candidate / mixed | 20.970008 | 15.867160 | 0.601571 | 0.362427 |
| Candidate / nonempty | 4.610891 | 4.372875 | 0.319276 | 0.209112 |

For ordinary infinitesimal descent in direction $-g$, the foreground-loss directional derivative is $-g_{\mathrm{FG}}^Tg$. It is negative in every row and for both objectives. The beta-one change reduces this aggregate foreground descent magnitude in three graphs and increases it in the control/nonempty graph. A blanket claim that the changed background term opposes all foreground learning would contradict these measurements.

### Full-gradient norms and prospective clipping

| Snapshot / batch | Full beta2 norm | Full beta1 norm | Full-gradient cosine | Beta2 clip factor | Beta1 clip factor |
|---|---:|---:|---:|---:|---:|
| Control / mixed | 32.178165 | 33.742030 | 0.990696 | 0.3107697283 | 0.2963662759 |
| Control / nonempty | 32.766271 | 34.727609 | 0.993300 | 0.3051918787 | 0.2879553213 |
| Candidate / mixed | 29.239366 | 29.670217 | 0.995292 | 0.3420046710 | 0.3370383029 |
| Candidate / nonempty | 30.221849 | 30.959487 | 0.995180 | 0.3308864282 | 0.3230027538 |

Each factor is the prospective single-batch value $\min(1,10/(\|g\|+10^{-6}))$, after verifying the installed Torch helper's epsilon. No clipping was applied. These are not the norms of accumulated historical training gradients. Global clipping could rescale unchanged backbone gradients even though the new one-to-one term has no direct backbone route; the actual accumulated norm and AdamW state would be needed to determine an optimizer step.

## Six fixed targets, twelve checkpoint observations

Preselection takes one-known-corner targets in round-robin order across batch images, preserving saved target-row order and stopping at three. The rule chose mixed rows `[0,45,13]` and nonempty rows `[6,42,7]` before any prediction. At each checkpoint, the selected target's actual native foreground anchor with positive quality is used; there is no replacement based on the measured sign. All six targets have such an anchor at both checkpoints.

The identifiers below refer to **saved augmented batch rows**, all zero-based. The return does not retain a mapping to the pre-augmentation annotation row, so these are not asserted to be original photograph `R` numbers.

| Saved target | Image ID | Retained target row within image | Current positive anchor at both checkpoints |
|---|---|---:|---:|
| Mixed / 0 | `new_000018` | 0 | 17114 |
| Mixed / 45 | `new_000101` | 3 | 82 |
| Mixed / 13 | `new_000018` | 13 | 17571 |
| Nonempty / 6 | `new_000030` | 6 | 17170 |
| Nonempty / 42 | `new_000069` | 4 | 16916 |
| Nonempty / 7 | `new_000030` | 7 | 17331 |

For each selected logit, the measured ordinary direction is $D_\gamma=\nabla_\theta z_i^T(-g_\gamma)$. A positive value means a locally upward logit direction and a negative value a downward one. The convention uses a unit learning-rate multiplier solely to express a directional derivative; these large values are **not predicted finite logit changes**. The actual training learning rate, accumulated gradients, AdamW moments and weight decay are not reproduced here.

| Snapshot | Saved target | p | q | Own FG ∂L/∂z | D beta2 | D beta1 |
|---|---|---:|---:|---:|---:|---:|
| Control | Mixed / 0 | 0.852919 | 0.930968 | −0.0001221051 | −35.813244 | −82.092520 |
| Control | Mixed / 45 | 0.230455 | 0.708443 | −0.0061071813 | **9.683391** | **−44.760664** |
| Control | Mixed / 13 | 0.813459 | 0.929396 | −0.0002554132 | −58.792252 | −101.811011 |
| Control | Nonempty / 6 | 0.855036 | 0.956719 | −0.0001316760 | −9.966534 | −42.256839 |
| Control | Nonempty / 42 | 0.880009 | 0.937562 | −0.0000618256 | **21.285752** | **−2.985418** |
| Control | Nonempty / 7 | 0.839394 | 0.939520 | −0.0001600595 | −82.829914 | −130.963963 |
| Candidate | Mixed / 0 | 0.860667 | 0.929782 | −0.0001010514 | −4.924482 | −46.382686 |
| Candidate | Mixed / 45 | 0.159791 | 0.713891 | −0.0076210336 | 47.186912 | 21.616023 |
| Candidate | Mixed / 13 | 0.831014 | 0.928069 | −0.0001859236 | **0.820307** | **−41.522074** |
| Candidate | Nonempty / 6 | 0.858240 | 0.956920 | −0.0001233744 | 23.446904 | 3.736743 |
| Candidate | Nonempty / 42 | 0.888371 | 0.937364 | −0.0000480669 | **12.019925** | **−7.200358** |
| Candidate | Nonempty / 7 | 0.850529 | 0.939379 | −0.0001280397 | −71.714116 | −136.855877 |

All twelve observations have $p<q$ and a negative direct foreground derivative. Their own scalar foreground terms therefore favor increasing their logits. Nevertheless, their parameters are shared with other foreground and background predictions. For the control/mixed target 45, the foreground component contributes +51.412129 to the logit direction. Background beta two contributes −41.728739, yielding +9.683391; beta one contributes −96.172793, yielding −44.760664. This supplies a concrete local mechanism while holding that graph's assignment and quality target fixed.

For another observation, control/nonempty target 7, the combined foreground component already points downward for that target even though its own foreground term points upward. Thus interference among foreground predictions also matters. The aggregate foreground sum and a particular foreground logit answer different questions.

## Research connection and next decision

[Yu et al., *Gradient Surgery for Multi-Task Learning*, NeurIPS 2020, §2.2](https://arxiv.org/pdf/2001.06782) motivates examining gradient direction together with magnitude and curvature. The paper explicitly distinguishes conflicting directions from detrimental optimization; conflict alone is insufficient. Our foreground/background partitions are parts of a detector objective, and this four-graph probe is not a test of the paper's multi-task setting or of PCGrad. Curvature was not measured, and no gradient projection was implemented. A blanket projection of aggregate foreground/background conflicts is not justified here: both control graphs have positive aggregate foreground/background cosines, yet each still contains an individual upward-to-downward sign change. Aggregate PCGrad-style conflict detection would not identify those particular observations.

The next concrete decision is to prepare an observer for the **actual accumulated optimizer direction before scheduling another loss-training comparison**. It should preserve consumed tensors, assignment identities, accumulation position, clipping and AdamW state so that an effective parameter-step direction can be compared with the foreground and selected-logit Jacobians. The current return lacks those historical optimizer states. A proposed observer should be checked with a bounded replay before any gradient-projection or further background-weighting method is promoted.

This finding gives a reason to investigate shared classifier updates; it does not justify a backbone change, a new loss choice or a claim that all downward positive-logit directions are bad. Only two selected batches and final EMA snapshots were examined. The targets are training-batch examples, not the seven newly lost development fronts. An inference miss, an aggregate foreground-loss change and an individual logit's local derivative must remain separate outcomes.

## Evidence and reproduction

The [driver](../../scripts/probe_foreground_background_r97.py) verifies the R93 two-part archive and all 260 inventoried members, both complete R95 checkpoints, and the union of the R92 100-file and R95 111-file source closures: 114 distinct unchanged source files. It checks exact consumed tensor hashes and the shared 142-photo supervision lineage. Installed native source hashes are also checked. The current CPU Torch runtime differs from the original L4 runtime; no exact GPU replay is claimed.

[The NumPy verifier](evidence/foreground-background-r97/verify_arithmetic.py) independently reconstructs classifier Gram matrices and selected-Jacobian dot products from saved vectors, recomputes complete-gradient arithmetic and prospective clip factors, and checks the direct-logit derivatives against analytic formulas. The largest absolute analytic discrepancy is approximately $1.53\times10^{-9}$. This verification uses zero additional model forwards or backwards. A separate [independent root review](evidence/foreground-background-r97/independent-root-review.json) also rederived all four saved classifier Gram matrices and twelve Jacobian dot products, checked the eight positive foreground/complete dot products, backbone disconnection, zero direct foreground delta and state hashes, and passed without another model call. Full parameter-component vectors outside the classifier block are not retained; their norms are supported by the saved per-parameter Gram matrices and the executed driver, rather than a second independent parameter-backward run.

| Artifact | SHA-256 |
|---|---|
| Executed driver | `53e54a2ee11e1ad6c93fb4e336ef8d3d4d6543c4a9d23bcdcd5c57807fb43aab` |
| Prespecified protocol | `445f7c34ea212fa8cc78c7b4b73ffb7dbe62f741126923a3d2b4aa7043619a9d` |
| Native summary | `6632a6ba641e1fc212d5ca60b0e4862dde69089153c74a7b110b9fe7f29dd99c` |
| Native validation receipt | `56f225441eea63cefbdfceb96b5ac89909cf22fe16f91903362eb966cf460a63` |
| Arithmetic verification | `0a26cd184964b0afc163d179bd28a43e069b09b0481d7925b9667bfad817992b` |
| Control / mixed raw arrays | `371e32610ade7b3743aa83fc997eb1f2dc155a16d2d00a287c9b41d852dd9e46` |
| Control / nonempty raw arrays | `816f526808c0270d43e93495ff2c0c46683261e951ee97526a84ad071ab201c1` |
| Candidate / mixed raw arrays | `0f5bd1c6e5aeb55867ed9fbb0bc48c13094d80a0c655b14ffec7a93766045878` |
| Candidate / nonempty raw arrays | `3364973520e84e22e7ba66e386e3dc41bafd3ab03dced70fe9f6f6324795763b` |

The [evidence README](evidence/foreground-background-r97/README.md) gives commands and file roles. No additional graphs should be silently appended to this completed four-graph protocol.

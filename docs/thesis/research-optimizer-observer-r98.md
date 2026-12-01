# Actual optimizer updates and partial-front classification

**Status update, 1 December 2026 (R100):** the full-resolution resource trial, both 30-epoch arms and evaluation completed in [PR #175](https://github.com/Siuuuers/dl/pull/175). Read the [audited return and interpretation](research-r98-return-r100.md) for the completed findings. The notebook is now optional reproduction. The preparation record below is preserved unchanged.

## Question and scope

The preceding paired result reduced duplicates and other extras but increased missed fronts from 21 to 28 at the fixed score gate. The frozen diagnostic then found adverse directions for some individual foreground logits even while aggregate foreground descent remained favourable. Those are different observations. The frozen result did not include accumulated gradients, native clipping, AdamW history or an actual parameter update. See [the returned-run audit](research-r95-return-r97.md) and [the frozen diagnostic](research-foreground-background-r97.md).

This follow-up asks whether the adverse direction remains in the **real classifier update**, and whether its first-order prediction agrees with a finite classifier evaluation on unchanged features. It prepares a fresh instrumented repeat of the existing two recipes. It does not introduce a new loss or establish improved recognition.

The returned final checkpoints contain stripped EMA weights rather than the raw training model and complete historical optimizer state. They cannot reconstruct the past update exactly. The fresh run therefore captures the needed tensors while each native update occurs.

## What is measured

The driver retains the original 142 training photographs, reviewed labels, initializer, seed 46 and native FP32 AdamW recipe. The reference uses QFL exponent 2. The candidate changes only actual one-to-one background assignments to exponent 1, preserving assigned foreground, including foreground with a zero quality target. Both arms retain their native assignment and geometry losses.

Lightweight boundary records cover all 80 actual updates in each arm. Raw classifier captures occur at updates 5, 40 and 80. Their last contributing global batch indices are 5, 430 and 1070. Update 5 uses batches 4–5, update 40 uses 415–430, and update 80 uses 1055–1070. The native final nine batches 1071–1079 receive no further optimizer update. The observer does not flush them.

For each selected window, at most three targets with fewer than two known corners are selected from annotations in the final contributing batch, before predictions. Selection cycles across batch images in annotation order. The native one-to-one owner supplies the anchor. An absent owner is recorded and is not replaced with a prediction-selected target. These selected training targets are not assumed to be the seven lost development fronts.

The original optimizer boundary performs unscaling, global norm-10 clipping, AdamW, scaler update, gradient clearing and EMA update. The observer records its actual clipping return and actual parameter change without repeating any of those operations. Enabled AMP is outside this fixed protocol and is rejected.

### Three distinct directions

Let the classifier parameters immediately before and after an update be $\theta_c^-$ and $\theta_c^+$, and let $J_c$ be a selected pre-update logit's Jacobian. The primary first-order quantity is

$$\Delta z_{\mathrm{linear}}=J_c^\top(\theta_c^+-\theta_c^-).$$

It uses the **observed parameter difference**, not an assumed SGD step. For context, the archive also records the Jacobian product with the negative accumulated gradient before and after clipping.

AdamW combines the current gradient with existing first and second moments, bias correction, live learning rates and separate weight decay. A current gradient direction alone therefore need not predict its parameter update. The independent verifier reconstructs these terms from the saved state using predeclared FP32 error bounds. It distinguishes an absent gradient from a present zero gradient, and zero parameter movement from a skipped optimizer invocation. See [PyTorch AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) and [Loshchilov and Hutter, ICLR 2019](https://arxiv.org/abs/1711.05101).

The finite comparison evaluates the updated classifier on the complete cached pre-update features and reads the same frozen anchor. It measures the classifier's nonlinear change at fixed features. It does not include changes in backbone features on a later full-model forward.

This distinction matters because the native one-to-one path detaches the incoming feature tensors during training. Detachment blocks that branch's training gradients from reaching the shared features. It does not keep the shared feature extractor unchanged when the other head trains.

### Preserving the training process

Selected-logit Jacobians reuse the existing training graph before native backward. They do not populate parameter gradients. The driver checks existing gradients, buffers and random state around those derivative calls.

The finite probe runs only the three classifier scale branches, with the complete batch and spatial extent. It preserves their original TRAIN modes. Before the probe it restores the classifier's original pre-forward buffers, and afterwards it restores the live post-update buffers and random state. Exact before/after state hashes cover parameters, all buffers, modes, gradient flags, gradients, optimizer, scaler and EMA. BatchNorm uses batch statistics during training and keeps running estimates for evaluation, so changing mode or cropping the cached feature batch would change the question being measured. See [PyTorch BatchNorm2d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm2d.html).

The full feature arrays, original classifier buffers, pre/post parameters and moments, accumulated gradients, selected Jacobians and finite logits are retained. The NumPy-only audit independently checks their arithmetic, identities and hashes. It does not execute a model or independently rerun the recorded restoration check. Classifier-only arrays cannot reconstruct the full model's gradient norm; the audit labels that part as scalar consistency checking.

## How the result will guide the next change

1. If the actual classifier projection and finite change both lower an under-target foreground logit, the adverse direction survives the real optimizer boundary for that sampled target. A subsequent same-state gradient contrast can then test which loss component is responsible.
2. If the ordinary negative-gradient direction is adverse but the actual update is favourable, optimizer history and scaling change the interpretation of the frozen diagnostic. The ordinary gradient result alone would not justify modifying the loss.
3. If the linear projection and finite classifier change disagree, the local linear approximation is insufficient at that update. The finite observation becomes the more relevant fixed-feature measurement.

These outcomes can vary between targets and capture times. At most nine selected targets per arm are observed, so this is a bounded mechanism diagnostic. Two evolving training trajectories do not provide a same-parameter, same-moment causal contrast for an individual update. No outcome by itself establishes why all seven development detections were lost.

## Verification and delivery

The final published-source CPU guard **passed**. For each loss variant, observation off/on gave identical losses, consumed tensors, initial parameters, final parameters and buffers, optimizer state, scaler state, EMA, gradients and random state. Both selected update-5 captures passed independent arithmetic checks for all 42 classifier tensors and all three selected targets. The CPU runtime was Torch 2.15.0+cpu with Ultralytics 8.4.182. This does not establish fused-CUDA equivalence.

The four accepted runs used 24 training forwards and 20 optimizer updates. Native model construction also performed four stride-initialization forwards and 16 FLOP-profile proxy forwards, giving 44 head-reaching model passes in total. The diagnostic added six existing-graph Jacobian calls and six classifier-scale forwards. These counts are separate from the preserved first attempt, which consumed 12 training batches and 10 updates before the checker rejected its operation-order mismatch. The first attempt's reference raw capture is byte-identical to the accepted reference raw capture.

### A bounded observation from the guard

All six first-order and finite classifier changes agreed in sign. One of the three preselected partial targets, in training image `new_000038`, decreased in both variants. Its fixed-feature finite logit change was approximately -0.00237 in each arm, even though its native quality target exceeded its predicted probability and its own foreground derivative favoured increasing the logit. The other two sampled targets increased.

For this target the **ordinary accumulated-gradient direction was also upward**. In the reference, the Jacobian product with the negative clipped gradient was +0.03095, while the product with the actual AdamW parameter change was -0.002374 and the measured finite change was -0.002369. Their magnitudes use different step scalings, so this is a sign comparison. It directly demonstrates that the ordinary-gradient interpretation can change at the real optimizer boundary. This observation does not isolate momentum from adaptive scaling or weight decay.

This demonstrates why an individual target's preferred direction need not equal the complete accumulated classifier update. It does **not** attribute the decrease to exponent-one background weighting: the decrease occurred in the reference too. It is an early, reduced-resolution training observation, not a development detection result, a conclusion about all partial fronts or evidence explaining the seven later losses. The prepared full-size captures test the question at the declared early, middle and final update windows.

The source-bound notebook has four code cells. It verifies the source and inputs, runs a reduced-resolution CPU passivity guard, runs a separate full-resolution GPU resource trial followed by the fresh paired training, then evaluates and packages the results. Both completed arms must retain identical consumed image/target tensor hashes and all expected native update boundaries.

The CPU guard compares observation off/on separately for each loss variant. Each disposable run uses six native batches and five optimizer updates at input setting 320, while keeping the planned 30-epoch warmup schedule. The full-resolution trial is separate and starts from a fresh initializer. Its six batches exercise the first retained optimizer capture before committing to the two full runs.

All completed-run backups include every nested observation file. The return archive bounds evidence and model wrappers to 20 MiB each and verifies the reconstructed hashes. Source changes, incompatible runtimes, partial runs and inconsistent backups are preserved and rejected.

The immutable source is `c8046572228878e283380a2a0467898769ea1cf9`. The run notebook was generated after source publication, and its complete first code cell passed with a documented local Drive stub and real Git fetch/hash checks. All 118 Python dependency hashes matched the driver. All four cells compiled. The stub does not test an actual Colab login or Drive mount. Full-size CUDA feasibility remains a separate gate.

### Arithmetic correction preserved

An initial native prefix exposed one FP32 rounding error in the independent checker. PyTorch's Python scalar division by a Tensor performs reciprocal followed by multiplication. Direct NumPy division differed by one FP32 unit for the recorded norm. The checker now matches the native operation order exactly. Its tolerance dictionary was not relaxed. The original failed receipt and source are preserved, and the corrected published source passed a separate complete passivity check. The [correction receipt](evidence/optimizer-observer-r98/verifier-clip-order-regression.json) binds the inspected source and exact regression.

The full-size resource trial, paired 30-epoch training and endpoint evaluation have **not run**. Their runtime resource feasibility and detection outcomes remain unknown. See the [evidence index](evidence/optimizer-observer-r98/README.md) and [prepared notebook](../../notebooks/baomai_optimizer_observer_r98.ipynb).

No report or application default is changed by this diagnostic. The final endpoint comparison remains the existing development evaluation of misses, duplicates and other extras, with corner precision secondary. The current main thesis candidate and compact report remain as recorded in PR173.

# R139 continuation and update-budget review

28 December 2026, Asia/Hong_Kong. Independent source and archived-data review; no model inference, optimizer update or fresh-process resume was executed for this review.

## Decision

**Complete the existing fixed full comparison in a continuing compatible GPU session. Exact-resume engineering is optional interruption protection, not an additional prerequisite for an uninterrupted run.** The current notebook already exposes the full-training checkbox after the declared CPU/GPU gates. If the original runtime is gone, recreate the pinned environment, repeat the existing gates and start the measured arms fresh. A restart from native EMA weights must not be called exact continuation.

PR217 contains four successful one-pass pilot receipts, not two completed 200-pass arms or a new recognition result. Its checkpoint backups are useful evidence, but the released runner deliberately does not implement partial-state restoration. The PR217 README's advice about validating a long *resumable* experiment applies if that capability is chosen; it does not supersede the already executable fresh-arm experiment. The thesis requirements explicitly permit enabling full training after the gates without another approval round. [1–4]

This is the smallest informative next step: hold architecture, QFL, inference policy, initializer and the existing equal-budget data treatment fixed, then measure its final misses, total extras and corner tradeoffs. Adding another treatment before this result would leave the current hypothesis unanswered. No further notebook or recovery implementation is required merely to start the already declared fresh-arm comparison. [1–3]

## What the pilot establishes

Each CPU/GPU arm consumed 142 images in 36 native minibatches, executed 13 optimizer updates, and completed native validation and checkpoint saving. Both GPU arms used size 1280 and batch four. The recorded GPU was a Tesla T4. These are engineering and coverage results; final recognition evaluation remains absent. The ZIP does not include the model checkpoints or original images. [4–5]

The current main thesis and R53 guide headers still describe the GPU gate as pending. They should now record the returned GPU execution, while retaining the separate limits on full training, recognition measurement and restoration. This is a documentation status correction, not a new experimental treatment. [1,6]

## Independent accumulation calculation

I recomputed all update indices from the pinned native loop rather than trusting the declared total. For zero-based global minibatch index \(n\), nominal batch size 64 and physical batch size four give:

\[
a(n)=
\begin{cases}
\max\{1,\operatorname{round}(1+15n/108)\},&n<108,\\
16,&n\ge108.
\end{cases}
\]

With previous update index \(\ell=-1\), update whenever \(n-\ell\ge a(n)\), then set \(\ell=n\). The exact rational calculation matches every one of the 463 declared update indices and the 13 indices in all four returned pilot receipts. [5,7–8]

| Portion | Update indices or count |
| --- | --- |
| Pass 1, batches 0–35 | 0, 1, 2, 3, 5, 7, 9, 12, 15, 19, 23, 28, 34 |
| Pass 2, batches 36–71 | 41, 49, 58, 68 |
| Pass 3, batches 72–107 | 80, 94 |
| Whole arm | 7,200 minibatches; 463 updates |
| Final update | 7,198 |
| Terminal batch without a later scheduled update | 7,199, containing two old images |

**The pinned native trainer does not zero gradients at ordinary epoch boundaries.** It initializes `last_opt_step = -1` and zeroes gradients before entering its epoch loop. Normal zeroing then occurs after optimizer updates; exceptional OOM/NaN restart paths also clear gradients. Consequently, in an uninterrupted ordinary run, gradients from batch 35 remain pending until the update at batch 41. The possibility of an epoch-end reset was checked and rejected by the exact source; it is not a project defect. [7]

Across the complete frozen slot schedule, all 200 presentations of the new `frame_0127` lie in a window ending in an optimizer update. Its final presentation is at zero-based slot 139, batch 7,198, exactly the last update. The only terminal tail is batch 7,199, whose two identities are `new_000067` and `new_000142` in both roles. [5,8]

These are planned schedule properties, not evidence that the unexecuted full run retains every object or gives every image a nonzero net gradient. Tail images still undergo forward/backward computation and can affect live normalization buffers, random-state consumption and logging; they should not be called wholly unused. Their pending parameter gradients have no subsequent scheduled optimizer update. The chosen final EMA is updated at optimizer steps. Flushing that final tail would change the frozen treatment/budget and is not proposed here. [7–8]

## What native checkpoints preserve

The exact 8.4.182 checkpoint writer stores `model: None` and an FP16 copy of EMA, plus optimizer state, scaler, epoch, EMA update count, training args, monitoring values and stopping metadata. It does not separately preserve the live FP32 training model, parameter `.grad`, the loop-local `last_opt_step`, or global/private augmentation RNG states. Its EMA snapshot strips the criterion. Native resume reconstructs some state, including the standard end-to-end loss schedule, but no end-to-end exact restoration of this custom R139 training stream has been implemented or tested. [3,7,9]

The optimizer conversion helper deserves precision: **it preserves `step`, `exp_avg`, `exp_avg_sq` and `square_avg` as FP32.** It is incorrect to claim that all AdamW moment tensors are converted to FP16. The missing live model, pending gradients and cursor already establish that the checkpoint alone is insufficient for exact uninterrupted continuation. [9]

For example, after the first pilot pass, a fresh native training process zeroes gradients and resets its local update cursor to -1. With global batch 36 and accumulation six, that reset would make an update eligible immediately, rather than at the uninterrupted schedule's next update 41. This is a source-level counterexample to generic exact-resume equivalence, not a claim that the current runner supports such a resume. [7–8]

An exact continuation feature would need a separately tested state contract, including live FP32 parameters/buffers, pending gradients and update cursor, optimizer/scaler/scheduler, EMA, loss schedule, all RNG streams, sampler/augmentation positions and committed trace position. That is worthwhile only if interruption tolerance is actually required. It is not a recognition algorithm and must not displace the already executable comparison. [3,7–9]

## Timing interpretation

The archived GPU runner elapsed times are 56.869863696 seconds for the reference and 56.080161159 seconds for the candidate. The printed pair estimate is exactly:

\[
\frac{200(56.869863696+56.080161159)}{3600}
=6.275001381\ \mathrm{hours}.
\]

Native CSV cumulative `time` values for the same first passes are 45.1401 and 44.4784 seconds. They measure a different interval: the runner starts timing before native trainer construction, and its end includes the pilot save/backup and receipt work. Native CSV time is written before the current epoch's checkpoint save/backup and omits some setup. Neither interval is a pure steady-state minibatch duration. [3,5,7–8]

Naively repeating the first pass implies 2,600 optimizer updates per arm, while the full arm has 463. Thus repeated setup and first-pass update work overrepresent those components. However, the actual run still performs all 7,200 forward/backward batches and 200 native validations/backups. Scaling the entire runtime by the update-count ratio would be wrong. [3,7–8]

A useful accounting model is:

\[
T_r\approx S_r+7200F_r+463U_r+200V_r+200B_r+E_r,
\]

where setup, batch forward/backward, optimizer update, validation, backup and remaining work have different costs. One first-pass observation does not identify those components. Final fixed evaluation, trace verification and packaging also add work. **The archive does not justify a precise shorter runtime or a guaranteed upper/lower bound.** Retain 6.275 hours as a rough planning extrapolation. Once full training runs past warmup, recent native CSV time differences can support a better empirical ETA without changing the experiment. [3,5,7–8]

## Actual blockers and one next action

The archive cannot answer whether the new data reduced misses/extras, and this review cannot perform the GPU run from pilot-only artifacts. A compatible GPU runtime and the original data/initializer access used by the existing notebook are needed. No newly discovered mathematical schedule defect blocks an uninterrupted full run. A future interruption remains an operational risk, and exact continuation remains unsupported. [3–5]

**Next action:** run the existing notebook's fixed full reference/candidate comparison, starting fresh after its existing gates, then return the complete package with final checkpoints, consumed traces and fixed evaluation. Preserve failed/partial evidence if interrupted. Keep all source identities and fixed operating points unchanged. [1–3]

## Sources and reproduction

1. [Current requirements, R139 section](https://github.com/Siuuuers/dl/blob/edef061fcf7ef9a8d7b877f108898872a0e4f46e/docs/thesis/requirements.md).
2. [R139 research note](https://github.com/Siuuuers/dl/blob/edef061fcf7ef9a8d7b877f108898872a0e4f46e/docs/thesis/research-training-real-r139.md).
3. [Pinned executed runner](https://github.com/Siuuuers/dl/blob/ecac5cb40ffa6524807f665dabad4ed68c555c91/scripts/run_training_real_r139.py), especially `budget_for`, `EpochBackup`, `run`, its `Trainer` callbacks and GPU estimate generation.
4. [PR217 returned-results README](https://github.com/Siuuuers/dl/blob/edef061fcf7ef9a8d7b877f108898872a0e4f46e/docs/thesis/evidence/training-real-r139/colab-results/README.md).
5. Returned ZIP at `docs/thesis/evidence/training-real-r139/colab-results/baomai-training-real-r139-diagnostics.zip`, SHA256 `158ac09f978e5dd7c512821fc85c9454d8af2ca457e48c76e6b7b114dc448076`. The audit reads its four receipts, declared protocol, complete slot schedule and native CSVs.
6. [Current thesis](https://github.com/Siuuuers/dl/blob/edef061fcf7ef9a8d7b877f108898872a0e4f46e/docs/thesis.md) and the current R53 inference, size/visibility, camera and literature guides.
7. Exact official Ultralytics 8.4.182 `trainer.py`, SHA256 `7016131a47b61a8b9b9ea51ef5a9e59b0fb896a328eed4901c89ac7a83169655`. Relevant methods: `_do_train`, `optimizer_step`, `save_model`, `resume_training`.
8. Independent calculation: `review_schedule.py`; executed output: `schedule-continuation-review.json`. It performs zero model forwards and zero optimizer updates, authenticates source/archive hashes, matches all update indices and records every new-image presentation's next update.
9. Exact official wheel `torch_utils.py`, SHA256 `274357cc6841205d1eb5a6016ff81bfd2ec961c53d1f689380bd0222ec3b1c33`, method `convert_optimizer_state_dict_to_fp16`; R139 `quality_focal_r61.py`, method `make_criterion`.

The official wheel URL and authenticated SHA256 are recorded in `native-source-provenance.json`. The saved wheel is `ultralytics-8.4.182-py3-none-any.whl`, SHA256 `11b90b26fa30f878807b0b8c4ed1870eb3c54e7e876a17a936bd92065a7e743b`. Extracted `augment.py` and `loss.py` are available for the separate target-retention audit.

```bash
python -B docs/thesis/evidence/training-real-r139/colab-results/review_schedule.py \
  --root . \
  --native-dir /path/to/extracted/native/sources \
  --output /tmp/schedule-continuation-review.json
```

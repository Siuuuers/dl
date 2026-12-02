# Returned training budget and native-curve audit

Completed 2 December 2026, Asia/Hong_Kong. **Both returned arms satisfy the declared 200-epoch record: 7200 batches, 28400 image presentations and 463 optimizer updates each.** Their complete consumed-input traces agree exactly. The recorded completed-arm durations total about **3 hours 39 minutes**, excluding setup and earlier failed attempts. This audit runs no model and performs no training update.

## What was independently checked

The reusable [audit helper](training-audit.py) reads the reconstructed PR181 return and the two reconstructed final model files. The [machine-readable result](training-audit.json) binds executable source `007cecb6e3918b1a1299c31a647648915aa2f0e0` and driver SHA-256 `86132486c11682b0ccab22765c5e83bd00bb708fd6a7ba81f527266bb69beb34`.

- All 111 returned Python dependency hashes agree with the staging inventory. The known published driver hash also agrees. The prior-recipe module is additionally checked against its independently fetched published Git blob before its pure recipe function is used.
- All 162 label files per arm are rehashed and counted, giving 324 stored copies. Each arm has 142 training photographs, 3999 fronts, 7259 known corners and 13 empty photographs. Its native validation set has 20 photographs, 664 fronts and 1227 known corners. The two staged image/label inventories are exactly equal.
- Each complete trace has 7200 consecutive batch records and 28400 image presentations. Every epoch contains all 142 training image identities exactly once, in 36 minibatches. Both traces have SHA-256 `53310504b4cf9250736c4be32da5e570f5d4ad40813ca86e6d0892250727c3c3`.
- The declared warmup and accumulation schedule independently yields the recorded 463 optimizer-step indices. The last update is at zero-based batch 7198. One trailing two-image minibatch is recorded without a further optimizer step, consistent with the native schedule. The audit does not add a flush or reinterpret 7200 batches as 7200 updates.
- Both CPU prefixes contain 2 batches and 2 updates per arm, and both GPU prefixes contain 4 batches and 4 updates per arm. Their paired consumed traces agree. Their exact receipt hashes match the gates stored in both complete training receipts.
- Both training CSVs contain epochs 1–200, finite numerical fields and increasing cumulative time. CSV hashes and the complete reconstructed final model hashes agree with the training receipts. The final progress files equal their receipts. Both constructors record fresh optimizer/scheduler state and distinct verified initial model states.

The image-byte and augmentation claim has a defined limit. This audit rechecks the actual returned label bytes, inventories and source-bound hash traces. It does not recreate the historical augmented image tensors or rerun the original loader. Original photographs are not included in the compact return. Matching recorded tensor hashes support paired inputs without constituting an independent replay of those tensor bytes.

## Recorded time and the recovered reference arm

| Arm | Complete-arm receipt | Final cumulative CSV time |
| --- | ---: | ---: |
| Supplied cassette start | 6342.70 s, or 105.71 min | 6319.64 s |
| Generic pose start | 6813.40 s, or 113.56 min | 6791.80 s |
| Sum of recorded complete-arm durations | 13156.10 s, or 219.27 min | 13111.44 s |

The receipt includes more of the arm's setup and completion work than the native CSV timer. These measurements should not be presented as the wall-clock length of the final Colab session. The returned reference log contains `Reusing verified completed reference`, while the candidate log records the full 200-epoch run and 463-update completion. The reference's original complete training log is not in this returned pack. Its verified model, receipt, CSV and consumed trace are present.

The full receipts have identical recorded software and GPU-class metadata: Tesla T4, Python 3.13.16, Torch 2.14.1+cu130, CUDA 13.0 and Ultralytics 8.4.182. This supports a matched recorded environment. It does not establish that both models were trained on the same physical GPU or during one VM session. Earlier interrupted candidates, download time, failed mounts and idle time are outside the completed-arm timers.

## What the native curves show

![Native supplied664 monitor curves for both returned training arms](training-curves.png)

**Figure R105.T1.** Raw epochs are faint, with a darker trailing ten-epoch mean. The right axis is logarithmic. These are the native supplied664 validation monitor, not the final R102 miss/duplicate/other-extra measures. The plot was visually inspected for readable labels, complete axes and unclipped annotations.

Selected native monitor values are shown below as percentages. These checkpoints were not retrospectively selected for the recognition comparison, which remains fixed at epoch 200.

| Epoch | Supplied box AP50 | Generic box AP50 | Supplied box AP50–95 | Generic box AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| 30 | 91.608% | 90.940% | 43.823% | 42.161% |
| 50 | 91.119% | 90.073% | 44.391% | 42.771% |
| 100 | 92.443% | 91.307% | 46.269% | 45.813% |
| 150 | 92.164% | 90.682% | 46.228% | 45.328% |
| 200 | 91.775% | 90.805% | 46.256% | 45.509% |

AP50 is already near its final value at epoch 30 in both arms, while the stricter box AP50–95 improves further along the recorded trajectory. Later native AP values fluctuate rather than increase monotonically. For example, the supplied arm's mean box AP50–95 is 46.2433% over epochs 181–190 and 46.2647% over 191–200. The corresponding generic means are 45.2965% and 44.9560%. These window comparisons describe the observed native monitor only. They do not certify convergence or establish a best stopping point.

The [supplied CSV](training-reference.csv), [generic CSV](training-candidate.csv) and JSON preserve every epoch, snapshots at 30/50/100/150/200, and six declared ten-epoch windows. Only final model checkpoints are returned. Earlier native AP or loss values cannot recover earlier R102 misses, duplicates, extra predictions or corner-success counts. Therefore the curves do not show that stopping at 30, 50 or 100 epochs would have preserved the final recognition result.

The live training QFL criterion and EMA/native validation are separate objective paths. Their classification-loss magnitudes are not directly compared as if they were the same loss on two interchangeable datasets. The pinned [native validator](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/engine/validator.py) selects `trainer.ema.ema` and evaluates `model.loss`. The pinned [native loss](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/loss.py) reports one-to-one loss items while combining both heads for its training objective. A logged classification-loss curve is consequently not a direct plot of the complete optimized objective or of final recognition errors.

## Why the historical improvement is not a 200-epoch-only effect

The earlier R95/R98 reference recipe and the new R104 recipe differ in four explicit settings:

| Setting | Earlier R95/R98 | R104 |
| --- | ---: | ---: |
| Epochs | 30 | 200 |
| Initial learning rate | 0.0001 | 0.001 |
| Initial bias warmup learning rate | 0.0001 | 0.001 |
| Intermediate save period | 10 | -1 |

The initial learning rate and bias warmup rate are both ten times larger. The native linear learning-rate decay and the native loss-head weighting schedule also extend over the declared epoch count. The native `E2ELoss.decay()` denominator is `hyp.epochs - 1`, so its weighting at a given early epoch differs between a 30-epoch and a 200-epoch plan. The epoch-30 state of this long run is not the endpoint of a separately decayed 30-epoch run.

The present paired initialization comparison remains controlled because both R104 arms share that recipe and recorded inputs. Comparing its supplied-start endpoint with an older supplied-start checkpoint changes the optimization recipe and historical runtime together. Such a comparison may be useful descriptively, but it cannot assign the difference solely to longer training.

## A lower-cost next step

First exploit the returned final predictions, dense arrays and complete models. Case classification and bounded output-policy replays can use this evidence without new training. The curve audit gives no reason to repeat the completed 200-epoch comparison.

If a later training question needs a new run, state its approximate measured cost before execution and declare a modest initial budget appropriate to that question. A future budget study should retain a few planned checkpoints and evaluate the same recognition outcomes at those milestones. Such a study could measure the trade-off between extra training and cassette recognition directly. Merely shortening the present schedule after seeing its results would define a new schedule, not prove that the original extra epochs were unnecessary. No new training budget, checkpoint selection rule or model promotion is adopted by this audit.

## Reproduction

```bash
python3 -B docs/thesis/evidence/initialization-return-r105/training-audit.py \
  --return-root /path/to/reconstructed-r104-return \
  --models-root /path/to/reconstructed-complete-models
```

The helper requires only the standard library and Matplotlib for the figure. It verifies records and hashes, copies the two exact CSVs, computes the summaries and renders the plot. It does not load `.pt` model objects, execute native model inference, change annotations, or perform optimizer updates.

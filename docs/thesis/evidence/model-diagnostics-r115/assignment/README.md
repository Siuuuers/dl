# R115 saved-output native assignment diagnostic

**Completed; no model change is justified by this diagnostic alone.** The current native targets already favor useful geometry at the highlighted suppression failure, but the recorded scores do not follow that ordering. The prespecified one-known-corner alternative improves the geometry of some selected training anchors and also changes supervision at correctly detected fronts. It was not trained or promoted.

## Scope and execution

The frozen protocol compares `native_pose` with `single_corner_ciou` for both returned R113 checkpoints, using all 20 development images and all 666 current R111 references: 23 zero-known, 60 one-known and 583 two-known corners. Candidate is primary; the fresh paired reference checkpoint provides context. All competing targets remain present. The analysis uses saved, unclipped, FP32 original-view one2one outputs from stored-normalization inference. It is neither an actual TRAIN-batch replay nor a historical explanation of how the checkpoint learned.

Only the pair-overlap formula for targets with exactly one known corner changes: mean(clamped CIoU, OKS) becomes clamped CIoU before alignment, top-7 selection, conflict resolution, final top-1 selection and target normalization. Alpha 0.5, beta 6, top-7/top-1, sigmas [0.5, 0.5], anchor geometry and all saved predictions stay fixed. Zero/two-known pair formulas remain native. One2many behavior is outside this experiment.

The frozen run completed 80 native and 80 independent NumPy assignment calls: 68 nonempty and 12 empty conditions. Native target packing was also checked for all 20 images. There were **zero detector loads/forwards, autograd/backward calls, optimizer updates, threshold sweeps or new recognition interventions**. Elapsed assignment-loop/serialization time was 5.5255 seconds; peak process RSS was 479,789,056 bytes. RNG state was unchanged. There was no failure, tolerance change or response-driven rerun.

All 40 saved primary output pipelines replayed exactly before assignment. Native and NumPy foreground masks, owners, center eligibility and final selection masks agreed exactly. Maximum target discrepancy was 1.7881393432617188e-7, within the frozen 2e-6 absolute / 2e-5 relative bounds. No positive top-7 or final top-1 ties occurred. Rounded sigmoid endpoints were explicitly handled by mathematical logit limits: 35 candidate and 26 reference coordinates across the 20 images, unchanged across conditions. The separate retained-array review verified all 2,664 reference/role/condition records without executing native assignment or a detector; its maximum independent IoU discrepancy was 4.440892098500626e-16.

Source: [protocol.json](protocol.json), [freeze.json](freeze.json), [baseline-parity.json](baseline-parity.json), [results.json](results.json), [saved-array-review.json](saved-array-review.json).

## What happened at the suppression pair

At image 8/R001, eligible anchor 239 has score 0.355513, IoU 0.545346 and native pair quality 0.715078. The retained extra 14759 has the higher score 0.413813 but lower IoU 0.468026 and lower pair quality 0.671332. Both enter the native initial top-7; neither is the final native positive. Both receive background target zero under both conditions.

The actual native positive is a third anchor, **238**: score 0.168233, target 0.831095, IoU 0.764116, CIoU 0.662974 and OKS 0.999216. Its alignment metric is 0.135164, above 239's 0.079716 and 14759's 0.058888. The alternative selects 237, whose geometry is slightly better but whose recorded score is lower still. These observations do not support the claim that the native quality formula currently rewards the surviving extra over the eligible competitor. They locate a current disagreement between target assignment and recorded scoring; they do not establish its historical cause or the result of another training run.

The isolated-logit QFL calculation gives a positive direction to the third anchor and negative directions to both background competitors. This is a coordinate-local calculation with detached targets, not the shared classifier parameter gradient or AdamW update. No full pose, RLE or model gradient was computed.

## All ten candidate misses

`p` is the unchanged saved class probability; `q` is the recomputed assignment target. IoU is clipped original-image box IoU against the current reference, not the CIoU/OKS pair quality. Values are rounded here; [interpretation.json](interpretation.json) retains full precision and both best-eligible probe records for every miss.

| Reference | Saved failure | Native anchor / p / q / IoU | Alternative anchor / p / q / IoU |
|---|---|---|---|
| 08/R001 | postclip_suppression | 238 / 0.168233 / 0.831095 / 0.764116 | 237 / 0.091795 / 0.710292 / 0.784352 |
| 08/R007 | score | 475 / 0.138228 / 0.850709 / 0.884485 | 475 / 0.138228 / 0.764713 / 0.884485 |
| 08/R033 | score | 9117 / 0.060436 / 0.845197 / 0.806772 | 9117 / 0.060436 / 0.718403 / 0.806772 |
| 11/R055 | score | 9036 / 0.029086 / 0.879693 / 0.774751 | 9036 / 0.029086 / 0.770874 / 0.774751 |
| 53/R022 | score | 245 / 0.307916 / 0.631652 / 0.358647 | 242 / 0.001968 / 0.543040 / 0.645256 |
| 58/R019 | score | 9206 / 0.068592 / 0.897621 / 0.898811 | 9206 / 0.068592 / 0.897621 / 0.898811 |
| 58/R020 | score | 9687 / 0.168612 / 0.505247 / 0.512783 | 9687 / 0.168612 / 0.505247 / 0.512783 |
| 86/R057 | score | 12383 / 0.232288 / 0.801373 / 0.626032 | 12383 / 0.232288 / 0.616872 / 0.626032 |
| 87/R048 | score | 9209 / 0.214088 / 0.954197 / 0.909642 | 9209 / 0.214088 / 0.909465 / 0.909642 |
| 88/R057 | no_eligible_geometry | 12383 / 0.127845 / 0.722955 / 0.464279 | 12383 / 0.127845 / 0.453188 / 0.464279 |

All ten misses have a native positive target above its current score. Eight native assigned boxes pass the evaluator's 0.50 overlap rule. Image 53/R022 is the only candidate whose assigned geometry crosses that rule under the alternative: 245 at IoU 0.358647 becomes 242 at IoU 0.645256. The replacement's saved probability is only 0.001968; this is an assignment-eligibility change, not recovered recognition. Its native mixed pair quality was already higher than 245's, but the combined score/quality alignment favored 245.

Image 88/R057 retains **no geometrically eligible probe**. Its native assigned anchor 12383 remains below 0.50 under both conditions. Assigning a target to that anchor is not a recovered object. Among the eight score misses, five best-eligible probes are native background while another anchor owns their reference; the other three best-eligible probes are own positives with insufficient scores.

## All thirteen changed candidate positive identities

Each checkpoint changes exactly thirteen one-known-corner positive identities, eleven on references already detected and two on misses. Every replacement has higher reference IoU. The complete inventory for both checkpoints is in [interpretation.json](interpretation.json); the candidate inventory follows.

| Reference | Already detected? | Native anchor / p / q / IoU | Alternative anchor / p / q / IoU |
|---|---|---|---|
| 08/R001 | No | 238 / 0.168233 / 0.831095 / 0.764116 | 237 / 0.091795 / 0.710292 / 0.784352 |
| 08/R035 | Yes | 17357 / 0.270490 / 0.811826 / 0.768241 | 10396 / 0.108808 / 0.739273 / 0.893578 |
| 09/R056 | Yes | 10156 / 0.601861 / 0.812420 / 0.630435 | 10155 / 0.359334 / 0.659161 / 0.661402 |
| 10/R024 | Yes | 17173 / 0.790731 / 0.869129 / 0.742841 | 9866 / 0.046828 / 0.942927 / 0.942946 |
| 11/R056 | Yes | 9357 / 0.594495 / 0.854489 / 0.714258 | 9356 / 0.191241 / 0.785388 / 0.788526 |
| 53/R022 | No | 245 / 0.307916 / 0.631652 / 0.358647 | 242 / 0.001968 / 0.543040 / 0.645256 |
| 55/R023 | Yes | 233 / 0.362835 / 0.790711 / 0.737623 | 232 / 0.134554 / 0.691032 / 0.802664 |
| 55/R026 | Yes | 17711 / 0.602065 / 0.881900 / 0.768401 | 12063 / 0.141673 / 0.884286 / 0.884399 |
| 56/R013 | Yes | 17010 / 0.561509 / 0.795092 / 0.599815 | 9382 / 0.012397 / 0.891730 / 0.892560 |
| 89/R041 | Yes | 16998 / 0.566910 / 0.829854 / 0.661379 | 9197 / 0.170694 / 0.821307 / 0.821618 |
| 89/R048 | Yes | 17089 / 0.558885 / 0.847204 / 0.703366 | 9221 / 0.053416 / 0.880380 / 0.881098 |
| 90/R042 | Yes | 10473 / 0.676627 / 0.909646 / 0.823746 | 10633 / 0.234607 / 0.942177 / 0.942204 |
| 90/R043 | Yes | 13815 / 0.625649 / 0.805517 / 0.616666 | 13975 / 0.178391 / 0.735013 / 0.737650 |

For the candidate's sixty one-known-corner references, assigned-box eligibility changes 58/60 → 59/60, mean q changes 0.873342 → 0.782862, and q falls for 55 references and rises for 5. The number of selected training anchors whose **already recorded** scores exceed 0.25 changes 52/60 → 41/60. The reference checkpoint shows 58/60 → 59/60 eligibility, mean q 0.877428 → 0.791521 and above-gate selected scores 52/60 → 42/60. These are target-selection descriptors. No detection score, box, corner, miss count or extra count changed.

All 666 references retain exactly one positive in every role/condition, and every positive q remains above 0.25. The 23 zero-known and 583 two-known references retain exactly the same positive identities and q in this executed comparison. No general independence is implied: all targets were allowed to compete, and another input could exhibit indirect reassignment.

## Controls, extras and loss coupling

All fifteen fixed candidate extras are assignment background with q=0 under both conditions. The complete extra/owner inventory is in [interpretation.json](interpretation.json). However, 25 of 656 correctly matched candidate outputs and 29 of 655 correctly matched reference outputs are also native assignment background. Under the alternative these counts become 36/656 and 39/655 with exactly the same final outputs. Assignment background is not verified physical background and cannot be used as an inference rejection rule.

The fifteen predetermined detected controls remain in the report. None changes its assigned positive identity, but five one-known controls have lower q: 11/R059, 58/R018, 86/R048, 87/R052 and 88/R043. Their isolated positive logit directions weaken before shared normalization. A partial control was unavailable for image 53 and was left absent. All thirteen changed candidate identities, including eleven already detected references, remain visible in the table rather than being counted only as favorable IoU changes.

**Exact zero/two-known q and identity parity does not mean their scaled gradients are unchanged.** Native detection classification and both `reg_max=1` box terms (CIoU and normalized L1) divide by the shared target-score sum, clamped to at least one. That denominator decreases on fourteen of twenty images for each checkpoint. Their unscaled own-logit derivatives are identical here; their scaled contributions can change through that denominator. In actual minibatches the normalizer couples the whole batch, whereas this diagnostic explicitly uses batch size one.

The proposed assignment rule is neither a box-loss-only change nor a classification-strength-only change. In the pinned `utils/loss.py`, `get_assigned_targets_and_loss` passes the foreground mask, target owner and target box into `PoseLoss26.calculate_keypoints_loss`. Those values select predicted/target keypoints, visibility targets and any RLE samples, with box area used by the keypoint location loss. The q weights and shared target-sum denominator directly affect classification/box losses; q is **not** a universal direct weight or normalizer for all pose terms. R115 recomputes assignment and the isolated QFL derivative only, so it does not quantify any total pose/RLE/model gradient change.

## What this supports next

Keep the current trained model, architecture and loss recipe. The one-known alternative has one local geometry-eligibility gain alongside broader supervision changes, with no trained performance evidence. If the rule remains a research candidate, the bounded next step is a separately frozen diagnostic on actual amended TRAIN labels and a prescribed augmented pass. It must measure how cropping/rotation changes the number of known corners, preserve shared consumed tensors, declare stored-statistics versus training-normalization behavior, and declare one2one versus both-branch scope. Saved R113 training traces contain hashes/shapes, not those full forward outputs; that work would require new bounded forwards. No such TRAIN diagnostic, notebook or training run is included here.

## Retained files and reproduction

The main machine-readable inventories are:

- `all-reference-assignments.json.gz`: all 2,664 reference/role/condition rows, assigned anchors, target/pair quality, eligibility, score, selection and local derivative fields.
- `assignment-arrays.npz`: dense native foreground/owner/q arrays plus sparse eligible pair-component arrays, 3,683,758 bytes.
- `highlighted-probes.json.gz`: all 172 role/condition highlight rows, including misses, gains, controls, suppression competitor and extras.
- `interpretation.json`: full thirteen-change inventories for both roles, all ten candidate misses, all fifteen extras and all fifteen controls, with full precision.
- `protocol.json`, `cohort.json`, `freeze.json`, `baseline-parity.json`, `results.json`, `progress.json`: frozen choices, input/source hashes, gates and actual counters.
- `static-review.md`, `saved-array-review.md`, `saved-array-review.json`: independent review records.

The runner and independent NumPy helper must stay adjacent: `scripts/run_assignment_quality_r115.py` and `scripts/numpy_quality_r115.py`. Also retain `scripts/review_saved_assignment_r115.py` and `scripts/describe_assignment_r115.py`. The inert checkpoint reader already belongs at `docs/thesis/evidence/training-label-return-r114/training/inspect_checkpoint_r114.py`. [source-copy-manifest.json](source-copy-manifest.json) lists exact source/destination paths and hashes; the 113 inherited repository source dependencies and eight native source hashes are bound in `protocol.json`. The inherited repository files were read from commit `e28411474bb8acf33afa50708c33c40fc0e3fbe9`.

For an inference-free independent review of retained results, using Python with NumPy:

```bash
python scripts/review_saved_assignment_r115.py \
  --prepared /path/to/archived/assignment \
  --evidence /path/to/extracted/R113-return \
  --output /path/to/new-review-output
```

For a new native assignment reproduction, use the recorded CPU runtime (Torch 2.14.1+cpu, NumPy 2.4.6 and exact hash-matching Ultralytics 8.4.182 source), the same two verified checkpoints, R113 return evidence and twenty verified original PNGs. Run `prepare` into a **new directory**, inspect its logical source/input hashes and settings against the archive, then use identical arguments with action `run`:

```bash
python -B scripts/run_assignment_quality_r115.py prepare \
  --repo /path/to/repository \
  --evidence /path/to/extracted/R113-return \
  --models /path/to/models \
  --images /path/to/original/val \
  --native /path/to/site-packages/ultralytics \
  --inspector /path/to/repository/docs/thesis/evidence/training-label-return-r114/training \
  --output /path/to/new-r115-reproduction
```

`--models` must contain `candidate-last.pt` and `reference-last.pt` with the hashes in the protocol. `prepare` makes no assignment/model call. The single following `run` executes the prescribed eighty native and eighty NumPy calls, never a detector. All recorded equality/tolerance gates remain fixed. Archive files must not be overwritten. The original protocol records absolute paths; relocation changes its JSON hash, so a portable reproduction must generate its own freeze and compare logical hashes/settings rather than reuse the old freeze with changed paths.

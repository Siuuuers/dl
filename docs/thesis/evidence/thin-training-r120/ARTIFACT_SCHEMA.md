# R120 retained-array artifact schema

This directory implements the prospective R117 thin-source TRAIN mechanism screen. The scientific design is the unchanged, SHA256-bound `recording-validation-r117/thin-protocol/protocol.json`. The runner's `freeze` command authenticates the runtime, original helper source, checkpoint bytes and materialized tensors without deserializing a detector. Root launches `run` only after independent source review and review tolerances are frozen.

## Files and roles

| Path | Content |
|---|---|
| `input/materialization.json` | Verified restoration of all 142 TRAIN source image/label pairs, 36 native batches and 142 affine visibility audits, with the seven selected tensor files. |
| `input/source-to-retained.json` | Source coordinates, native transform tracing and all ten thin-source dispositions, including the two dropped rows. |
| `protocol.json`, `freeze.json` | Dedicated execution contract, full native/runtime/input source hashes, source copies, and freeze recorded before detector loading. |
| `source/` | Frozen runner and original R116/R108/R61/R113 helpers. |
| `execution.json` | Most recent status, invocation, actual entry-point call counters and failure information if a guard stops execution. |
| `cases/{role}-batch-{index:03d}.json` | One batch's losses, every target, empty-image controls, normalization sums, state restoration and actual call counts. |
| `array-manifest.json` | File hashes and a complete per-condition inventory of array keys, dtypes, shapes and SHA256 hashes. |
| `arrays/{role}-batch-{index:03d}-native_pose.npz` | All retained native-condition arrays for both heads. |
| `arrays/{role}-batch-{index:03d}-single_corner_ciou-delta.npz` | Complete arrays for every alternative-condition key whose dtype, shape or bytes differ from the native condition. |
| `results.json` | All fourteen case records, execution counts, elapsed time and peak RSS. |
| `summary.json` | Per-role group counts and assignment/IoU changes, all eight retained thin rows, summed loss vectors and all ten source dispositions. |
| `receipt.json` | Successful execution's source/protocol bindings, invocation, output-file hashes and actual call budget. A failed or stopped run has no successful receipt. |

Roles are `candidate` (primary) and `reference`; conditions are `native_pose` and `single_corner_ciou`; heads are `one2many` and `one2one`. Batch indices are `3, 10, 16, 19, 20, 21, 29`. Each role retains 907 targets: eight prescribed thin one-known, 104 other one-known, 26 zero-known and 769 two-known. Dropped source rows remain in accounting and are not injected into target tensors.

## Exact alternative reconstruction

NPZ is lossless. No arrays are quantized, rounded or omitted from the logical per-condition inventory. For each manifest case, load `native_file` with `allow_pickle=False`; for the alternative, copy that dictionary and update it with every array from `alternative_delta_file`:

```python
with np.load(root / case["native_file"], allow_pickle=False) as saved:
    native = {key: saved[key].copy() for key in saved.files}
alternative = native.copy()
with np.load(root / case["alternative_delta_file"], allow_pickle=False) as saved:
    alternative.update({key: saved[key].copy() for key in saved.files})
```

The complete key set must match `conditions[condition]` for both materialized conditions. The manifest's `alternative_unchanged_keys` and `alternative_changed_keys` must be disjoint and cover that entire set; the latter must exactly match the delta file's keys. A descriptor is `{"dtype": str(array.dtype), "shape": list(array.shape), "sha256": SHA256(np.ascontiguousarray(array).tobytes())}`. Deduplication and read-back verification compare these descriptors, so positive and negative floating-point zero are distinguished. File hashes authenticate the NPZ containers separately. The reviewer reconstructs both conditions independently of runner summaries.

## Array keys

Each key below is prefixed by `one2many/` or `one2one/`. Let `B=4`, `A` be the raw anchor count, `G` the maximum padded GT count in the batch, `P` the sparse eligible-pair count and `K=2` keypoints. Padding validity is explicit in `input_5`.

| Keys | Meaning |
|---|---|
| `raw_scores`, `raw_boxes`, `raw_kpts`, `raw_kpts_sigma` when present | Original tensor outputs of the single native TRAIN forward; class scores are logits here. The feature-list container is not copied. |
| `input_0`, `input_1`, `input_2` | Actual assigner inputs: sigmoid class probabilities `(B,A,1)`, decoded pixel boxes `(B,A,4)`, and pixel anchor points `(A,2)`. |
| `input_3`, `input_4`, `input_5` | Padded class labels, padded pixel GT boxes `(B,G,4)`, and valid-GT mask. |
| `input_pd_kpts`, `input_gt_kpts` | Decoded predicted pixel keypoints and padded GT keypoints supplied to the native pose assigner. |
| `pair_batch`, `pair_gt`, `pair_anchor`, `pair_known` | Sparse eligible-pair indices and each pair's postaugmentation known-corner count. |
| `pair_ciou`, `native_pair_quality`, `pair_quality` | Nonnegative CIoU, native pose quality, and actual condition-specific quality for all sparse eligible pairs. |
| `eligible`, `topk`, `pre_conflict_mask`, `mask` | Native center eligibility, initial top-k mask, mask entering native conflict resolution, and final assignment mask `(B,G,A)`. |
| `initial_topk_indices`, `initial_topk_values` | Exact `torch.topk` outputs copied immediately before native valid-GT masking can mutate its returned index tensor. |
| `secondary_topk_indices`, `secondary_topk_values` when invoked | Exact secondary top-k outputs on alignment multiplied by the postconflict mask. Native one2many has no separate secondary stage because its two top-k settings agree. |
| `labels`, `assigned_boxes`, `q`, `fg`, `owner` | Native final assigned labels, boxes, normalized target qualities, all-anchor foreground mask and GT owner indices. Owner indices on background anchors do not establish ownership. |
| `q_sum_torch_fp32`, `q_normalizer_torch_fp32` | Native output q summed in Torch FP32, and that sum clamped to at least one. Separate NumPy FP32/FP64 reductions appear in each case record. |
| `sigmas` | Native OKS keypoint sigmas, separate from predicted RLE uncertainty. |
| `config_stride_val`, `config_stride`, `config_alpha`, `config_beta`, `config_topk`, `config_topk2`, `config_eps`, `config_num_classes` | Actual native assigner configuration: center-side floor 16 pixels, strides `[8,16,32]`, alpha 0.5, beta 6, epsilon 1e-9, one class; one2many top-k 10/10, one2one top-k 7/1. |
| `config_loss_gain_box`, `config_loss_gain_pose`, `config_loss_gain_kobj`, `config_loss_gain_cls`, `config_loss_gain_dfl`, `config_loss_gain_rle` | Actual criterion gains captured on its native invocation. |
| `rle_sigma`, `rle_log_phi`, `rle_error`, `rle_target_weight`, `rle_output` when invoked | Passive capture of the actual RLE scalar loss's four inputs and result. The learned flow is not invoked again by capture or numerical review. |

Native center eligibility enlarges valid GT sides below `stride_val=16` about the GT center. Therefore `eligible` does not mean containment in the original thin GT box. Native conflict resolution chooses maximum pair quality across all eligible GTs, including a GT outside an anchor's initial top-k claimants. Full pair values and masks preserve this behavior for independent review. Recorded top-k outputs expose floating ties; a numerical reviewer validates their rank values/sets before using native indices to resolve ties. There is no invented NumPy tie-order assumption.

## Case records and scientific interpretation

`losses[condition][head]` contains the actual batch-scaled native branch vector in order `[box, keypoint_location, keypoint_visibility, class, dfl, rle]` when RLE exists. `losses[condition]["weighted"]` is the actual native E2E return, checked against FP32 `0.1 * one2many + 0.9 * one2one` in that operation order. Both heads use the established beta-2 quality focal classification wrapper. One2many arrays and losses must remain identical between conditions.

Each `targets` entry identifies image, batch image index and retained local GT row. Its postaugmentation pixel box is shared across conditions. `max_raw_iou` covers every raw box; `max_center_eligible_iou` covers the unchanged native center-eligible subset. These fields distinguish absent raw geometry from a center-eligibility restriction. Each condition retains explicit zero-or-one positives with anchor, existing probability `p`, IoU, pair quality and final `q`; an unassigned target has `assigned_iou: null` rather than a fabricated zero. The 0.50 IoU and 0.25 score thresholds are fixed diagnostics on unupdated TRAIN predictions.

Every batch starts from the original checkpoint state. Parameters, all buffers, modes, gradient flags, RNG and head caches are restored and verified after its one forward and two criterion calls. The entire timed interval covers both checkpoint loads, all fourteen forwards, all loss calls, array serialization/read-back, summaries and final artifact hashing. Memory and wallclock guards remain active through finalization; exceeding one stops without retries. Native internal assignment fallback is blocked before any second kernel can run.

This package measures current-state assignment and loss response. It does not measure optimized weights, gradient directions, learned confidence, missed/extras counts or unseen-recording performance. The R117 non-promotion rules and confirmed recording-overlap limitation remain in force.

# Reproduce the saved-array review

The retained [review report](saved-array-review.json) is the successful independent NumPy reconstruction after the explicitly documented scalar-descriptor amendment. It uses no detector, Torch, Ultralytics, native assigner or optimizer. Reproducing this review does not require another model forward or a GPU notebook.

## Required inputs

The seven portable `batch-003.npz`, `batch-010.npz`, `batch-016.npz`, `batch-019.npz`, `batch-020.npz`, `batch-021.npz` and `batch-029.npz` archives are in the parent `batches/` directory. Their container hashes and five input-tensor descriptors are recorded in [materialization](../input/materialization.json). The full evidence directory supplies the native/delta arrays, producer results, original review plan, source freeze and parser amendment.

The fourteen large native NPZ archives are delivered in two binary parts each under `arrays/parts/`, with each part at most 8 MiB. Small condition-delta archives and input batches are stored directly. The [storage map](../archive-storage.json) specifies the original filenames, part order and full/part hashes. Before review, restore the exact original native archive bytes from the repository root:

```bash
python scripts/restore_thin_training_r120_arrays.py
```

The [roundtrip verification](../storage-verification.json) records exact reconstruction of all fourteen original archives from their twenty-eight parts. This packaging step does not regenerate or recompute any scientific array. The reviewer still authenticates and consumes the original native NPZ filenames described by the frozen producer manifest and receipt. The restore script also accepts `--check` to verify existing archives and their parts, or `--output-root` to write the original `arrays/` paths beneath a separate output root.

The reviewer additionally requires the original R116 `input-validation.json`, with SHA-256 `0fe133a8545feb22b5889aa8b4c898dfa632af9b75903e4b3f29f01ac288a1dc`, and the complete corrected TRAIN source dataset of 142 original images and 142 label files. This source census is checked even though only seven augmented batches enter the model diagnostic. The dataset root must contain the exact `images/train/` and `labels/train/` paths listed by that validation file. The source files include the five supplementary JPEGs and the corrected R113 candidate labels. Seven augmented batches alone do not provide this source audit.

Recover the R116 validation document from the [R116 capsule](../../training-assignment-r116/README.md), using its restore script in a new output directory. The current recovered source locations are recorded in [preparation intent](../input/preparation-intent.json). Its `paths.legacy` points to the recovered R116 package and `paths.work` contains the materialized `dataset/`. For another host, materialize the exact sources named in those records and verify their recorded hashes. Do not substitute a currently revised label release or infer absent images from the augmented tensors. Model checkpoint recovery is unnecessary for this saved-array review.

## Command

Run from the repository root in a NumPy/Pillow environment. The original review used Python 3.12.16, NumPy 2.4.6 and Pillow 11.3.0. The following command uses the recovered dataset and validation paths from this session. On another host replace those two paths with the verified equivalents. `mktemp` creates a parent directory, leaving the review output itself absent as required by the script.

```bash
r120_review_parent="$(mktemp -d)"
python scripts/review_thin_training_r120_scalar_adapter.py \
  --evidence docs/thesis/evidence/thin-training-r120 \
  --batches docs/thesis/evidence/thin-training-r120/batches \
  --r116-input-validation /workspace/scratch/2f546f6364db/r120-inputs/r116-restored/input-validation.json \
  --dataset-root /workspace/scratch/2f546f6364db/r120-inputs/dataset \
  --r117-protocol docs/thesis/evidence/recording-validation-r117/thin-protocol/protocol.json \
  --output "$r120_review_parent/review"
```

The script writes `saved-array-review.json`, `independent-targets.json` and `independent-summary.json` to that new output directory. It refuses to overwrite an existing review directory. Omit `--freeze`: this post-outcome adapter explicitly prohibits replacing the original pre-execution freeze. The preserved `review_thin_training_r120.py` records the original failed reviewer and is not the corrected reproduction entry point. Do not rerun the producer to work around a review-input failure.

## Scalar metadata convention

The frozen [artifact schema](../ARTIFACT_SCHEMA.md) records scalar raw shape `[]`. The NPZ scalar retains that shape. The producer's descriptor function applies `np.ascontiguousarray`, which promotes the scalar to shape `[1]` for its canonical descriptor. Its dtype and underlying scalar bytes remain unchanged. Array identity checks therefore compare the descriptor with `list(np.ascontiguousarray(value).shape)`, as the [amendment](../review-parser-amendment.json) and [exact diff](../review-parser-amendment.diff) specify.

The [initial failure log](../initial-review-failure.log), original [review plan](../review-plan.json), frozen schema and original reviewer remain unchanged. The adapter was prepared after the producer results and first review failure. It preserves all numerical and rank tolerances and verifies its original-source and amendment bindings before reconstruction. This explicit convention explains the discrepancy without claiming a new pre-outcome review or changing the scientific result.

## Scope of reproduction

The reviewer reconstructs assignment and the first five native loss components, checks passive scalar RLE arithmetic and verifies the full native weighted loss aggregation. Learned-flow log-probabilities and numerical tie-boundary inputs remain retained model outputs with the limitations stated in the report. Source/hash verification and saved-array reconstruction do not measure new recognition performance. The separately retained [normalization supplement](normalization-supplement.json) is post-outcome arithmetic and is not generated by the command above.

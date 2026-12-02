# R104: a controlled initialization experiment and focused training-label review

**Completion update, 2 December 2026:** [PR181](https://github.com/Siuuuers/dl/pull/181) has returned both full arms and recognition evidence. The [R105 audit](research-initialization-return-r105.md) verifies the result, training time and saved-output follow-ups. No rerun is required. The following preparation record preserves what was known on 1 December; its pending statements are historical.

Prepared 1 December 2026, Asia/Hong_Kong. The supplied-versus-generic initialization experiment is implemented and its source is published. Both starting files are byte-verified. Constructor, published-source CPU-prefix and notebook checks pass. A directed training-label review is complete. **The paired GPU training and its recognition comparison have not run.** Completed-prefix recovery also passes, as scoped below.

## 1. Hypothesis and intervention

The question is whether a fresh adaptation from the original generic COCO pose initializer is more useful than a fresh adaptation from the supplied cassette checkpoint under the same declared training budget. This develops the [R103 initialization proposal](research-initialization-context-r103.md) into an executable comparison.

The reference arm uses the supplied epoch-173 cassette model. The candidate uses the official `yolo26s-pose.pt` asset. Its downloaded SHA-256 exactly matches the original generic initializer declared in the repository: `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646`. This closes R103's pending byte-verification question. It does not independently reconstruct the historical pretraining run.

Both arms rebuild the same scale-s Pose26 model with one cassette-front class and two lower corners. They start fresh optimization states. Neither arm is random initialization or a continuation of the preceding experimental candidate. The generic policy includes compatible head transfer and newly initialized incompatible tensors, so a result concerns the complete initialization policy. It would not isolate the backbone or prove that earlier annotation errors caused a difference.

The [fixed protocol](evidence/initialization-r104/protocol.json) and [driver](../../scripts/run_initialization_r104.py) are published at immutable source `007cecb6e3918b1a1299c31a647648915aa2f0e0`. The driver SHA-256 is `86132486c11682b0ccab22765c5e83bd00bb708fd6a7ba81f527266bb69beb34`. Execution verifies source, data and model identities before proceeding.

## 2. Fixed supervision and budget

Both arms use the existing reviewed **142 training photographs with 3999 fronts and 7259 known corners**, including 13 empty photographs. The 137 shared photographs retain the reviewed label hashes already audited in R103. The five supplementary photographs remain included. The label review below creates no new training overlay.

The target stays an identifiable embedding-cassette front's visible extent and its physically locatable lower corners. Unavailable corners remain unavailable. No rack padding, inferred hidden geometry, partial-front exclusion or crop-merging pipeline is introduced.

The declared per-arm budget is:

| Setting | Fixed value |
| --- | --- |
| Epochs and input size | 200 epochs, 1280-pixel full-image setting |
| Batch and presentations | Batch 4, 7200 batches, 28400 image presentations |
| Optimizer updates | 463 expected native updates |
| Optimizer and initial learning rate | AdamW, 0.001 |
| Warmup | 3 epochs, initial bias learning rate 0.001 |
| Seed and objective | Seed 46, beta-two QFL in both native branches |
| Selected checkpoint | Fixed final-epoch native EMA in `last.pt` |

Gradient accumulation explains why batches and updates differ. After warmup, the nominal batch target of 64 gives an accumulation target of 16 batches per update. The expected update boundaries are declared and checked against execution. The schedule is longer than the recent 30-epoch fine-tuning experiments, but 200 epochs is an engineering budget chosen before results, not a demonstrated convergence threshold.

Training and evaluation arithmetic use FP32 with mixed precision disabled. The native checkpoint writer serializes its EMA model in FP16, and evaluation loads that model and converts it to FP32. Therefore “FP32” must not imply an unquantized FP32 checkpoint history. Both arms use the same serialization and evaluation procedure.

## 3. Completed constructor and compatibility evidence

The [initialization validation](evidence/initialization-r104/initialization-validation.md) verifies the actual source files, native implementation and transfer values. Both final models have **10576562 parameter elements and 879 state tensors**. The supplied model transfers all 879 tensors. The generic model transfers 795 and initializes 84 afresh, comprising 60 parameter tensors and 24 buffers. Its changed keypoint-branch widths make an “only the last layer changes” description inaccurate.

Each arm was constructed twice under seed 46. Repeated states agree exactly, while the intended difference between initializer arms remains. Construction preserves the caller's Python, NumPy and Torch CPU RNG states. The runner additionally checks consumed augmented-tensor hashes and image order, because equal seed values alone do not establish paired training inputs.

The disposable CPU check uses two fixed original training photographs resized to 320 by 192 pixels and a synthetic blank, with 89 targets. Each arm completes one QFL forward, backward pass and native-parameter-grouped AdamW update with finite loss, gradients and final state. Original checkpoint files remain unchanged and no disposable checkpoint is retained. These checks establish executable compatibility, not GPU memory adequacy, full-schedule completion or improved recognition.

The native model's inference-branch selector is recorded separately from its dual-head training structure. Both one-to-many and one-to-one branches exist, and native `E2ELoss` trains both. The common primary evaluation explicitly selects one-to-one output.

## 4. Training labels: two questions, no accepted amendment

The [bounded review](evidence/initialization-r104/training-label-review.md) checks all 142 label-file hashes for selection and visually examines ten rows in six original photographs. Selection combines geometry-selected partial fronts, nearby complete-corner comparisons and two deterministically selected unflagged cases. It does not use predictions or confidence scores. The review first inspects original pixels, then current-label overlays.

Eight inspected rows have no supported amendment from this pass. Two need instance-ownership adjudication:

- **`new_000041/R009`:** the gripper covers much of the current region. The crop does not securely establish a second independently identifiable front beneath the supported R008 material. Determine whether separate visible material supports R009 before choosing boundaries or deletion.
- **`new_000114/R007`:** an approximately 4.43-pixel-high top-edge strip has uncertain separation and right termination. Determine whether it is a distinct front. Small height alone does not justify exclusion.

These are review questions, not certified false labels. No coordinate, visibility flag, row membership or training file changes. A different approximately 5.2-pixel-high clipped front is retained because its visible structure supports a distinct instance, illustrating why a global size cutoff would be inappropriate.

Useful future amendments require supported object ownership, visible boundaries including the front's own rim, and actual corner locations. A box overlap or dark appearance alone is insufficient. The parser has no per-instance ignore state, so deleting an uncertain row would not encode ignore. If adjudication later supports corrections, version that label set and test it under one fixed initializer in a separate comparison. The present ten-row review neither certifies the remaining 3989 rows nor estimates dataset error prevalence.

## 5. Evaluation and interpretation

Both final checkpoints use the frozen R102 reference: **658 fronts, 1224 known corners and 583 complete pairs on 20 development photographs**. The primary output is one-to-one detection with score strictly above 0.25 and the existing post-clipping NMS at IoU 0.50. Whole-image matching requires box IoU at least 0.50. Predicted points require confidence at least 0.50, and missed or unusable pairs remain in the complete-pair denominator for five- and ten-pixel success. One-to-many results are secondary.

Compare misses, duplicate extras and other extras together, then inspect gained and lost identities, partial fronts, empty scenes and corner quality. A reduced duplicate count accompanied by more missed fronts remains a trade-off. Do not invent an exchange rate between error types. A promising first seed needs a later paired confirmation before describing the direction as stable.

The native validation monitor still uses the original supplied664 annotations. It is distinct from R102 recognition scoring. The same familiar development photographs participated in historical checkpoint selection and repeated later review. This experiment therefore measures equal-budget development performance, not independent-capture generalization or maximum attainable accuracy. Inherited generic pretraining and cassette adaptation also have different historical compute costs, despite equal new target-training budgets.

## 6. Execution status and delivery

- **Completed:** exact initializer-byte verification, constructor/finite-update checks, training-label review and source publication. Authoring checks also reproduce four saved-output R102 measurements and exercise packaging with synthetic bytes. These are not new model results.
- **Published-source CPU prefixes:** both strict CLI arms pass against source `007cecb6e3918b1a1299c31a647648915aa2f0e0`, using the real loader at the bounded CPU setting. Each consumes two batches, four image presentations and two real optimizer updates. Initial states differ as intended. Consumed-input traces match exactly at SHA-256 `8d211b3c5547e2dad707b510ecc2d26510d1615c3495269b48a0d346f2bfb61e`. This checks pairing through those prefixes, not the complete schedule.
- **Recovery and preservation checks:** The completed CPU-prefix folders were preserved separately and restored from their verified backups. Both helper-level and strict CLI recovery checks preserve every checked file byte, both gate identities and the paired trace, with zero additional model forwards or updates. This checks completed CPU-prefix recovery, not an interrupted full-arm resume or an actual Colab runtime termination. See the [recovery receipts](evidence/initialization-r104/README.md#completed-checks).
- **Notebook checks:** all four code cells compile. The exact setup cell passes fresh and reused GitHub sparse fetches and strict source checks; only `Drive.mount` is stubbed. A deliberately modified source sentinel is preserved and rejected, and the actual constraints expression produces the intended newline. Notebook SHA-256 is `72b601a0a565bb12539592d86fcd66f86de0648486f1ce04bd8f1261e567704f`, with source pinned to the commit above. These checks do not constitute a complete Colab execution.
- **GPU/full experiment:** not run. The notebook must complete both full-resolution resource prefixes before the two 200-epoch arms and common-reference evaluation.

Keep this protocol and diagnostic detail in companion evidence. The source-bound Word manuscript remains unchanged until actual recognition results support a coherent, rendered revision. No inference model or annotation default is promoted by preparation alone.

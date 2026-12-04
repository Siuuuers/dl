# Independent static review before R120 execution

**Verdict: pass for the frozen R117 diagnostic contract.** This is a source and input review prepared before R120 model execution. It does not predict the numerical outcome.

Reviewed producer: `scripts/probe_thin_training_r120.py`, SHA-256 `968f512237648dbd312bbfcb555564e86b73c210b506d5ae132790a08d850784`.

Independent reviewer: `scripts/review_thin_training_r120.py`, SHA-256 `15320bf244836eee66d9d263bf3b9e5769d514f65adada6258eb484ba5142f97`. The separate `review-plan.json` binds this source, its arithmetic tolerances, the producer freeze, and the input audit before execution.

## Scientific contract checked

- Two prescribed checkpoint loads and seven complete four-image TRAIN batches per role give fourteen detector forwards. The actual native entry wrappers count twenty-eight E2E calls and fifty-six PoseLoss26, assignment, and assignment-inner calls. No backward, optimization, EMA update, extra recognition evaluation, or parameter search is authorized by this protocol.
- Both assignment conditions reuse the same raw predictions. Only one2one pairs belonging to a GT row with exactly one post-augmentation known corner receive nonnegative CIoU in place of the native mean of nonnegative CIoU and known-corner OKS. Zero-known and two-known pair formulas, native center eligibility, one2many behavior, full target populations, and labels are retained.
- Native selection includes initial top-seven ranking, conflict resolution across the whole eligible quality tensor, and the final per-GT top-one reduction. The conflict winner can be a GT outside an anchor's initial claimant set; the independent reconstruction explicitly preserves that native behavior.
- Each batch begins with the same checkpoint parameters and buffers. Ordinary TRAIN BatchNorm is allowed to update within that one forward, and its parameters, persistent and nonpersistent buffers, module modes, flags, RNG, and head-cache presence/values are restored. This does not reconstruct historical online training or accumulated BatchNorm adaptation.
- The lossless native-plus-delta archive scheme checks every reconstructed condition array by dtype, shape, and raw-byte SHA-256. Deduplication and exact branch/weighted-loss parity preserve signed zeros as well as numerical values.
- The resource guard and internal native assignment wrapper stop the run instead of retrying, changing a seed, substituting a batch, reducing resolution, or relaxing a gate.

## Input-only independent preflight

The reviewer imported neither Torch nor Ultralytics and checked all 142 source images and 142 source labels against the original R116 hashes. It independently identified the ten source one-known fronts with box short side at most 12 pixels, then mapped eight retained targets and two dropped source rows through the frozen augmentation audit. All five tensors in all seven selected batches match R117 exactly.

The retained population per role is 907 targets: 26 zero-known, 112 one-known, and 769 two-known. The source-to-augmented known-corner transitions are 25 zero-to-zero, 105 one-to-one, 769 two-to-two, seven two-to-one, and one two-to-zero. Thus the intervention includes seven targets whose source rows had two known corners before augmentation. Their presence is prescribed by the post-augmentation rule.

The primary eight are defined by **source** thinness. Rotation can enlarge a transformed axis-aligned box's short side. “Known corner” describes annotation and transform availability; it does not independently measure physical occlusion.

## Independent numerical review planned

The reviewer uses standalone NumPy/scalar arithmetic and does not import producer or native assignment/loss code. It reconstructs GT packing, center eligibility, pair CIoU and OKS, ranking cutoffs, conflict resolution, final masks, owners, and normalized targets. Captured native top-k identities resolve exact or floating-point-indistinguishable ties after their values, uniqueness, descending order, and cutoff are checked. Validated native FP32 pair values and scores serve as numerical boundary inputs for exact assignment reconstruction.

The five main loss components are recomputed. Passive RLE inputs permit checking its scalar arithmetic and clamp, while learned-flow log-probabilities remain retained model outputs and are not independently regenerated. All six reported components enter the exact FP32 weighted E2E check. The reviewer reports NumPy float64, NumPy float32, and captured Torch float32 target sums separately and uses the captured native denominator to check native loss arithmetic.

The planned output includes every one of the 907 targets per role, explicit unassigned cases, all eight thin fronts, the two dropped source dispositions, raw-all-anchor versus center-eligible geometry, and collateral assignment/target-strength changes in every control group. Lower loss, altered selected confidence, or stronger box alignment will not be described as learned recognition improvement.

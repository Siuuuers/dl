# Independent static scientific review of the R115 assignment diagnostic

**Pass; no blocker.** Review completed before native assignment execution. No detector, native assigner, autograd, gradient or optimizer call was made by this reviewer.

Reviewed runner SHA-256: `6358d138736fe4961d6dae88034b81196e945f2b2833174a1ee91d1761e5309c`.

Reviewed protocol SHA-256: `f3bb87b314822cc732bde9d4756da7b0337da2a12a48e55ef47e927f08faca94`.

The subclass changes pair quality only where the reference has exactly one known corner. It calls the pinned base box-overlap method, which uses nonnegative CIoU. This switch happens before alignment, top-seven selection, competing-reference conflict resolution, final top-one selection and target normalization. Native zero- and two-known-corner pair formulas remain unchanged; their assignments may still change through competition. The runner explicitly checks pair-formula equality without promising unchanged ownership.

The unclipped saved decoded xyxy boxes and corner xy values are the appropriate assignment coordinate domain. The existing float32 padded-reference round-trip is checked against the exact native target preprocessing and keypoint batching functions. The lattice has the same anchor centers and strides. Frozen baseline parity reconstructs native pools, selected rows, mapped records, suppression and final scoring for both checkpoints before target analysis. Unknown-corner visibility is preserved.

The independent NumPy helper follows the existing R106 arithmetic for nonnegative CIoU, OKS, eligibility and normalization. Its new conditional selector uses the reference known-corner count before alignment. I checked its conflict handling against pinned `tal.py`: conflicting anchors choose the maximum overlap across references, followed by the native top-one aligned-candidate filter. Exact foreground, foreground-owner, eligibility and final-mask gates expose consequential tie differences. Numeric target comparisons keep the existing absolute `2e-6` and relative `2e-5` bounds, with no fallback tolerance.

For fixed target q, the exponent-two QFL own-logit derivative is correctly represented by `(p-q)*((p-q)**2 + 2*p*(1-p)*BCE(p,q))`. Its stated sigmoid-endpoint limits are valid; rounded endpoint counts are retained. The scaled expression applies the documented class gain, final branch coefficient and native target-sum denominator. It describes independent logit coordinates at a fixed saved state, not an actual shared-network or historical AdamW update.

The declared budget is 80 native assignment calls and 80 NumPy comparisons, including 12 empty-image calls in each implementation, plus 20 box and 20 keypoint preprocessing checks. All 666 references in both roles and both conditions are retained. The image-88 no-geometry row receives no invented replacement anchor. Input/source hashes, fixed runtime, exact baseline parity, time/memory bounds and failure-on-mismatch gates are concrete. No source correction was requested after this freeze.

Execution parity is still a separate requirement. Even a fully passing target replay establishes no improvement in detection, corners or trained parameters; output predictions remain fixed throughout the diagnostic.

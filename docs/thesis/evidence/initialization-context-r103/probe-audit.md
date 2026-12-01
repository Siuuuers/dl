# Independent audit of the R103 context-padding probe

**Result: pass; no material errors found.** This bounded audit read the driver, reused its verified data-only output loader, and independently implemented scalar rectangle geometry, confidence-ordered matching, corner checks and stable-identity transition accounting. It did not run a model, repeat training, regenerate the figure or rerun the large return pipeline. Exact file bindings, per-arm checks and edge examples are in [probe-audit.json](probe-audit.json).

## Geometry and reference integrity

All 20 R102 label files match their manifest hashes. They contain 658 fronts, with 17 zero-known-corner rows, 58 one-known-corner rows and 583 complete pairs: 1,224 known individual corners. Each padding arm retains all 658 identities, all point coordinates/flags and classes, and all complete-front boxes. Only the 75 partial boxes are eligible for the fixed 5-/10-pixel expansion; the zero arm preserves the exact reference.

All **225 geometry rows** and their grouped aggregates were independently recomputed. Top-edge R53/R022, bottom-edge R10/R034, right-edge R8/R034 and interior R11/R059 examples agree. R53/R022 has oracle IoU **0.5497075** at 5 pixels and **0.3507462** at 10 pixels. Its tiny negative original top coordinate is a pre-existing serialization excursion; geometry clips it to the image while the zero-margin evaluation retains the original label. This is not a physical coordinate correction.

Neighbour statistics compare each expanded target against the other **original** reference rectangles. They measure rectangle intersection, not material ownership or a rack-pixel fraction. The subset with an original short side at most 16 pixels contains 11 partial fronts; all 11 original-box oracles fall below IoU 0.50 against their 10-pixel padded alternatives.

## Evaluation and transitions

All **24 model/margin evaluations**—8 fixed output sets × 3 margins—match the reported count vectors and complete transition ledgers. The independent implementation preserves the existing confidence order, inclusive IoU 0.50 match rule, stable index tie-breaks and duplicate definition. All 658 fronts participate in every match calculation. Prediction record hashes remain unchanged through the audit, including invalid zero-height outputs that remain other extras under the existing procedure.

Historical main QFL changes from **20 / 1 / 26** to **19 / 1 / 25** at 5 pixels and **48 / 0 / 55** at 10 pixels. The former combines 4 gains with 3 losses; the latter combines 1 gain with 29 losses. All 665 model outputs are unchanged. No complete-front state changes occur in any arm. These altered-reference results do not show improved recognition or improved NMS.

## Native training-curve provenance

Both CSV files and receipts match the returned inventory hashes and sizes. Every one of the 30 CSV rows and every reported first/last and five-epoch mean agrees with a direct reconstruction. Both roles report 80 optimizer steps, 1,080 batches and 4,260 image presentations.

The staged validation image and label hashes match the original 20-image, **664-front** manifest in both roles. These native monitor values therefore must not be presented as R102 fixed-threshold one-to-one recognition measurements. The documented caveats about changing learning rates/branch weights, differing criterion contexts, and the absence of a demonstrated benefit from longer training are retained. The audit does not diagnose overfitting or convergence and does not select an epoch.

## Figure

The actual `target-context-example.png` was visually inspected. Text, axes, source-pixel coordinates and the two box styles are legible. Its source-image hash and recorded exact geometry agree. Both panels use the same original crop; only the overlays differ. No visual defect was found.

The current source loader was reused for provenance and data assembly; the geometry, matcher and transition arithmetic were independent. Model checkpoint weights were not loaded, and no annotation or application default was changed.

## Reproduction

The independent implementation is preserved in [verify_probe.py](verify_probe.py). From the repository root, provide the verified extracted PR175 return and the original-image directory:

```bash
python docs/thesis/evidence/initialization-context-r103/verify_probe.py \
  --return-root /path/to/pr175-return \
  --image-root /path/to/original-images
```

The script derives the repository root from its own location, verifies the required source hashes, and rewrites only `probe-audit.json`. Its figure-review statement is bound to the exact PNG hash inspected here; a changed figure requires another actual-image review. The final parameterized verifier completed successfully with the supplied local inputs.

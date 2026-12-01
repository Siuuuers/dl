# R103 initialization and context evidence

The [research note](../../research-initialization-context-r103.md) is the entry point. This package contains a completed source/data-lineage audit, primary-paper reviews, 24 full-dataset saved-output evaluations (three target definitions by eight output sets), a recorded-curve audit and a prospective initialization protocol. No model was trained or inferred, no prediction changed and no label was exported.

| File | Purpose |
| --- | --- |
| [training-lineage.md](training-lineage.md) and [JSON](training-lineage.json) | Original generic ancestry declaration, exact native implementation, dataset identities and update budgets |
| [literature-initialization.md](literature-initialization.md) | Primary evidence and limits for fresh, generic and random initialization |
| [context-review.md](context-review.md) and [JSON](context-review.json) | Input context versus target extent, earlier crop results and source verification |
| [padding-summary.json](padding-summary.json) | All eight R102 reproductions, three margins, counts and identity transitions |
| [padding-geometry.json](padding-geometry.json) | Every partial-front rectangle and geometry-only effect |
| [recorded-training-curves.json](recorded-training-curves.json) | Verified returned CSVs, original-664 monitor identity and descriptive windows |
| [target-context-example.png](target-context-example.png) | Original-image teaching figure with exact coordinate overlays |
| [initialization-comparison-protocol.md](initialization-comparison-protocol.md) | Proposed next pair, with construction and numerical schedule not yet validated |
| [user-clarification.json](user-clarification.json) | R036 withdrawn as a typo, without a substituted identity |
| [probe-audit.md](probe-audit.md) and [JSON](probe-audit.json) | Independent bounded audit of the executed geometry and replay |

## Reproduction

From the repository root, with the verified PR175 return extracted and the original 20 development PNGs available:

```bash
python scripts/probe_label_context_r103.py \
  --return-root /path/to/extracted/return \
  --image-root /path/to/original/images
```

The script requires the project's existing scoring modules, NumPy, Pillow and Matplotlib. It does not require Torch. It verifies input hashes and all eight baseline measurements before hypothetical padding. The figure uses original pixels and coordinate overlays, without generative editing. All three scenarios retain 658 references and 583 complete-corner fronts. The 75 affected references have fewer than two annotated corners, which is not a direct measure of occlusion or size.

Padding changes the reference being scored. These outputs cannot demonstrate improved learning or justify adopting a padded target. The audit CSVs use the supplied 664-front validation monitor, not the R102 recognition reference. The proposed initialization comparison has not been run.

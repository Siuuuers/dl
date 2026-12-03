# Original-pixel review of R113 outcomes

The four panels were rendered from twelve verified original 1280×720 RGB photographs and the recovered R111 reference plus retained R113 predictions. Original file/label hashes, crop coordinates, selected outputs, renderer hash and figure hashes are recorded in `panel-provenance.json`. Images use nearest-neighbor display, with no geometric warping, color alteration or synthesis. Unknown reference corners are omitted; predicted corners are shown only when their saved confidence is at least 0.50. No labels, models or inference settings were changed.

## Reproduction

The renderer accepts explicit directories and can run from any working directory, including after it is copied into repository evidence. It requires Python, NumPy, Matplotlib and Pillow.

```bash
python build_review_panels.py \
  --evidence /path/to/extracted-r113-return \
  --images /path/to/original-validation-pngs \
  --analysis /path/to/r114-output-audit \
  --output /path/to/rebuilt-review-panels
```

`--evidence` must contain the recovered `staging.json`, `evaluation/` and `references/` trees. `--images` supplies the original PNGs, which are checked against the staged hashes. `--analysis` supplies the saved-output audit's `summary.json` for the suppression example. `--output` receives all four PNGs and refreshed provenance; it need not contain the renderer or any inputs.

The explicit-path invocation was rerun from `/tmp` against the same inputs. All four PNG SHA-256 hashes were unchanged, and `panel-provenance.json` now records the portable renderer's updated hash. `portable-renderer-check.json` preserves the exact invocation and before/after image hashes.

## Suggested thesis figures

1. **`suppression-linked-miss-extra-original-pixels.png`** is the most compact mechanism example. It connects one reference miss to one other extra through an independently audited suppression event.
2. **`detection-transitions-original-pixels.png`** shows all two detection gains and the one loss without selecting only successes. Each row has identical raw-image, fresh-control and corrected-label crops.
3. **`candidate-ten-misses-original-pixels.png`** and **`candidate-fifteen-extras-original-pixels.png`** provide complete residual review inventories. They are useful as supplementary figures rather than shrinking all cases into a single thesis-page thumbnail.

## Reading the transition panel correctly

This is a **final-output panel**, not a visualization of every dense proposal. If the reference was missed, the displayed comparator is the overlapping final output with maximum IoU to that reference. It can already be matched to a different reference. The panel explicitly labels it “not matched,” and it is not assigned physical ownership. Its score must not be substituted for the score of the best geometrically eligible dense proposal.

The root's saved-array audit provides the separate dense-proposal comparison:

| Reference | Fresh-control best eligible anchor / score | Candidate best eligible anchor / score | Qualification |
| --- | --- | --- | --- |
| new_000008/R036 | A14368 / 0.228331 | A14368 / 0.257128 | Same anchor; crosses the 0.25 score gate |
| new_000010/R034 | A14448 / 0.235231 | A14447 / 0.319483 | Best eligible anchor changes; this is not a same-anchor score trajectory |
| new_000008/R033 | A8957 / 0.252495 | A16959 / 0.130620 | Best eligible anchor changes; candidate has eligible geometry but fails the score gate |

Source: `../output/all-reference-stages.json.gz`. The panel shows final outcomes; this table explains why an apparently nearby final output does not reveal the complete failure mechanism.

### What is visible

- **Both gains concern image-bottom strips.** R036 in image 8 spans approximately y703–720; R034 in image 10 spans y711.48–720. Both have no known reference corners. The crops show pale material cut by the bottom image boundary. They do not show enough of the objects to infer hidden extent or new corners.
- **The new loss is at the image-right boundary.** Image8/R033 spans x1227–1280 and has one known corner. The control emitted a matching box; the candidate's nearby emitted output lies mainly below it. The separate dense audit establishes that this is a score failure rather than absent eligible candidate geometry.
- **The remaining misses occupy difficult visibility contexts.** Three target regions touch the top boundary, one touches the right boundary, and six occur next to the visible gripper or hand. This is a description of these ten selected cases, not an estimate of failure prevalence in new scenes.
- **Extras occur in several contexts.** E01 and E07 are at the top image edge; E08 and E09 are near the rack base; the remaining eleven are at or adjacent to the gripper. Several saved boxes extend across more white foreground material than the highest-overlap reference. Similar color or spatial overlap does not establish which physical object produced a prediction.

### Hypotheses the pixels motivate, without settling

Very short visible regions and occluder boundaries can make a fixed IoU threshold sensitive to a small box-height or extent change. Some extras may involve boxes extending across an occluder or neighboring structure. The figures justify examining this behavior; they do not authorize changing a reference, relabeling a gripper as a cassette, or declaring a physical duplicate.

## The explicit suppression example

For candidate image 8/R001, the retained NPZ pre-clipping rows contain both anchors 239 and 14759. The panel applies the returned mapper's exact float32 inverse letterbox operation (subtract 8 from y coordinates, then clip to 1280×720). The mapped eligible box equals the root audit's box, and the mapped suppressor equals the actual retained final prediction.

- **A239:** score 0.355513; reference IoU 0.545346. It passes the score and reference-overlap gates but is suppressed.
- **A14759:** score 0.413813; reference IoU 0.468026. It survives and is counted as an other extra.
- **Their mutual box IoU:** 0.791419, above the fixed 0.50 post-clipping suppression threshold.

This is a recorded case where score ordering preserves a less suitable box under the evaluation rule. It does not prove that a global NMS change would improve total performance. The current inference policy and both prediction boxes remain unchanged.

## Review and scope

All four panels were visually inspected after rendering. Title spacing was corrected in the complete residual grids; legends and crop boundaries are legible. Source coordinates remain on the axes, and paired transition crops agree exactly. The raw-pixel column remains free of overlays so thin boundaries can be inspected. The root owns dense-stage interpretation and the full common-corner audit; this visual work adds no model calls and makes no annotation amendments.

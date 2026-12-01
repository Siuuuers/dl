# R102: three additional visible-boundary corrections

## Proposed amendments

The three supplied screenshots mark **one vertical box boundary each**. No new purple corner corrections are present. The nominal changes are:

| Attachment | Reference | Existing box, original pixels | Proposed box, original pixels | Changed field |
|---|---|---|---|---|
| `444698.jpg` | `new_000010/R030` | `[453,607,511,643]` | **`[453,607,493,643]`** | Right edge, `xmax: 511 → 493` |
| `444701.jpg` | `new_000011/R059` | `[778,447,810,471]` | **`[786,447,810,471]`** | Left edge, `xmin: 778 → 786` |
| `444703.jpg` | `new_000056/R015` | `[414,672,480,705]` | **`[414,672,473,705]`** | Right edge, `xmax: 480 → 473` |

Displayed values above are rounded for readability. The [machine-readable record](mark-mapping.json) preserves the exact R101 floating-point values for every unmarked component, plus original and proposed keypoints. It is a proposal only; the mapping step does not modify official labels.

For each changed x coordinate, use a declared **±2 original-pixel sensitivity envelope**: R030 `[491,495]`, R059 `[784,788]`, R015 `[471,475]`. Hold all other fields fixed. This is a deterministic transfer sensitivity range, not a statistical confidence interval or measured human annotation variance.

## How the screenshots were registered

The screenshots are cropped and enlarged portions of the final R101 PDF. Their corresponding source pages are **12, 16 and 18**. The PDF manifest gives the original-image crops:

- R030: `[391,567,592,686]`.
- R059: `[694,400,895,519]`.
- R015: `[355,629,556,720]`.

The existing PDF builder supplies each crop's exact placement and scale on A4. Registration fits separate x/y scales and translations between the 120-dpi page raster and the screenshot, using pixels within the enlarged photograph and its overview locator. This avoids treating screenshot coordinates or whole-file size ratios as original-image coordinates.

| Reference | Registration samples | Median absolute grayscale residual, on 0–255 scale | Nominal centerline extremum |
|---|---:|---:|---:|
| R030 | 15,852 | 0.839 | Rightmost x ≈ 493.44 |
| R059 | 15,852 | 0.663 | Leftmost x ≈ 785.99 |
| R015 | 13,172 | 0.969 | Rightmost x ≈ 472.90 |

The grayscale residuals measure registration-image agreement; they must not be reported as pixel-location errors. Source photograph, screenshot, PDF, manifest and input hashes are retained in the JSON, together with each fitted transformation and stroke-extraction record.

## Interpreting the orange strokes

The new marks are thick pen strokes. The intended contour is estimated from their **centerline**, rather than the leftmost or rightmost painted pixel. Their slight slopes are retained when converting them into an axis-aligned box: take the smallest centerline x for a left edge, and largest x for a right edge, over the existing top-to-bottom extent.

For **R030**, the revised right edge excludes the finger from the cassette's visible extent. The known left corner remains approximately `(457,641)`; the right corner remains unavailable.

For **R059**, the revised left edge follows the exposed cassette fragment beside the gripper. The known right corner remains `(807,468)`; the left corner remains unavailable.

For **R015**, the revised right edge excludes the area covered by the finger. The known left corner remains approximately `(417.13,702.10)`; the right corner remains unavailable.

The raw pen marks extend slightly above or below some old boxes. These extensions are pen endpoints, not additional instructions to change top or bottom boundaries. Only the marked x component changes. Enlarged original-source crops were inspected without label or prediction overlays to check that the ownership interpretation is consistent with the visible material.

## Validation and use

All proposed boxes have positive area and lie within the original 1280 × 720 image. Existing known points remain inside their proposed boxes without moving any point. Unknown corners remain zero, and visibility flags are unchanged. There are no added or removed reference instances and no changes to the number of known corners or complete pairs.

Keep R101 frozen when applying these three changes in a separately versioned reference. Re-scoring unchanged predictions will then isolate the effect of these annotation corrections. A change in the number of reported misses, matches or extras after this step is not evidence that the network learned a better detector.

These selected corrections do not establish that all remaining errors have the same cause. They do, however, reinforce the need to apply the visible-material rule consistently where fingers or gripper jaws occlude a cassette. The governing rules remain [the annotation definition](../../../annotation-definition.md) and [the thesis requirements](../../requirements.md).

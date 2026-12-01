# R101: mapping the user's orange and purple corrections

## Decision and scope

Four of the six panels in the supplied marked screenshot contain proposed amendments. Orange marks define visible cassette material; purple marks define actual left/right lower cassette corners. The two unmarked panels are retained unchanged. This is a mapping proposal; it does not modify official labels, train a model or by itself change any published recognition score.

Coordinates below refer to the **original 1280 × 720 photographs**, with x increasing right and y increasing down. Boxes are `[xmin, ymin, xmax, ymax]`. A known corner has visibility `2`; an unavailable corner remains `[0, 0, 0]`. Displayed old coordinates are rounded for readability; the JSON preserves their exact original floating-point values and every unmarked component.

| Reference | Existing reference | Proposed amendment | Fields held unchanged |
|---|---|---|---|
| `new_000010/R032` | Box `[599, 497, 727, 533]`; both corners unavailable | Box **`[693, 497, 727, 533]`** | Top, right, bottom, both unavailable corners |
| `new_000010/R013` | Box `[597.5, 430, 760, 462]`; both corners unavailable | Box **`[597.5, 428, 755, 462]`**; left corner **`[601, 459, 2]`** | Left and bottom box extent; unavailable right corner |
| `new_000010/R014` | Box `[598, 463, 747, 496]`; both corners unavailable | **No new mark; no amendment inferred** | All fields |
| `new_000053/R002` | Box `[528, 15, 638.660, 61]`; left `[532.750, 56.970, 2]`, right `[638.660, 41.440, 2]` | Right corner **`[634, 39, 2]`** | Whole box, left corner and visibility values |
| `new_000008/R033` | Box `[1230, 409.440, 1280, 455]`; left `[1238, 447, 2]`; right unavailable | **No new mark; no amendment inferred** | All fields |
| `new_000008/R034` | Box `[1214, 449, 1280, 490]`; left `[1225, 482, 2]`; right unavailable | Box **`[1214, 453, 1280, 487]`** | Left/right extent, existing left corner, unavailable right corner |

The associated machine-readable record is [mark-mapping-proposal.json](mark-mapping-proposal.json). Its `changed_fields` lists make the exact scope explicit. **No mark is not a certificate that an existing label is correct**; it means this particular screenshot supplies no amendment for that field.

## Recovering the original coordinates

The 1536 × 1018 JPEG is a resized and vertically cropped version of the 1890 × 1350 R100 scientific sheet. Scaling by the ratio of the two complete image sizes would therefore give the wrong y coordinates.

The original sheet was recreated with the existing R100 renderer and original photographs. The recreated pixel array matched the repository PNG exactly: maximum per-channel pixel difference **0**. This recovers the six Matplotlib transforms from original-image coordinates to plot-display coordinates. Registration of the sheet to the marked attachment then gave:

```text
attachment_x = 0.8124140013751805 × sheet_x + 0.5304639127080218
attachment_y = 0.8122145391442211 × sheet_y − 68.64980083496289
```

The robust fit used **22,195** sampled pixels inside the six photograph panels. Median absolute encoded grayscale residual was **0.679/255**, and RMS residual was **1.759/255**. These numbers describe image agreement; they are **not spatial error estimates in pixels**. Per-panel residuals, all affine matrices, method details and source SHA-256 hashes are retained in the JSON.

Colored marks were isolated within small manually identified regions. For orange strokes, the nominal boundary was estimated from the center of the stroke, not its painted thickness. For purple circular marks, a fitted circle center estimated the intended point. Color-threshold sensitivity was checked. The full original photographs and enlarged, unoverlaid source crops were inspected to check the physical interpretation.

## Why these amendments follow the marked material

### R032: the orange line is the left boundary of a narrow fragment

The orange stroke maps to a sloping boundary with x approximately **692.92 at y497** and **696.18 at y533**. Its minimum x gives nominal axis-aligned `xmin = 693`. Using the median x would omit material near the top of this sloping boundary.

The broad white region left of this line belongs to the gripper; the user-marked cassette is the small visible fragment between the jaws. This corrects the earlier visual suggestion that two disconnected pieces of the same cassette justified the broad reference. The annotation rule allowing an enclosing box over disconnected visible pieces still holds, but it cannot justify including material whose ownership was mistaken. Neither lower corner is newly marked, so both remain unavailable.

### R013: a short orange L changes the top as well as the right edge

The orange horizontal portion maps to **y427.85**, while the vertical portion maps to **x754.59**. The source photograph shows this short horizontal portion along the exposed upper-right cassette rim just above the gripper. The proposed integer coordinates are therefore `ymin = 428` and `xmax = 755`. The two-pixel upward change should not be missed by treating the orange mark as purely vertical.

The purple circle maps to **(600.94, 458.79)**, giving the left lower corner **(601, 459)**. That supplies one newly known corner. It does not supply the obscured right lower corner, which remains unavailable.

### R002: move a corner without changing its box

The purple right-corner marker maps to **(634.11, 38.76)**, giving **(634, 39)**. This moves the old endpoint inward and upward onto the visible cassette endpoint. No orange box change is supplied. The point is a physical lower corner, so it is not forced to coincide with the box's rightmost or bottommost coordinate.

### R034: enclose both sloping contours

The fitted upper contour runs from approximately **y453.23 to y456.49** across retained x1214–1280; the lower contour runs from **y484.58 to y487.21**. The axis-aligned enclosure therefore has nominal `ymin = 453` and `ymax = 487`. The brush itself extends close to y488, but brush thickness is not the material boundary. The short unpainted end spans are covered by the transfer sensitivity below.

The existing left corner **(1225, 482)** is unmarked and held. The right side is clipped by the image boundary. No actual right lower corner is introduced at x1280.

## Transfer sensitivity and evidence limits

Use a **±2 original-pixel deterministic sensitivity envelope** for each changed coordinate component. The JSON lists each interval explicitly. This envelope accommodates nominal integer rounding, JPEG/resizing and registration differences, stroke-center choice and short endpoint extrapolation. It is deliberately broader than the observed variation from plausible purple-color extraction thresholds, which was below 0.5 original pixel.

The envelope is **not a confidence interval**, a measured human repeatability estimate, or a guarantee about the exact physical surface boundary. The transferred marks should be displayed on the original photograph in the review PDF so the user can inspect them directly. Unmarked coordinates and visibility decisions remain fixed when assessing transfer sensitivity.

All proposed boxes have positive area and remain inside their source image. Every known point remains inside the image; every unavailable point stays zero. No point was inferred from a box corner or moved merely to satisfy containment. These checks verify a consistent proposal, not the physical truth of every retained field.

## Implications for the next analysis

A changed reference can turn an apparent model miss into a localization or annotation disagreement without changing the model at all. Keep the old reference and old scores frozen; save accepted changes as a new version and replay the same predictions against both versions. The particularly large R032 width correction may change which existing prediction is geometrically eligible. The R013 corner addition increases the number of known individual corners by one. It does not add a complete pair because the right corner remains unavailable, so a metric restricted to complete known pairs retains its denominator.

The selected review does not establish how common annotation errors are in the dataset. It motivates a consistent visible-material and corner-visibility review, including correctly detected examples and unmarked fields, before assigning every remaining failure to scarce data, loss design or architecture. This proposal follows [the annotation definition](../../../annotation-definition.md) and [the thesis requirements](../../requirements.md), and preserves the distinction between reference correction and trained-model improvement.

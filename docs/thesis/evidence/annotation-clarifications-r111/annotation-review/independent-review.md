# Independent review of the R111 blue and green amendments

**Annotation review passed before inspection of new prediction outcomes.** All eight uploaded screenshots and their corresponding original-pixel panels were inspected. The six source PNGs match both encoded-file and decoded-RGB hashes in the published R109 image receipt. This review used no model execution, matching calculation or revised scores.

## Recommended reference changes

Coordinates are original-image pixels in the order `[xmin, ymin, xmax, ymax]`. The user rectangles provide ownership and intended extent. Their line centres were mapped through the printed crop bounds, then checked against the exact native pixels. These are manually adjudicated coordinates, not calibrated physical measurements.

| Mark | Reference | Recommended box | Decision |
| --- | --- | --- | --- |
| V01 | new_000008/R033 | [1227, 400, 1280, 453] | One existing front, including the marked upper material; retain the image boundary at x = 1280. |
| V02 | new_000089/R048 | [777, 439, 844, 474] | Narrow the left extent and refine the top of the existing rim/body target. |
| V03 | new_000089/R041 | [579, 439, 664.14, 457] | Refine the vertical extent. Preserve both original horizontal coordinates. |
| V04 | new_000008/R037 | [938, 635, 968, 669] | Tighten the triangular visible fragment to the supplied outline. |
| V05, blue | new_000009/R054 | [684, 466, 721, 493] | Refine the existing upper front. |
| V05, green | new_000009/R057 | [705, 494, 715, 508] | Add the separately identified lower strip. |
| V06, green | new_000058/R019 | [682, 439, 719, 461] | Add the separately identified upper patch. |
| V06, blue | new_000058/R020 | [684, 461, 710, 478] | Add the separately identified lower patch. |
| V07 | new_000086/R057 | [504, 600, 513, 619] | Tighten the narrow visible face. |
| V08 | new_000088/R057 | [508, 598, 515, 615] | Tighten the narrow visible face. |

This gives **seven existing-box corrections and three additions**, with no deletions. Existing row identities and all existing corner fields should be preserved. All three added fronts should use `0 0 0` for both unknown lower corners.

The five known corners in the seven amended rows remain inside the recommended boxes. In image 88, the retained left point lies on the new left boundary; a point on that boundary is valid. A box amendment alone does not justify moving any corner.

## The three previous questions

The new rectangles operationally resolve the three ownership questions left open in R110:

- **U03 becomes V01:** one blue box encompasses the upper material and R033 body, so the requested correction is to one existing reference.
- **U09 becomes V05:** the upper blue box and lower green box identify two targets. Preserve the upper R054 identity and append the lower strip as R057; do not stretch R054 to include both.
- **U12 becomes V06:** the green upper and blue lower boxes identify two targets. Append R019 and R020 in top-to-bottom order. The lower dark triangular sliver is outside both supplied rectangles and is not a third requested instance.

The V05/V06 object count is **user-supplied ownership adjudication**. The native crops are consistent with the requested locations, but their brightness and texture alone do not independently prove object count or distinguish every receding plane from frontal material. This distinction should remain explicit in the research explanation.

## Precision and preservation

The screenshot-only helper initially rounds the R041 right edge to 664. The existing value, 664.14, agrees within the precision of the user's line and should be retained. There is no evidence for a separate 0.14-pixel amendment. Likewise, R033 reaches the frame boundary; retain x = 1280 rather than interpreting the inner part of the drawn stroke as an artificial one-pixel crop.

Some boundaries are blurred at native resolution. The colored strokes define the requested manual reference, but enlargement does not create missing optical detail. Any later boundary-sensitivity experiment must retain the nominal decision and must not choose the coordinate variant that gives the most favorable score.

Three new fronts with both lower corners unknown increase the reference from 663 to **666 fronts**, while retaining **1226 known corners** and **583 complete pairs**. The partial-front count becomes **83**, where partial means fewer than two known lower corners.

## Review records

- `independent-review.json` records every recommendation, the exact parent row hash, preserved points, source checks and work counts.
- `provisional-mark-review.json` preserves the initial screenshot-only recommendations.
- `measure_mark_rectangles.py` and `screenshot-line-centres.json` reproduce the ten colored-rectangle measurements without reading predictions.
- `native-source-checks.json` binds all eight inspected native-coordinate panels to six exact source images.

No label file was written by this reviewer. No new prediction outcome was inspected. No model, derivative, optimizer or matching calculation was run.

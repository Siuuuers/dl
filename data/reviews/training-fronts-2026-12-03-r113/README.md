# Reviewed training-front overlay

3 December 2026, Asia/Hong_Kong.

This release resolves the two ownership questions from the R104 training-label review. It changes two label files in the exact 142-photo TRAIN cohort consumed by R104. Apply it only to the base hashes in [manifest.json](manifest.json). It is not a complete dataset or an evaluation-reference replacement.

| Historical identity | Accepted change |
| --- | --- |
| `new_000041/R009` | Retain the separate front. Set its nominal right bounding extent to 720 pixels at the right gripper's inner aperture edge. Preserve the other three edges and both unknown corners. |
| `new_000114/R007` | Merge ownership into the existing R008 cassette because this strip is its cap. Remove the redundant separate-instance row. |
| `new_000114/R008` | Include the visible owned cap with nominal xmin 595 pixels. Preserve its other edges and both known corners. Do not take the old strip's full numerical union, which extends into rack dividers. |

The coordinates are nominal original-pixel annotations of blurred boundaries. Descriptive transition ranges are 718–721 pixels for the first right extent and 594.5–596 pixels for the cap's left extent. These are not statistical confidence intervals or permission to select coordinates by detector scores. The first extent covers the visible material farther right in the aperture, rather than using the upper jaw tip alone as the box limit.

There are 3998 retained fronts, 7259 known corners, 3397 complete-corner fronts and 601 partial fronts. All 142 images and 13 empty photographs remain. The 140 other label files and every unamended row are byte-identical to the actual training release. The separate development reference remains R111 with 666 fronts.

YOLO text rows do not store permanent identities. The manifest therefore preserves every original identity and its new one-based row position. In image 114, historical R008 is serialized as row 7 after the redundant old R007 is removed. Do not call that survivor the old cap instance.

See the [original-pixel review and audit](../../../docs/thesis/evidence/training-labels-r113/README.md) and [paired training protocol](../../../docs/thesis/evidence/training-labels-r113/protocol.json). Corrected annotations do not establish a better trained detector.

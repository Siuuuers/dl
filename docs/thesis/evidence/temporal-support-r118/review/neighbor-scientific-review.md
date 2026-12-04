# Independent scientific and geometry review of the neighboring-image audit

4 December 2026, Asia/Hong_Kong. Read-only review of the completed audit, followed by preservation of this review note. No detector, training, feature-extraction or registration execution was performed by this reviewer. The frozen producer source, protocol and outputs were not changed.

## Scope of review

The reviewer read the complete `scripts/audit_neighbor_support_r118.py` source, the [frozen protocol](../neighbor/protocol.json), the [case JSON](../neighbor/cases.json), the [20-direction CSV](../neighbor/case-directions.csv), the [summary](../neighbor/summary.json), and the retained summaries for all 32 directed registration fits. The review also inspected these two delivered panels, including their clean original-pixel crops:

- [Image 58 / R020](../neighbor/panels/new_000058-R020.png).
- [Image 87 / R048](../neighbor/panels/new_000087-R048.png).

This is not a claim to have visually inspected every delivered panel. Reading the producer's runtime receipts does not independently re-observe its execution.

The static review checked input hash gates, the unchanged 10-miss baseline and 671 final predictions, the numeric-adjacency availability rule, separate previous/future directions, the image-boundary clipping of projected polygons, retention of raw-polygon comparisons, local versus global support descriptors, and the distinction between frame-local row IDs and physical identity. The code uses all image features without a background mask. Its transforms therefore describe image registration, not a verified decomposition of camera, rack, gripper or cassette motion.

The current script and its preserved source copy both have SHA-256 `1cbfdf6294094a6e3746672aaed440759ea1ed50f4961b748e329a8c974a2c45`, matching the value stored in the frozen protocol.

## Independent scalar geometry reconstruction

Without invoking OpenCV or rerunning registration, the reviewer used the saved raw projected polygon coordinates to recompute image-boundary clipping with scalar Sutherland-Hodgman clipping. Areas were calculated with the shoelace formula. Polygon/rectangle intersections were clipped against the rectangle's four axis-aligned bounds. IoU was calculated as intersection area divided by the union area.

The check covered all 17 available case-directions and every retained top reference/prediction candidate, including both raw and image-clipped polygon comparisons. It did not independently regenerate feature matches, fit affine matrices, or verify every omitted lower-ranked candidate.

| Check | Observed result |
| --- | ---: |
| Available case-directions reconstructed | 17 |
| Retained raw/clipped candidate IoU values reconstructed | 56 |
| Maximum polygon-area discrepancy from the stored result | 0.001409193646395579 px² |
| Maximum IoU discrepancy from the stored result | 2.387757153249348e-7 |
| Available directions with no source inlier within the target plus 40 px | 16 |
| Positive expanded-context source inlier counts | One direction with 2 |

The numerical discrepancies are small and consistent with the producer's float32 OpenCV contour calculations compared with this scalar float64 reconstruction. No clipping or coordinate-order defect was identified in the inspected outputs. This statement is limited to the retained coordinates and comparisons above, not a claim of exact binary equality or independently validated physical correspondence.

## Scientific interpretation requirements

### Local support is mostly unresolved

Sixteen of the 17 available case-directions have no source inlier inside the missed target's rectangle expanded by 40 pixels. The remaining direction, image 87 / R048 toward image 88, has two. No available direction has an inlier inside the target rectangle itself. Global registration success and a small global inlier residual therefore do not establish local alignment at these missed fronts.

Some retained directions have median forward/backward corner roundtrip errors of approximately 35 to 95 pixels despite small global inlier residuals. Both measures must remain visible when discussing whether a projection is useful. A low roundtrip error alone would also be insufficient to certify a correct correspondence.

The sole projected-reference overlap at least 0.50 is image 87 / R048 toward image 86. It has reference IoU 0.5611274137807098, best saved-prediction IoU 0.4877250094020502, median forward/backward corner roundtrip error 20.879022378579833 px, and no expanded-context source inliers. Its reference overlap is a geometric review candidate, not established temporal support.

### Visible extent need not be constant across frames

The annotation target is the visible cassette-front extent. Even correct camera alignment need not map that rectangle onto the neighboring frame's visible-extent rectangle when occlusion changes. Image 87 / R048 is approximately 44.33 px wide in its current reference. The previous and future geometric candidate references are approximately 63 px and 80.69 px wide respectively. These remain frame-local labels. This review does not certify that they identify one physical cassette.

Consequently, IoU at least 0.50 is a declared geometric descriptor, not a necessary condition for the same physical object or useful temporal appearance evidence. The zero saved-prediction overlaps at that cutoff cannot establish that neighboring images contain no usable evidence.

### Availability and direction constrain the conclusion

Three requested neighbor directions are unavailable within the selected DEV collection. This does not establish the beginning or end of a source recording, or the first time a cassette was observed. Numeric filename adjacency does not verify capture intervals or original recording identity. Previous and future evidence must stay separate. Future-frame evidence would not establish a causal online recovery.

The projected polygon is clipped to the image for one comparison while its raw coordinates and raw IoU are retained. Unobserved area outside the image cannot be counted as evidence that an object is absent. A clipped projected sliver can have a larger overlap ratio, so overlap should be read together with the retained in-frame area fraction.

### Object identity and performance remain unmeasured

Neither matching row numbers, anchor numbers, projected overlap nor the global fit verifies a physical cassette identity. Inlier features can belong to rack, gripper, cassette or other image content. No physical identity is confirmed by this review.

The audit changes no detections and evaluates no association policy. It cannot be reported as a recovered detection count, a temporal performance comparison, or a failure of temporal methods generally. Its valid conclusion is that this fixed global-registration audit does not establish reliable same-object support for the remaining misses. The available neighboring images remain candidates for visual and local-correspondence review.

## Review decision

No blocking scientific or static-code defect was identified for the audit's declared descriptive scope. Report local support and forward/backward corner error alongside projected overlap in the research companion. Preserve the distinction between this geometric audit, the separately reconstructed confidence/suppression replay, and any future temporal detection experiment. Do not modify the frozen outputs to hide failed or ambiguous directions.

This review makes no determination about the interrupted thin-assignment artifacts and no claim of newly measured recognition improvement.

# Independent review of the two marked R115 crops

**Frozen before rescoring.** Base: PR193 head `61070af53b768fdc22325a7b978dce2f73429702`; current reference R111. This is an independent agent review of original pixels, existing labels, screenshot marks and historical records. It is not a blinded human annotation study. No repository file, label, model or published artifact was changed.

## Main finding

Both small outlined regions already have reference rows. Green in image53 is **R022**, the previously restored clipped wedge; purple in image88 is **R051**, the lower front exposed beside the gripper. The screenshots establish **no added or deleted instance and no new visible corner**.

The R115 extra-review panel draws only one maximum-IoU comparison reference (R001 or R050). R022 and R051 are present in the reference files but absent from that panel overlay. Showing all local references with IDs would remove this presentation ambiguity. A maximum-IoU comparison is not an ownership claim.

## Independent coordinate recommendation

Coordinates are original 1280×720 image pixels, in `[xmin,ymin,xmax,ymax]` order. These are nominal annotation coordinates, not claims of subpixel physical precision.

| Reference / user mark | Existing R111 box | Conservative proposal | Reason |
| --- | --- | --- | --- |
| image53 R022 / green | [639,0,686,10] | Preserve | Existing top wedge. The left/rack transition and faded right/frame intersection do not resolve exact extrema. The green stroke confirms location/identity; its literal boundary changes are not independently established. |
| image53 R001 / purple | [640,0,749.13,40] | **[640,0,752,40]** | Visible upper-right material extends beyond the known lower-right junction at749.13. Purple xmax maps approximately752.7. Preserve the top at0 because the front/rim appears clipped at the upper-right. Do not cut to4 solely to separate overlapping reference rectangles. Other side shifts are about one native pixel and not clearer than the current visible-extents judgment. |
| image88 R050 / cyan | [750,434.03,834,461.37] | **[750,434.03,834,455.5]** | Old lower edge extends into lower R051; cyan follows their separation at approximately455.3. Preserve observed right corner(832.77,455.2), which remains inside. |
| image88 R051 / purple | [802,451.99,830.5,475] | **[808,455.5,830.5,475]** | Existing lower sliver begins right of the gripper near808 and below the seam near455.5. Preserve its right/bottom, consistent within marker thickness and blur. |

This changes four box coordinates across three existing rows. R022 stays unchanged. **All corner coordinate and visibility tokens must remain unchanged.** R001 retains both visible corners; R022 retains left only; R050 and R051 retain right only. No inferred hidden point is justified.

## Quantitative mapping of the screenshots

Original crop bounds are verified from R115 `case-manifest.json`: E07 image53 `[591,0,790,61]`, E12 image88 `[686,424,898,488]`. A four-parameter x/y scale and translation was fit between original grayscale pixels and the screenshot photo, excluding colored strokes and surrounding text. Robust fitting yielded median absolute grayscale residuals **0.768/255** and **0.694/255**; 95th-percentile residuals were2.550 and2.413. This supports the crop registration, not physical-edge precision.

Colored centerline estimates, rounded for interpretation:

| Screenshot / color | Existing row | Approximate native centerline rectangle | Stroke half-width in native pixels |
| --- | --- | --- | --- |
| 478284 / green | image53 R022 | [637.1,0.5,682.5,9.4] | about0.8–1.0 |
| 478284 / purple | image53 R001 | [640.8,3.8,752.7,38.9] | about0.9–1.0 |
| 478285 / cyan | image88 R050 | [750.4,433.8,833.7,455.3] | about1.2–1.3 |
| 478285 / purple | image88 R051 | [807.9,455.5,831.2,474.8] | about0.6–0.9 |

The centerlines are measured marks, not automatically valid boxes. In particular, the R022 left/right difference exceeds paint thickness but the original physical extrema remain unclear; this is a genuine unresolved boundary judgment, not an assertion that the existing box is exact. The R001 top stroke could be an approximate rectangle drawn inside the photograph rather than evidence that all visible front material begins at y4. A front's bounding envelope can overlap its neighbor's envelope even when they are separate instances.

The registration's intensity sampler uses pixel-center indices with an extra−0.5 offset. For box/point geometry use `(screenshot_coordinate−translation)/scale+crop_origin` without that offset. `independent-review.json` preserves the transforms, color-support spans, hashes and exact source rows.

## History and neighboring labels

- R67 restored image53 currentR022 from oldR37 row1. R102 explicitly judged its slanted lower contour and left termination distinct from the band below. See `docs/thesis/partial-inclusion-r67.md` and `docs/thesis/research-inclusion-r102.md`.
- Image53 R001 has visible lower junctions(645.05,37.35) and(749.13,18.83). Their positions do not force the box's right/bottom extrema to equal those landmarks.
- Image88 R049 already covers the front above R050: approximately[749.99,407.5,834,439]. R050 and R051 are consecutive existing rows. R051 has known lower-right junction(829.27,474.11).
- The image88 R057 discussed in R110/R111 is a different lower sliver near[508,598,515,615]; it must not be confused with this screenshot's R051.

## Uncertainty and next use

1. Apply only the supported nominal box edits after root review; retain R022 and all corner tokens.
2. Run the normal whole-image frozen-output rematching and coordinate sensitivity after the annotation proposal is frozen. Count changes would be reference effects, not a trained-model improvement.
3. For sensitivity, explicitly report whether a perturbation would put a known point outside the box. R050 ymin/ymax perturbations must not silently alter its known corner. Choosing the best-performing perturbed coordinate would invalidate this physical review.
4. Include all neighboring references in the updated cropped PDF. If R022's two side boundaries are subsequently adjudicated, treat that as a separately recorded edit.
5. There is no unresolved question that currently changes the instance count, class definition or architecture. The remaining uncertainty is boundary placement in blurred/clipped material.

## Files

- `independent-review.json`: frozen proposal, mapping, original rows and source hashes.
- `screenshot-registration.json`: intensity-registration fit parameters and residuals.
- `estimate_mapping.py`, `freeze_review.py`: reproducible local inspection calculations.
- `native-axis-53.png`, `native-axis-88.png`: original pixels enlarged by nearest-neighbor with coordinate rulers; no enhancement or generated detail.
- `original-53-nearest.png`, `original-88-nearest.png`: broader original-pixel context crops.

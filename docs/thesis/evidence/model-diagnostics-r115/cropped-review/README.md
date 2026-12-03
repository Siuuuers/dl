# Cropped review of missed fronts and extra detections

`missed-extras-cropped-review-r115.pdf` is a five-page A4 review of the saved R113 candidate's primary one-to-one outputs: **10 misses, zero duplicate extras and 15 other extras**. It presents five cases per page, with identical original-image crops in the reference and prediction columns. No new inference, training or label amendment is introduced.

## Reading the pages

- **M01-M10** are the ten misses, ordered by the R111 reference identity.
- **E01-E15** are all fifteen other extras, ordered by image and final prediction index.
- Yellow boxes and diamonds show the selected R111 reference and its known corner labels. Unknown reference corners are not drawn.
- Solid magenta shows a retained final output. For a miss, this is the maximum-IoU overlapping final output, if one exists; its caption states whether it matches another reference or is an extra.
- Dashed cyan shows a diagnostic dense proposal, not a delivered detection. It is the highest-scoring eligible proposal for score/suppression misses. M10 instead shows the highest-IoU proposal and explicitly labels it **ineligible** because its maximum overlap is below 0.50.
- Predicted corner circles are drawn only when finite, in-frame and confidence is at least 0.50. An absent marker is not filled in by the renderer.

For extra detections, the reference column shows the label with maximum positive IoU. This is a geometric comparison, not a physical ownership decision. E02 and E04 have zero reference overlap, so their reference panels contain no selected label. The PDF rounds scores and IoUs to three decimals; the manifest retains full values.

The header retains the relevant corner tradeoff: complete pairs within 5 pixels increase from 567 to 570 of 583, while the median error on the same available endpoint slots increases from 1.597 to 1.805 pixels. These are reused development observations, not a deployment decision.

## Sources and verification

The raw return is pinned to [PR191](https://github.com/Siuuuers/dl/pull/191), commit `b8afadf45667d936866471ad812a8bdc502f7b69`. The saved-output audit is pinned to [PR192](https://github.com/Siuuuers/dl/pull/192), commit `e28411474bb8acf33afa50708c33c40fc0e3fbe9`.

`case-manifest.json` records all 25 case identities, pages, rows, original crop coordinates, boxes, corner values, proposal/final anchor IDs, selection rules, input hashes and image hashes. All twenty original development photographs and their R111 label files are verified. Images are cropped by integer coordinates and embedded as original RGB bytes, without resampling or color adjustment; boxes and markers are PDF vector overlays.

`quality-review.json` records the five-page visual inspection and artifact checks. All 25 expected case headings occur in order, all embedded crop pixels match their original-byte hashes, the used TrueType fonts are embedded, and no text character extends beyond a page. Every page was rendered at 150 dpi and inspected for label readability, alignment, overlaps and clipping.

## Reproduce

Run the generator from the repository root. Dependencies: Python, NumPy, Pillow and ReportLab. ReportLab's bundled Vera TrueType fonts are embedded automatically; no system font path is required.

```bash
python scripts/build_missed_extras_review_r115.py \
  --evidence /absolute/path/to/recovered-r113-evidence \
  --analysis /absolute/path/to/r114-analysis-output \
  --images /absolute/path/to/original-validation-images \
  --output /absolute/path/to/review-output
```

The evidence root contains `staging.json`, `references/` and `evaluation/`. The analysis directory contains the pinned R114 `summary.json`, `actual-extras.json` and `all-reference-stages.json.gz`; the published R114 evidence directory is also suitable. The image directory contains the original `<image_id>.png` validation photographs. The program verifies all required input identities before writing the PDF and case manifest.

For visual review with Poppler:

```bash
mkdir -p /absolute/path/to/review-output/tmp/pdfs
pdftoppm -png -r 150 \
  /absolute/path/to/review-output/missed-extras-cropped-review-r115.pdf \
  /absolute/path/to/review-output/tmp/pdfs/page
```

PDF SHA-256: `4d3af16c41202281239b4967945b13f87c93584a737045da464fb8bd8f5888d4`.

# R102 PDF validation

Final PDF: `cassette-boundary-inclusion-review.pdf`; 10 pages; 8,646,167 bytes.

SHA-256: `0b04df16016db0ff3e4ff6975eb32e40c834de7937f1d78ed74beb0266ff50cd`

Builder SHA-256: `7e89568d0bde6cab8c3659b4d6e5816020a59e025f9235fa90205dbc277ca6f3`

All 10 pages were individually inspected as 120 dpi Poppler renders. After the final role-wording and neighbouring-corner fixes, pages 1 and 9 were re-rendered and visually inspected again; final PNGs for pages 2–8 and 10 are byte-identical to their inspected versions. No blocking visual issues remain. Page-specific render hashes and observations are in `pdf-validation.json`.

The review checked the original unmarked crops, user-marked thumbnails, exact before/after vector geometry, known reference points, held model boxes, eight-arm count table, four inclusion decisions, identifier resolution and all 16 exclusion subsets. All manifest-bound input hashes and original-image dimensions agree.

The supplied-detector regression remains explicit: P021 against new_000056/R015 changes from IoU 0.514 to 0.460; its match becomes a miss plus an other extra. The other seven aggregate count vectors remain unchanged.

All four inclusion candidates remain in the exported reference. R034 is unresolved; R036/P036 needs identity clarification. The R029 known point is intentionally omitted from the page 9 locator panel so it cannot be mistaken for an R034 corner. Exclusions and the zero-height-output filter are diagnostic and not promoted. No new inference or training was run for the PDF.

## Individual page inspection

- Page 1: All eight model rows, four inclusion recommendations and overlay legend are legible. The revised role sentence identifies Main QFL as the historical main detection candidate and the supplied detector as the unchanged benchmark. No overlap or clipping.
- Page 2: R030 unmarked original and user thumbnail are visible. The old/new vector box right edges differ as stated; historical raw candidate is explicitly not a returned detection. Labels and outcome table are clear.
- Page 3: R059 original, thumbnail and old/new left edges are clear. The gripper-adjacent patch stays visible; available right point remains unchanged. No overlap or clipping.
- Page 4: R015 original and marked thumbnail are clear. Fixed supplied P021 shows the adverse IoU change 0.514 to 0.460; the separate main/fresh outcome table is legible.
- Page 5: R001 original top strip is visible before overlays. The frame-clipped reference, single known corner and candidate overlay are distinguishable. Keep recommendation and caution are clear.
- Page 6: R034 original bottom band is visible before overlays. The unresolved retain status, zero known corners and matched-output table are clear. No label covers the narrow focus band.
- Page 7: R022 original top wedge precedes overlays. Very low scores use scientific notation and are legible; keep recommendation and coordinate caution are clear.
- Page 8: R023 original top strip precedes overlays. Focus tag sits below the clipped box; the known left corner and model box are visible. No overlap or clipping.
- Page 9: R036/P036 ambiguity and the two image regions are clearly separated. The neighbouring R029 box is grey and its known point is deliberately omitted from this locator panel; the caption explicitly says no R034 corner is available. The zero-height P035 line lies on y=720. No overlap or clipping.
- Page 10: All sixteen exclusion subsets and their denominators/counts fit on one page. Common-population, discrete sensitivity and output-validity caveats are readable. No overlap or clipping.

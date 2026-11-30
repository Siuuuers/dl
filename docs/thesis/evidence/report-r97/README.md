# R97 detection-focused report delivery

The current [manuscript](../../report.md) presents the historical QFL one-to-one method with post-clipping IoU 0.50 suppression as the main detection candidate. The main comparison uses the corrected 658-front reference throughout. It compares saved complete recipes across recorded CPU runtimes, rather than claiming an isolated QFL effect or a new common-runtime benchmark.

The delivered Word document has 13 pages, including its cover, abstract, contents, references and appendices. It contains 2 scientific tables, 4 editable numbered equations, 1 target figure, 27 decimal headings in the contents and 10 references. The original 12-point Times New Roman text, 1.15 spacing, Letter page and 25 mm margins are retained. NMS attribution is added at first use, and the earlier quarter-cell decoding convention is attributed to an existing source.

## Verification

- `source-validation.json` binds the current manuscript to the main-recipe, training-label and PR172 evidence. It recalculates the two tables, checks citation order and retained metadata, preserves equation expressions with their new ordering, and verifies the preceding edition's exact snapshots.
- `equation-layout-validation.json` checks all 4 native Word equations and their rendered placement.
- `headings.json` and `page-map.json` bind the contents to the final rendered pages.
- `visual-pages-01-03.json`, `visual-pages-04-08.json` and `visual-pages-09-13.json` record individual full-resolution inspection of every final page, bound to the document, PDF and page-image hashes.
- The [delivery receipt](../../report-validation-fyp-i.json) records the final document identity and aggregate checks.

These are document and transcription checks. The [main-recipe rescore](../main-recipes-r97/README.md), [label-reference rescore](../label-reference-r97/README.md), [PR172 audit](../r95-return-r97/README.md) and [frozen-gradient diagnostic](../foreground-background-r97/README.md) have separate scientific scopes and receipts. No formal novice-comprehension study is claimed. The prior edition remains in `docs/thesis/history/`, and no recognition default or published training source pin is changed by this delivery.

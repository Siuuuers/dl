# Condensed thesis delivery

30 November 2026, Asia/Hong_Kong.

**Passed.** The manuscript is shortened from 53 to 21 pages through substantive selection and synthesis, with the same page geometry and readable body typography. It contains the target definition, implemented method, supplied-model benchmark, controlled label/loss comparisons, current detection trade-offs and concise limits. Detailed experiments and future protocols remain in supporting notes.

| Item | Previous | Delivered |
| --- | ---: | ---: |
| Pages | 53 | 21 |
| Complete source words | 19,969 | 6,911 |
| Main body words | — | 5,498 |
| Abstract words | 287 | 232 |
| Contents headings | 50 | 29 |
| Data tables | 29 | 6 |
| Editable display equations | 6 | 4 |
| Explanatory figures | 1 | 1 |
| References | 41 | 15 |

Body text remains Times New Roman 12 point with 1.15 spacing, Letter portrait and 25 mm margins. All twenty-one pages were individually opened and reviewed. The contents map is stable, table headers are complete, and all four equations retain centered native Office Math with separate right-aligned numbers.

DOCX SHA256: `91355dc95b2f376339898e6a166601479c3ac53138c3a364f24ea7ffafba42d2`.

QA PDF SHA256: `e374e8f60a6e55ad6f30b8441fc23a15e5f0ac76af8926e8951b5a746f94af43`.

The Word file is the delivered artifact. Rendered PDFs and PNGs are layout-check intermediates.

## Evidence and scope

- [Full validation](../../report-validation-fyp-i.json).
- [Equation checks](equation-layout-validation.json).
- [Pages 1–7](visual-pages-1-7.json), [pages 8–14](visual-pages-8-14.json), [pages 15–21](visual-pages-15-21.json).
- [Editorial selection and evidence map](../../editorial-reduction-r94.md).
- [Previous complete report](../../history/report-r93.md) and [validation](../../history/report-validation-r93.json).
- [New guarded-fusion evidence](../next-hypotheses-r94/README.md).

The validator checks all six compact tables against the exact preceding report and preserves the hashes of historical scientific artifacts. It retains adverse annotation-reference comparisons and distinguishes the supplied checkpoint from a paired native-loss control. The new cached guarded-averaging sentence is checked separately against its frozen protocol and result. The validator makes no model forward or optimizer update. Native preparation checks for the new training experiment have their own evidence and do not establish recognition accuracy.

The [delivery validator](../../../../scripts/verify_thesis_delivery_r94.py) accepts `--source-only` for a source/evidence check. Final delivery additionally requires the Word file, render directory, measured page map, heading manifest, equation receipt and individual final-page receipts. The historical validators retain their old manuscript contracts and are not the active gate for the deliberately condensed edition.

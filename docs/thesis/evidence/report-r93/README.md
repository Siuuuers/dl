# R93 thesis delivery validation

30 November 2026, Asia/Hong_Kong.

**Passed.** The updated manuscript reports the completed PR166 frozen-batch diagnostic and the three fixed cached head-fusion experiments. It distinguishes saved numerical verification from native execution receipts, and completed experiments from the proposed next training comparison.

## Final document

| Item | Verified result |
| --- | --- |
| Pages | 53 |
| Abstract | 287 words |
| Linked contents entries | 50, all matching stable final page numbers |
| Data tables | 29, including all 27 previous table bodies unchanged |
| Major equations | Six centered, numbered, editable native Word equations |
| Figure | One, preserved |
| References | 41 in first-citation order |
| Body | Times New Roman, 12 point, 1.15 spacing |
| Contents | Existing 11-point font, compact spacing fitting all entries on one page |
| Visual inspection | Every final page individually reviewed at full resolution |
| DOCX SHA256 | `41d38a87b3667e11bd71d439406a5f16fedcaefc91cbcedd51d16fe0cb4de744` |
| QA PDF SHA256 | `c68809e08f3fd8a030f92fc81a051fd44e7a813b56845713656804a90fdfc8c1` |

The Word document is the user-facing deliverable. The PDF and PNGs are layout-check intermediates. Section 7.24 and Table 26 describe the gradient diagnostic. Section 7.25 and Table 27 report fusion. Appendix tables are renumbered to 28 and 29, including their prose references. The previous manuscript, bibliography and validation remain in [R92 history](../../history/report-r92.md).

## Bound checks

- [Full delivery record](../../report-validation-fyp-i.json).
- [Equation layout](equation-layout-validation.json).
- [Visual pages 1–18](visual-pages-1-18.json).
- [Visual pages 19–36](visual-pages-19-36.json).
- [Visual pages 37–53](visual-pages-37-53.json).
- [PR166 numerical audit](../training-batch-r93/README.md).
- [Fusion replay and protection cases](../head-fusion-r93/README.md).

The [delivery validator](../../../../scripts/verify_thesis_delivery_r93.py) retains the earlier scientific and notebook gates, binds 158 historical files, checks the completed PR166 return separately from its immutable preparation records, reconstructs the fixed fusion choices and verifies gained/lost front identities and useful-background protections. It makes no model forward, parameter backward or optimizer update.

During visual review, an appendix prose reference still named the former Table 26. It was corrected to Table 28. The document was regenerated and rerendered. All fifty heading locations remained stable. Page 51 was reopened and reviewed, while the other 52 final page PNGs were verified byte-identical to the images already individually reviewed. The final visual receipts bind the corrected document and PDF hashes above. An explicit source gate now prevents those stale appendix table references.

## Reproduction

Use the repository's document runtime with python-docx and PyMuPDF installed. Generate the Word document and heading manifest using `scripts/build_thesis_docx_r56.py`, render it, rebuild with the measured page map and render again. Verify equations and individually review every final page. Then run:

```bash
python -B scripts/verify_thesis_delivery_r93.py \
  --docx /path/to/cassette-vision-fyp-i-report.docx \
  --render-dir /path/to/final-render \
  --page-map /path/to/page-map.json \
  --headings /path/to/headings.json
```

`--source-only` checks source and numerical-evidence bindings without asserting final document delivery. It does not substitute for the rendered page and equation checks. The historical R92 notebook needs no rerun, and no new training notebook is prepared in this revision.

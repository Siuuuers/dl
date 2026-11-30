# One-to-one investigation report delivery

This revision adds Section 7.23 and Table 25 to the manuscript. It preserves all twenty-six previous data-table bodies, six editable numbered equations, the figure and thirty-nine bibliography entries. The report now has twenty-seven data tables and forty-eight linked contents entries. Appendix tables are renumbered to 26 and 27.

The final Word render contains fifty pages. Contents spacing is slightly tightened, with the same font and unchanged body styles, so all entries fit on one contents page. Every final page was individually opened at full resolution. The three visual receipts record exact PNG, PDF and DOCX hashes. No clipping, overlapping text, broken glyphs or footer collisions were found. Multi-page tables repeat their headers.

| Record | Scope |
| --- | --- |
| [Equation layout validation](equation-layout-validation.json) | Source/Word/PDF identities, six native display equations and their rendered geometry |
| [Visual pages 1–18](visual-pages-1-18.json) | Title, abstract, contents, figure, equations and early results |
| [Visual pages 19–36](visual-pages-19-36.json) | Intermediate and later experimental results, including repeated table headers |
| [Visual pages 37–50](visual-pages-37-50.json) | Current-head table, new residual analysis, discussion, conclusion, references and appendices |
| [Complete delivery validation](../../report-validation-fyp-i.json) | Manuscript preservation, historical science, new residual evidence, prepared notebook, actual bootstrap and final document |

The [R92 validator](../../../../scripts/verify_thesis_delivery_r92.py) supports `--source-only` for manuscript/evidence checks without the Word render. Full validation additionally requires the final `--docx`, `--render-dir`, `--page-map` and `--headings`, plus the equation and all-page visual receipts.

The [preceding R91 manuscript](../../history/report-r91.md), [bibliography](../../history/bibliography-r91.json) and [delivery receipt](../../history/report-validation-r91.json) remain exact snapshots. This delivery adds completed cached measurements and a prepared experiment. It does not report execution of the new four training-mode graphs or a newly trained recognition improvement.

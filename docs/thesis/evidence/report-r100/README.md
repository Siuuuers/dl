# R100 thesis delivery validation

The [current validation](../../report-validation-fyp-i.json) binds the report source, bibliography, unchanged builder and final editable Word artifact. The R99 predecessor is retained in [history](../../history/report-validation-r99.json).

The document remains 26 physical pages: an unnumbered cover, roman i–vi and Arabic 1–19. The main body has 3098 whitespace-separated source tokens under the same convention that gave 2968 for R99. The abstract remains 211 words. Both data tables, all four editable equation expressions and all ten bibliographic entries match R99.

- [Format and navigation checks](format-validation.json) verify A4, 25 mm margins, single-sided layout, 12-point double-spaced prose, captions, page labels, all 29 navigation links and the exact acknowledgements.
- [Equation checks](equation-validation.json) verify the four native OMML equations and their rendered positions.
- [Individual page review](visual-review.json) records every page and its final PNG hash. Pages 1 and 2 were visually reviewed in the preceding render and verified byte-identical in the final corrected render. Pages 3 through 26 were opened individually from the final corrected render.
- [Headings and captions](headings.json) and [physical page map](pages.json) record the populated Contents, List of Figures and List of Tables. Extraction from the final PDF matches the populated map.
- [Substantive review](substantive-review.json) checks the new recognition result and its scope against the audited returned evidence.

No source, typography or layout adjustment was required beyond the parent manuscript edits. The rendered PDF and PNG files are internal QA. The user deliverable is the editable Word report.

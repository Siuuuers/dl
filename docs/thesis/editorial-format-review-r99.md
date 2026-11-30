# R99 thesis format and evidence review

30 November 2026, Asia/Hong_Kong.

## Reader facing changes

The title is **Improving Embedding Cassette Detection with Reviewed Annotations and Quality Focal Loss**. The introduction identifies embedding cassettes, the requested visible front and lower corners, and the image-recognition scope. Background now includes the model outputs, QFL equation and distinction between training assignment and inference suppression. Methodology retains the full-image implementation and its controls. The main QFL candidate and its recorded operating threshold remain unchanged.

The report follows the user's A4, 2.5 cm margin, single-sided, double-spaced requirements. Body text, captions, tables and references use 12-point Times New Roman. All data tables are monochrome. The title page is unnumbered. Abstract, Contents, List of Figures, List of Tables and the supplied Acknowledgements use roman i–vi. Main numbering begins at Introduction, Chapter 1, page 1. The two balanced Contents pages include all 26 numbered chapter/subsection entries and exclude front matter. The figure and two tables have chapter-based captions in the requested positions. All four equations remain editable and centered.

The user's three acknowledgement paragraphs are preserved exactly, including Professor Hongsheng LI, Professor Huxin GAO and Professor Thierry BLU. No unsupported author or student details are inserted.

## Scientific clarifications

The main comparison consistently uses 658 corrected front annotations. Its counts remain supplied 37/5/55, adapted 21/5/45 and QFL 21/1/27 for misses/duplicates/other extras. The two data tables, all four equation expressions and ten bibliography entries are identical to R97 apart from labels and placement. Earlier references and adverse rankings remain in the appendix.

The added subgroup result makes the remaining task visible: all 583 complete-corner fronts are detected, but only 54/75 fronts with fewer than 2 annotated corners are detected, or 72.0%. The report does not describe this as measured occlusion severity.

The training/development audit verifies no identical image IDs, encoded files or decoded RGB photos across 142 training and 20 development images. The supplied model card nevertheless records epoch-173 selection by validation loss on those same 20 photographs. Their subsequent reuse for annotation and method selection is now explicit. Exact-photo separation does not establish capture-session independence.

A single retrospective cached-output probe compares the existing NMS 0.50 cutoff with 0.44, chosen from the remaining duplicate's mutual overlap. It removes the duplicate but loses 2 real partial fronts, changing 21/1/27 to 23/0/27. Higher-scoring unmatched boxes suppress the useful predictions. The report records this adverse result in one short paragraph. No model inference, training or application-default change occurred in the probe.

The recovered R98 notebook and full CPU evidence are separately reviewable. Its full-resolution GPU trial, 30-epoch paired training and final recognition evaluation remain pending. The CPU update-direction finding stays in the research note. It is not presented as a new recognition improvement or as proof that exponent-one weighting caused past losses.

## Size and validation

The main body grows from 2599 to 2968 whitespace-separated source tokens, including equations and table tokens. The abstract is 211 words. There are still 2 data tables, 4 equations, 1 target figure and 10 references. The 26-page Word edition comprises a cover, 6 front-matter pages and 19 Arabic pages including references and appendices. Page growth follows the required double spacing and new front matter.

The [validation](report-validation-fyp-i.json) binds the exact source, builder, bibliography and final DOCX. All 26 final page PNGs were reviewed at full resolution. Following the final NMS paragraph, physical page 19 was reopened and the other 25 pages matched their reviewed predecessors byte for byte. Actual headings/captions agree with the populated Contents and lists. All 29 internal links resolve. Structural checks cover page size, margins, numbering, double spacing, table colors and editable equations. The check is based on native OOXML and LibreOffice rendering, not a Microsoft Word device test.

The [R97 manuscript](history/report-r97.md), requirements, bibliography, source map and validation are preserved in history. The living thesis guide and experiment guide now distinguish completed returns from the prepared R98 experiment. The source map includes the split audit and suppression probe. The prepared publication is a draft review, with no merge or application promotion. Automatic approval review blocked the new-branch push because it did not accept prior publication consent as explicit authorization for this exact payload. The revised Word report has been delivered privately. On 1 December 2026, the user explicitly approved publication of the completed package and a draft PR without merging. The package is published in [draft PR #174](https://github.com/Siuuuers/dl/pull/174). Publication used the connected GitHub app because the local Git client had no authenticated credentials; the initial public commit `d9aac18b7080c89c83d3a772d51ebf706c2f197e` has the exact reviewed tree `aaff892bdabca87ad75159766ac336f7125ec4e2`. The notebook's executable source pin remains unchanged, and the current guides use this public delivery commit. The user also clarified that downstream robot-action checks are outside the project's responsibility and unspecified. That clarification is recorded in requirements; the validated manuscript already limits its claims to recognition and needs no body change.

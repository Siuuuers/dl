# Embedding cassette recognition thesis

Updated 1 December 2026, Asia/Hong_Kong.

The [current report](thesis/report.md) is titled **Improving Embedding Cassette Detection with Reviewed Annotations and Quality Focal Loss**. It explains the physical target, annotation procedure, implemented QFL one-to-one method and measured trade-offs. The report keeps 2 data tables, 4 editable equations, 1 target figure and 10 references. Detailed diagnostic records remain outside the manuscript.

The [formatting requirements](thesis/requirements.md) now follow the user's A4, 2.5 cm margins, 12-point double-spaced text and monochrome tables. Abstract, Contents, List of Figures, List of Tables and the supplied Acknowledgements use roman page numbers and are excluded from Contents. Introduction begins Chapter 1 and Arabic page 1. Captions and equations use chapter-based numbering.

On the corrected 658-front reference, the supplied / earlier adapted / QFL methods give misses, duplicates and other extras of **37/5/55**, **21/5/45** and **21/1/27**. QFL's overall detection rate is 637/658 (96.8%), but only 54/75 fronts with fewer than 2 annotated corners are detected (72.0%). The same 20 images selected the supplied checkpoint and supported later development. They are not an independent final test.

The R98 full-resolution resource trial, paired 30-epoch training and evaluation have **completed in [PR #175](https://github.com/Siuuuers/dl/pull/175)**. The [independent return audit](thesis/research-r98-return-r100.md) gives **24/1/27 → 29/0/23** for the fresh one-to-one pair. All 5 newly missed fronts retain eligible boxes below the score cutoff. The removed duplicate's owner is itself lost. This fresh control is distinct from the historical main candidate above. The [source-pinned notebook](../notebooks/baomai_optimizer_observer_r98.ipynb) remains available for optional reproduction, with no rerun required.

The [failure-property investigation](thesis/research-failure-properties-r100.md) combines the historical main candidate's geometry profile with original-image review. The [actual-update evidence](thesis/evidence/optimizer-return-r100/README.md) records fixed-feature classifier decreases despite an individual foreground term asking for an increase, without attributing later missed detections to particular updates. Detailed case records remain outside the manuscript.

Start with the [thesis guide](thesis/README.md), [source map](thesis/report-source-map.md), [experiment guide](thesis/experiments.md) and [Word validation](thesis/report-validation-fyp-i.json). Misses, duplicates and other extras remain primary, with corner precision secondary. The preceding [R99 manuscript](thesis/history/report-r99.md) and its requirements are preserved in history.

The user confirmed on 1 December 2026 that downstream robot-action checks are outside this project's responsibility and unspecified. The recognition study assumes no particular approval or control architecture. The completed R99 package is available in [draft PR #174](https://github.com/Siuuuers/dl/pull/174), and the GPU optimizer return is available in [PR #175](https://github.com/Siuuuers/dl/pull/175).

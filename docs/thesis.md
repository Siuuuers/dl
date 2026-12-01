# Embedding cassette recognition thesis

Updated 1 December 2026, Asia/Hong_Kong.


## R104 runnable initialization experiment

The [new four-cell notebook](../notebooks/baomai_initialization_r104.ipynb) compares the supplied cassette checkpoint with the verified original generic pose initializer under identical reviewed labels and a fixed 200-epoch budget. [Constructor, paired CPU-prefix, recovery and notebook checks](thesis/evidence/initialization-r104/README.md) pass. The GPU training and its recognition result remain pending. The [research note](thesis/research-initialization-r104.md) records the hypothesis, exact budget and limits.

A [focused training-label review](thesis/evidence/initialization-r104/training-label-review.md) inspects ten rows in six original photographs. Eight have no supported amendment and two need instance-ownership adjudication. No label is changed. Follow the [current experiment guide](thesis/experiments.md#current-training-experiment-supplied-versus-generic-initialization). The source-bound R100 Word manuscript below remains unchanged.

## R103 initialization and context addendum

The [new investigation](thesis/research-initialization-context-r103.md) recommends preserving visible-front labels and comparing a fresh generic-pretrained start with the supplied cassette initializer. Recent paired experiments already restart independently from the supplied checkpoint. They are not random initialization. The [lineage evidence](thesis/evidence/initialization-context-r103/training-lineage.md) records the supplied model's declared COCO ancestry, actual training cohorts, native-source behavior and the current 80-update fine-tuning budget.

The completed geometry experiment keeps all predictions and 658 R102 references fixed in membership, then hypothetically pads the 75 partial boxes. Main QFL misses/duplicates/other extras change from 20/1/26 to 19/1/25 at 5 pixels and 48/0/55 at 10 pixels. This demonstrates sensitivity to the requested target extent, not improved recognition. The detector already receives rack pixels in its full-image input. No padded annotations or new model are adopted. The user withdrew the R036 identifier as a typo without mapping it to another row. The [prospective training protocol](thesis/evidence/initialization-context-r103/initialization-comparison-protocol.md) and literature stay outside the frozen Word manuscript.

## R101 annotation-review addendum

The latest [human-marked annotation review](thesis/research-annotation-targets-r101.md) amends 4 rows in 3 photographs, preserving the same 658 fronts and 20 development images. The new [R101 reference](../data/reviews/fronts-2026-12-01-r101/manifest.json) contains 1224 known corners instead of R73's 1223, with the same 583 complete-corner fronts. Its [review evidence](thesis/evidence/annotation-review-r101/) records the missed/unmatched PDF, original-pixel amendments, saved-output replay and coordinate sensitivity. No model inference or training is repeated.

Under R101, unchanged historical main QFL predictions give **20 misses / 1 duplicate / 26 other extras**, matching **638/658 fronts (96.96%)**, including **55/75 partial fronts (73.33%)**. The fresh R98 one-to-one pair gives **23/1/26 → 29/0/23**, with 6 lost fronts and no gains. The R73 comparison remains 24/1/27 → 29/0/23 with 5 losses. These are reference-dependent results from the same outputs. The amendment also worsens both one-to-many detection results and several five-pixel corner counts, and those adverse outcomes are retained.

All detection counts and match assignments are stable across the declared discrete -2/0/+2-pixel coordinate grid. One complete pair's five-pixel result is sensitive to the moved corner. The [residual profile](thesis/evidence/annotation-review-r101/residual-profile.json) leaves 13 main-model misses among 64 partial fronts with shorter box side above 16 pixels, so the next review checks visible-material ownership and wide unmatched boxes alongside matched controls. Neither the size slices nor model disagreement alone establish annotation error or insufficient data.

## Retained R100 manuscript and historical studies

The [R100 report](thesis/report.md) is titled **Improving Embedding Cassette Detection with Reviewed Annotations and Quality Focal Loss**. Its manuscript and Word delivery remain frozen with their R73 primary comparison pending a separately rendered manuscript revision. It explains the physical target, annotation procedure, implemented QFL one-to-one method and measured trade-offs. The report keeps 2 data tables, 4 editable equations, 1 target figure and 10 references. Detailed diagnostic records remain outside the manuscript.

The [formatting requirements](thesis/requirements.md) now follow the user's A4, 2.5 cm margins, 12-point double-spaced text and monochrome tables. Abstract, Contents, List of Figures, List of Tables and the supplied Acknowledgements use roman page numbers and are excluded from Contents. Introduction begins Chapter 1 and Arabic page 1. Captions and equations use chapter-based numbering.

On the historical R73 658-front reference used in R100, the supplied / earlier adapted / QFL methods give misses, duplicates and other extras of **37/5/55**, **21/5/45** and **21/1/27**. That QFL detection rate is 637/658 (96.8%), including 54/75 fronts with fewer than 2 annotated corners (72.0%). These historical counts are retained separately from the R101 addendum above. The same 20 images selected the supplied checkpoint and supported later development. They are not an independent final test.

The R98 full-resolution resource trial, paired 30-epoch training and evaluation have **completed in [PR #175](https://github.com/Siuuuers/dl/pull/175)**. The [independent return audit](thesis/research-r98-return-r100.md) gives the historical R73 comparison **24/1/27 → 29/0/23** for the fresh one-to-one pair. All 5 newly missed fronts in that comparison retain eligible boxes below the score cutoff. The removed duplicate's owner is itself lost. This fresh control is distinct from the historical main candidate above. The [source-pinned notebook](../notebooks/baomai_optimizer_observer_r98.ipynb) remains available for optional reproduction, with no rerun required.

The [historical failure-property investigation](thesis/research-failure-properties-r100.md) combines the historical main candidate's geometry profile with original-image review. Its dated R101 addendum withdraws the earlier R032 disconnected-material interpretation while preserving the old-reference evidence. The [actual-update evidence](thesis/evidence/optimizer-return-r100/README.md) records fixed-feature classifier decreases despite an individual foreground term asking for an increase, without attributing later missed detections to particular updates. Detailed case records remain outside the manuscript.

Start with the [thesis guide](thesis/README.md), [source map](thesis/report-source-map.md), [experiment guide](thesis/experiments.md) and [Word validation](thesis/report-validation-fyp-i.json). Misses, duplicates and other extras remain primary, with corner precision secondary. The preceding [R99 manuscript](thesis/history/report-r99.md) and its requirements are preserved in history.

The user confirmed on 1 December 2026 that downstream robot-action checks are outside this project's responsibility and unspecified. The recognition study assumes no particular approval or control architecture. The completed R99 package is available in [draft PR #174](https://github.com/Siuuuers/dl/pull/174), and the GPU optimizer return is available in [PR #175](https://github.com/Siuuuers/dl/pull/175).

# Thesis clarity and evidence review

Updated 30 November 2026, Asia/Hong_Kong.

## Judgment and scope

The concise manuscript explains a defensible recognition study: define the visible cassette front, adapt a supplied full-image detector, measure missed fronts and unwanted outputs separately, and investigate why focused changes help some cases while harming others. It is suitable for an undergraduate electronic-engineering audience after a few short definitions and method distinctions. This judgment comes from an assistant readability review, not a measured comprehension study with an unfamiliar human reader.

The claims are supported at different levels. Literature supports the methods and known limitations. Saved project measurements support the reported results on the named development collection. Source inspection and implementation checks support the stated code behavior. These forms of evidence do not establish universal recognition accuracy, physical robot accuracy, or a completed benefit from the currently running training experiment.

The [preceding concise source](history/report-r94.md), [bibliography](history/bibliography-r94.json) and [delivery record](history/report-validation-r94.json) are preserved. The current changes add no experimental table or development roadmap to the manuscript. It retains six data tables, four editable equations and fifteen references.

## Changes made for the reader

The opening now states the software contract directly: a camera image enters, and each reported front has a rectangle, object-confidence score and up to two accepted lower-corner coordinates. Camera-to-robot mapping and arm control remain outside this image-recognition study.

Section 5.2 identifies the reviewed-label adapted detector with optional reflected-corner averaging as the method in the supplied-model benchmark. The filtered QFL one-to-one recipe is a separate reference for later experiments. These are distinct trained models and comparisons, and their result counts should not be combined.

The report defines a prediction head as an output branch, explains foreground and background as assignment categories for candidate predictions, and describes the quality target as held fixed when calculating gradients. The one-to-one branch retains **at most one** positive per front. It does not guarantee an assignment for every target, even though every target received one in the reported diagnostic.

Section 6 now introduces its heatmap as a two-dimensional corner grid within a crop and identifies it as part of the rejected local refiners. This prevents the ideal coordinate simulation from being mistaken for the selected full-image detector or for a recognition test.

The conclusion now calls the union result five **more matches overall**. The score-ordered union gains six identities and loses one, while the priority union gains five and loses none. Their identical net miss count does not mean identical behavior.

The seed-reversal statement now names the corrected 658-front reference. Under the older reviewed reference, the second pair has no miss change rather than an adverse change, so the stated reference is essential to the strict reversal claim.

## Literature audit

The review checked every retained reference and its manuscript use against primary publications or official documentation. The detailed records are [references 1–8](evidence/reader-audit-r95/citations-1-8.json) and [references 9–15](evidence/reader-audit-r95/citations-9-15.json). They distinguish direct paper statements, project adaptations, source-code evidence and access limits.

| Item | Evidence and correction |
| --- | --- |
| Quality Focal Loss | The GFL paper learns a joint class and localization-quality representation with continuous targets. The report uses that precise wording. Its equation agrees with QFL at exponent two. The project retains native pose targets and geometry, so it remains an adaptation rather than a reproduction of the complete GFL detector. |
| Classification confidence | Guo et al. study classification calibration. The report now explicitly says that this does not calibrate the cassette model's corner scores. |
| Reflected-view averaging | Simple Baselines averages heatmaps before locating landmarks. The cassette method averages associated decoded corner coordinates. The difference is now explicit. |
| Test-time aggregation | Better Aggregation demonstrates net gains alongside individual errors in classification. Its motivating principle is distinguished from the cassette experiment. |
| Task alignment | TOOD supplies the box-quality alignment principle. The pinned native pose implementation supplies the available-corner extension and unknown-corner behavior. |
| Native one-to-one assignment | Official Ultralytics v8.4.182 sets the final assignment top-k to one and intersects it with the positive mask. This supports zero or one final positive per target. Fresh official source hashes match the project's saved head, loss and assignment pins. |
| TOOD metadata | The IEEE DOI uses publisher pages 3490–3499. The CVF copy uses 3510–3519. The manuscript now pairs the DOI with the publisher pages and the bibliography retains both ranges separately. |
| Other references | No further bibliographic correction was found. Existing limits for TIDE, Weighted Boxes Fusion, box voting, YOLO family documentation and paired benchmark variance remain. |

No paper is used as evidence that the project itself achieved a numerical result. The [source map](report-source-map.md) connects those claims to local experiment evidence. The [empirical-claim audit](evidence/reader-audit-r95/empirical-claims.json) checks the six tables and decisive result statements against the saved records without rerunning historical models.

## A useful completed investigation while training runs

The new question was whether aggregate gains are distributed across photographs or driven by one scene. The [photograph concentration audit](evidence/photo-concentration-r95/README.md) uses only fixed saved outputs, references and thresholds. It freshly rematches the main benchmark's saved boxes and reconstructs the later head comparisons from their published per-image ledgers. It makes no model calls or parameter updates.

The protocol was written before deriving the per-photograph results, but aggregate findings were already known. This is an exploratory descriptive check, not a confirmatory preregistered experiment. All comparisons contain seventeen photographs with annotated fronts and three empty photographs. These are not verified independent capture sessions.

### What the totals conceal

| Fixed comparison | Aggregate change in misses / duplicates / other extras | Gained / lost front identities | Main observation |
| --- | --- | --- | --- |
| Adapted benchmark versus supplied model, 654-front reference | −16 / 0 / −10 | 18 / 2 | Miss counts improve on eight nonempty photographs and tie on nine. Unchanged duplicate totals conceal improvements on three photographs and worsening on three others. |
| QFL one-to-one IoU 0.50 versus unchanged native one-to-many, 658-front reference | 0 / −3 / −17 | 4 / 4 | Other extras improve on six nonempty photographs and worsen on three. One photograph contributes twelve of the net seventeen fewer other extras. |
| QFL one-to-one IoU 0.50 versus QFL one-to-many IoU 0.50, 658-front reference | +2 / +1 / −14 | 4 / 6 | Other extras improve on eight nonempty photographs and worsen on two. The improvement retains a miss and duplicate cost. |

All three empty photographs have zero outputs in every selected arm. They remain visible in the audit instead of inflating the nonempty-photo tie counts.

For each metric, let the paired error-count difference on photograph i be d_i, with candidate minus control. Omitting one photograph changes the aggregate difference from the sum of all d_i to that sum minus d_i. This arithmetic measures sensitivity to one member of this collection. It is not a new training run, a confidence interval or a probability of future improvement.

| Fixed comparison | Miss-difference range after omitting one photo | Duplicate-difference range | Other-extra-difference range |
| --- | --- | --- | --- |
| Adapted versus supplied | −16 to −11 | −1 to +1 | −12 to −5 |
| QFL one-to-one versus unchanged native | −1 to +1 | −4 to −2 | −20 to −5 |
| QFL one-to-one versus filtered QFL one-to-many | +1 to +4 | 0 to +1 | −15 to −9 |

The main benchmark's miss and other-extra reductions survive every single-photo omission. The later one-to-one other-extra advantage also survives, although its size is concentrated in a few images. Its miss cost versus filtered one-to-many remains after every omission. These observations strengthen the descriptive account without converting it into evidence about new scenes.

## What is worth learning next

### Separate the source of uncertainty

[Bouthillier et al.](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf) distinguish sources of benchmark variance and explain pairing in Appendix C.2. Pairing helps isolate a treatment within a run. It does not make one or two seeds equivalent to a population of new training runs, and it does not create new capture diversity. The new per-photo diagnostic answers a different question from the paired seed studies, so both should retain their own interpretation.

[Dwork et al., Generalization in Adaptive Data Analysis and Holdout Reuse](https://proceedings.neurips.cc/paper/2015/hash/bad5f33780c42f2588878a9d07405083-Abstract.html) explain how repeated adaptive use can overfit an evaluation set. Their theoretical mechanisms are not implemented here. The practical implication for this project is narrower: keep calling the twenty reused photographs development data, keep new candidate rules fixed before a controlled comparison, and reserve a later independent capture group for a future generalization claim. Resampling the present images cannot undo the history of method and annotation selection.

### Distinguish annotation agreement from independent annotation evidence

[ObjectLab, Section 2](https://arxiv.org/html/2309.00832v1) uses out-of-sample model predictions from five-fold cross-validation to avoid a model's training-set overfitting bias when ranking suspicious labels. This project borrows the idea of directing review toward disagreements. It does not reproduce that independent ranking evaluation.

The existing reference reversals make one further question useful: would an independent annotator, applying the written visible-front definition without model scores or candidate names, agree about included partial fronts and their visible box extent? A small blind repeat review of already available difficult photographs could measure inclusion agreement, corner availability and boundary disagreement. It would provide annotation evidence, not new capture diversity. No such agreement result is claimed, and no label is changed merely because a model disagrees with it.

### Read the running result through identifiable failures

The one-to-one background experiment remains pinned to executable source `e480f316ce85b950a07a073444db7b5cbf93d01d`. The notebook and its three source scripts are unchanged. Its return should be interpreted through misses, duplicate extras and other extras, the identities gained and lost, and the existing useful-background and original-recovery cases. The new photo-concentration diagnostic gives an additional descriptive view of where a change occurs. It is not a new selection threshold or a substitute for the fixed primary outcomes.

No extra training arm, fusion rule, confidence threshold or inference default is introduced in this review. The next scientific decision depends on the actual paired training return.

## Review and delivery records

- [Readability assessment](evidence/reader-audit-r95/reader-review.json)
- [Primary literature audit 1–8](evidence/reader-audit-r95/citations-1-8.json)
- [Primary literature audit 9–15](evidence/reader-audit-r95/citations-9-15.json)
- [Empirical claim checks](evidence/reader-audit-r95/empirical-claims.json)
- [Photograph-level protocol and reproducible analysis](evidence/photo-concentration-r95/README.md)
- [Current delivery validation](report-validation-fyp-i.json)

The Word report is rebuilt and checked using the same page geometry and readable typography. Its final page count, contents mapping, editable-equation validation and individual page-review records are bound to the delivered artifact. The compact manuscript remains distinct from this supporting review.

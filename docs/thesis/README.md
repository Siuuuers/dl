# Cassette vision Final Year Project I

Updated 1 December 2026, Asia/Hong_Kong.

## Current report and experiment

The R100 [report](report.md) retains **QFL with the existing one-to-one head and post-clipping NMS at IoU 0.50** as the main detection candidate. The unchanged supplied model and earlier adapted detector are its benchmarks. Reflected-corner averaging remains a separate study on the earlier detector, without assuming that its benefit transfers to QFL. The report contains 2 data tables, 4 essential equations, 1 target figure and 10 references. Chapters 2 and 3 explain the theory, measurements, chosen method and controls for a first-time reader. Percentages accompany their underlying counts, and large experimental ledgers remain in companion evidence.

The preceding [R99 report](history/report-r99.md), [requirements](history/requirements-r99.md), [source map](history/report-source-map-r99.md) and [validation](history/report-validation-fyp-i-r99.json) remain available. The current [source map](report-source-map.md) and [R100 editorial audit](editorial-return-review-r100.md) identify the new evidence. Formatting requirements retain A4, 2.5 cm margins, 12-point double-spaced text, roman front matter, Arabic main pages, chapter-numbered captions and the supplied acknowledgements. Final pagination and individual page review belong to the exact source bound by [delivery validation](report-validation-fyp-i.json).

The R95 background-exponent-one training comparison has **completed in [PR172](https://github.com/Siuuuers/dl/pull/172)** and its [return is audited](research-r95-return-r97.md). The [pinned notebook](https://colab.research.google.com/github/Siuuuers/dl/blob/41b72c5e094bd5b90f40cef0fdbe03b2b2349178/notebooks/baomai_one2one_background_r95.ipynb), [protocol](evidence/one2one-background-r95/protocol.json) and [preparation evidence](evidence/one2one-background-r95/README.md) remain unchanged for optional reproduction. No rerun is required. The bounded [frozen foreground/background parameter-gradient diagnostic](research-foreground-background-r97.md) has also completed: 4 training-mode graphs, 0 optimizer or EMA updates, and all model and random state restored. It is a local derivative measurement, not a new recognition result.

Misses, duplicate extras and other extras are primary. Duplicates are already included in total extras. Five-pixel corner precision is secondary. Naming the main manuscript candidate does not change the application's selected model or promote any experimental rule automatically.

The R98 full GPU resource trial, paired 30-epoch training and recognition evaluation have **completed in [PR #175](https://github.com/Siuuuers/dl/pull/175)**. For optional reproduction, use the unchanged [pinned optimizer-observer notebook in Colab](https://colab.research.google.com/github/Siuuuers/dl/blob/d9aac18b7080c89c83d3a772d51ebf706c2f197e/notebooks/baomai_optimizer_observer_r98.ipynb), published in [draft PR #174](https://github.com/Siuuuers/dl/pull/174). The finalized notebook is also available at `notebooks/baomai_optimizer_observer_r98.ipynb` and can be uploaded directly to Colab. The notebook delivery and its executable source have separate immutable pins. The user explicitly approved publication on 1 December 2026. No rerun is required.

## Findings that determine the next step

The [audited PR175 return](research-r98-return-r100.md) changes the fresh one-to-one pair from **24 misses / 1 duplicate / 27 other extras** to **29 / 0 / 23**. All 5 losses retain eligible top-300 boxes below 0.25, with no gained fronts. The removed duplicate belongs to `new_000010/R033`, which also becomes missed. Both arms miss the same complete-corner front, `new_000053/R002`, while the historical main candidate detects all complete fronts. These fresh endpoints do not replace the historical 21 / 1 / 27 benchmark. The [case-profile investigation](research-failure-properties-r100.md) examines size, visible material, borders and inaccurate extents without changing the evaluation set.

The [completed PR172 comparison](research-r95-return-r97.md) changes one-to-one output from **21 misses / 1 duplicate / 28 other extras** to **28 / 0 / 20** under the corrected 658-front reference. Other extras decrease by 28.6% (28 to 20), but misses increase by 33.3% (21 to 28). All 7 new losses retain eligible top-300 boxes below the fixed cutoff. Retrospectively recovering all 7 gives 21 / 1 / 29, and no candidate score threshold meets all 3 primary-control error limits together. Its one-to-many output improves modestly from 21 / 0 / 45 to 20 / 0 / 44. These results do not justify replacing the main historical QFL candidate.

The earlier [PR168 comparison](research-r94-return-misses.md) gives **24 / 1 / 27** for its own fresh QFL control and **33 / 0 / 20** for the half-BCE/QFL candidate. All 9 new losses retain eligible boxes below the fixed cutoff. R94 and R95 have different controls and recorded runtimes, so their candidates must be judged against their respective paired controls.

The completed [returned-checkpoint assignment diagnostic](research-returned-assignments-r96.md) finds a native one-to-one positive for all 9 PR168 losses in both models. Every candidate positive scores below its quality target. Its 17 CPU image forwards include 1 stopped numerical-correspondence check, with 0 backward passes or optimizer updates. These current reference-conditioned assignments are neither historical training-mask replay nor measurements of the later R95 checkpoints.

The [ordering diagnostic](research-quality-followups-r95.md) recovers 1 candidate suppression loss at the fixed gate, while the [head-fusion comparisons](research-next-hypotheses-r94.md) fail to improve all 3 detection counts together. The completed [foreground/background diagnostic](research-foreground-background-r97.md) measures the same 6 preselected training-batch targets at 2 final checkpoints. Each of the 12 observations has a score below its target and its own foreground term asks it to rise. Changing the background exponent from 2 to 1 lowers all 12 combined logit descent directions and flips 4 observations from upward to downward, not 4 distinct targets. The complete-gradient descent direction still locally decreases the aggregate foreground loss in all 8 objective/graph combinations. This supports investigating and protecting partial-positive shared-classifier directions before choosing another loss, without claiming aggregate foreground-loss ascent or reconstructing actual training harm.

The completed [R98 actual-update observations](evidence/optimizer-return-r100/observed-update-directions.json) examine 9 selected training targets in each arm at updates 5, 40 and 80. In 9 of the 16 observations whose individual foreground term asks for an increase, the actual fixed-feature classifier logit decreases. All 6 ordinary-gradient/actual-step sign reversals run downward-to-upward. The reverse pattern seen in the reduced-resolution CPU prefix is absent from these full-run captures. These selected training observations are not the 5 development losses, and fixed-feature changes do not measure the complete network's next-forward score. Cross-arm differences occur at different learned states and do not isolate a same-state causal loss effect. The original [R98 preparation note](research-optimizer-observer-r98.md) remains a historical protocol record.

## Main detection comparison

The primary reference now contains **658 fronts** on the same 20 development photographs. The [saved-recipe comparison](evidence/main-recipes-r97/README.md) first reproduces the historical measurements and then rescores the unchanged outputs consistently. Parentheses show relative error-count reductions against the supplied row.

| Method | Misses | Duplicate extras | Other extras |
| --- | ---: | ---: | ---: |
| Supplied model | 37 | 5 | 55 |
| Earlier adapted detector | 21 (43.2%) | 5 (0.0%) | 45 (18.2%) |
| QFL one-to-one with NMS | 21 (43.2%) | 1 (80.0%) | 27 (50.9%) |

QFL detects 637/658 fronts (96.8%). This includes all 583 complete-corner fronts but only 54/75 fronts with fewer than 2 annotated corners (72.0%). Against the earlier adapted detector it gains 4 fronts and loses 4 different fronts, despite the equal miss totals. Its 5- and 10-pixel complete-pair results are 565/583 and 582/583. The earlier adapted single view gives 566/583 and 582/583, and reflected-corner averaging gives 569/583 and 583/583 on that detector only.

The supplied/adapted outputs share the earlier CPU run, while QFL uses a separate saved CPU run with a different PyTorch version. The head and output filtering also differ. This is a **cross-runtime comparison of complete recipes**, not a causal estimate of QFL alone. The [earlier common-runtime benchmark](original-comparison.md), original 654-front measurements and full source/runtime hashes remain preserved.

Under each older reference, QFL has 6 more misses and 10 fewer extras than the supplied model. It has no more misses and fewer extras than the earlier adapted detector under all 4 references. Those adverse distinctions remain in the report's second table. The supplied epoch-173 checkpoint was already selected on these same 20 validation photographs, which later guided annotation and method development. The current training/development split has no identical photos, but capture independence is not established. The development results do not establish accuracy on independent captures or physical robotic positioning.

The [targeted cached suppression probe](research-suppression-probe-r99.md) also rejects a global IoU change from 0.50 to 0.44. It removes the sole duplicate but loses 2 further partial fronts, giving 23 / 0 / 27 with no change in the complete-pair count. The main 0.50 recipe is retained.

## Read and reproduce

| Entry | Purpose |
| --- | --- |
| [Report](report.md) | Reader-facing manuscript |
| [Completed optimizer-observer return](research-r98-return-r100.md) | Fresh paired results, gained/lost identities and actual-update interpretation |
| [Optimizer-observer audit](evidence/optimizer-return-r100/README.md) | Source binding, raw-array verification and saved-output replay |
| [Optional optimizer-observer reproduction](../../notebooks/baomai_optimizer_observer_r98.ipynb) | Unchanged four-cell source-pinned notebook, with no rerun required |
| [Failure properties](research-failure-properties-r100.md) | Geometry, original-image review and bounded next questions |
| [Requirements](requirements.md) | Current report, measurement and application requirements |
| [Source map](report-source-map.md) | Exact evidence behind the selected claims |
| [Notebook guide](experiments.md) | Completed returns, optional reproduction and the bounded gradient diagnosis |
| [Main recipe evidence](evidence/main-recipes-r97/README.md) | Consistent 658-front comparison and all 4 annotation references |
| [PR172 return](research-r95-return-r97.md) | Verified exponent-one comparison, 7 losses and score sensitivity |
| [Foreground/background diagnostic](research-foreground-background-r97.md) | Completed frozen 4-graph measurement and its local-direction limits |
| [Returned-checkpoint supervision](research-returned-assignments-r96.md) | Current assignments of newly lost fronts and numerical limits |
| [Quality and loss hypotheses](research-quality-followups-r95.md) | Completed ordering diagnostic and historical rationale for R95 |
| [Annotation definition](../annotation-definition.md) | Visible fronts, actual lower corners and unavailable points |
| [Earlier entry guide](https://github.com/Siuuuers/dl/blob/98d1dd582890ef741261c9302f1fe2317e18ea44/docs/thesis/README.md) | Complete historical experiment index |

The camera moves with the robotic arm and ordered consecutive frames can be supplied. The current 20 photographs are not a verified sequence. Recognition quality and simple full-image inference remain the scope. Capture timing and arm control are outside this study.

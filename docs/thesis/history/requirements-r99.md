# Final Year Project I report requirements

Updated 1 December 2026, Asia/Hong_Kong.

## Current editorial direction

The user requested a substantial reduction of the thesis on 30 November. The report must explain the problem, implemented method, decisive comparisons and supported conclusions. It is not a chronological experiment diary or a detailed development plan. This request supersedes the former requirement to retain all 29 tables, fifty headings, six equations and 41 references in the active manuscript.

The current R99 revision uses the title **Improving Embedding Cassette Detection with Reviewed Annotations and Quality Focal Loss**. Chapters 2 and 3 explain the theory and implemented method for a first-time reader. Background defines the outputs, measurements, quality-aware classification and assignment. Methodology explains the main detection candidate: reviewed-data QFL adaptation, the existing one-to-one head, score filtering and post-clipping NMS at IoU 0.50. Reflected-corner averaging is a separate study on the earlier adapted detector, without an assumed transfer to QFL. Keep 2 manuscript data tables: the main comparison and annotation-reference sensitivity. Retain 4 equations, 1 explanatory target figure and 10 cited references without shrinking the body type. Large diagnostic ledgers and prospective protocols remain in research notes. Page and word counts are editorial outcomes, not minimum targets. The [preceding R97 edition](history/report-r97.md) and its bibliography remain in history.

## Required report structure and presentation

The audience is an undergraduate Final Year Project I reader in Electronic Engineering, followed by Project II next semester. An institution-specific cover template and formal word or page limit have not been supplied. Do not invent author or student identifiers. The user's latest formatting and acknowledgement instructions supersede the previous Letter-paper, 1.15-spacing and omitted-acknowledgement settings.

| Section | Required purpose |
| --- | --- |
| Abstract | 150–300 words covering objectives, methods, main results and evidence limits |
| Contents | Main chapter and subsection entries with decimal section numbers and verified Word page numbers. Exclude all front matter. |
| List of Figures | Figure numbers, descriptive caption lead-ins and verified pages |
| List of Tables | Table numbers, descriptive caption lead-ins and verified pages |
| Acknowledgements | Preserve the user's supplied three paragraphs and professor names exactly |
| Introduction | Problem, aim and relevant published work |
| Background | Image features and outputs, annotation meaning, measurement equations, QFL theory and assignment justification |
| Methodology and Implementation | Data, selected recognition method, meaningful controls and evaluation |
| Simulation Results | Concise ideal-heatmap numerical check, clearly separate from recognition accuracy |
| Experimental Results | Supplied-model comparison, controlled label/loss findings and decisive output trade-offs |
| Discussions | Interpretation, practical limits and a brief research direction |
| Conclusions | Supported contributions and remaining limitation |
| References | External academic or professional works in IEEE first-citation order |
| Appendices | Reproduction settings, reference sensitivity and exact retained comparison procedures |

Use A4 portrait (210 by 297 mm), 2.5 cm margins on every side, single-sided layout, Times New Roman 12-point body text and double line spacing. Keep tables monochrome with black text and white backgrounds. Apply readable double spacing to prose, contents, captions, references and table text without fixed row heights. Preserve editable, centered equations with sufficient line height to avoid clipping. Do not shrink type to limit the page count.

The title page has no printed page number. Lowercase roman numbering starts at i on Abstract and continues through Contents, List of Figures, List of Tables and Acknowledgements. These are unnumbered headings and are excluded from Contents. Main Arabic numbering restarts at 1 on Introduction. Number the main chapters consecutively: 1 Introduction, 2 Background, 3 Methodology and Implementation, 4 Simulation Results, 5 Experimental Results, 6 Discussions, 7 Conclusions, 8 References and 9 Appendices. Contents retains the decimal subsection entries, with a deliberate two-page break if required by double spacing.

Front sections, Introduction, References and Appendices start on fresh pages. Main-body sections otherwise flow naturally. Use chapter-based figure, table and equation numbers. Figure captions appear below their images and table captions above their tables. The current figure is Figure 1.1, the tables are Tables 5.1 and 9.1, and the equations are (2.1), (2.2), (2.3) and (3.1). Contents and both lists must have actual populated page numbers that match the rendered document.

Major equations are centered, numbered and editable native mathematics with right-aligned numbers. Explain each equation's role immediately. Equation layout rows have automatic height and remain separate from captioned data tables. Every table and figure has a descriptive numbered caption. Headers, including “Photographs” and “Duplicates,” must remain readable without clipping. The [validation record](report-validation-fyp-i.json) binds the final source, contents map, equation layout, artifact hashes and individual review of every rendered page.

## Writing and sources

Write connected English prose for a reader unfamiliar with computer vision. Explain what a method receives, what it changes and how its result is measured. Define necessary terms near first use. Keep thresholds, comparison controls, denominators and material adverse findings visible when shortening the text.

Use numerals for measured quantities and `%` for percentages. Give counts with each principal percentage comparison and identify the baseline denominator. Distinguish a relative reduction in an error count from a percentage-point change in a rate. A large percentage based on a few duplicate outputs must not conceal the small underlying count.

Use no semicolons. Keep GitHub links, internal experiment codes, file hashes and detailed replay assurances out of the manuscript. Those belong in the [source map](report-source-map.md) and evidence notes. Explain the source's actual idea and this project's adaptation, without turning related work into a catalogue of methods.

Use IEEE bracketed numbers in first-citation order before sentence punctuation. Reuse numbers consistently. Every entry identifies 1 complete verified work with authors, title, venue, year and available pages, DOI or online source. Cite external principles and methods where used. The project's own settings, observations and derived percentages require traceable internal evidence rather than unrelated literature citations. Keep only sources cited in the concise manuscript. The existing [citation audit](citation-audit-r64.md) records metadata and source-scope decisions.

## Scientific meaning that must survive condensation

The target is one identifiable visible cassette front and its visible extent. Annotate each actual lower corner only when locatable. Unknown points remain `0 0 0`. Front inclusion does not depend on having two known corners. Do not replace visible extent with inferred hidden geometry.

Missed fronts, duplicate extras and other unmatched outputs are the primary outcome vector. Duplicates are included in total extras. Do not invent a numerical exchange rate between these errors. Five-pixel corner precision is secondary and is not an automatic veto. Preserve corner availability and coordinate errors as secondary measurements. An image-space error is not a demonstrated robotic positioning tolerance.

The unchanged supplied checkpoint remains the principal benchmark, while historical QFL one-to-one with post-clipping NMS at IoU 0.50 is the main detection candidate. Keep that comparison separate from a freshly trained native-loss control and from the later R95 control. The [main recipe evidence](evidence/main-recipes-r97/README.md) compares saved outputs across recorded CPU runtimes and different output rules. It is not a new common-runtime experiment or a QFL-only causal claim. Keep the adapted single-view control visible when judging the added value of reflected-view corner averaging. Distinguish a changed evaluation reference from changed training labels.

Use the corrected 658-front reference for every row of the main table. The executed saved-output rescore gives 37 misses / 5 duplicates / 55 other extras for the supplied model, 21 / 5 / 45 for the earlier adapted detector and 21 / 1 / 27 for historical QFL one-to-one. Preserve the original 654-front results and both older references in the sensitivity table. The correction restores 4 identifiable partial fronts and tightens 1 visible box boundary, without changing existing corner coordinates or availability. This is a reference-only rescore, not new training or new photographs. Do not pool reference denominators. Against the supplied model, QFL has 6 more misses but 10 fewer extras under each older reference, and that adverse trade-off must remain visible.

The supplied epoch-173 model was selected by minimum summed validation loss on these same 20 development photographs, which are reused across the experiments. The verified 142-training/20-development split has no identical image IDs, encoded-image hashes or decoded RGB images, but this does not establish capture-session independence. The 658 fronts are not independent experimental scenes. All 583 complete-corner fronts are detected, while only 54 of 75 fronts with fewer than 2 annotated corners are detected (72.0%). Preserve that subgroup distinction without equating annotation availability with measured occlusion severity. The classification-loss and training-label comparisons each use 1 paired seed. Branch-weight and classification-strength comparisons each use 2 paired seeds. Hardware is matched within each pair, while GPU and seed vary together between returned pairs. The older 137-photo label pair verifies the shared initializer, seed, settings and epoch sample order, but its individual augmentation draws were not archived. Do not claim identical consumed augmented tensors for that pair. The later R95 pair verifies matching consumed-tensor hashes throughout the paired traces, although historical batch bytes are not retained for a fresh reconstruction. Summarize these limits once. Equal seeds alone do not establish identical training across platforms.

## Scope and current experimental work

The recognition camera is mounted on a moving robotic arm and the program can receive ordered consecutive frames. The existing 20 photographs are not a verified temporal sequence. Capture timing relative to arm movement is outside this recognition study. No new photographs are currently available. Continue bounded work on the existing collection without treating acquisition as a prerequisite. Arm mounting alone establishes neither motion blur nor a required in-plane rotation range. The user confirmed on 1 December 2026 that downstream robot-action checks are outside this project's responsibility and are unspecified. Do not assume a particular approval or robot-control architecture or make that downstream information a prerequisite for the recognition study.

Use simple full-image inference. The completed crop and brightness comparisons remain supporting evidence. They do not justify a new crop pipeline, brightness default or rotation reduction by themselves. There is no user-imposed latency or hardware target. Record software, precision and GPU briefly for reproducibility.

The completed [PR168 return audit](research-r94-return-misses.md) records the half-BCE/QFL background experiment. At the fixed cutoff, its fresh QFL control gives 24 misses, 1 duplicate and 27 other extras under R73. The candidate gives 33, 0 and 20. All 9 new losses retain eligible top-300 geometry below the cutoff. Keep this as a short measured trade-off, with its own paired control.

The R95 background-exponent-one comparison has completed in [PR172](https://github.com/Siuuuers/dl/pull/172), and the [raw return audit](research-r95-return-r97.md) is complete. Its one-to-one control gives 21 / 1 / 28 and the candidate 28 / 0 / 20. Misses increase by 33.3% (21 to 28) while other extras decrease by 28.6% (28 to 20). All 7 new losses retain eligible top-300 geometry below the cutoff. Its one-to-many output changes from 21 / 0 / 45 to 20 / 0 / 44. Do not present this as an improved one-to-one operating point, combine it with the historical main checkpoint, or rank the R94 and R95 candidates by raw totals across different controls. Preserve the published notebook/source pins and all training/evaluation controls.

The completed [returned-checkpoint assignment diagnostic](research-returned-assignments-r96.md) examines current supervision on the PR168 models. Its assignments do not transfer to the R95 checkpoints and do not replay historical training masks. Detailed model hashes, CPU/producer numerical correspondence, owner identities and quality values remain in companion evidence.

The bounded [frozen foreground/background parameter-gradient diagnostic](research-foreground-background-r97.md) has completed 4 training-mode graphs with 0 optimizer or EMA updates and all state restored. Its 12 observations are the same 6 preselected training-batch targets at 2 final checkpoints. The exponent-one background change lowers all 12 combined logit descent directions and flips 4 observations upward-to-downward, despite each target's own foreground term asking its score to rise. Do not describe those as 4 distinct targets, transfer saved batch-row identities to original-photo annotation IDs, or infer actual historical training harm. Aggregate foreground/complete-gradient alignment remains positive in all 8 objective/graph combinations, so aggregate foreground-loss ascent is not demonstrated. Keep the detailed measurements in companion evidence. Investigate and protect partial-positive shared-classifier directions before choosing another loss. The source-pinned [R98 optimizer observer](../../notebooks/baomai_optimizer_observer_r98.ipynb) is prepared to capture actual accumulated-gradient, clipping and AdamW update behavior at steps 5, 40 and 80. The [research note](research-optimizer-observer-r98.md) and [preparation evidence](evidence/optimizer-observer-r98/README.md) distinguish completed CPU passivity checks from the unexecuted full-resolution resource trial and paired 30-epoch GPU run. No new recognition result or model promotion is claimed.

## Authorization and preservation

On 1 December 2026, the user explicitly authorized publication of the completed R99 thesis source, acknowledgements, notebook, scripts and evidence to public `Siuuuers/dl` and a draft pull request without merging. Publish reviewable report changes in a draft PR and preserve historical source pins. Publication and selection of a main manuscript candidate do not authorize a merge or an unmeasured change to live recognition defaults. The [R96 editorial record](editorial-essential-r96.md) preserves the preceding reduction decisions, and the [R97 recipe evidence](evidence/main-recipes-r97/README.md) supplies the updated method comparison without changing the application default.

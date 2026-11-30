# Final Year Project I report requirements

Updated 30 November 2026, Asia/Hong_Kong.

## Current editorial direction

The user requested a substantial reduction of the thesis on 30 November. The report must explain the problem, implemented method, decisive comparisons and supported conclusions. It is not a chronological experiment diary or a detailed development plan. This request supersedes the former requirement to retain all 29 tables, fifty headings, six equations and 41 references in the active manuscript.

The concise edition targets roughly 18–24 rendered pages and 5,000–6,000 main-body words, with six data tables, four essential equations and one explanatory figure. These are editorial targets, not institutional limits. Preserve enough detail to judge the comparisons and reproduce the selected method. Summarize adverse findings when they explain a design choice. Move detailed diagnostic inventories, gradient matrices, case identities, notebook instructions and prospective protocols to supporting notes. The exact preceding manuscript, bibliography, requirements, source map and validation remain in [history](history/).

## Required report structure and presentation

The audience is an undergraduate Final Year Project I reader in Electronic Engineering, followed by Project II next semester. An institution-specific cover template and formal word or page limit have not been supplied. Acknowledgements are omitted at the user's request.

| Section | Required purpose |
| --- | --- |
| Abstract | 150–300 words covering objectives, methods, main results and evidence limits |
| Table of Contents | Decimal section numbers and verified Word page numbers for every heading |
| Introduction | Problem, aim and relevant published work |
| Background | Annotation meaning and the measurements needed to understand the results |
| Methodology and Implementation | Data, selected recognition method, meaningful controls and evaluation |
| Simulation Results | Concise ideal-heatmap numerical check, clearly separate from recognition accuracy |
| Experimental Results | Supplied-model comparison, controlled label/loss findings and decisive output trade-offs |
| Discussions | Interpretation, practical limits and a brief research direction |
| Conclusions | Supported contributions and remaining limitation |
| References | External academic or professional works in IEEE first-citation order |
| Appendices | Essential settings and reference sensitivity only |

Use Letter portrait, 25 mm margins, Times New Roman 12-point body text and 1.15 line spacing. Front matter, Introduction, References and Appendices start on fresh pages. The main body flows between sections. Do not reduce the body font to achieve the shorter length.

Major equations are centered, numbered and editable native mathematics with right-aligned numbers. Explain each equation's role immediately. Equation layout rows have automatic height and remain separate from captioned data tables. Every table and figure has a descriptive numbered caption. Headers, including “Photographs” and “Duplicates,” must remain readable without clipping. The [validation record](report-validation-fyp-i.json) binds the final source, contents map, equation layout, artifact hashes and individual review of every rendered page.

## Writing and sources

Write connected English prose for a reader unfamiliar with computer vision. Explain what a method receives, what it changes and how its result is measured. Define necessary terms near first use. Keep thresholds, comparison controls, denominators and material adverse findings visible when shortening the text.

Use no semicolons. Keep GitHub links, internal experiment codes, file hashes and detailed replay assurances out of the manuscript. Those belong in the [source map](report-source-map.md) and evidence notes. Explain the source's actual idea and this project's adaptation, without turning related work into a catalogue of methods.

Use IEEE bracketed numbers in first-citation order before sentence punctuation. Reuse numbers consistently. Every entry identifies one complete verified work with authors, title, venue, year and available pages, DOI or online source. Keep only sources cited in the concise manuscript. The existing [citation audit](citation-audit-r64.md) records metadata and source-scope decisions.

## Scientific meaning that must survive condensation

The target is one identifiable visible cassette front and its visible extent. Annotate each actual lower corner only when locatable. Unknown points remain `0 0 0`. Front inclusion does not depend on having two known corners. Do not replace visible extent with inferred hidden geometry.

Missed fronts, duplicate extras and other unmatched outputs are the primary outcome vector. Duplicates are included in total extras. Do not invent a numerical exchange rate between these errors. Five-pixel corner precision is secondary and is not an automatic veto. Preserve corner availability and coordinate errors as secondary measurements. An image-space error is not a demonstrated robotic positioning tolerance.

The unchanged supplied checkpoint remains the principal benchmark. Keep its comparison separate from a freshly trained native-loss control. Keep the adapted single-view control visible when judging the added value of reflected-view corner averaging. Distinguish a changed evaluation reference from changed training labels.

Retain the original 654-front evaluation reference and the corrected 658-front reference as separately named results. The latter restores four identifiable partial fronts and later corrects one visible box boundary. Existing corner coordinates and availability remain unchanged. Do not silently pool denominators or manufacture a current-reference supplied-model result. Detailed reference versions and amendment evidence belong in the source map.

The twenty development photographs are reused across the experiments. The classification-loss and training-label comparisons each use one paired seed. Branch-weight and classification-strength comparisons each use two paired seeds. Hardware is matched within each pair, while GPU and seed vary together between returned pairs. Summarize these limits once. Equal seeds alone do not establish identical training across platforms.

## Scope and current experimental work

The recognition camera is mounted on a moving robotic arm and the program can receive ordered consecutive frames. The existing twenty photographs are not a verified temporal sequence. Capture timing relative to arm movement is outside this recognition study. No new photographs are currently available. Continue bounded work on the existing collection without treating acquisition as a prerequisite. Arm mounting alone establishes neither motion blur nor a required in-plane rotation range.

Use simple full-image inference. The completed crop and brightness comparisons remain supporting evidence. They do not justify a new crop pipeline, brightness default or rotation reduction by themselves. There is no user-imposed latency or hardware target. Record software, precision and GPU briefly for reproducibility.

The completed [PR166 audit and three cached head-fusion recipes](training-batch-and-fusion-results-r93.md) remain distinct from later training. PR166 contains four frozen TRAIN-mode graphs with zero optimizer updates. The saved-record audit performed no new model forward or backward pass. The fixed fusion recipes performed no new model calls and did not jointly improve the primary vector. These findings need only a concise synthesis in the report.

The R94 implementation prepares a fresh paired QFL control versus a one-to-one-only native-background half BCE/QFL mixture on the original 142-photo cohort, seed 46 and thirty epochs. Both heads train in both arms. The one-to-many objective, all actual foreground terms, native schedule and fixed output rules remain controlled. The assignment mask, not a zero quality target, defines background. Consumed batch tensors, final-epoch selection, update counts, source identity and data identity must be checked. A separate fusion change is excluded from this first training contrast.

Preserve the eighteen useful background-assigned matches and six original QFL recoveries as case-level evaluation groups. Report gains, losses, duplicate owners and other extras under both references with fresh matching. Local preparation, scalar/native gradient checks and later trained recognition results are different evidence levels. Only a completed training return may establish the mixture's recognition effect.

## Authorization and preservation

The user has authorized publication to public `Siuuuers/dl` and a draft pull request. Continue the existing draft PR and preserve historical source pins. Publication does not authorize a merge or an unmeasured change to live recognition defaults. The [editorial reduction record](editorial-reduction-r94.md) explains which report content was retained, merged or moved to supporting records.

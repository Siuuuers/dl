# Final Year Project I report requirements

Updated 30 November 2026, Asia/Hong_Kong.

## Current editorial direction

The user requested a substantial reduction of the thesis on 30 November. The report must explain the problem, implemented method, decisive comparisons and supported conclusions. It is not a chronological experiment diary or a detailed development plan. This request supersedes the former requirement to retain all 29 tables, fifty headings, six equations and 41 references in the active manuscript.

The current revision makes Sections 4 and 5 essential for a first-time reader. Background defines the outputs and measurements. Methodology distinguishes the benchmarked reviewed-label/reflection method from later candidate experiments. Exact annotation inventories and nonselected fusion procedures belong in the appendix, while large diagnostic ledgers and prospective protocols remain in research notes. Page and word counts are editorial outcomes, not minimum targets. Keep the six decision-relevant tables, four equations and explanatory target figure without shrinking the body type. The complete preceding edition and bibliography remain in history.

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
| Appendices | Reproduction settings, reference sensitivity and exact retained comparison procedures |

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

The completed [PR168 return audit](research-r94-return-misses.md) replaces the earlier pending status of the half-BCE/QFL background experiment. At the fixed cutoff, its fresh QFL control gives 24 misses, one duplicate and 27 other extras under R73. The candidate gives 33, zero and twenty. All nine new losses retain eligible top300 geometry below the cutoff. This result belongs in the report as a short measured trade-off, distinct from Table 4's earlier checkpoints.

The R95 notebook tests actual one-to-one background exponent one against a fresh QFL baseline on the same 142-photo cohort. It is prepared and awaiting its training return. Do not present R95 as a completed recognition improvement or add its full protocol to the manuscript. Preserve its published source pin and all training/evaluation controls while editing the report.

The bounded returned-checkpoint assignment diagnostic investigates current supervision on the existing PR168 models while R95 runs. Its detailed model hashes, CPU/producer numerical correspondence, owner identities and quality values belong in companion evidence. Current reference-conditioned assignments are not a replay of historical training masks.

## Authorization and preservation

The user has authorized publication to public `Siuuuers/dl` and a draft pull request. Publish reviewable report changes in a draft PR and preserve historical source pins. Publication does not authorize a merge or an unmeasured change to live recognition defaults. The [essential-method editorial record](editorial-essential-r96.md) explains which report content and citations were retained, moved or removed.

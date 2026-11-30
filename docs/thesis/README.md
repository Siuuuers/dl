# Cassette vision Final Year Project I

Updated 30 November 2026, Asia/Hong_Kong.

## Current report and experiment

The [report](report.md) distinguishes the unchanged supplied model, the benchmarked reviewed-label method with optional reflected-corner averaging, and later experimental alternatives. It contains six data tables, four essential equations, one target figure and nine references. Sections 4 and 5 explain the measurements and chosen method before the comparisons. The [essential-method editorial record](editorial-essential-r96.md) explains the reductions and citation decisions. The preceding [report](history/report-r94.md), [bibliography](history/bibliography-r94.json) and [validation](history/report-validation-r94.json) remain available. Final pagination and layout checks are recorded in [delivery validation](report-validation-fyp-i.json).

The current prepared experiment is the [R95 background-exponent-one notebook](https://colab.research.google.com/github/Siuuuers/dl/blob/41b72c5e094bd5b90f40cef0fdbe03b2b2349178/notebooks/baomai_one2one_background_r95.ipynb). It compares a fresh QFL control with a candidate that changes only actual one-to-one background from exponent two to one. Foreground and one-to-many QFL remain unchanged. Both arms use the original 142-photo cohort, seed 46, thirty epochs and the same inference policy. The [run guide](experiments.md#current-training-experiment-one-to-one-background-loss), [protocol](evidence/one2one-background-r95/protocol.json) and [preparation evidence](evidence/one2one-background-r95/README.md) distinguish verified preparation from its pending training return. This editorial update leaves the executable source and notebook pins unchanged.

Misses, duplicate extras and other extras are primary. Duplicates are already included in total extras. Five-pixel precision is secondary. The notebook evaluates both heads, fresh front matches and the historical useful-background and recovery identities under the 654-front and corrected 658-front references. It does not promote a model automatically.

## Findings that determine the next step

The [completed PR168 comparison](research-r94-return-misses.md) gives **24 misses / one duplicate / 27 other extras** for its fresh QFL control and **33 / zero / twenty** for the half-BCE/QFL candidate under the corrected 658-front reference. All nine new losses retain eligible boxes below the fixed cutoff. Retrospective confidence sensitivity shows crossing trade-offs and does not promote a new default.

The [current returned-checkpoint assignment diagnostic](research-returned-assignments-r96.md) finds a native one-to-one positive for all nine newly lost fronts in both models. Every candidate positive scores below its quality target. Missing current positive supervision therefore does not explain all nine losses. The diagnostic uses seventeen CPU image forwards including one stopped numerical-correspondence check, with zero backward passes or optimizer updates. It preserves the explicit differences from saved T4 output and is not historical training-mask replay.

The [reference-informed ordering diagnostic](research-quality-followups-r95.md) recovers one candidate suppression loss at the fixed gate, while the [head-fusion comparisons](research-next-hypotheses-r94.md) fail to improve the three detection counts together. These bounded studies narrow possible causes. They remain research evidence outside the simplified recognition method.

## Main supplied-model benchmark

This comparison uses the original reviewed **654-front** reference and twenty development photographs. It is separate from the corrected-reference QFL head comparison above.

| Measure | Unchanged supplied model | Adapted detector with reflected-corner averaging |
| --- | ---: | ---: |
| Misses | 34 | 18 |
| Duplicate extras | 5 | 5 |
| Other extras | 56 | 46 |
| Both corners within 5 pixels | 555/583 | 569/583 |
| Both corners within 10 pixels | 577/583 | 583/583 |

The [common-runtime benchmark](original-comparison.md) includes the adapted single-view control, which gives 566/583 five-pixel and 582/583 ten-pixel successes. The report retains adverse comparisons under the supplied and earlier fixed references. These development results do not establish accuracy on new captures or physical robotic positioning.

## Read and reproduce

| Entry | Purpose |
| --- | --- |
| [Report](report.md) | Reader-facing manuscript |
| [Requirements](requirements.md) | Current report, measurement and application requirements |
| [Source map](report-source-map.md) | Exact evidence behind the selected claims |
| [Notebook guide](experiments.md) | Current four-cell experiment and completed returns |
| [Returned-checkpoint supervision](research-returned-assignments-r96.md) | Current assignments of newly lost fronts and numerical limits |
| [Quality and loss hypotheses](research-quality-followups-r95.md) | Completed ordering diagnostic and rationale for the pending run |
| [Annotation definition](../annotation-definition.md) | Visible fronts, actual lower corners and unavailable points |
| [Earlier entry guide](https://github.com/Siuuuers/dl/blob/98d1dd582890ef741261c9302f1fe2317e18ea44/docs/thesis/README.md) | Complete historical experiment index |

The camera moves with the robotic arm and ordered consecutive frames can be supplied. The current twenty photographs are not a verified sequence. Recognition quality and simple full-image inference remain the scope. Capture timing and arm control are outside this study.

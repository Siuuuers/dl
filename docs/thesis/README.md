# Cassette vision Final Year Project I

Updated 30 November 2026, Asia/Hong_Kong.

## Current report and experiment

The [report](report.md) is now a concise account of the annotation definition, recognition method, supplied-model benchmark, decisive controlled comparisons and remaining partial-front problem. It contains six data tables, four essential equations and fifteen references. The full chronological report remains in [history](https://github.com/Siuuuers/dl/blob/98d1dd582890ef741261c9302f1fe2317e18ea44/docs/thesis/report.md), with its [source map](https://github.com/Siuuuers/dl/blob/98d1dd582890ef741261c9302f1fe2317e18ea44/docs/thesis/report-source-map.md). The [editorial record](editorial-reduction-r94.md) explains the selection. Final pagination and layout checks are recorded in [delivery validation](report-validation-fyp-i.json).

The [clarity and evidence review](clarity-and-evidence-r95.md) makes the input/output contract, training terms and roles of the two methods explicit. It checks all fifteen references, corrects one publisher page range, and audits the empirical claims. A completed [photograph concentration diagnostic](evidence/photo-concentration-r95/README.md) shows how gains and losses are distributed across images. Its descriptive sensitivity ranges remain in supporting research, without expanding the manuscript or changing the running notebook.

The next executable experiment is the [four-cell one-to-one background notebook](../../notebooks/baomai_one2one_background_r94.ipynb). It trains a fresh paired QFL control and a candidate that changes only actual native-background classification terms in the one-to-one head to an equal BCE/QFL mixture. Both arms use the original 142-photo cohort, seed 46, thirty epochs and the same inference policy. The [run guide](experiments.md#current-training-experiment-one-to-one-background-loss), [protocol](evidence/one2one-background-r94/protocol.json) and [preparation evidence](evidence/one2one-background-r94/README.md) distinguish verified preparation from a future trained result.

Misses, duplicate extras and other extras are primary. Duplicates are already included in total extras. Five-pixel precision is secondary. The notebook evaluates both heads, fresh front matches and the historical useful-background and recovery identities under the 654-front and corrected 658-front references. It does not promote a model automatically.

## Findings that determine the next step

The [completed PR166 diagnostic](training-batch-and-fusion-results-r93.md) shows that the one-to-one-only mixture changes the relevant gradient without adding a direct shared-feature gradient. Native global clipping can still affect the resulting update across parameter groups. Four frozen graphs and zero optimizer updates do not establish a training benefit.

Under the corrected 658-front reference, the existing QFL one-to-one recipe with IoU 0.50 suppression gives **21 misses, one duplicate and 27 other extras**. Its [residual audit](one2one-investigation-r92.md) finds eighteen confidence-limited misses, two raw-geometry failures and one suppression loss. Twenty-four of its other extras are native background, but eighteen correct predictions also receive background assignments in the diagnostic. The next experiment therefore measures which fronts are gained and lost, not only aggregate background loss.

The [three original head-fusion recipes](evidence/head-fusion-r93/README.md) do not jointly improve the error counts. A new [corner-corroborated pairing test](research-next-hypotheses-r94.md) prevents one earlier averaging failure but still gives **22 misses, one duplicate and 28 other extras**, with zero gains and one lost baseline front. It is rejected. The research note retains one conditional later hypothesis, a background focal exponent of one, without adding it to the current paired run.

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
| [Next hypotheses](research-next-hypotheses-r94.md) | Conditional background weighting and completed failed fusion follow-up |
| [Annotation definition](../annotation-definition.md) | Visible fronts, actual lower corners and unavailable points |
| [Earlier entry guide](https://github.com/Siuuuers/dl/blob/98d1dd582890ef741261c9302f1fe2317e18ea44/docs/thesis/README.md) | Complete historical experiment index |

The camera moves with the robotic arm and ordered consecutive frames can be supplied. The current twenty photographs are not a verified sequence. Recognition quality and simple full-image inference remain the scope. Capture timing and arm control are outside this study.

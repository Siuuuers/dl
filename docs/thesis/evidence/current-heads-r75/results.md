# R75 completed comparison: fewer extras, with lost partial fronts

## Measured decision

The current checkpoint's native one-to-one path substantially reduces unmatched outputs, but it does not meet the joint accuracy requirement. Keep the established one-to-many path. The fixed comparison loses four net partial-front matches and one ten-pixel complete pair; it supplies no reason to adopt the candidate automatically.

The [frozen protocol](protocol.json) was published before inference. The successful [four-cell notebook](../../../../notebooks/baomai_current_heads_r75.ipynb) executed unchanged at source commit `ee95e65c2dbe9e6e8a65bceccc707b1a22781898`. Both heads used the same checkpoint, input tensors and 40 shared forwards across 20 original and 20 reflected views. There was no training, crop, threshold search or cross-head combination. Both paths retained the common postclip suppression and existing corner averaging.

| Native head and output | Misses | Extras | Duplicates within extras | Both corners ≤5 px | Both corners ≤10 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-to-many, original | 18 | 50 | 14 | 570/583 | 582/583 |
| One-to-many, two-view | 18 | 50 | 14 | 572/583 | 583/583 |
| One-to-one, original | 22 | 17 | 2 | 572/583 | 581/583 |
| One-to-one, two-view | 22 | 17 | 2 | 570/583 | 582/583 |

Source: [measurement.json](measurement.json), [summary.json](summary.json), and complete saved reference/output cases in [details.json.gz](details.json.gz). All 658 reference fronts remain in detection scoring; all 583 two-known-corner references remain in the complete-pair denominator. Original and two-view rows are separate fixed methods and must not be combined by selecting the better result for each metric.

One-to-one reduces 33 extras: 12 duplicates and 21 other unmatched outputs. The retained output count falls from 690 to 653, while reference matches fall from 640 to 636. Both paths produce zero outputs on all three empty photographs and no finite nonpositive clipped boxes in this run. Those cases remain explicitly included in the measurement contract.

## Which targets change?

The candidate recovers `new_000009/R056` and `new_000011/R057`, but loses `new_000008/R001`, `new_000008/R035`, `new_000011/R058`, `new_000055/R023`, `new_000089/R049` and `new_000090/R049`. The same detection identities change in original and two-view output, since the common averaging stage retains original-view boxes and their scores.

| Known reference corners | Fronts | One-to-many matches | One-to-one matches |
| --- | ---: | ---: | ---: |
| None | 18 | 13 | 11 |
| One | 57 | 44 | 42 |
| Two | 583 | 583 | 583 |

The loss of recall is confined to partial-front references. Known-corner count describes annotation availability; it is not a measured occluded-area percentage. Available endpoints returned on matched boxes fall from 1,209 to 1,208 of 1,223, and this count also checks predicted corner confidence.

For original output, the five-pixel complete-pair total improves by two, comprising six gains and four losses. For two-view output it falls by two, comprising five gains and seven losses. The ten-pixel case `new_000008/R011` succeeds with one-to-many and fails with one-to-one in both output modes. Every changed pair identity is recorded in [summary.json](summary.json). Fewer extra boxes therefore does not establish preserved corner performance.

## Verification and execution accounting

The native-stage replay reconstructs all 80 head/view records from cached candidate rows, including selected anchor identities. Separate inverse-letterbox arithmetic reconstructs every mapped native output. The common scorer reproduces all four measurement rows and all 2,632 reference-case rows from the saved native records, without additional model inference. Checkpoint state hashes remain equal before and after inference, all parameters remain frozen, and no optimizer is constructed. See [verification.json](verification.json), [runtime.json](runtime.json) and [notebook-execution.json](notebook-execution.json).

A [separate verifier](verify_r75_independent.py), importing only the standard library and NumPy, independently reconstructs clipping, within-head reflected-view association and averaging, greedy reference matching, unmatched/duplicate identities, corner errors and paired changes. Its [receipt](r75-independent-evaluation.json) confirms all four summary rows, 80 image rows and 2,632 target-case rows. It starts from saved native predictions and does not independently reimplement the pinned native NMS or top-k kernels.

An earlier attempt at `f81f80cb7de18b9b5224bcf26d6747afa192ab71` stopped after 35 forwards on the first empty original photograph. Native ordinary NMS returned a float-typed empty index tensor; using it to address the cached anchor pool raised an indexing error. The repair converts returned indices to integers, preserving all native row values and the fixed protocol. Empty fixtures for both heads and a populated six-candidate replay passed before the repair was published. The failed notebook, log and [failure receipt](failed-attempt-receipt.json) are preserved. The complete rerun used 40 forwards, so the two inference attempts together used 75; source-verification stops used zero. There were no warmup forwards or optimizer updates in either inference attempt.

The verified result archive is `baomai-current-heads-r75-results.zip`, 3,129,613 bytes, SHA256 `350022644a8ee93f15dfc9a9d284a22ec598f458ba0925a0a059717b04709a75`. Its [receipt](archive-receipt.json) identifies the exact source and package inventory. The notebook execution receipt is recorded separately because the notebook finishes after its result archive is created.

## What this establishes

The current one-to-one head demonstrates that the checkpoint contains a substantially less redundant prediction path. The fixed-cutoff result also shows the cost of selecting that path: lost partial fronts and some changed corner results. It is a useful measured tradeoff, not a general solution to duplicates or a basis for combining outputs after inspecting the reference.

The experiment does not isolate the training cause of the tradeoff, compare a changed training schedule, establish that a different threshold would be better, or measure new-session reliability. It reuses the existing development photographs. The matched unfused one-to-many control reproduces the earlier reported aggregate counts, but exact historical fused-array equivalence was not a requirement and is not claimed. Literature and historical context remain in the [R75 research note](../../research-current-heads-r75.md).

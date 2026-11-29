# Completed selective value-curve comparison

Completed 29 November 2026, Asia/Hong_Kong. **No joint improvement is established. Original image values remain the default.**

All four actual code cells of the [published notebook](../../../../notebooks/baomai_spatial_value_probe_r81.ipynb) executed unchanged from source `f67e638fb26a7df240e733ab276b432d11fb5617`. The [execution receipt](notebook-execution.json) binds the executed copy, logs, source and result archive. All 480 calls completed on CPU with no optimizer update. The 160 identity controls passed before the 320 treatment calls. No user rerun is required.

## Primary result

These are two-view outputs under the corrected r73 reference: 658 fronts and 583 complete corner pairs. Duplicates are a subset of extras. Corner successes count complete pairs with both endpoints within the named pixel tolerance. Each treatment is compared with its own unchanged checkpoint.

| Seed and schedule | Treatment | Misses | Extras | Duplicates | Other extras | Within 5 pixels | Within 10 pixels |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 46, native decay | Identity | 18 | 51 | 15 | 36 | 573 | 583 |
| 46, native decay | Global curve | 18 | 50 | 13 | 37 | 568 | 582 |
| 46, native decay | Local curve | 16 | 54 | 16 | 38 | 570 | 583 |
| 46, constant | Identity | 16 | 46 | 12 | 34 | 570 | 583 |
| 46, constant | Global curve | 18 | 50 | 10 | 40 | 568 | 582 |
| 46, constant | Local curve | 17 | 54 | 15 | 39 | 569 | 583 |
| 47, native decay | Identity | 15 | 54 | 14 | 40 | 571 | 583 |
| 47, native decay | Global curve | 18 | 57 | 15 | 42 | 572 | 582 |
| 47, native decay | Local curve | 15 | 54 | 14 | 40 | 570 | 583 |
| 47, constant | Identity | 16 | 52 | 11 | 41 | 573 | 583 |
| 47, constant | Global curve | 18 | 55 | 15 | 40 | 573 | 582 |
| 47, constant | Local curve | 16 | 56 | 14 | 42 | 573 | 583 |

The [independent CSV](independent-primary-two-view.csv) preserves these rows and the mean-error and known-corner partitions. The local treatment recovers two incomplete fronts only for seed 46 with native decay, while adding three extras and losing three five-pixel successes. Seed 46 with constant weighting gains one front and loses two. The seed 47 detected sets do not change. Three of four local rows have more extras and fewer five-pixel successes than identity.

The unmasked global curve loses the same thin complete front, `new_000007/R013`, in every checkpoint. The local recipe retains it in all four. The bounded output range avoids hard numeric clipping but does not guarantee recognition. This finding does not establish the internal cause of the lost detection. Full pre-filter candidate tensors are not available in this return.

For the local seed-46 native treatment, the gained fronts are `new_000010/R014` with zero known corners and `new_000010/R030` with one. There are no lost detections. The constant-weight counterpart gains `R030` and loses zero-corner fronts `new_000010/R032` and `new_000090/R049`. [All individual detection and corner changes](independent-case-changes.json) retain per-reference, per-checkpoint and per-output identities. Empty-image outputs remain empty in every recipe and checkpoint.

## What “local” means here

The [fixed protocol](../spatial-value-probe-r81/protocol.json) applies a common RGB gain derived only from a smooth map of original encoded pixel values. It does not target annotated fronts or a fixed lower half. The local recipe changes between 85.6717% and 99.9961% of pixels, with a median of 97.6650%. It is spatially varying in strength, rather than confined to a small isolated region. The median across photographs of the mean channel increment is 12.6029 levels locally versus 25.9249 globally. The maximum channel increment is 32 levels in both treatments.

The [preview](new_000090-fixed-treatment-panel.png) and [receipt](preinference-panel.json) were created and inspected before inference. The preview's historical “no outcome measured” wording refers to that inspection stage. Dark background and gripper regions may receive high weight. The mask is not cassette segmentation or a measured physical illumination field. The [independent pixel receipt](independent-pixel-validation.json) and [front-region measurements](independent-front-transform-regions.csv) preserve the complete calculations.

## Independent verification and runtime

The [independent verifier](verify-independent.py) checks the published source directly and uses unchanged R78 gates and scoring without importing the new R81 driver. Its [passed receipt](independent-validation.json) verifies all 99 source files, archive inputs, 96 scoring comparisons, 63,408 reference-case states, 64 treatment-change groups, all 480 calls in control-first order, all 60 independently reconstructed uint8 image arrays and their full photometry records. It also binds the actual notebook cells and logs. Verification performs no model inference.

The CPU identity outputs are not byte-identical to the archived GPU values. Every required discrete decision is identical, and the greatest differences are 0.000274658 pixels in coordinates, 5.930662e-6 in probability and 0.000123485 pixels in endpoint error, all within the unchanged original gates. [Baseline receipts](baseline-gates.json) and [runtime](runtime.json) record those distinctions. The runtime uses FP32, four CPU threads and the recorded Ultralytics inference-source hashes. The preseeded inputs are hash checked, and the source checkout was acquired from the published commit. Hosted Colab and browser download behavior were not exercised.

The raw [9,810,036-byte result archive](baomai-spatial-value-probe-r81-results.zip) has SHA-256 `54b871836b78c1af0b6cddf76b82318fc9d82d241cc3f29494d8a580dba3d2d9`. The [archive receipt](archive-receipt.json), [native predictions](native-predictions.json.gz), [complete replay details](replay-details.json.gz), [call ledger](calls.json), [photometry](photometry.json) and [summary](summary.json) preserve the result without another model run.

## Interpretation

The separate [spatial brightness audit](../spatial-brightness-r81/findings.md) supports investigating spatial variation but does not prove that darkness caused misses. The local and global recipes also differ in total enhancement strength. This completed comparison does not isolate spatial selection from strength, measure generalization to unseen captures, test moving video, or establish that every adaptive filter would fail. The camera's attachment to the moving arm is now explicit in the requirements. Its exact roll range and whether capture occurs during motion remain unspecified.

The [research synthesis](../../research-local-enhancement-r81.md) explains LIME, Zero-DCE, the earlier completed CLAHE comparison, physical-image limits and the next decision. Neither enhancement recipe is selected for the live pipeline, and no model or annotation was changed.

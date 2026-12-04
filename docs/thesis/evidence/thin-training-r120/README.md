# Thin-source TRAIN assignment evidence

4 December 2026, Asia/Hong_Kong. **Completed diagnostic. Keep the existing model recipe and inference settings.**

The prescribed comparison asks whether replacing pose quality with CIoU for exactly-one-known-corner targets supplies missing geometric assignments. All eight retained thin fronts already receive a native positive with ordinary box IoU at least 0.50 in both checkpoints. The candidate changes one thin assignment toward higher IoU, while selecting a lower-scored existing prediction. The reference changes none. No target gains a previously absent qualifying assignment, and no learned detection improvement is measured.

The full seven-batch population contains 28 images and 907 targets per checkpoint. Ten source fronts satisfy the frozen thinness rule, eight survive augmentation and two move completely outside the image. The intervention changes 10 candidate and 7 reference assignments across the full population. Lower quality targets also reduce the shared classification denominator, increasing some unchanged groups' normalized loss contributions. These effects are retained together.

## Reading the result

| Evidence | Purpose |
| --- | --- |
| [Research synthesis](../../research-thin-training-r120.md) | Explains the scientific question, all primary cases, collateral effects and interpretation |
| [Frozen protocol](protocol.json) and [freeze receipt](freeze.json) | Bind the prescribed inputs, treatment, sources and execution budget |
| [Input materialization](input/materialization.json) and [source dispositions](input/source-to-retained.json) | Identify all source cases, seven complete batches and two clipped-out rows |
| [Producer results](results.json) and [summary](summary.json) | Retain every role, batch, condition and target group |
| [Execution](execution.json) and [artifact receipt](receipt.json) | Record actual calls, state restoration and original artifact hashes |
| [Array manifest](array-manifest.json) | Resolves each condition from its native archive and lossless delta archive |
| [Archive storage map](archive-storage.json) | Binds the parts used to deliver the fourteen large native NPZ archives and their exact reconstructed bytes |
| [Independent review](review/saved-array-review.json), [all target rows](review/independent-targets.json) and [group summaries](review/independent-summary.json) | Independently reconstruct assignment and loss arithmetic from retained arrays |
| [Scientific review](scientific-review.md) | Separates verified findings, recovery checks and limits |
| [Review instructions](review/README.md) | Documents required source inputs, portable batches and the scalar-descriptor amendment |
| [Case figures](diagnostics/README.md) | Shows every prescribed thin target and the two dropped source rows |
| [Normalization supplement](review/normalization-supplement.json) | Reconstructs unchanged-group and empty-image contributions after outcomes were known |
| [Assignment carry-forward](assignment-carryforward.md) | Checks the applicability of earlier Image 8 and Image 58 ranking evidence |
| [Next decision](next-diagnostic.md) | Stops this assignment escalation and distinguishes future hypotheses from completed work |

## Execution and scope

The fourteen large native NPZ archives are delivered as two binary parts each under `arrays/parts/`, with each part at most 8 MiB. The seven input batches and small condition-delta archives are delivered directly. From the repository root, run `python scripts/restore_thin_training_r120_arrays.py` before the saved-array reviewer to restore each original native NPZ filename. The [roundtrip verification](storage-verification.json) reconstructs all fourteen archives from twenty-eight parts into a fresh directory with exact original sizes and SHA-256 hashes. The array values, experiment conditions and producer receipt remain unchanged. The [review instructions](review/README.md) describe the separate dataset requirements.

The original run completed 2 model loads, 14 TRAIN forwards, 28 native E2E criterion calls and 56 pose-branch, assignment and passive RLE calls. Parameters and temporary model state were restored after each batch. There were no backward calls, optimizer or EMA updates, new recognition evaluations or threshold sweeps.

The producer's result timer is 98.93 seconds. The receipt records 99.34 seconds through final artifact hashing. Peak resident memory was 1,409,310,720 bytes. These are bounded diagnostic measurements, not camera performance measurements. Resuming publication adds no model execution.

The original independent reviewer stopped on a scalar metadata-shape convention. Its [failure log](initial-review-failure.log), original [review plan](review-plan.json), [explicit amendment](review-parser-amendment.json) and [exact diff](review-parser-amendment.diff) remain preserved. The amended saved-array review passes without changing numerical tolerances or the scientific experiment. The frozen [artifact schema](ARTIFACT_SCHEMA.md) remains historical execution evidence. The review instructions explain the actual canonical scalar-descriptor convention.

The previous development result remains **10 misses, 0 duplicate extras and 15 other extras**. The selected TRAIN diagnostic does not establish the historical cause of those failures, adequate independent appearance coverage or performance on unseen recordings. The latest study needs no GPU notebook and does not revise the separately source-bound R100 Word manuscript.

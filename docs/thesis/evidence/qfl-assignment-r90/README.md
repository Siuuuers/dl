# Frozen native/QFL assignment diagnostic

Prepared 30 November 2026, Asia/Hong_Kong. The native model pass has not run locally.

The [four-cell CPU notebook](../../../../notebooks/baomai_qfl_assignment_r90.ipynb) uses immutable source `9f8c710fb2f14f14c9508c3206af905088e1a239`. Follow the [run and return guide](../../experiments.md#next-diagnostic-missed-duplicate-and-other-unmatched-outputs). The [research note](../../research-detection-priorities-r90.md) gives the hypotheses and their limitations.

## Completed preparation

- The [preexecution receipt](preexecution-validation.json) binds the final driver to 168 finite-difference comparisons, 70 exact foreground preservation checks, zero-target foreground handling, unavailable/ambiguous correspondence, cross-output collision rejection and preservation of repeated roles for one archived output.
- Earlier exact-archive checks verified all 509 inventory members, forty original per-image metric groups, 1,410 operating selectors and 72 low-floor support roles. Two final attempts to refresh the whole archive check terminated with exit 137. The receipt retains the prior successful execution and verifies that the archive and selector staging functions have identical ASTs in the final driver. It does not claim those final attempts completed.
- The [notebook delivery validation](notebook-delivery-validation.json) records the final immutable source, compilation and exact first-cell source/bootstrap checks. It is not an execution receipt for cells two through four.
- The [packaging validation](packaging-validation.json) tests direct and wrapped return formats, the 20 MiB size boundary, independent round-trip reconstruction, deterministic output, preservation of conflicting existing files and verification binding.
- The separate [detection-priority analysis](../detection-priorities-r90/README.md) completed 104 cached recipe rows. Its current-reference filtered metrics are freshly matched and must not be confused with retained subsets of the unfiltered case inventory.

## Fixed model measurement

The exact original native and QFL checkpoints each receive the twenty original images once. Both heads are observed within each image forward. The total is forty image forwards, eighty raw branch/image outputs and 160 separately reconstructed assignment records across r50 and r73. Every branch retains all 19,320 anchors, not just above-cutoff candidates.

The cache records logits, probabilities, true native foreground flags, normalized quality targets, owner indices, box/corner coordinates and native CIoU, known-only OKS, combined quality and alignment values. Zero-target foreground remains foreground. Ineligible owner components remain unevaluated, and r50 focus identities are not silently transferred into r73. The original reference preserves the historical controlled question. The corrected reference is an additional calculation using the same outputs.

All four scalar objectives use identical detached targets, foreground masks, native target-sum denominators and classification gains. The objectives are native BCE, exponent-two QFL, a global 50:50 mixture and a background-only 50:50 mixture. Foreground direct terms are preserved exactly for the background-only variant. Branch quantities are kept separate before the end-to-end schedule weights.

Every archived-output association checks all eleven saved coordinate/probability channels. It requires a unique candidate within the declared bounds, with no nearest-neighbour fallback. Distinct archived outputs cannot claim the same raw anchor. Absent, ambiguous and changed correspondences remain visible. The retained additional-0.50 subgroup keeps original unfiltered categories for mechanism inspection. It does not claim that those are the filtered recipe's rescored categories.

The replay reconstructs native NMS, the operating confidence cutoff and postclip suppression from the saved raw matrices, then compares the retained outputs. Model state dictionaries, named parameters and registered buffers must remain unchanged. Derived unregistered decode caches are outside that learned-state hash scope. No training, optimizer, augmentation or model backward pass is included.

## Evidence limits and return

The native Torch guard and full diagnostic remain unexecuted locally. The notebook runs those guards before any model evidence is collected. A preparation receipt cannot establish that this runtime completes the native measurement.

Direct derivatives describe the current frozen signal. They do not reconstruct the original training trajectory or shared-parameter gradient cancellation, and they cannot establish a trained detection improvement. Positive assignment, evaluation matching and physical cassette identity are different concepts.

Cell four returns the complete numeric cache and summaries without checkpoint weights. A result at or below 20 MiB is returned directly. A larger result is wrapped into individually bounded part ZIPs plus a manifest and verification JSON, delivered inside one download. Extract only the outer `-upload.zip`, then upload every part ZIP and both JSON files together. Keep the original download.

# Current checkpoint diagnostic evidence

All four cells of [the CPU notebook](../../../../notebooks/baomai_current_assignment_r74.ipynb) completed unchanged from source `1b830a895493aace746188552b12e83d9948f18b`.

- [Results and interpretation](../../current-assignment-results-r74.md)
- [Frozen protocol](protocol.json)
- [Execution receipt](execution-receipt.json) and [executed notebook](executed-notebook.ipynb)
- [Independent verification](independent-validation.json) and [verifier](verify-independent.py)
- [Assignment summary](summary.json), [case anchors](case-anchors.json.gz), [per-image records](images.json)
- [Gradient summary](gradient-summary.json), [per-target gradients](target-gradients.json.gz), [case gradients](case-gradients.json.gz)
- [Runtime](runtime.json), [unchanged-model invariants](invariants.json), [continuous comparison with saved inference](development-continuity.json)
- [Archive identity](archive-receipt.json), [member validation](package-validation.json) and [compact evidence inventory](compact-evidence.json)

The complete raw archive has 146 members and is 114172522 bytes. Its SHA256 is `25d109b853718a17c94131d66bb0254b4d2a790e7ab483a608c43c5a58aa206a`. Compact repository evidence retains the measured results and validation. The raw archive also contains the larger assignment primitives and per-anchor caches.

The run used 157 frozen image forwards, with no augmentation, optimizer updates or model-parameter gradients. All 3784 training targets and 658 development targets have positive-weight assignments in both branches. Assignment diagnostics on development labels are counterfactual snapshots, not historical training supervision. Box-coordinate derivatives do not establish trained accuracy.

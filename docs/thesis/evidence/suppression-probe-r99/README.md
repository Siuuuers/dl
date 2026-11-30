# R99 bounded suppression replay

This evidence compares the existing historical QFL one-to-one post-clip NMS threshold of 0.50 with one retrospective alternative, 0.44. The alternative was chosen after inspecting the remaining duplicate's mutual box IoU of 0.44161. It is a diagnostic on the same 20 development photographs, not independent validation or an automatic method promotion.

The script reconstructs all 721 above-score-gate native top-300 candidates from the exact R97 retained predictions and the 56 R92 suppressed predictions. It applies each NMS threshold to this same original pool and freshly evaluates the outputs. Coordinates, scores, corners, confidence threshold, matching, annotations, and model weights remain fixed. No model is loaded; there are zero new model forwards and zero optimizer updates.

- `summary.json`: inputs and scorer hashes, reference hashes, aggregate results, gained/lost front identities, the three removed outputs and their suppressors, and the surviving R033 match.
- `cases.json.gz`: all kept anchor identities, suppression traces, per-image scores, and per-front outcomes for both references and both thresholds.
- [`../../research-suppression-probe-r99.md`](../../research-suppression-probe-r99.md): interpretation and limits.

The 0.50 control exactly reproduces the R97 retained anchor order, aggregate measurements, all per-image scores, and all per-front outcomes on R73 and R50. Evaluation code is checked byte-for-byte against source commit `c8046572228878e283380a2a0467898769ea1cf9`. The new replay script is identified by its separate SHA-256 in the summary.

Reproduce from a full repository checkout:

```bash
python scripts/probe_suppression_r99.py
```

For a sparse checkout, use `--reference-root PATH` to supply a full checkout containing the R50 and R73 labels; every label is verified against the saved R92 hash. The accepted run used this option with an existing local checkout. A preliminary sparse-checkout attempt to retrieve missing Git blobs was stopped without a result; the final script requires local labels and performs no such retrieval. It refuses to overwrite different evidence bytes. No neural inference or training dependency is required.

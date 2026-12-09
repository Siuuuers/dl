# R127: fixed rotation comparison

**Completion update, 9 December 2026:** The [R128 return audit](../rotation-return-r128/README.md) and [research analysis](../../research-rotation-return-r128.md) supersede the pending-execution status in this historical preparation. PR206 supplies the completed pair; its actual continuation evidence and remaining source gaps are explicit. The original protocol and preparation records below remain unchanged.

6 December 2026, Asia/Hong_Kong.

This preparation turns the frozen R125 degrees 5 versus 0 design into one executable training comparison. Both arms use corrected labels, seed 47 and the unchanged 200-epoch recipe. Source-image slants remain, and inference gains no deskew stage.

- [Research and interpretation](../../research-training-rotation-r127.md).
- [Fixed execution protocol](protocol.json).
- [Actual source-label check](source-label-check.json), [runner checks](runner-check.json), [observer fixture](augmentation-observer-check.json), [result-delivery fixture](delivery-check.json) and [validation scope](validation.json).
- [Source-pinned notebook](../../../../notebooks/baomai_training_rotation_r127.ipynb).
- [Release identities and execution limits](release.json), [published-source check](published-source-check.log), [notebook check](notebook-check.json) and [evidence manifest](manifest.json).

The notebook requires one GPU runtime for its full-resolution checks and complete pair. Local software validation is distinct from GPU execution. No R127 recognition result is available yet; the accepted seed-46 baseline remains in place. Completed compatible arms are backed up and may be reused, while incomplete arms are preserved and must restart from the shared initializer. Partial training is not resumed.

The final cell retains the complete verified return bundle in the Drive backup's `final-return` folder, then downloads `baomai-training-rotation-r127-diagnostics.zip` by default. This smaller ZIP contains the evaluation summary, staging and pairing metadata, six execution receipts and a manifest binding those files to the full bundle. Raw arrays and weights remain in the complete bundle for any later independent replay. Existing identical delivery files are reused; conflicting files are preserved and rejected.

A completed-arm retry still executes the child source/runtime verification, but it does not append verification messages to the frozen run logs. A bounded orchestration fixture checks that the existing logs and synthetic package bytes remain unchanged, while output from a new arm is retained.

## Reproduce the bounded software checks

```bash
python -B scripts/run_training_rotation_r127.py check
python -B scripts/probe_rotation_trace_r127.py --native-source /path/to/ultralytics/data/augment.py --albumentations-source-dir /path/to/albumentations/core
python -B scripts/build_training_rotation_r127_notebook.py --delivery-fixture
```

The probe requires the exact source bytes named by its retained hashes. It executes source-derived control flow with synthetic private leaf methods and a mathematical OpenCV stand-in. It does not load cassette images, train a model or establish native-image/GPU parity. The notebook's actual prefixes are separate execution checks.

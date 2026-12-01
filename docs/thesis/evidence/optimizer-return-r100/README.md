# R100: independently audited R98 return

The fresh instrumented QFL/background comparison returned in [PR #175](https://github.com/Siuuuers/dl/pull/175), commit `7cff91176c761a871b3221ce5bd8f9057505a14a`. The executable source remains `c8046572228878e283380a2a0467898769ea1cf9`; this audit runs no model inference, backward pass or training update.

## Measurements and checks

- `recovery-validation.json`: 35 wrapped evidence/model parts, member hashes, reconstructed archive/model hashes, and safe extraction. The evidence ZIP has 503,610,280 bytes and SHA-256 `0bb552b7d53d16baf95ff676ab918507e45143b049b4b20aef489aa8b3a146e0`.
- `audit-summary.json`: all 562 inventoried files and 118 source files checked against their hashes and the immutable source commit's Git blob IDs; complete paired budgets, 1,080 equal consumed-batch hashes and image order; CPU passivity rechecked; successful full-resolution resource trial; exact saved-output matching and post-clip suppression replay.
- `reference-independent-arithmetic.json` and `candidate-independent-arithmetic.json`: the pinned NumPy-only verifier recomputed all 6 full-run raw optimizer captures at updates 5, 40 and 80. All passed the predeclared bounds. These files retain the analysis machine's paths as provenance; reproduction may use any directories.
- `observed-update-directions.json`: all 18 preselected training-target observations and their direction summaries. Training target indices refer to augmented batch rows, not automatically original-photo reference identities.
- `missed-front-stages.json`: all 24 reference and 29 candidate one-to-one misses on R73, their eligible raw/top300/gated/final candidates and best compatible scores. The first-exclusion label `top300` is distinct from a causal recovery claim: both such cases in each arm also have scores far below 0.25.
- `audit_return_r100.py`: source and receipt validation, saved-output replay, raw one-to-one stage checks, direction aggregation and miss-stage extraction.
- `recovery-helper-validation.json`: the portable recovery helper exercised with cached parts in evidence-only and model-inclusive modes, with exact reconstructed hashes and extraction checks.

The primary one-to-one result is **24 misses / 1 duplicate / 27 other extras → 29 / 0 / 23**. The candidate loses 5 fronts and gains none. The duplicate owner `new_000010/R033` itself becomes a miss. Both arms miss the same complete-corner front, `new_000053/R002`; both have 567/583 pairs within 5 pixels and 581/583 within 10 pixels.

## Recover the pinned return

The standard-library [recovery helper](../../../../scripts/recover_optimizer_return_r100.py) downloads the exact public `return-manifest.json` and verifies its pinned SHA256 before using it. By default it reconstructs only the evidence from 31 wrapped parts:

```bash
python scripts/recover_optimizer_return_r100.py --output /absolute/path/to/r98-recovery
```

The output directory must be new or empty. The extracted evidence is placed in its `return/` subdirectory, beside the verified archive, manifest and `recovery-validation.json`. Each wrapper, wrapped member and assembled file is checked against its recorded size and hash. Extraction rejects unsafe paths, symlinks, special files and duplicate entries, and limits expanded evidence to 1 GiB. The helper never loads a model.

Use `--parts-dir /absolute/path/to/cached-parts` to reuse existing wrapped files without modifying them. A cached `return-manifest.json` in that directory also avoids the manifest download. Missing parts are downloaded into the new output directory, while an existing invalid cached file stops recovery. Add `--include-models` only when both checkpoint files are also needed. That option verifies all 35 parts and reconstructs the two model files without deserializing them. Models are unnecessary for the saved-array audit below. Reproduction outputs belong outside the repository's tracked files.

## Reproduce the numerical audit

In the commands below, `RETURN_ROOT` is the recovery output's `return/` directory and `AUDIT_OUTPUT` is a separate output directory. `SOURCE_REPOSITORY` is a checkout containing the pinned executable source commit:

```bash
python "$RETURN_ROOT/source/scripts/verify_optimizer_observer_r98.py" --input "$RETURN_ROOT/reference/observer" --output "$AUDIT_OUTPUT/reference-independent-arithmetic.json"
python "$RETURN_ROOT/source/scripts/verify_optimizer_observer_r98.py" --input "$RETURN_ROOT/candidate/observer" --output "$AUDIT_OUTPUT/candidate-independent-arithmetic.json"
python docs/thesis/evidence/optimizer-return-r100/audit_return_r100.py --return-root "$RETURN_ROOT" --source-repository "$SOURCE_REPOSITORY" --output "$AUDIT_OUTPUT"
```

No checkpoint is deserialized. The audit uses Python and NumPy. It reruns the recorded post-clip filters and scorer on saved predictions, and independently reconstructs one-to-one top300 membership, the score gate and coordinate mapping. It does not rerun the original native one-to-many NMS operator; its cached selected rows, mapping, and later stages are checked. The arithmetic verifier checks saved arrays and finite-probe records without rerunning the neural classifier or claiming bitwise CUDA replay.

## Interpretation limits

The two arms have evolved different model and optimizer states. A cross-arm difference at a selected update is not a same-state intervention on the loss. Fixed-feature classifier changes are not full-model next-forward changes. Nine target selections at three update boundaries do not summarize the entire training trajectory, and these training observations are not the five development losses. The same 20 development photographs support both annotation references; there is no independent capture or physical robot validation.

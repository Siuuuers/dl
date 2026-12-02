# R106 quality, extent and score evidence

Prepared 2 December 2026, Asia/Hong_Kong. Start with the [research synthesis](../../research-quality-extent-r106.md). All results retain the R102 population of 658 fronts, 1224 known corners and 583 complete pairs in 20 development photographs.

## Results and evidence

| Question | Readable record | Machine-readable evidence |
| --- | --- | --- |
| Do partial fronts differ from detected controls in score, size, boundary or ranking? | [Geometry note](geometry-note.md) and [paired-score figure](geometry-head-score-comparison.png) | [Summary](geometry-summary.json), [all 2632 observations](geometry-ledger.json.gz), [protocol](geometry-protocol.json), [validation](geometry-validation.json) |
| Are partial examples present in training? | Training-visibility section of the geometry note | Training visibility and both-arm label hashes in the geometry summary and validation |
| Do missed fronts have current native positives, and does box-only quality change them? | [Assignment note](assignment-note.md), including all 8 supplied and 13 generic misses | [Summary](assignment-summary.json), [all 1316 reference/arm records](assignment-targets.json.gz), [cases](assignment-cases.json), [protocol](assignment-protocol.json) |
| Does the independent assignment calculation agree with native code? | Fidelity section of the assignment note | [Final native gate](assignment-validation.json), [preserved first generation](assignment-validation-run01.json) |
| Does a fresh reproduction describe its call count accurately? | Generation accounting in the assignment note | [Presentation-only validation](assignment-rendering-validation.json), [exact numerically executed source](assignment-executed-script.py.gz) |
| Can same-anchor cross-head agreement improve scores while keeping per-anchor geometry? | [Fixed score experiment](score-note.md) | Protocol, summary, candidate outputs and validation linked from that note |
| Which published mechanisms address the observed questions? | [Primary-literature review](literature-review.md) | Immutable native source links and verified publication links in the review |
| What was delivered and independently checked? | [Research synthesis](../../research-quality-extent-r106.md) | [Delivery validation](delivery-validation.json) |

## Provenance and scope

The return is [PR181](https://github.com/Siuuuers/dl/pull/181), commit `e6a08a907bf674f25ede7ee793621e5311230297`, generated using executable source `007cecb6e3918b1a1299c31a647648915aa2f0e0`. Its source/notebook delivery is `79caf3bbce9ba6c698a259523ad237e412e4b3cd`. The [R105 evidence](../initialization-return-r105/README.md) verifies the return archive, checkpoints, training cost and original output scoring.

The saved `evaluation/native-stage-arrays.npz` SHA-256 is `c4c260a06f042aab9e6eaefe8ce92055d96437397c0c3a972e6c37e2ae6a5270`. It contains 400 arrays, including 80 decoded arrays whose individual identities are checked. The native source pin is Ultralytics `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`.

The assignment audit executes the pinned assigner on saved, un-clipped one-to-one outputs. It records 80 native calls per complete generation, 160 across the 2 preserved generations. It performs 0 checkpoint deserializations, 0 model forwards, 0 backward passes and 0 optimizer updates. Its current reference-conditioned targets do not reconstruct historical augmented training assignments.

The final native gate preserves the hash of the exact numerically executed script, archived above. The delivered script subsequently received a prose-only fix so a fresh run correctly reports no earlier calls. The rendering receipt binds both source identities, verifies unchanged nonrendering AST and numerical files, and tests the note without any additional native execution.

The score experiment is an output-only counterfactual on saved arrays. It does not retrain, edit labels or change application defaults. Geometry-at-anchor preservation does not imply the final selected representative or corner outcome is preserved.

## Reproduction

Use the extracted R104 return described in the R105 evidence, including its evaluation cache, staging metadata and both training-label directories. From the repository root, run:

```bash
python3 scripts/audit_partial_geometry_r106.py \
  --return-root /path/to/r104-return \
  --output /path/to/new-geometry-audit
```

The native audit additionally needs NumPy and CPU Torch 2.14.1+cpu, and the immutable Ultralytics files whose paths and hashes are recorded in `assignment-validation.json` under `native_source_hashes`. Point `--native-root` at the pinned checkout's `ultralytics/` package directory, containing the required `utils/`, `nn/`, `models/` and `data/` paths. The directory must contain those verified files, not a newer installed package. Use the complete project checkout, including its R73 labels and R96 preprocessing evidence. A standalone copy of the new script omits those inputs. The script extracts the relevant native definitions without loading a detector:

```bash
python3 scripts/audit_native_quality_r106.py \
  --return-root /path/to/r104-return \
  --native-root /path/to/verified-native-source \
  --output /path/to/new-assignment-audit
```

Use a new output directory when reproducing, so the preserved delivery evidence and its historical call count remain intact. Each complete native reproduction adds 80 assigner calls. The score note provides the corresponding command for its single fixed recipe.

These diagnostics are optional CPU reproductions. There is no new GPU notebook to run. The R100 Word manuscript and its page-validation record remain bound to their existing edition.

# Reproducing the R111 current-case diagnostic

The executed artifact is complete; no GPU notebook is required to inspect its results. The existing files preserve all 31 selected-logit Jacobians, all 140 component-gradient vectors, nine independently differentiated native gradients, the native assignments and logits for 173,880 anchors, and both suppression-pair calculations. `independent-arithmetic-review.json` binds the retained vectors by hash and independently recomputes the calculations.

## Input identities

The final [protocol](mechanism-protocol.json) specifies every required input file hash and native source hash. [Asset recovery](asset-recovery.json) records recovery of the exact supplied checkpoint and R104 return from ordinary Git ZIP wrapper parts at `Siuuuers/dl` result commit `e6a08a907bf674f25ede7ee793621e5311230297`, under `results/t4/baomai-initialization-r104-t4-001/`. The return archive SHA256 is `8e2c825bd0d67627ceeeec2cdb764dfac2a334ceb2ed309d1079b921fe8986d8`; its supplied checkpoint SHA256 is `532faf2b091a9dcd24859c5819bf5a9e5fe1776d311296a95d08eb3204c629b3`.

The checkpoint must remain unfused. Check out `ultralytics/ultralytics` at `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`. The executed isolated runtime uses Python 3.12.16, Torch 2.14.1+cpu, torchvision 0.29.1+cpu, NumPy 2.3.5, opencv-python-headless 5.1.0.95 and the editable native Ultralytics 8.4.182 checkout. Read the runtime record for actual values. The runner validates the native revision and source hashes, package paths, checkpoint bytes, input tensors and dense prediction parity before derivatives.

Required returned layout:

```
R104_WORK/models/reference-last.pt
R104_WORK/return/staging.json
R104_WORK/return/evaluation/native-stage-arrays.npz
R104_WORK/return/evaluation/traces.json
R104_WORK/return/evaluation/summary.json
R104_WORK/return/source/scripts/quality_focal_r61.py
```

The two saved-ledger descriptive audits also use `return/evaluation/native-predictions.json.gz` and `return/evaluation/details.json.gz`. Original images are the exact repository PNGs, not the user-marked JPEGs. The label directory is `data/reviews/fronts-2026-12-03-r111`, and the replay is `docs/thesis/evidence/annotation-clarifications-r111/replay-details.json.gz`.

## Reuse the sealed plan

For a new reproduction, create a separate empty output directory and copy these four immutable files into it: `mechanism-protocol.json`, `mechanism-cohort.json`, `mechanism-freeze.json`, and `saved-suppression-competitors.json`. Do not copy the existing execution record. Then execute the checked-in runner from the same repository revision, supplying the actual paths:

```bash
python scripts/probe_current_failures_r111.py run \
  --repo REPOSITORY_ROOT \
  --images ORIGINAL_PNG_DIRECTORY \
  --r104-work R104_WORK \
  --reference REPOSITORY_ROOT/data/reviews/fronts-2026-12-03-r111 \
  --replay REPOSITORY_ROOT/docs/thesis/evidence/annotation-clarifications-r111/replay-details.json.gz \
  --native-root PINNED_NATIVE_CHECKOUT \
  --output NEW_EMPTY_OUTPUT_WITH_THE_FOUR_SEALED_FILES
```

The protocol contains hashes and byte lengths rather than machine-specific paths. The runner permits one execution per output directory, preserves a failure record, and does not retry or loosen bounds. It uses two CPU threads and one interop thread, requires at least 4 GiB available system memory before each graph, and checks a 300-second image-loop budget before and after each image. These are execution guards, not an instruction to replace failed cases.

`prepare` is a prospective design step, not needed to rerun this sealed plan. The two earlier preparation versions are preserved under `preparation-history/initial` and `preparation-history/restoration-guards`. Their differences are documented before any model call. The final preparation requires the already saved suppression-competitor audit because the two named suppressor probes were added from that ledger before execution. No case was added after seeing derivatives.

## Restore the packaged array

The GitHub connector's 16 MiB request limit prevents a single base64 upload of the 13,707,195-byte `new_000008-mechanism.npz`. Its two numbered binary parts preserve the exact original bytes. Before a saved-array review, reconstruct it from the repository root:

```bash
python scripts/reconstruct_r111_array.py \
  --manifest docs/thesis/evidence/annotation-clarifications-r111/mechanism/array-parts.json
```

The helper verifies each part's length and SHA-256, then verifies the complete original length and SHA-256 before writing. An existing output must have the same hash. `--output-directory` can select a separate destination. The original hash is `e3b505586ace8aed370c833e44b688942336acad1c638fa5b5b6b1d3af7d0e6d`. All eight other NPZs remain direct files. No model call, derivative calculation or numerical rerun is needed for reconstruction. The original prepared scientific tree is recorded in the part manifest as local commit `0af4ce5b097091ebefe99c0e17ec8909f4dd50e0`.

## Saved-array reviews only

The independent reviewer needs only NumPy and the retained evidence:

```bash
python docs/thesis/evidence/annotation-clarifications-r111/review-source/review_mechanism_evidence.py \
  --evidence NEW_EVIDENCE_DIRECTORY
```

Inspect that review script's command-line options before use; its outputs are written beside the supplied evidence. The production-independent review recomputes the QFL derivative, geometric partition, gradient closure, per-level support, all individual projections and both margin projections, without Torch or model execution.

The assignment correspondence can be reproduced separately:

```bash
python scripts/describe_current_assignments_r111.py \
  --evidence MECHANISM_EVIDENCE_DIRECTORY \
  --replay R111_REPLAY_JSON_GZ \
  --output NEW_ASSIGNMENT_CORRESPONDENCE_JSON
```

The original suppression ledger can likewise be described with `scripts/audit_current_suppression_r111.py --r104-work R104_WORK --replay R111_REPLAY_JSON_GZ --cohort COHORT_JSON --output NEW_SUPPRESSION_AUDIT_JSON`. The executed suppression audit was produced from the preserved `restoration-guards` cohort; its audit-source hash intentionally names that pre-amendment cohort. Residual stages, controls and reference groups are unchanged by the subsequent two-probe amendment. Neither descriptive script performs a model call, a threshold sweep or a new suppression application.

## Scientific scope

The classifier objective is a fresh current-label, batch-size-one objective with frozen inference statistics. It is not a historical optimizer update, native training-BN experiment or independent-test result. Restoring all model state does not turn a derivative into an applied training step. Report the current 11 misses / 1 duplicate / 22 other primary outputs unchanged until a separately trained or postprocessed candidate is actually evaluated.

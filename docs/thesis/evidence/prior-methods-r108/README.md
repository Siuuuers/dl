# R108 prior-method review and classifier evidence

Prepared 2 December 2026, Asia/Hong_Kong. Start with the [research synthesis](../../research-prior-methods-r108.md).

## Completed finding

Doubling partial-foreground QFL at the current R104 supplied-start checkpoint strengthens all five selected under-target partial score directions. All five already point upward. It changes none of the 12 selected direction signs, pushes three over-target scores farther upward, weakens complete-group descent per unit classifier-gradient norm in both saved batches, and introduces background-objective ascent in the nonempty batch. These are fixed-state classifier derivatives, not a trained recognition improvement.

Two under-target complete controls have background contributions that outweigh favorable foreground contributions. The partial reweighting cannot affect one of these raw projections because the partial gradient and selected-logit Jacobian occupy disjoint classifier levels. Keep the existing training and inference defaults. There is no new GPU notebook to run.

The completed edge attribution finds that the selected 3.70- and 2.75-pixel strips contribute 15.54% and 15.69% of their respective partial/background opposition; the rest remains elsewhere. Their projections onto all six complete controls are exactly zero because of disjoint classifier-level support. The saved-output duplicate audit separately explains why the current two formal duplicate extras survive hard NMS: their mutual prediction overlaps are only 0.41206 and 0.47631. All 30,785 retained prediction pairs in both primary arms satisfy the existing 0.50 boundary. No new detector or filter is evaluated.

## Evidence map

| Record | Purpose |
| --- | --- |
| [Historical review](historical-review.md) | Earlier partial weighting, corner suppression, branch weights and already completed transfers |
| [Primary literature](literature-note.md) | QFL, gradient interactions, ranking and pose suppression, with transfer limits |
| [Classifier note](classifier-note.md) | Complete method, all-group findings, numerical meaning and resource accounting |
| [Frozen protocol](classifier-protocol.json), [freeze](classifier-protocol-freeze.json), [input verification](classifier-input-validation.json) | Label-only preselection, fixed current model, unchanged normalization and one factor-2 sensitivity |
| [Combined results](classifier-results.json) | All 12 probes, group objectives, component contributions and cumulative operation counts |
| [Mixed record](classifier-mixed.json) and [raw arrays](classifier-mixed.npz) | First graph; JSON reconstructed after the preserved serialization error |
| [Nonempty record](classifier-nonempty.json) and [raw arrays](classifier-nonempty.npz) | Second graph with complete runtime and restoration receipt |
| [Independent review](independent-review.md) | Separate NumPy arithmetic, 1111 scalar/dot checks, inputs, masks and 20 classifier artifact hashes |
| [Level-support attribution](classifier-level-support.json) | Explicitly post hoc explanation of the exact-zero partial projection, using existing vectors |
| [Illustrative figure](classifier-contributions.png) | Saved-vector explanation of one already preselected complete-front control |
| [Classifier validation](classifier-validation.json) | Frozen executable and classifier artifact checks; no model updates or recognition evaluation |
| [Completed edge attribution](edge-note.md), [protocol](edge-protocol.json), [results](edge-results.json), [validation](edge-validation.json) | Contribution of the two previously selected thin terms; no removal intervention or original-row provenance claim |
| [Independent resumption review](independent-resumption-review.md), [complete result](independent-resumption-review.json) | 24 sealed identities, 168 classifier and 52 edge scalar comparisons with separate wider-precision arithmetic |
| [Duplicate-pair audit](duplicate-pairs-note.md), [protocol](duplicate-pairs-protocol.json), [complete ledger](duplicate-pairs-results.json), [validation](duplicate-pairs-validation.json) | Both initializer arms, every duplicate owner and retained prediction pair, and all other-extra overlap descriptors |
| [Independent duplicate review](independent-duplicate-review.md), [complete result](independent-duplicate-review.json) | Separate scalar/exact-rational implementation checks all 30,785 pairs, 2,466 extra/reference overlaps and every retained output/corner record |
| [Next diagnostic design](next-diagnostic.md) | Bridge actual current misses and duplicates to classification contributions and inference statistics; design only |
| [R93 recovery](r93-recovery.json), [R104 recovery](r104-recovery.json), [runtime setup](runtime-setup.json) | Immutable input recovery and observed CPU dependencies |
| [Delivery validation](delivery-validation.json) | Complete repository deliverable checks, including later explanatory artifacts |

## Preserved initial failure and bounded continuation

The first graph finished its numerical gates and checked state restoration and saved the raw NPZ. JSON export then failed on one NumPy Boolean. Its [original executable](classifier-initial-runner.py), [protocol](classifier-initial-protocol.json), [freeze](classifier-initial-protocol-freeze.json) and [failure receipt](classifier-initial-execution.json) are preserved. The original `classifier-execution.json` also remains the failure receipt; the authoritative completion record is the separate [continuation execution](classifier-continuation-execution.json).

The repaired runner converts that field to a Python Boolean. The [continuation protocol](classifier-continuation-protocol.json) and [freeze](classifier-continuation-freeze.json) permit reconstruction of the mixed report from saved arrays and **only the remaining nonempty graph**. The mixed graph is never repeated. Lost first-graph timing, exact native scalar rounding, loss-vector metadata and state hashes remain unavailable. Its restoration is supported by the checked source path before the raw save; the nonempty graph retains its actual before/after hashes. The independent review distinguishes those evidence levels.

The candidate is the fixed algebraic combination of stored component gradients. Its reused baseline-closure sensitivity threshold is not a separate candidate-backward accuracy certificate. All scalar, gradient and derivative gates retain their original numerical limits.

## Optional reproduction

Use a fresh output directory so published records remain intact. No notebook or GPU is needed. A complete checkout is simplest; a sparse checkout must include the R108 scripts and `scripts/quality_focal_r61.py`.

Recover both immutable returns with the standard-library helpers:

```bash
python3 scripts/obtain_training_batches_r108.py --work-dir /path/to/r108-r93
python3 scripts/obtain_initialization_return_r105.py --work-dir /path/to/r108-r104
```

The verified compressed evidence and model payloads total approximately 161 MB; the R104 helper recovers both model files although this study loads only the supplied-start model. Wrapped files, extracted files, native source and Python dependencies need additional space. Recovery does not deserialize a model.

Use Python 3.12 with Torch `2.14.1+cpu`, torchvision `0.29.1+cpu` and the pinned native Ultralytics source at commit `ee00414e1d86e111ab17fe2aa12a29452eb4b55d` (version 8.4.182). The observed versions of NumPy, headless OpenCV, Polars and the other import dependencies are recorded in `runtime-setup.json`. The task environment installed that source editable with `--no-deps`, because the selected CPU graph uses saved tensors and does not require the optional platform/NVIDIA packages. Headless OpenCV supplies `cv2` instead of the distribution name requested by native metadata. This environment is not a promise that every unrelated Ultralytics workflow is supported.

With that environment active and the native checkout at `/path/to/native-ultralytics`, first freeze the input-only protocol:

```bash
YOLO_AUTOINSTALL=false python -B scripts/probe_classifier_balance_r108.py prepare \
  --r93-work /path/to/r108-r93 \
  --r104-work /path/to/r108-r104 \
  --native-root /path/to/native-ultralytics \
  --output /path/to/new-r108-result
```

Then execute the two native TRAIN graphs:

```bash
YOLO_AUTOINSTALL=false python -B scripts/probe_classifier_balance_r108.py run \
  --r93-work /path/to/r108-r93 \
  --r104-work /path/to/r108-r104 \
  --native-root /path/to/native-ultralytics \
  --output /path/to/new-r108-result
```

Fresh reproduction uses the repaired runner and is not expected to need the historical continuation. The [continuation script](../../../../scripts/continue_classifier_balance_r108.py) remains available to explain and verify the published recovery, with its exact preserved input and executable hashes. Do not overwrite or rerun the initial failed invocation.

The published execution uses two model loads and two forwards, eight component/native classifier-gradient calls, two direct-logit calls and 12 selected Jacobians. It performs zero optimizer updates, EMA updates or recognition evaluations. The nonempty graph took 7.60 seconds with approximately 1.31 GiB process peak memory. The mixed graph's timing and peak memory were not retained, so no total graph runtime is asserted. The runner requires at least 4 GiB available memory before model loading and each graph.

To recreate the illustrative chart from published JSON only:

```bash
python3 scripts/plot_classifier_balance_r108.py \
  --evidence docs/thesis/evidence/prior-methods-r108
```

The repository photographs remain development material. This evidence does not replace an independent evaluation or alter the source-bound R100 Word manuscript and page-validation records.

The saved-array resumption check needs NumPy only:

```bash
python3 -B scripts/verify_classifier_balance_r108.py \
  --evidence docs/thesis/evidence/prior-methods-r108 \
  --out /path/to/new-independent-r108-review.json
```

For a fresh duplicate-pair arithmetic reproduction after return recovery, first freeze a new retrospective protocol, then execute against that new directory:

```bash
python3 -B scripts/audit_duplicate_pairs_r108.py \
  --return-root /path/to/verified-pr181-return \
  --output /path/to/new-r108-duplicate-audit --freeze
python3 -B scripts/audit_duplicate_pairs_r108.py \
  --return-root /path/to/verified-pr181-return \
  --output /path/to/new-r108-duplicate-audit
```

Neither arithmetic reproduction loads a model or changes the original source evidence. The edge attribution was completed before this resumption; the resumed session independently verifies it and adds the duplicate-pair description. Cumulative R108 model execution remains the original two CPU graphs.

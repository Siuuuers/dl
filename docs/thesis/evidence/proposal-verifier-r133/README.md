# R133 executed proposal appearance verifier

26 December 2026, Asia/Hong_Kong. See the [research note](../../research-proposal-verifier-r133.md) for interpretation and primary literature.

**Measured result:** the fixed rejection policy removes one extra from the frozen R127 zero-added-rotation seed-47 candidate. On the unchanged twenty-image, 666-front R116 DEV reference, misses / total extras change from **7 / 19 to 7 / 18**. All 659 matched reference/anchor identities and all 1,218 available endpoint errors stay identical. Admission selects an explicit abstention on TRAIN calibration and recovers no misses.

| Output arm | Matched fronts | Misses | Duplicate extras | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing score > 0.25 | 659 | 7 | 1 | 18 | 19 |
| Unverified score > 0.10 | 664 | 2 | 4 | 97 | 101 |
| Fixed appearance admission | 659 | 7 | 1 | 18 | 19 |
| Fixed appearance rejection | 659 | 7 | 1 | 17 | 18 |

Only `new_000089/A17078` is removed. Its oversized box has maximum reference IoU 0.304198 with R042; the correct A9514 detection of R042 remains. This is an other extra under the fixed evaluator, not proof that its crop contains no cassette material. The one duplicate remains, all three empty DEV images remain empty, and complete-pair success remains 570/583 at five pixels and 581/583 at ten pixels.

## Evidence map

| File or directory | Recorded role |
| --- | --- |
| [protocol.json](protocol.json) | Fixed before actual verifier feature extraction, fitting, calibration and DEV scoring; previous R127/R129 errors were already known. |
| [implementation.json](implementation.json) | Exact feature/fit specification, pre-fit tests and an integration correction that stopped before any fit. |
| [input-manifest.json](input-manifest.json) | Hashes and counts for all 162 originals and labels: 142 TRAIN / 20 DEV. |
| [parity/](parity/) | One label-free CPU numerical check against authenticated saved native outputs. |
| [export/](export/) | Plan, receipt, traces and all frozen TRAIN proposals; 142 detector forwards, no updates. |
| [fit/split.json](fit/split.json) | 112 whole photographs for fitting, 30 other TRAIN photographs for calibration. |
| [fit/fit-examples.json.gz](fit/fit-examples.json.gz) | Full selected/ignored proposal ledger: 3,454 positives and 148 negatives. |
| [fit/model.json](fit/model.json) | Portable HOG/scaler/linear coefficients; no pickle. |
| [fit/calibration.json.gz](fit/calibration.json.gz) | Every declared admission and rejection threshold, calibration outcome and selected policy. |
| [fit/fit-summary.json](fit/fit-summary.json) | One fit, iteration/count summaries, timings and selected policies. |
| [fit/sealed-fit.json](fit/sealed-fit.json) | Input, source and fitted-artifact identities sealed before DEV scoring. |
| [dev/evaluation-start.json](dev/evaluation-start.json) | Seal binding and DEV start time. |
| [dev/details.json.gz](dev/details.json.gz) | Complete four-arm outputs, matches, unmatched records and corner outcomes. |
| [dev/scores.json](dev/scores.json) | Every lower-floor proposal score, invalid-ROI abstention and policy membership. |
| [dev/results.json](dev/results.json) | Primary counts, changed identities, endpoint comparisons and recorded work. |
| [independent-audit.json](independent-audit.json) | 27 successful independent checks, including matching and a held-out crop replay. |
| [adapter-integration.json](adapter-integration.json) | Optional program replay on all twenty baseline sets and failure-path checks. |
| [delivery.json](delivery.json) | Standalone HTML identity, structural/interaction validation and Library persistence status. |

The source archive, detector checkpoint, raw native arrays, private access URLs and duplicate original image bytes are not republished here. Their exact digests remain in the protocol and receipts. The public proposal/score ledgers support inspection of the result without those private access details.

## Use the optional runtime helper

The helper is an explicit research option after existing baseline postprocessing. It does not change application defaults. Install its small feature stack in an appropriate environment:

```bash
python -m pip install -r requirements-r133-helper.txt
```

Add `scripts` to the import path and load the artifact once:

```python
from apply_proposal_verifier_r133 import load_fixed_verifier, reject_frame

model, policy = load_fixed_verifier()
kept_predictions, audit = reject_frame(original_rgb_image, predictions, model, policy)
```

The image must be the clean original Pillow RGB frame. Prediction dictionaries use `bbox_xyxy`, `confidence`, `class_id` and `keypoints` in original pixel coordinates. Keep the original native output as the comparator. The helper returns retained record objects in their original order; it changes no coordinate, corner or detector score and admits no extra boxes. Invalid ROIs stay unchanged and are reported. Actual feature-contract failures stop execution. Fixed artifacts and feature-library versions are checked, and the cutoff is not a user-adjustable CLI parameter.

For an existing image and JSON prediction file:

```bash
python scripts/apply_proposal_verifier_r133.py \
  --image original.png --predictions baseline.json --output candidate.json
```

The output must be new. This helper imports neither Torch nor Ultralytics. The measured baseline-only adapter pass takes about 35 ms per DEV frame at the median in this CPU workspace, excluding file loading and the detector. That measurement includes three empty frames and is not a production latency guarantee.

## Reproduce the completed experiment

Run from the repository root at the published R133 revision. Retain the exact authenticated R127 evidence directory and candidate checkpoint locally. The evidence directory must contain `staging.json`, `evaluation/native-stage-arrays.npz`, `evaluation/traces.json`, candidate label payloads and the R116 reference. Arbitrary replacement checkpoints or images do not reproduce this experiment; the scripts check their identities.

Use the recorded CPU native environment: Torch 2.14.1+cpu, TorchVision 0.29.1+cpu, Ultralytics 8.4.182, NumPy 2.4.6, Pillow 13.0.0 and one OpenCV 5.0.0.93 provider (the executed run used `opencv-python-headless`). Fitting additionally uses scikit-learn 1.8.0, scikit-image 0.25.2, SciPy 1.17.0 and `threadpoolctl`. The receipts include the actual runtime and native source hashes. Merely installing a similarly named newer model package is insufficient.

In the commands below, set these task-specific variables to your local paths. Use a fresh `R133_RUN` directory; existing stage outputs are preserved, not overwritten.

```bash
R133_EVIDENCE=/absolute/path/to/authenticated-r127-evidence
R133_WEIGHTS=/absolute/path/to/candidate-last.pt
R133_RUN=/absolute/path/to/new-r133-run

python scripts/stage_proposal_verifier_r133.py \
  --evidence "$R133_EVIDENCE" --destination "$R133_RUN/data" \
  --media-cache "$R133_RUN/media-cache"

cp docs/thesis/evidence/proposal-verifier-r133/protocol.json "$R133_RUN/protocol.json"

python scripts/export_proposals_r133.py --mode parity \
  --staging "$R133_EVIDENCE/staging.json" \
  --images "$R133_RUN/data/images/val" --weights "$R133_WEIGHTS" \
  --parity-arrays "$R133_EVIDENCE/evaluation/native-stage-arrays.npz" \
  --parity-traces "$R133_EVIDENCE/evaluation/traces.json" \
  --output "$R133_RUN/parity"

python scripts/export_proposals_r133.py --mode train \
  --staging "$R133_EVIDENCE/staging.json" \
  --images "$R133_RUN/data/images/train" --weights "$R133_WEIGHTS" \
  --parity-receipt "$R133_RUN/parity/receipt.json" \
  --output "$R133_RUN/export"

python scripts/run_proposal_verifier_r133.py fit-calibrate \
  --evidence "$R133_EVIDENCE" --data "$R133_RUN/data" \
  --train-export "$R133_RUN/export" --output "$R133_RUN/fit"

python scripts/run_proposal_verifier_r133.py evaluate \
  --evidence "$R133_EVIDENCE" --data "$R133_RUN/data" \
  --fitted "$R133_RUN/fit" --output "$R133_RUN/dev"

python scripts/render_proposal_verifier_r133.py \
  --evidence "$R133_RUN" --data "$R133_RUN/data" \
  --output "$R133_RUN/cassette-proposal-verifier-r133.html"
```

The staging helper uses the pinned repository base for original public image bytes, including the provenance-bound R43 supplement. `--offline` requires those source objects and image payloads to be available locally; `--ca-bundle` accepts a trusted CA bundle when the local environment requires one. The exporter's optional `--limit` is a partial smoke run and does not satisfy the complete 142-image fitting input contract.

The actual completed run used one parity forward plus 142 TRAIN forwards. The verifier fit/calibration took about 39 seconds, and the DEV verifier pass took about 1.30 seconds over 764 valid lower-floor proposals plus one invalid-ROI abstention. DEV detector outputs were replayed from saved arrays. Reproduction timings and timestamp-bearing receipts need not be byte-identical; do not replace the published first-result evidence with a later run.

## Validation and limits

Six feature/selection tests and four policy tests passed before the real fit. The independent audit verifies input/source bindings, all four output arms, matching, score/outcome joins, 659 unchanged match identities and 1,218 identical endpoint errors. The optional runtime adapter independently reproduces all twenty rejection outputs, preserving 677 of 678 baseline records. The report retains all five lower-floor recovery opportunities and clearly separates them from successful helper recoveries, of which there are none.

The standalone HTML uses exact embedded original photo bytes and SVG overlays from recorded coordinates. Its structure, evidence identities and interaction handlers are checked. A native browser executable was unavailable; attempted browser installation was blocked, so rendered layout and mobile-browser behavior are not claimed as tested. See `delivery.json` for the precise scope.

The thirty calibration photographs were held out from verifier fitting but were used to train the detector. All twenty DEV photographs and 106 TRAIN photographs share a known source video; DEV also influenced the supplied initializer's model selection. This is reused development evidence. The one-extra reduction does not establish independent-video performance or a future no-loss guarantee. HOG margins are not calibrated correctness probabilities. The admission failure is retained: every calibration threshold recovering any front adds at least eight extras. No accepted labels, detector weights, baseline inference, historical seed-46 research choice or source-bound R100 manuscript changed.

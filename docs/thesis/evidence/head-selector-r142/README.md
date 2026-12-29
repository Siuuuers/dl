# R142 alternate-head selector: completed evidence

30 December 2026, Asia/Hong_Kong.

**Result:** the fixed helper changes R139 candidate **12 misses / 14 extras to 9 / 18**. Seven additions recover three fronts and add four extras. No previous detected reference is lost. All 1,217 old endpoint errors remain unchanged, two endpoints become available, and five-/ten-pixel pair counts stay 569/583 and 582/583. The helper fails the joint criterion and is not adopted. Read the [research explanation](../../research-head-selector-r142.md).

## Evidence map

| File or directory | Purpose |
| --- | --- |
| `protocol.json` | Prospective eight-feature model, data split, parity, policy and calibration rules |
| `export-implementation.json` | 112 source hashes sealed before the first detector forward |
| `implementation.json` | 116 source hashes sealed before helper fitting |
| `weight-receipt.json` | Actual candidate checkpoint bytes, wrapped parts and outer upload integrity |
| `train-manifest.json`, `parity-manifest.json` | Exact original-image and TRAIN-label identities |
| `parity/` | One actual numerical parity forward and its input/output feature checks |
| `export/` | Complete 143-TRAIN-forward plan, traces and receipt |
| `export-summary.json` | Descriptive output and execution census |
| `fit/` | One fitted model, all selected/excluded examples, twelve calibration trials, policy and pre-DEV seal |
| `dev/` | One fixed evaluation of authenticated saved R139 outputs, both reference editions, scores and exact predictions |
| `independent-audit.json` | Independent scalar feature, target, coefficient, policy, matching and corner replay |
| `adapter-numpy235.json`, `adapter-numpy246.json` | Actual runtime adapter replay in both numerical environments |
| `incremental-admission-census.json` | Post-outcome TRAIN-only single-addition usefulness diagnostic; no second classifier fit |
| `append-matching-lemma.md` | Scoped mathematical consequence of the actual append-only matching contract |
| `report-manifest.json`, `report-control-audit.json` | Standalone report source bindings and actual inline-JavaScript control verification |
| `release-audit.json` | Final publication inventory and preserved experiment source checks |

The standalone interactive HTML is saved separately for the user. Original photos, trained detector weights, full R139 native arrays and the 5.50 MB TRAIN proposal export remain private/reproducible inputs rather than being duplicated here. The public receipt authenticates the complete proposal export. The full fitted example ledger, calibration record, model and development result are included.

## What executed

- One fixed CPU parity forward on `new_000007`, then 143 TRAIN forwards. Both native heads are decoded from each shared forward: **144 detector forwards total**, two model loads, no warmup forwards and no detector optimization.
- One L2 logistic classifier fit on 113 photographs. The fitting examples are 3,481 adequate positives and 148 inadequate negatives; thirteen duplicates and three multiple-owner proposals are excluded.
- Twelve candidate thresholds on the original thirty calibration photographs, with explicit abstention. The selected margin threshold is **−4.583577276830993**, changing calibration 5/15 to 4/15 through one recovery.
- One sealed DEV evaluation on saved detector outputs: **9/18**, with three recovered reference identities, no lost references, and one change of prediction ownership that makes an unchanged primary record a duplicate extra.
- Eight synthetic core-contract tests; **116,441 independent numerical assertions** without another fit; 51 actual adapter calls and 510 checks in each of NumPy 2.3.5 and 2.4.6. The independent audit has zero detector calls and zero classifier fits.

Numerical parity passes with exact input tensor, native/final anchor identities and selected support anchors. Maximum decoded coordinate difference is 0.00048828125 pixels, maximum probability difference approximately 3.338e-6, and maximum feature difference approximately 1.343e-5. The predefined tolerances remain unchanged. This is not bit-identical CPU/GPU decoding or a proof about arbitrary future inputs.

One nonpositive-height primary TRAIN prediction, `new_000031/A14591`, is deliberately preserved and counted as an invalid other extra. It is excluded only from feature-support geometry. Both adapter runtimes preserve it exactly.

## Sealed identities

- Protocol: `2b18ee90a130d77da15c5568925e8d7d907eda8903dfdb86ce8513e93e53c32e`.
- Pre-export implementation: `80ef8037521ea0ece9620f7a089f9dce4493cae44f311421182c741cadee8b50`.
- Pre-fit implementation: `1894b0dfd18e45dda21f4081cf088593fb6ca915fc7ba379a8cb297ccb59f213`.
- Fitted model/policy seal: `51101e09b6d66e31ef96c0c02c167958d65794b591fc24f067691fb9ef443776`.
- Actual candidate weight file: `b38ac3a99f63f8669776e00689ad5a4c24e6378b4e0bf09d0de5d67d53b5277d`, 21,740,782 bytes.
- Original native diagnostics archive: `c34df53a6b33a3a917a475a1815a9218af04acf5585f471d7a2175d37ec3da13`.
- Original upload archive containing wrapped model parts: `c0b178ead52fcd1fbb7b3df81e0392efc1f8b83d54732b6f8a9d6007a02ba1c4`.
- Complete fresh TRAIN proposal export: `3ebeaf2c49391c7ce0eaf888b7a49c1c9fc5a8e0ce1796cf83baea9c587e197b`, 5,504,510 bytes.

## Reproduction

Use a fresh output directory for each execution. Existing evidence is preserved. The source and model checks reject changed inputs. The commands below are for reproduction; the reported experiment has already completed and needs no new notebook run.

### 1. Inputs and separate environments

Obtain the authorized R139 native diagnostics and candidate `last.pt` from the existing completed return. Authenticate the archive and candidate hashes above before extracting/loading. The candidate can be reconstructed by reading its two wrapped ZIP parts in `return-manifest.json` order, checking every wrapper and inner-member hash/length, concatenating the inner bytes, and checking the final weight hash. `weight-receipt.json` records that exact completed reconstruction. Never deserialize an unauthenticated checkpoint.

Stage unchanged images and TRAIN labels:

```bash
python scripts/stage_head_selector_r142.py \
  --native /private/r139-native \
  --output /fresh/r142-data
```

Supply `--ca-bundle /path/to/required-ca.pem` if the environment has an explicit certificate bundle. Reuse `--offline` only when the complete authenticated image cache is available. The fixed source inventory contains 143 TRAIN photographs and the separate one-image parity input. The stager writes only TRAIN TXT labels to its output folder.

Create a separate frozen-detector CPU environment with the exact versions in `protocol.json`: Torch 2.14.1+cpu and TorchVision 0.29.1+cpu from the official CPU wheel index, Ultralytics 8.4.182, NumPy 2.4.6, the sole OpenCV provider `opencv-python-headless==5.0.0.93`, Pillow 13.0.0 and psutil 5.9.5. The exporter checks those versions and native package file hashes before loading the checkpoint. In the executed environment, supporting dependencies were inherited from the existing runtime; the complete relevant record is in `parity/plan.json`.

For helper fitting and saved-output evaluation use the separate environment specified by `requirements-r142-helper.txt`: NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, threadpoolctl 3.6.0 and Pillow 13.0.0. The runtime adapter itself uses the serialized JSON model and NumPy, without scikit-learn or a detector import.

### 2. Fixed parity, then TRAIN export

Run these with the CPU inference environment's Python:

```bash
python scripts/export_head_selector_r142.py \
  --mode parity \
  --manifest /fresh/r142-data/parity-manifest.json \
  --manifest-sha256 791b71d4f4f626ec480bb75699002abd1c5c12720e9ece7ebdc141c90b528ca0 \
  --images /fresh/r142-data/images \
  --weights /private/candidate-last.pt \
  --protocol docs/thesis/evidence/head-selector-r142/protocol.json \
  --protocol-sha256 2b18ee90a130d77da15c5568925e8d7d907eda8903dfdb86ce8513e93e53c32e \
  --parity-arrays /private/r139-native/evaluation/native-stage-arrays.npz \
  --parity-traces /private/r139-native/evaluation/traces.json \
  --output /fresh/r142-parity

python scripts/export_head_selector_r142.py \
  --mode train \
  --manifest /fresh/r142-data/train-manifest.json \
  --manifest-sha256 a9a7785b193381e0a1809bdb6d66b7ace7d810a96a993fd7b7ecab3a8ce90cd3 \
  --images /fresh/r142-data/images \
  --weights /private/candidate-last.pt \
  --protocol docs/thesis/evidence/head-selector-r142/protocol.json \
  --protocol-sha256 2b18ee90a130d77da15c5568925e8d7d907eda8903dfdb86ce8513e93e53c32e \
  --parity-receipt /fresh/r142-parity/receipt.json \
  --output /fresh/r142-train-export
```

The second command refuses a failed parity gate or a changed source/runtime/model. It consumes no development arrays and reads no label TXT files. It does not fit or update the detector.

### 3. Helper fit/calibration, then one sealed evaluation

Run these with the helper fitting environment:

```bash
python scripts/run_head_selector_r142.py fit-calibrate \
  --implementation docs/thesis/evidence/head-selector-r142/implementation.json \
  --train-manifest /fresh/r142-data/train-manifest.json \
  --train-data /fresh/r142-data \
  --train-export /fresh/r142-train-export \
  --split docs/thesis/evidence/proposal-verifier-r133/fit/split.json \
  --output /fresh/r142-fit

python scripts/run_head_selector_r142.py evaluate \
  --implementation docs/thesis/evidence/head-selector-r142/implementation.json \
  --fitted /fresh/r142-fit \
  --native /private/r139-native \
  --output /fresh/r142-dev
```

The first command reads TRAIN annotations only, fits once and serializes the entire calibration grid and policy before its seal. The second cannot fit or choose a threshold. Runtime timestamps and elapsed times will differ on reproduction; exact numerical decisions are checked separately from those provenance fields.

### 4. Independent numerical and runtime replay

```bash
python scripts/audit_head_selector_r142.py \
  --implementation docs/thesis/evidence/head-selector-r142/implementation.json \
  --train-data /fresh/r142-data \
  --train-export /fresh/r142-train-export \
  --original-split docs/thesis/evidence/proposal-verifier-r133/fit/split.json \
  --fitted /fresh/r142-fit \
  --development /fresh/r142-dev \
  --native /private/r139-native \
  --output /fresh/r142-independent-audit.json

python scripts/verify_head_selector_runtime_r142.py \
  --implementation docs/thesis/evidence/head-selector-r142/implementation.json \
  --fitted /fresh/r142-fit \
  --development /fresh/r142-dev \
  --train-export /fresh/r142-train-export \
  --native /private/r139-native \
  --output /fresh/r142-adapter-audit.json
```

The first program independently recalculates features, supervision, normalization, coefficient margins, policy, matching and corners; it does not refit the model. The second calls the actual portable adapter on twenty development frames, thirty calibration frames and one invalid-primary TRAIN case. The published adapter receipts cover both NumPy versions, with exact recorded decisions and zero margin difference. These are bounded software checks, not a future-recognition guarantee.

### 5. Post-outcome TRAIN census and interactive report

```bash
python scripts/census_incremental_admission_r142.py \
  --train-data /fresh/r142-data \
  --train-export /fresh/r142-train-export \
  --fitted /fresh/r142-fit \
  --output /fresh/r142-incremental-census.json

python scripts/report_head_selector_r142.py \
  --fit /fresh/r142-fit \
  --dev /fresh/r142-dev \
  --historical docs/thesis/evidence/proposal-verifier-r133/dev/results.json \
  --train-export /fresh/r142-train-export \
  --parity /fresh/r142-parity \
  --independent-audit /fresh/r142-independent-audit.json \
  --incremental-census /fresh/r142-incremental-census.json \
  --output /fresh/cassette-head-selector-r142.html

node scripts/audit_head_selector_report_r142.cjs \
  /fresh/cassette-head-selector-r142.html \
  /fresh/r142-report-control-audit.json
```

The census uses existing TRAIN predictions and reference labels only. It tests 134 proposals individually and verifies the exact single-addition count identity, with 9,059 checks. It does not fit or evaluate a second learned policy. Among the fitting partition's fifteen metric-useful proposals, one has multiple eligible reference owners and remains excluded. All fourteen existing conflict-free positives retain their positive usefulness label; all 101 existing conflict-free negatives retain their negative label. The six extra adequate duplicate proposals were previously excluded rather than mislabeled.

The compact report contains no duplicated photographs. Its controls browse twelve recorded calibration thresholds plus abstention, four case views, two reference editions and twenty per-image rows. The delivered report is 79,261 bytes. Its actual inline JavaScript passed 1,903 assertions across 61 states. Native browser rendering and mobile layout have not been verified. The calibration explorer never changes the sealed development result.

## Interpretation limits and stopping decision

Calibration had only three primary-conflict-free recovery opportunities and selected one. Only fourteen adequate fitting proposals survive primary conflict; the separate single-addition census verifies that all fourteen recover distinct missed references when tested alone. The image-89 reassignment demonstrates that adequacy and incremental usefulness differ. The supplementary TRAIN-only counterfactual census measures that distinction without fitting a second selector or changing the R142 result.

All calibration photographs trained the detector. The twenty development photographs are reused and share a recording with part of TRAIN. R116 and R111 reuse predictions. No new recording, hidden-box target, accepted label change or independent generalization result is claimed. Keep the 9/18 outcome, all first-run artifacts and the simpler existing candidates. The remaining research questions concern residual-admission supervision and a qualified broader real-photo bank; neither has been validated as an improved runtime policy here.

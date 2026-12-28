# R140 independent audit of the PR217 R139 Colab return

## Finding and recommended next step

The returned evidence passes the independent archive, pairing, source, schedule and target-geometry audits. It establishes that the CPU and full-resolution GPU **coverage pilots** ran with the intended recorded inputs and controls. It does not contain completed 200-pass training or recognition evaluation, so it cannot establish a change in misses or extras.

Complete the already specified fresh full reference/candidate pair before adding a new mechanism. Keep the recipe and evaluation fixed. Exact partial continuation is a separate engineering question; a fresh uninterrupted run is already supported. The actual pilot return provides no reason to invalidate the pair or to change its augmentation during execution.

## Evidence identity and audit scope

- Return: PR217, immutable head `edef061fcf7ef9a8d7b877f108898872a0e4f46e`.
- Executed source: `ecac5cb40ffa6524807f665dabad4ed68c555c91`.
- Archive: `baomai-training-real-r139-diagnostics.zip`, 2,468,313 bytes, 530 unique members.
- Archive SHA-256: `158ac09f978e5dd7c512821fc85c9454d8af2ca457e48c76e6b7b114dc448076`.
- Main audit: `audit_colab_return_r140.py` → `colab-return-audit.json`: **30,127 assertions passed**.
- Independent NumPy geometry replay: `replay_affine_retention_r140.py` → `affine-retention-replay.json`: **5,594 assertions passed**.
- Audit execution imported no PyTorch or Ultralytics and performed **zero model forwards and zero optimizer updates**. The geometry replay loads no original pixels.

The main audit authenticates 116 archived source dependencies against the source contract and available repository copies; staged label bytes; all four receipts; all 144 consumed batches and 568 image presentations; initialization inventory hash aggregation; native source pins; source-to-final target identities; numeric bank-target hashes; RNG continuity; CPU pilot gates; and backup index trace/source bindings. The assertion count describes repeated program checks, not independent statistical evidence about recognition.

The receipt records the supplied cassette initializer, 879 transferred tensors, zero newly initialized tensors and matching construction/training-initial hashes. Checkpoints are absent, so this is an audit of recorded state hashes and their internal consistency, not an independent numerical reexecution of model construction or updates.

## The actual treatment and pilot budget

Both roles stage the same 143-image TRAIN union: 4,041 source fronts, 7,335 known corner slots, 747 unknown slots and 13 empty images. They consume 142 photographs per pass.

In the returned first pass, the candidate replaces `old_000038` with `frame_0127` at zero-based global image slot 115, batch 28. For each mode, the 141 common slots have exactly matching augmented image hashes, final label hashes, target maps and augmentation traces. All 142 slots have the intended matched stochastic controls, including the substitution. All 13 empty photographs remain.

This is an equal-image-slot comparison. It is not an equal-object-row comparison: the substituted old photograph supplies 10 two-known-corner fronts, while the new photograph supplies 43 fronts and 76 known corners. The candidate therefore consumes 33 more source front rows and 56 more known corner slots in this pass.

| Recorded quantity per arm | CPU pilot | GPU pilot |
|---|---:|---:|
| Recipe `imgsz` | 320 | 1280 |
| Actual image tensor | 3 × 192 × 320 | 3 × 736 × 1280 |
| Consumed photographs | 142 | 142 |
| Training forwards / batches | 36 | 36 |
| EMA validation forwards | 3 | 3 |
| Optimizer updates | 13 | 13 |
| Completed training passes | 1 | 1 |

The independent native accumulation calculation reproduces update indices `[0, 1, 2, 3, 5, 7, 9, 12, 15, 19, 23, 28, 34]`. The full planned budget is 200 passes, 7,200 batches, 28,400 image presentations and 463 optimizer updates per arm. The final pilot batch, index 35, has two images and has not yet triggered an optimizer update. A future exact-resume implementation must preserve the pending gradient and accumulation cursor as well as checkpoint state.

## Source targets versus the labels actually retained

| Run | Source fronts | Retained fronts | Dropped fronts | Source known corners | Known corners on retained source rows | Final known corners |
|---|---:|---:|---:|---:|---:|---:|
| CPU reference | 3,998 | 3,962 | 36 | 7,259 | 7,211 | 7,186 |
| CPU candidate | 4,031 | 3,995 | 36 | 7,315 | 7,267 | 7,242 |
| GPU reference | 3,998 | 3,955 | 43 | 7,259 | 7,194 | 7,149 |
| GPU candidate | 4,031 | 3,988 | 43 | 7,315 | 7,250 | 7,205 |

In either CPU arm, 48 known corners disappear with dropped rows and 25 more are cleared on retained rows after transformation. In either GPU arm, these counts are 65 and 45. These losses occur on shared old photographs, so they do not indicate a pairing failure. No source-unknown corner becomes known.

### Complete source-known → final-known transition counts

Every source row appears in exactly one destination column. The final-known columns contain retained rows; the dropped column contains source rows removed by the native candidate filter.

| Run | Source known corners | Final 0 | Final 1 | Final 2 | Dropped |
|---|---:|---:|---:|---:|---:|
| CPU reference | 0 | 128 | 0 | 0 | 8 |
| CPU reference | 1 | 4 | 453 | 0 | 8 |
| CPU reference | 2 | 0 | 21 | 3,356 | 20 |
| CPU candidate | 0 | 128 | 0 | 0 | 8 |
| CPU candidate | 1 | 4 | 463 | 0 | 8 |
| CPU candidate | 2 | 0 | 21 | 3,379 | 20 |
| GPU reference | 0 | 129 | 0 | 0 | 7 |
| GPU reference | 1 | 6 | 452 | 0 | 7 |
| GPU reference | 2 | 5 | 29 | 3,334 | 29 |
| GPU candidate | 0 | 129 | 0 | 0 | 7 |
| GPU candidate | 1 | 6 | 462 | 0 | 7 |
| GPU candidate | 2 | 5 | 29 | 3,357 | 29 |

These are supervision-retention counts. They do not measure positive-anchor assignment, gradient contributions or recognition performance.

## Why CPU and GPU retention differ: replayed mechanism

All 142 source slots in each role have exactly equal native normalized random draws between CPU and GPU modes, including the same scale and translation draws. The global Python/NumPy state traces also match. Different randomness is not the explanation.

The authenticated Ultralytics 8.4.182 geometry was replayed from the recorded source-label arrays and affine draws. Every observed retain/drop decision and every affine/final corner visibility mask matches exactly across all four pilots. The replay authenticates the wheel and `data/augment.py` against the receipt's SHA-256, then extracts only inspected pure NumPy methods. Local NumPy was 2.3.5; Colab records 2.4.6. Exact output-mask agreement is measured despite that version difference; it is not an assertion of complete runtime equivalence.

The native box predicate requires transformed clipped width and height each greater than 2 pixels, retained area ratio greater than 0.10, and aspect ratio less than 100. It compares clipped area against the source box after the sampled scale. There are 31 common drops, five CPU-only drops and twelve GPU-only drops, yielding seven net additional GPU drops.

**Five CPU-only drops:** `new_000024` row 1, `new_000035` row 59, `new_000070` row 4, `new_000027` row 14, and `new_000120` row 4. Each fails only the absolute 2-pixel width or height test at CPU scale. All five survive at GPU scale. For example, `new_000035` row 59 has CPU width 1.9732 pixels and GPU width 7.8928 pixels, with essentially complete retained area.

**Twelve GPU-only drops:** `new_000001` row 15; `new_000025` row 5; `new_000102` rows 5, 10 and 15; `new_000002` row 4; `new_000123` row 42; `new_000051` row 19; `new_000003` row 16; `new_000083` row 21; `new_000126` row 14; and `new_000044` row 16. They are clipped at the top or bottom and fail the size/area/aspect predicate. The JSON contains full preclip and clipped rectangles, widths, heights, area ratios, aspect ratios, corner counts and failed conditions for every changed row. Row numbering is one-based within the staged source label file.

To establish the canvas contribution directly, the audit performed a **label-only numerical intervention**: retain GPU source dimensions, source labels, sampled scale and normalized translation draws, but change output height from 736 to 768, the exact fourfold CPU height. All twelve GPU-only drops then survive. If the pixel-size threshold on this larger canvas is also scaled from 2 to 8 pixels, the CPU retention masks are reproduced exactly on every affected image. Thus the observed difference is explained by the combination of fixed pixel thresholds and different relative rectangular canvas geometry. No training recipe, image pixels or model were changed by this intervention.

The mechanism does not demonstrate harmful training or improved recognition under another canvas. It is a reason to keep full-resolution target monitoring, not to introduce a second treatment into the locked data comparison.

## New bank coverage and limitations

`frame_0127` retains all 43 fronts and all 76 known corners in both actual candidate pilots; ten corners remain unknown. Its source groups are 33 two-known, ten one-known, and zero zero-known fronts. Original box shorter sides range from 15.0 to approximately 33.17 pixels; none are at most 12 pixels.

The proposed data treatment therefore tests one additional photographed configuration. It does not directly supply source examples in the zero-known-corner group or the smallest at-most-12-pixel fragment group. Those limitations should temper any later explanation of residual misses. Augmented geometry may alter visibility in later passes; this first-pass finding does not predict all later exposures.

## Timing, GPU memory and evidence boundary

The GPU receipts record a Tesla T4, batch 4, input size 1280, AMP disabled, and peak allocated CUDA memory of 5,325,292,544 bytes per arm (about 4.96 GiB). This measures allocated memory reported by the process, not total reserved or whole-card memory.

Recorded elapsed GPU times are 56.8699 seconds and 56.0802 seconds; the saved first-pass extrapolation is 6.2750 hours for both 200-pass arms together. It is a rough scheduling estimate, not a guaranteed duration. The receipt includes setup, validation, saving and backup work. The single CSV row is a pilot training monitor; its mAP fields are not the fixed visible-front miss/extra evaluation.

Each run includes an indexed Drive destination and an epoch-one backup index. Their source-contract, staging and trace hashes match the actual archive. However, the archive omits the backup-generation manifests and model/checkpoint bytes. No Drive state was independently accessed by this audit. The ZIP supports the indexed records; it cannot authenticate current checkpoint contents on Drive.

No `.pt` checkpoint, original photograph, final 200-pass receipt, evaluation arrays or full result bundle appears in the supplied archive. The correct thesis status is **coverage pilots returned and independently audited; full paired recognition comparison pending**.

## Reproduction

Run the standard-library audit against the exact original return and checkout:

```bash
python -B audit_colab_return_r140.py \
  --archive baomai-training-real-r139-diagnostics.zip \
  --delivery delivery.json \
  --repo /path/to/dl \
  --output colab-return-audit.json
```

Run the numerical label replay with the pinned official wheel; NumPy is the only imported third-party package:

```bash
python -B replay_affine_retention_r140.py \
  --archive baomai-training-real-r139-diagnostics.zip \
  --wheel ultralytics-8.4.182-py3-none-any.whl \
  --output affine-retention-replay.json
```

The geometry script records and verifies the expected archive, wheel and native-source hashes. It does not install or import the wheel.

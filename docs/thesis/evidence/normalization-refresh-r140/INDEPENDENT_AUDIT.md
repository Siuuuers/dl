# Independent audit of the R140 TRAIN-only BN refresh

The executed single-variant experiment and independent audit are complete. The candidate does **not** meet the predefined detection-success rule: it removes one net extra while losing one correctly detected front. No application promotion is supported by this result.

| Fixed development result | Fresh R127 baseline | BN-refresh candidate |
|---|---:|---:|
| Correctly matched fronts | 659 | 658 |
| Misses | 7 | 8 |
| Total extras | 19 | 18 |
| Duplicate extras | 1 | 2 |
| Other extras | 18 | 16 |
| Outputs on the three empty photographs | 0 | 0 |
| Available known endpoints | 1,218 | 1,221 |
| Usable complete pairs, denominator 583 | 582 | 583 |
| Complete pairs within five pixels | 570 | 569 |
| Complete pairs within ten pixels | 581 | 582 |

There are no newly recovered front identities. The one lost identity is `new_000009/R057`: a reference box approximately ten by fourteen pixels with neither corner annotated as known. Unknown corners do not make that front expendable; the detection endpoint counts it as a real loss.

At the unchanged operating point, its sole qualifying baseline native anchor, A10328, scores 0.25071576 with approximately 0.59709 box IoU. After refresh the same anchor remains adequately placed at approximately 0.57259 IoU but scores 0.23762645, below the fixed strictly-greater-than-0.25 admission rule. No refreshed raw anchor simultaneously satisfies this reference's 0.50 matching threshold and the fixed score rule. This is a read-only diagnosis of the retained arrays, not a threshold sweep or evidence that lowering the threshold would be a safe policy.

The three newly available endpoints are `new_000008/R001/K1` and `new_000008/R003/K0,K1`. R001 is a one-known-corner reference and therefore does not belong to the complete-pair denominator. R003 is a complete reference that was box-matched in both outputs; its previously unavailable pair becomes available at errors 5.2903 and 3.3998 pixels. It therefore improves the ten-pixel pair count without improving the five-pixel pair count. The other five-pixel changes are a gain on `new_000056/R002` and losses on `new_000008/R005,R006`.

All 583 complete-reference fronts are box-matched in both conditions. Thus the baseline pair breakdown is 582 usable plus one matched-but-unavailable, while the candidate has 583 usable. The endpoint and pair results are consistent and use different eligible sets.

On the same 1,218 available endpoints, mean error changes from 1.82843 to 1.84181 pixels, median from 1.67059 to 1.67580, and 95th percentile from 3.81206 to 3.80445. Reporting the common endpoints prevents improved availability from silently changing the error denominator.

## Execution and lineage

- Frozen execution source: `88ff5f2c3df5a8a236be558d48700dcacebc3c60`.
- Protocol SHA-256: `5c9a7ffe17423803fe8172df392456529d708a77136c779ab92f28bf1d7e163d`.
- Core SHA-256: `452b70fc68fb668efd888a2f160819113b677d02d0e737d4073ea639f8c1914c`.
- Original checkpoint SHA-256: `d229d6fc8fca7e2686d7783132e46481f300628087a67230b171d5592e81ed01`.
- Actual workload: twenty fresh baseline parity forwards, 36 TRAIN calibration forwards and twenty candidate EVAL forwards; 76 total, zero optimizer or backward calls.
- Calibration: all 142 accepted old TRAIN photographs, fixed sorted order, 35 batches of four and one batch of two; no R139 new photograph, DEV image, label or augmentation enters calibration.
- CPU elapsed time recorded by the producer: 404.5436 seconds. This is one execution, not a performance guarantee.

All twenty fresh baseline replays pass the original numerical gates. The maximum decoded-coordinate difference is 0.00088501 pixels against a 0.05-pixel bound; the maximum probability difference is 0.000012815 against a 0.0001 bound. Admission masks and retained anchor orders match. Historical baseline detection identities and counts remain unchanged.

## Independent audit

`audit_bn_refresh_r140.py` produces `independent-audit.json`. **26,601 assertions passed.** It imports NumPy and OpenCV, but neither Torch nor Ultralytics, and performs no model load, model forward, optimization or additional experiment.

The audit independently:

- Authenticates the checkpoint bytes, fixed source closure, protocol, original image bytes, archived baseline arrays, R116 labels, execution receipt and candidate-seal bindings.
- Reconstructs every clean TRAIN batch tensor and every DEV input tensor from original pixels, matching the recorded hashes.
- Checks each of 126 BN layers was visited once per calibration batch and verifies actual per-layer `N×H×W` counts. The final two-image batch has exactly half the weight of each four-image batch.
- Pools copied batch means/unbiased variances with an independent FP64 central-moment merge, including the between-batch term and removal of the per-batch Bessel correction.
- Separately replays the selected shifted-moment arithmetic in NumPy, reproducing **all 252 stored FP32 statistics buffers bit-for-bit**. All 19,376 channels have nonnegative pooled variance; the minimum is approximately `3.6202723e-7`, and no channel requires clamping.
- Reconstructs native stage rows, inverse letterbox coordinates and strict postclip suppression; independently matches all predictions and references and checks duplicates, misses, extras, gains/losses and all corner outcomes.

### Floating-point detail

The independent central-moment and selected shifted-moment FP64 estimates agree within the declared arithmetic-comparison bounds. Every variance also casts to exactly the same FP32 value. Five mean channels cast to the adjacent FP32 number under the alternate summation order. Exact rational arithmetic proves that each mathematical weighted mean is precisely the midpoint between those adjacent FP32 values. The audit records these five ties explicitly; it does not describe both summation orders as universally bit-identical or widen a recognition-evaluation tolerance. Replaying the actual selected arithmetic reproduces every stored buffer exactly.

## Full-ledger artifact and evidence limits

The complete per-layer, per-batch moment ledger is a separate reproduction artifact rather than being embedded in the public summary:

| File | Bytes | SHA-256 |
|---|---:|---|
| `calibration.json.gz` | 13,987,491 | `686f9424a94d8fbf0925748e5c4aa53031d69e0bbec2314d86d527936beb32fb` |
| `candidate-bn-statistics.npz` | 211,915 | `0069b3773515ed9b35b9cb3f6198a291b171e27e17aa1b2a2094ed0358eedbd4` |
| `candidate-seal.json` | 13,421 | `445bbff73164a0bd594bb3eaaa06c780bc3a3e5db715674e64665e4a58a3219f` |
| `receipt.json` | 12,197 | `ae65ea091f2eb548ad5d1346eb82dddd9c2a921a6ba32d73631af91ddd478c9e` |

The execution guards verify restoration of counters, modes, caches and unrelated registered state and preserve every learned parameter. The independent audit checks these recorded guard hashes and independently verifies the numerical statistics; it does not reload a full candidate model. Its report states that boundary explicitly.

The candidate was sealed before candidate DEV export and reference-label reading. These remain measurements on the reused twenty-image development collection, with shared recording content and prior model-selection exposure. The result closes this one proposed refresh procedure. It neither proves that normalization adaptation can never help nor changes the pending R139 data-treatment experiment.

## Reproduction

The recorded audit runtime used NumPy 2.5.5 and OpenCV 5.0.0, supplied by `opencv-python` 5.0.0.93. It needs the complete execution artifact folder, authenticated R127 evidence, original staged pixels and checkpoint bytes. The checkpoint is hashed only.

```bash
python -B audit_bn_refresh_r140.py \
  --execution /path/to/r140-execution \
  --evidence /path/to/r127-evidence \
  --images /path/to/staged/images \
  --weights /path/to/candidate-last.pt \
  --repo /path/to/dl \
  --output /tmp/r140-independent-audit.json
```

The script requires a completed receipt and preserves any existing differing audit output. It modifies no source, original evidence, training recipe or application configuration.

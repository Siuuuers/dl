# Verified assignment return and completed cache analysis

The [result and research decision](../../qfl-assignment-results-r91.md) explains the findings. Source return: [PR165](https://github.com/Siuuuers/dl/pull/165), head `49a46bbc1d41c6a7e7c4c8cb64124079e70878e1`. Its original notebook records forty frozen forwards. This directory adds no new model calls or optimizer steps.

| File | Scope |
| --- | --- |
| [package-verification.json](package-verification.json) | Eight wrapper/member hashes, fixed reconstructed archive hash, byte-for-byte checks of all 215 extracted members, 214 inventory entries, 147 published and current source/reference files, recorded frozen-state checks |
| [audit.md](audit.md) and [audit.json](audit.json) | Independent raw assignments, scalar objectives, full-record correspondence, fresh matching, original-category migrations, suppression neighborhoods, useful protections and fixed-owner box-quality targets |
| [cache-analysis.json](cache-analysis.json) | Complete direct-logit budget, score bins, empty-image split, fixed groups of four denominator sensitivity, 20 head/reference recipe rows and case changes |
| [head-matrix.csv](head-matrix.csv) | Exact original-view detection and known-corner counts for both checkpoints, two references and five head/output recipes |
| [head-cases.json.gz](head-cases.json.gz) | Fresh per-image matches, misses, extra identities and original-view corner outcomes |
| [head-selection.json.gz](head-selection.json.gz) | Selected raw anchor identities and cap/tie audit |

## Reproduce

Obtain all eleven ordinary Git files from `results/cpu/baomai-qfl-assignment-r90-cpu-001/` at the immutable return head. Place them in a separate return directory. Read each single member of the eight ordered part ZIPs and concatenate its bytes. Do not concatenate the wrapper ZIP bytes. The reconstructed archive must be 150,088,271 bytes with SHA256 `83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966`.

Extract its safe, unique, non-symlink members into `RETURN_DIR/extracted`. Retain the wrappers, return manifest, external verification and reconstructed results ZIP in `RETURN_DIR`. The package verifier independently compares every extracted member to the verified ZIP before trusting any extracted inventory. Make the original source commit available with `git fetch origin 9f8c710fb2f14f14c9508c3206af905088e1a239` if it is absent from the local repository.

```bash
python scripts/analyze_qfl_cache_r91.py \
  --return-dir /absolute/path/to/RETURN_DIR \
  --output /absolute/path/to/new-cache-analysis

python scripts/audit_qfl_return_r91.py \
  --return-dir /absolute/path/to/RETURN_DIR/extracted \
  --output /absolute/path/to/new-independent-audit
```

Both scripts use NumPy and the existing repository helpers. They need no model weights, GPU, Torch installation or new image data. New output directories preserve the published evidence. The raw archive is retained in its original return PR rather than duplicated in this evidence directory.

## Limits

All analyses use repeatedly inspected development photographs. The independent checks reproduce NumPy target calculations, scalar derivatives and saved-output scoring. They do not repeat the producer's exact Torch FP32 sigmoid/BCE/NMS or its forty model forwards. The new one-to-one comparison is a saved-row selection reconstruction, with no above-cutoff ties or cap effects. Its corners are original-view only.

Direct-logit mass is not a parameter-gradient norm. The four-image pooling is only denominator sensitivity on cached evaluation outputs. Fixed-owner box-quality targets do not rerun native top-k assignment and do not predict future detections. No trained improvement or default promotion is claimed.

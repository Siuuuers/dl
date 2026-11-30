# PR168 offline miss investigation

Read the [research note](../../research-r94-return-misses.md) for conclusions, primary literature, and the proposed next experiment.

## Bound inputs

- Return: [PR168](https://github.com/Siuuuers/dl/pull/168), commit `42a109b87e1d0f1c45855a00b17a714227ea35f2`.
- Path: `results/t4/baomai-one2one-background-r94-t4-001/`.
- Manifest SHA256: `014a3a88d9091bacb8783ff67fb7cf15ae75f5dd18a545d95b914f2951f57e2f`.
- Reconstructed evidence archive SHA256: `7d8307692c465b147f3eede30e8ff501dffbbe7a36d7b852e4c8c618e7f52f22`.
- Executable experiment source: `e480f316ce85b950a07a073444db7b5cbf93d01d`.
- Analysis branch starts from PR167 notebook head `09932c6e837bfb306eda2242175c3faac2913ac6`; runtime helpers match the archived source. Its later Drive-mount notebook generator is not used by this audit.

The model checkpoint wrappers are unnecessary for this analysis. Do not unpack or load model pickles to reproduce it.

## Rerun

Use a checkout containing this script and its existing project dependencies. NumPy is required; Pillow and Matplotlib are required only for figures. In a shell from the repository root:

```bash
git fetch origin 42a109b87e1d0f1c45855a00b17a714227ea35f2
mkdir -p /tmp/r94-miss-input
git archive 42a109b87e1d0f1c45855a00b17a714227ea35f2 \
  results/t4/baomai-one2one-background-r94-t4-001/return-manifest.json \
  'results/t4/baomai-one2one-background-r94-t4-001/baomai-one2one-background-r94-results.part*.zip' \
  | tar -x -C /tmp/r94-miss-input

python scripts/analyze_r94_return_misses.py \
  --return-dir /tmp/r94-miss-input/results/t4/baomai-one2one-background-r94-t4-001 \
  --work /tmp/r94-miss-extracted \
  --output docs/thesis/evidence/r94-return-misses

git lfs pull --include='data/images/val/*.png' --exclude=''
python scripts/render_r94_miss_audit.py \
  --evidence docs/thesis/evidence/r94-return-misses \
  --returned-evidence /tmp/r94-miss-extracted
```

The extraction directory is scratch work and should remain outside the repository. The script checks each wrapper, chunk, archive, inventory member, reference, and archived source dependency before scoring. The graph and crops use original image hashes from the recorded lineage.

## Files

| File | Contents |
|---|---|
| `summary.json` | Original measurements, replay receipts, miss taxonomy, exact selected operating points, gained/lost identities, and historical protection membership |
| `misses.json.gz` | Each missed front, target geometry, witness predictions, highest eligible score, top300/threshold/final-stage membership, and suppression witnesses |
| `misses.csv` | Flattened miss ledger for spreadsheet inspection |
| `confidence-curves.csv` | Every attainable one-to-one score event for both arms on R73/R50; preserves native top300 and postclip suppression |
| `new-misses-contact-sheet.png` | Source photograph crops of the nine new fixed-cutoff misses |
| `confidence-tradeoff.png` | Misses versus total extra outputs on R73, with both models and selected points |
| `confidence-tradeoff.pdf` | Exportable single-page version of the confidence plot |
| `figure-manifest.json` | Verified photograph identities, figure input/output hashes, and renderer version |

## What is verified

Six wrappers reconstruct the expected94,512,603-byte archive. All506 inventoried inner files are hash-verified. The analysis checks111 archived source files,1,080 paired consumed training batches,160 official per-image score records, and40 one-to-one raw native selections. Both references are annotations of the same20 development photographs. There are zero new model forwards or optimizer updates.

Exact event thresholds use the immediately lower FP32 value; Python float64 `nextafter` would round back to the original score in native FP32 inference and incorrectly exclude the event. Independent selected-point replays check the published0.25 rule, rounded0.13 sensitivity, and matched-budget events.

This is retrospective operating-point analysis, not probability calibration or a validated new deployment cutoff. At candidate confidence>0.12849922478199005, the primary counts are22 misses/0 duplicates/27 other extras, but the protected `new_000010/R033` remains lost relative to the control. A rounded literal0.1285 does not retain the same event group. The ordinary0.13 point has23 misses/0 duplicates/27 other extras.

One-to-many native NMS is not replayed with torch/torchvision; its saved native rows, postclip suppression, and all scoring records are verified. Model binaries and current training-time assignment masks are outside this audit. The selected model, reference labels, loss implementations, and inference policy are unchanged.

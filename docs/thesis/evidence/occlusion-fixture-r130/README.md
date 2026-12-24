# R130 visible-occlusion label fixture

**C01 is excluded from recognition training.** It is a source-bound label/coverage fixture with an artificial lower seam and an implausible extra-prong appearance. No accepted TRAIN labels are changed.

The [protocol](protocol.json) records the donor mask, placement, reviewed proposals and exclusion. The [results](fixture-results.json) bind image/label bytes, all generated assets and the complete twenty-object identity map. The [fixture labels](C01-proposed-labels.txt) are a separate proposal only. The [independent visual review](independent-review.json) checks all three affected fronts and the full scene.

All 20 fronts remain. Known corners change 38→36: row 11 right and row 12 left become `(0,0,0)`. Row 11's nominal visible ymax tightens 384.03→380.0; row 8 and row 12 boxes remain unchanged. Eighteen source lines are exact. Original-image and source-label hashes are enforced before generation. Pixel changes are confined to the pasted mask. These are array/annotation checks, not a native-loader/loss test or recognition result.

```bash
python scripts/build_occlusion_fixture_r130.py --image /path/to/new_000080.png --labels /path/to/r127-return/datasets/candidate/labels/train/new_000080.txt --output /path/to/fixture-r130
```

The separate companion review shows the full-image seam as well as the target detail. See the [R130 synthesis](../../research-real-data-occlusion-r130.md) for the shift toward a bounded existing-real-image review before another training treatment.

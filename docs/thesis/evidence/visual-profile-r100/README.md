# Returned failure properties and cached output probes

This evidence extends the earlier R78 size and encoded-brightness study to the historical main QFL candidate and the fresh R98 return in [PR175](https://github.com/Siuuuers/dl/pull/175). It joins physical image context to exact candidate-selection stages. It does not introduce a trained detector or change the benchmark reference.

## Evidence and reproduction

- [Summary](summary.json): input hashes, descriptive cohorts, extra-output associations, annotation-informed ordering and valid-area probes.
- [Per-front records](cases.json.gz): 1316 rows for 658 references in two fresh arms, unmatched outputs, descriptive same-image controls, and all 40 exact matching checks.
- [Visual review](visual-review.md): provisional physical observations tied to cases, with explicit uncertainty.
- [Selected image crops](figures/selected-01.png) and [further cases](figures/selected-02.png): original RGB pixels with reference and cached-prediction overlays.
- [Figure manifest](figures/manifest.json): original-image hashes and selection identities.
- [Historical QFL and training profile](../failure-profile-r100/README.md): 658 development fronts, 3999 training fronts and coarse geometric coverage.
- [Raw return audit](../optimizer-return-r100/README.md): archive, source, training, optimizer and saved-output checks.

Run from the repository with the verified, extracted PR175 return and the original 20 PNGs. Git LFS pointer text is not an image; image and label SHA256 checks must pass before analysis.

```bash
python3 scripts/profile_returned_failures_r100.py \
  --return-root /absolute/path/to/extracted-return \
  --image-root /absolute/path/to/original-pngs \
  --output docs/thesis/evidence/visual-profile-r100

python3 scripts/render_failure_review_r100.py \
  --image-root /absolute/path/to/original-pngs \
  --output docs/thesis/evidence/visual-profile-r100/figures
```

The renderer's optional `--include-inventory` writes all missed-front and unmatched-output review sheets. Dependencies are NumPy, SciPy, Pillow and Matplotlib; the two imported project parsing/scoring modules do not load a model. These analyses use **0 model forwards and 0 training updates**.

## What is checked

The driver checks the four evaluation evidence hashes, all 20 original image hashes and all 20 corrected R73 label hashes. An independently written score-ordered matcher reproduces every match identity, count and IoU in the 40 fresh one-to-one image/model comparisons. It verifies that cached native rows map to decoded boxes and selected anchor IDs exactly. The companion raw-return audit independently reconstructs top-300 membership and the strict score gate.

Dense one-to-one candidates are decoded `xyxy` boxes. The 8-pixel vertical letterbox offset is removed, then coordinates are clipped to 1280 by 720. The score gate is strictly greater than 0.25. Matching requires reference IoU at least 0.50; suppression removes overlaps strictly above 0.50. These inequalities are kept separate.

A miss is assigned its earliest observed exclusion: no dense eligible geometry; eligible boxes outside top 300; no eligible top-300 box above the score gate; suppression; or final matching competition. Both outside-top-300 misses have compatible scores far below 0.25, so removing that cap alone would not recover them.

The fresh reference has 24 misses, 1 duplicate and 27 other extras. The candidate has 29, 0 and 23. Both miss one complete-corner front. All five newly lost fronts have a shorter box side above 16 pixels and an eligible top-300 box below the score cutoff. The 16-pixel split is descriptive, not a physical detectability threshold or an exclusion from evaluation.

## Two explicit output probes

The **annotation-informed ordering probe** uses greatest IoU to a human reference to order NMS over the unchanged above-cutoff pool. Final matching still uses the original object scores. It recovers only `new_000009/R056`: reference 24/1/27 becomes 23/2/27; candidate 29/0/23 becomes 28/0/23. The reference gains another duplicate. This needs evaluation labels, cannot be deployed, and is not a maximum-recall bound or a learned quality estimator. It replicates a mechanism question already examined in R95 on different checkpoints.

The **positive-area output probe** removes only final boxes whose clipped width or height is nonpositive, applying the same rule to both arms. Reference anchor 14606 in `new_000010` has y1 = y2 = 720. Removing that invalid output gives 24/1/26; the candidate remains 29/0/23. Matched reference/anchor identities are preserved. Consequently their associated corner coordinates and corner-success states are unchanged. This is a separate output-validity policy, not a change to the recorded benchmark, a newly recognized cassette, or an application-default promotion.

## Descriptors and limits

Width, height, aspect ratio, border distance and neighbour overlap are annotation geometry. Any positive-IoU extra association uses the greatest-overlap reference; it does not prove physical ownership, nor reproduce the full TIDE taxonomy.

Appearance fields are exploratory. Pixel coverage floors the left/top box edges and ceils the right/bottom edges, then clips to the image. This differs from the earlier R78 pixel-centre inclusion rule, as do the statistics and ring definitions; numerical photometric values are not directly comparable across the two protocols. Weighted encoded RGB uses 0.2126R + 0.7152G + 0.0722B; it is not calibrated luminance. The gradient is the mean Sobel magnitude divided by 8 within the reference rectangle. The contrast proxy compares its mean with an 8-pixel rectangular ring after excluding all annotated boxes, requiring at least 8 ring pixels. Excluding these rectangles does not guarantee pure background; rack, gripper and other unannotated material can remain. The ring therefore uses reference annotations and is not a deployable feature. Interior occluder pixels can dominate the rectangle. A gradient can come from a gripper edge or texture, so it is not a calibrated blur measure or visibility score.

Descriptive controls share photograph and known-corner count and minimize squared log width/height ratios. Controls may be reused, can be geometrically dissimilar when no close alternative exists, and are not independent pairs. No causal conclusion or inferential test is based on their brightness differences. The stronger earlier R78 photograph-by-corner analysis remains the source for the old brightness observation; the new pooled medians do not supersede it.

Qualitative categories are provisional observations, not validated segmentation masks or prevalence estimates. Frame truncation and occluders may coexist. Neither a zero-corner label nor a large box reveals the visible fraction. These 20 photographs were already used throughout model selection; object counts are not independent capture counts. No result establishes performance on a new capture session.

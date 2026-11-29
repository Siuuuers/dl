# Completed fixed-checkpoint intensity probe

PR161 returns the completed R78 intensity experiment at commit `2750a53ba24023fee2067fca7d98767a64f7c488`. The [original compact archive](https://github.com/Siuuuers/dl/blob/2750a53ba24023fee2067fca7d98767a64f7c488/results/t4/baomai-intensity-probe-r78-t4-001/baomai-intensity-probe-r78-results.zip) has 9,736,438 bytes, SHA-256 `c58e484b114f1792b4c5cbde19523d9c0043ac7461de73d60997c8436ee23038`, and 193 members. It contains no model weights or photographs.

The recorded run uses published source `b5e4ab659c66a6632acf7d7ff1b7fece14e3c289`. It makes 480 model calls across four unchanged checkpoints, three gains, 20 photographs and two raw views. All 160 unchanged-image calls occur first. Their native JSON outputs exactly equal the archived R76/R77 controls, so their numeric drift and discrete decision changes are zero. The notebook in the repository remains the unexecuted published template. The return is the evidence that the separate notebook run completed.

## Primary result

All rows use the corrected 658-front reference and established two-view corner average. Pair denominators are 583. Duplicates are included in extras, and other extras equal extras minus duplicates. Identity gain 1.0 is each checkpoint's own comparator.

| Seed and schedule | Gain | Misses | Extras | Duplicates | Other extras | Pair ≤5 px | Pair ≤10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46 native | 0.8 | 21 | 41 | 5 | 36 | 571 | 582 |
| 46 native | 1.0 | 18 | 51 | 15 | 36 | 573 | 583 |
| 46 native | 1.2 | 18 | 54 | 18 | 36 | 572 | 583 |
| 46 constant | 0.8 | 20 | 43 | 5 | 38 | 570 | 582 |
| 46 constant | 1.0 | 16 | 46 | 12 | 34 | 570 | 583 |
| 46 constant | 1.2 | 16 | 54 | 16 | 38 | 569 | 583 |
| 47 native | 0.8 | 21 | 49 | 11 | 38 | 571 | 582 |
| 47 native | 1.0 | 15 | 54 | 14 | 40 | 571 | 583 |
| 47 native | 1.2 | 17 | 52 | 10 | 42 | 571 | 582 |
| 47 constant | 0.8 | 20 | 48 | 10 | 38 | 570 | 582 |
| 47 constant | 1.0 | 16 | 52 | 11 | 41 | 573 | 583 |
| 47 constant | 1.2 | 17 | 55 | 13 | 42 | 571 | 582 |

Darkening reduces duplicates in each checkpoint, but increases misses by 3, 4, 6 and 4, without recovering any primary reference. Its effect on other extras is 0, +4, −2 and −3. Every checkpoint loses a ten-pixel complete-pair success. Brightening gives no net detection improvement and increases other extras in three checkpoints. The fourth retains its other-extra count while adding three duplicates. Neither altered gain gives a joint improvement. No gain or checkpoint is promoted.

## Changed cases

- At gain 0.8, `new_000008/R011` stays detected but its maximum averaged corner error rises from 6.8449 to 11.4571 px, 6.5244 to 11.1584 px, 5.9233 to 18.6607 px and 5.7469 to 18.3136 px, in table checkpoint order. Thus fewer extras do not establish better corner localization.
- At gain 1.2, both seed-47 models lose `new_000007/R013`, a complete reference approximately 74.5 × 10 pixels at the top image boundary. Their returned complete-pair denominator becomes 582, while the success denominator remains all 583 eligible fronts. Mean error is conditional on returned pairs, so its denominator must accompany any comparison.
- The only primary detection gain occurs for seed-46 constant weighting at gain 1.2: `new_000011/R059`, with one known corner. The greatest retained IoU moves from 0.4944037 to 0.5000216, only just crossing the 0.50 matching threshold. This run also loses zero-known `new_000010/R032`, leaving the total misses unchanged.
- Twelve reference fronts are missed by all four identity controls. Eleven remain missed across all twelve checkpoint/gain conditions. The exception is the threshold-near gain above.

Both altered gains increase the mean maximum complete-pair error for all four checkpoints. The complete original-view and two-view results, all four evaluation references, known-corner strata and gained/lost identities remain in `independent-outcome-summary.json`. `independent-primary-changed-cases.json` includes reference and prediction coordinates, known-corner errors and greatest-overlap retained alternatives for every changed primary case. These are retained-output diagnostics, not reconstruction of decoded pre-filter candidates.

## Pixel intervention and limits

The original images are 1280 × 720. The intervention multiplies encoded BGR values by 0.8 or 1.2 using float64, rounds to nearest even, clips to 0–255 and returns uint8. Identity is an exact copy. Input geometry, checkpoints, score and IoU thresholds, full-image inference and reflection/averaging remain fixed.

Gain 1.2 clips at least one channel in 0.0225% to 7.7332% of pixels depending on the photograph, with a mean of 1.7067% over the 20 equal-sized images. The mean clipped channel fraction is 1.1612%. Gain 0.8 causes no clipping. These statistics are reconstructed from original pixels. They do not establish that clipping caused a particular failure, and a gain of 1.2 is not a measured 20% increase in physical illumination.

The fixed global gains do not evaluate every local contrast, tone, denoising or learned enhancement method. This result is evidence about these four checkpoints under this specified digital intervention. The same photographs have guided repeated development, and the four related checkpoints are not four independent capture populations.

## Independent verification

[The independent verifier](../../../../scripts/verify_intensity_return_r79.py) is a standalone replay whose scoring primitives originate in the earlier independent verifier. It imports no producer/project scorer, Torch, OpenCV or Ultralytics. It performs zero model forwards and zero optimizer updates.

The passed receipt verifies two Git blobs, all 193 archive members, the 94 published source files including the 93-script import closure, 80 reference-label files, four exact identity controls and the ordered 480-call log. It separately hashes the four previously reconstructed checkpoint files without unpickling them. PIL decodes the 20 verified PNGs and NumPy independently reconstructs all 60 transformed pixel arrays and clipping records.

Independent reflection, suppression, box association, corner averaging, matching, duplicate/other-extra classification and scoring reproduce 16,675 native records, 96 reference/model/gain/output comparisons, 1,920 image scores and 63,408 reference cases. The maximum float difference is 8.88e−16. The compact evidence here preserves the returned native predictions and summaries, independent reconstructed cases and changed-case details. The larger original replay payload remains in the returned archive and is bound by hash.

Reproduce from the safely extracted archive, original-image folder and optional reconstructed checkpoint folder:

```bash
python scripts/verify_intensity_return_r79.py \
  --evidence /path/to/extracted-r78-return \
  --archive /path/to/baomai-intensity-probe-r78-results.zip \
  --images /path/to/original-images \
  --model-dir /path/to/reconstructed-models \
  --output-dir docs/thesis/evidence/intensity-probe-r78-return
```

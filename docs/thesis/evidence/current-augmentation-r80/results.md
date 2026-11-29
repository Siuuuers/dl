# Current training cohort in cached augmentation draws

Exact image and label hashes identify all 137 current training photographs inside the earlier 142-photograph audit. The full training recipe also matches. The selected records contain 3784 distinct source fronts, 11352 object presentations and 411 image presentations.

These are the original three diagnostic draws. Their seeds retain the original 142-image indexing. No new image transform, model inference, training or historical-training replay is performed. Repeated presentations are not independent photographs.

| Source known corners | Retained with 0 | Retained with 1 | Retained with 2 | Removed |
| --- | ---: | ---: | ---: | ---: |
| 0 | 397 | 0 | 0 | 14 |
| 1 | 13 | 1337 | 0 | 21 |
| 2 | 21 | 78 | 9394 | 77 |

The native pipeline removes 112 presentations: 103 have zero clipped rectangle area and 9 retain positive area. The latter have a largest short side of 4.047 pixels. There are 363 retained clipped boxes. No previously unavailable corner becomes available, and all 39 empty-image presentations remain empty.

## Rotation and rectangle envelopes

Each recorded matrix transforms the four corners of the original annotation rectangle. The ratio below compares its axis-aligned enclosing rectangle with that transformed rectangle polygon. It does not measure cassette material, background, occlusion or annotation correctness. Correct rotation of a true rectangular target can require a larger axis-aligned box.

| Source known corners | Median envelope area ratio | Maximum ratio | Median short-side factor after removing scale |
| --- | ---: | ---: | ---: |
| 0 | 1.143 | 3.807 | 1.094 |
| 1 | 1.135 | 3.070 | 1.111 |
| 2 | 1.165 | 3.216 | 1.149 |

The source short-side bands are descriptive, with 94 distinct source rows within 0.0001 pixel of a band boundary. Continuous geometry is retained for every row. No physical size cutoff is claimed.

The fixed review cases are the largest envelope ratio in each known-corner group among retained, unclipped records. They identify geometric inspection cases, not confirmed bad labels or evidence that rotation harmed training.

| Source known corners | Cached case | Source width × height px | Envelope area ratio |
| --- | --- | ---: | ---: |
| 0 | new_000114/pass01 / row 7 | 177.760 × 4.430 | 3.807 |
| 1 | new_000027/pass02 / row 14 | 216.000 × 8.000 | 3.070 |
| 2 | new_000001/pass02 / row 4 | 162.000 × 6.000 | 3.216 |

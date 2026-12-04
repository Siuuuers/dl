# Neighboring-frame geometric evidence

This bounded exploratory audit asks whether an adjacent available DEV image offers a geometric candidate for each of the ten frozen misses. It does not run a detector, modify predictions, establish object identity, or measure an improvement.

## Frozen method and source

`protocol.json` and `source/audit_neighbor_support_r118.py` were saved before the first registration run. The prior development outcomes were already known. Input hashes bind the 20 original images, R116 reference labels, R114 miss ledger, recovered predictions, and R116 independent replay. The supplied script reproduces the audit with `--run` after input verification.

The 32 directed fits cover every numeric-adjacent available DEV pair. Filename gaps reset the analysis. ORB mutual ratio matches and one fixed full-affine RANSAC configuration are used, with no sweep. `registration/*.json` retains the matched point arrays, inlier masks, transforms, residuals and global spatial coverage. No feature is chosen using reference boxes.

## Per-case directions

IoU is measured against the **image-clipped projected polygon**, with raw-polygon IoU also retained in `cases.json`. A large overlap is a geometric candidate only. Local counts refer to inlier source points within the current target box expanded by 40 pixels. Empty image area is unobserved.

| Current miss | Direction | Neighbor | In-frame area | Local inliers | Best reference / IoU | Reference detected at .25 | Best saved prediction IoU |
| --- | --- | --- | ---: | ---: | --- | --- | ---: |
| [new_000008/R001](panels/new_000008-R001.png) | previous | new_000007 | 1.000 | 0 | new_000007/R003 / 0.232 | True | 0.218 |
| [new_000008/R001](panels/new_000008-R001.png) | future | new_000009 | 1.000 | 0 | new_000009/R006 / 0.210 | True | 0.200 |
| [new_000008/R007](panels/new_000008-R007.png) | previous | new_000007 | 0.322 | 0 | — / — | — | — |
| [new_000008/R007](panels/new_000008-R007.png) | future | new_000009 | 1.000 | 0 | — / — | — | — |
| [new_000008/R033](panels/new_000008-R033.png) | previous | new_000007 | 1.000 | 0 | — / — | — | — |
| [new_000008/R033](panels/new_000008-R033.png) | future | new_000009 | 1.000 | 0 | — / — | — | — |
| [new_000011/R055](panels/new_000011-R055.png) | previous | new_000010 | 1.000 | 0 | new_000010/R014 / 0.150 | True | 0.119 |
| [new_000011/R055](panels/new_000011-R055.png) | future | unavailable | — | — | — / — | — | — |
| [new_000053/R022](panels/new_000053-R022.png) | previous | unavailable | — | — | — / — | — | — |
| [new_000053/R022](panels/new_000053-R022.png) | future | new_000054 | 1.000 | 0 | new_000054/R001 / 0.114 | True | 0.110 |
| [new_000058/R019](panels/new_000058-R019.png) | previous | new_000057 | 1.000 | 0 | — / — | — | — |
| [new_000058/R019](panels/new_000058-R019.png) | future | new_000059 | 1.000 | 0 | new_000059/R018 / 0.048 | True | 0.054 |
| [new_000058/R020](panels/new_000058-R020.png) | previous | new_000057 | 1.000 | 0 | — / — | — | — |
| [new_000058/R020](panels/new_000058-R020.png) | future | new_000059 | 1.000 | 0 | — / — | — | — |
| [new_000086/R057](panels/new_000086-R057.png) | previous | unavailable | — | — | — / — | — | — |
| [new_000086/R057](panels/new_000086-R057.png) | future | new_000087 | 1.000 | 0 | — / — | — | — |
| [new_000087/R048](panels/new_000087-R048.png) | previous | new_000086 | 1.000 | 0 | new_000086/R048 / 0.561 | True | 0.488 |
| [new_000087/R048](panels/new_000087-R048.png) | future | new_000088 | 1.000 | 2 | new_000088/R048 / 0.382 | True | 0.421 |
| [new_000088/R057](panels/new_000088-R057.png) | previous | new_000087 | 1.000 | 0 | — / — | — | — |
| [new_000088/R057](panels/new_000088-R057.png) | future | new_000089 | 1.000 | 0 | — / — | — | — |

## Interpretation limits

- Exploratory follow-up on repeatedly inspected development images; this is not independent validation.
- No detector invocation, training, association policy, threshold change, or detection improvement is evaluated.
- Numeric filename adjacency is a bounded availability rule; it does not verify timestamps, frame interval, or recording identity.
- Only the 20 verified DEV images are available here; no TRAIN neighbors or gap-crossing pairs are used.
- An affine transform approximates image motion; parallax, occlusion, repeated texture, and object movement can invalidate local correspondence.
- Small global inlier residuals do not demonstrate local alignment at a missed front; sparse local support remains unresolved.
- Overlapping projected boxes, row labels, and detector anchor IDs do not establish the same physical cassette across frames.
- A neighbor's within-frame detected state comes from the fixed R116 one-to-one evaluation; it is not a temporal detection or identity label.
- Pixels outside either image are unobserved. A partially clipped projection cannot be counted as evidence that a cassette is absent.
- All automatic correspondences require visual identity review; no physical identities are confirmed by this script.

## Review artifacts

Open `review.html` for all ten PNG panels. Each has annotated and clean original-pixel crops, with no image warping. All intersecting reference rows are shown; mapped regions are yellow, current missed targets red, and other references blue. The JSON retains the requested crop separately from its bounded in-image extent. Each reference/prediction correspondence is frame-local and unresolved across time.

`case-directions.csv` contains every case and both directions, including unavailable frames. `summary.json` counts geometric candidates only. `receipt.json` binds the frozen source/protocol to the outputs.

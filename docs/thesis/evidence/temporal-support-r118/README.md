# R118: cutoff reconstruction and neighboring-image evidence

4 December 2026, Asia/Hong_Kong. Completed from verified published predictions and original images, with no model execution or training.

Read the [research companion](../../research-temporal-support-r118.md) for the findings and next decision. For visual review, start with the [ten-case panel index](neighbor/README.md) or open [review.html](neighbor/review.html) locally with its adjacent panel files. Physical identities remain unresolved.

## Results and scope

| Candidate one2one condition | Misses | Duplicate extras | Other extras | Invalid outputs |
| --- | ---: | ---: | ---: | ---: |
| Unchanged pipeline, score > 0.25 | 10 | 0 | 15 | 0 |
| Unchanged pipeline, score > 0.10 | 4 | 7 | 131 | 6 |
| Separate exclusion of zero-area outputs at 0.10 | 4 | 7 | 125 | 0 |

Six fronts are recovered at the cost of 123 additional extras in the unchanged pipeline. All complete-front records remain unchanged. At the lower cutoff, image 58 R020's useful A9687 is suppressed by the higher-scoring A9527. Both reference IoU and mutual proposal IoU are retained. The earlier conversation's 125 other extras differs by the six invalid outputs, but its unavailable source prevents determining its exact implementation.

The neighboring-image audit retains all ten misses and twenty directions, seventeen available. All 32 directed global fits return matrices, but no available miss-direction has an inlier inside its target. One has two inliers within the target expanded by 40 pixels. These are geometric descriptors, not a temporal detection result. Neither weak local registration nor low cross-frame visible-box overlap proves that useful temporal evidence is absent.

The 0.10 comparison is a retrospective reconstruction with known prior conversational results. The neighbor source and protocol were frozen before their first registration outcome. Both studies use already inspected development images with confirmed recording overlap. Keep the existing 0.25 diagnostic baseline. No live defaults change.

## Evidence map

| Artifact | Purpose |
| --- | --- |
| [Recovery procedure](review/recovery.md) and [receipts](recovery/) | Exact six published wrappers, complete archive verification and all twenty original-image hashes |
| [Cutoff protocol](cutoff/protocol.json) | Frozen inputs, 113 local source hashes, two fixed conditions and explicit invalid-output accounting |
| [Cutoff summary](cutoff/summary.json) and [details](cutoff/details.json.gz) | Every prediction, reference match, extra, suppression link and corner outcome |
| [All ten miss diagnoses](cutoff/miss-cases.json) | Dense proposal eligibility and earliest failing stage under each cutoff |
| [Preserved preliminary attempt](cutoff/preliminary/) | Stopped-before-scoring source/protocol and the bounded numerical-parity correction |
| [Independent summary](review/independent-summary.json) and [details](review/independent-details.json.gz) | Scalar mapping, suppression and scoring independent of the production reconstruction |
| [Crossimplementation receipt](review/crossimplementation-receipt.json) and [source review](review/source-review.md) | Complete output/case comparison and saved-array mechanism review |
| [Prior-count discrepancy](review/prior-count-discrepancy.json) | Exact six-invalid-output numerical distinction, without inventing the missing source |
| [Neighbor protocol](neighbor/protocol.json), [summary](neighbor/summary.json) and [receipt](neighbor/receipt.json) | Fixed method, original inputs, source identity and all 49 bound output files |
| [Registrations](neighbor/registration/) | All 32 transforms, raw mutual feature matches, inliers, residuals and coverage |
| [Neighbor cases](neighbor/cases.json) and [complete CSV](neighbor/case-directions.csv) | All twenty directions, projected polygons, clipping, local support, roundtrips and ranked overlaps |
| [Scientific review](review/neighbor-scientific-review.md) and [root visual review](review/visual-review.md) | Independent overlap arithmetic, interpretation limits and inspection of all ten panels |
| [Package checksums](checksums.json) and [validation receipt](validation.json) | Final deliverable integrity and bounded publication checks |

The interrupted later thin-TRAIN assignment arrays, runner and temporal-history policy were **not recovered**. They are not part of this package, and their conversation-only outcomes are not certified. The original published detector arrays remain recoverable through PR #191 rather than being duplicated in this directory.

## Scripts and reproduction

- [analyze_temporal_candidates_r118.py](../../../../scripts/analyze_temporal_candidates_r118.py) reconstructs the fixed cutoff comparison using the established production scoring pipeline. It prohibits Torch, TorchVision and Ultralytics imports.
- [review_cutoff_r118.py](../../../../scripts/review_cutoff_r118.py) independently maps float32 rows, suppresses and scores them with the reviewed scalar scorer.
- [compare_production.py](review/compare_production.py) compares every retained prediction, anchor, reference case, extra identity, suppression owner and measurement across both implementations.
- [audit_neighbor_support_r118.py](../../../../scripts/audit_neighbor_support_r118.py) executes the fixed ORB/affine diagnostic. Its exact Python, NumPy, OpenCV and Pillow versions are bound in the protocol. It refuses source/runtime/input drift or overwriting a completed receipt.
- [validate_package.py](review/validate_package.py) verifies the final file manifest and frozen source/output identities without invoking a model or repeating registration.

Restore the published inputs using [recovery.md](review/recovery.md). For a cutoff replay, use a new empty scratch directory containing a copy of the published `cutoff/protocol.json`, then run from the repository root:

```bash
python3 -B scripts/analyze_temporal_candidates_r118.py \
  --repo /absolute/path/to/dl \
  --evidence /absolute/path/to/recovered-r113/extracted \
  --output /absolute/path/to/new-cutoff-replay \
  --protocol-sha e1ba187ed6188ad45e3a244f56d174bf8500c4eac70d547d40f07b1b27a2273b
```

Use a separate empty output directory for the independent review with the same `--repo` and `--evidence` arguments. The comparison program accepts `--repo`, `--evidence`, `--production` and `--review`. Preserve the committed evidence rather than rerunning into it.

The neighbor runner writes to the fixed evidence path in its checkout. Reproduce it only in a disposable checkout whose neighbor destination contains the published protocol and frozen source copy but no completed outputs, using the recorded runtime and `--raw`, `--images`, `--run`. A different runtime requires a separately identified new freeze, not rewriting this result. It is unnecessary to rerun registration to inspect the retained feature arrays, transforms and panels.

## Verification limits

The production baseline agrees with the R116 reference replay. The independent comparison covers 40 condition/image sets and 1332 case records, with 68,902 numeric and 16,162 nonnumeric comparisons. Maximum absolute numeric difference is 4.44 × 10⁻¹⁶ under the existing 10⁻¹² tolerance. Native/final prediction records and discrete decisions match exactly.

The first production preparation stopped before any image scoring because exact equality was applied to equivalent floating-point IoU expressions. Its source, protocol and failure record remain in `cutoff/preliminary/`. The revised preparation uses the already published R116 tolerance, retaining exact discrete outcomes. No score, suppression, geometry, label or outcome rule was changed in response to a result.

The independent neighbor review checks 56 polygon overlaps across all seventeen available directions, with maximum IoU discrepancy 2.39 × 10⁻⁷ from float32/float64 arithmetic. All ten panels were inspected for legibility, reference context and explicit unobserved areas. These checks establish numerical integrity and reviewability, not cross-frame physical identity, correct camera motion, causal training effects or unseen-recording generalization.

# R141 saved-output diagnosis of the completed R139 comparison

This is a descriptive replay of the authenticated PR #219 return. It changes no recognition policy and executes zero model forwards, backwards or optimizer updates. The source archive SHA-256 is `c34df53a6b33a3a917a475a1815a9218af04acf5585f471d7a2175d37ec3da13`.

## Verification scope

The script passes 1,489 checks. It independently reconstructs above-0.25 native selection for both heads in all 80 saved head/image records, FP32 inverse coordinate mapping, both fixed post-clipping suppression stages, and deterministic match and duplicate identities under both references. It also calls the authenticated original scorer to reproduce every saved per-image detection record and aggregate detection/pair count. The independent IoU comparison uses a 1e-12 arithmetic check while all matching and suppression decisions retain their original exact thresholds. No threshold is selected here.

The one-to-many native check replays the admitted >0.25 subset. The original lower 0.001 NMS pool is not independently rerun. Lower-score proposals cannot suppress a higher-score proposal in the greedy NMS ordering. The resulting admitted anchor IDs and pre-clipping rows match exactly. The 300-output cap remains present. This audit does not rerun a detector or establish correctness on new recordings.

## Primary detection changes

| Change | Front | Size, px | Known corners | Best eligible score, reference → candidate | Best eligible IoU, reference → candidate |
| --- | --- | ---: | ---: | ---: | ---: |
| gained | `new_000010/R034` | 142.16 × 8.52 | 0 | 0.209775 → 0.259876 | 0.559700 → 0.544805 |
| gained | `new_000087/R048` | 44.33 × 21.00 | 1 | 0.248386 → 0.301942 | 0.830334 → 0.870464 |
| lost | `new_000008/R007` | 75.00 × 23.00 | 1 | 0.409103 → 0.217305 | 0.816325 → 0.803196 |
| lost | `new_000008/R033` | 53.00 × 53.00 | 1 | 0.558097 → 0.151754 | 0.747258 → 0.778279 |
| lost | `new_000008/R034` | 66.00 × 34.00 | 1 | 0.272919 → 0.091117 | 0.807539 → 0.790342 |
| lost | `new_000056/R016` | 48.00 × 16.00 | 0 | 0.334777 → 0.237437 | 0.661025 → 0.719251 |

The primary candidate gains two fronts and loses four, producing 10 → 12 misses. All four losses retain adequate dense geometry and fail the strict >0.25 score requirement. Three reference boxes touch the right image edge in `new_000008`, including R007 which also touches the top. The fourth touches the bottom edge in `new_000056`. Boundary contact uses a declared 1e-4-pixel tolerance for TXT-coordinate roundoff. Their shorter sides are approximately 23, 53, 34 and 16 pixels. A tiny-only explanation does not account for all four. Edge location describes the annotated visible extent, not a measured physical occlusion percentage.

## Earliest unresolved stage

| Role/head | Score | Geometry | Native NMS | Postclip suppression |
| --- | ---: | ---: | ---: | ---: |
| reference/one2one | 8 | 1 | 0 | 1 |
| reference/one2many | 2 | 1 | 1 | 1 |
| candidate/one2one | 11 | 1 | 0 | 0 |
| candidate/one2many | 3 | 1 | 1 | 0 |

The candidate primary head has 11 score-limited misses and one geometry-limited miss. Changing NMS at the unchanged score cutoff cannot recover any of those twelve from the candidate primary head. Lowering a score cutoff cannot repair the remaining geometry-limited case in that head.

`new_000088/R057` is a 7 × 17-pixel one-known-corner reference. The largest dense box IoU is approximately 0.455364 in the reference primary head and 0.466845 in the candidate primary head, below the fixed 0.50 requirement. The already measured alternate head detects it in both arms. Geometry failure is therefore head-specific, not proof that no available model representation can locate it.

The reference primary head has a genuine suppression failure at `new_000009/R057`. Its only adequate proposal, A10329, has score 0.261850 and reference IoU 0.568477. A10168 suppresses it at a prediction-to-prediction IoU of 0.616369. The suppressor has score 0.272691 but reference IoU 0.478351 and matches no reference. In the candidate the same front is score-limited, so the historical reference suppression case does not justify an NMS change for the candidate.

The candidate alternate head misses `new_000011/R055` because native NMS suppresses adequate A9036 (score 0.526699, reference IoU 0.571358) in favor of A9037 (score 0.680495, reference IoU 0.496169). Their pre-clipping box IoU is 0.856912. This is a concrete ranking/localization conflict, not evidence that a new NMS threshold would improve the overall output.

## Cross-head complementarity

The candidate alternate head detects all 654 primary detections and seven additional fronts:

- `new_000008/R007`, `new_000008/R033`, `new_000008/R034`
- `new_000010/R032`
- `new_000056/R016`
- `new_000058/R020`
- `new_000088/R057`

All four newly lost primary fronts are among those seven. No reference identity is detected exclusively by the primary head in either arm. The matched-identity union is 661/666 in each arm. Independently computed maximum bipartite matching on the combined final output sets also gives 661/666. This establishes a five-miss ceiling for that already postprocessed proposal pool under reference-aware optimal matching. It does not produce a usable fusion policy or imply that selecting the seven recoveries can avoid new extras. The candidate alternate head already has 27 extras, versus 14 for the primary.

Five candidate references remain missed by both final head outputs: `new_000008/R036`, `new_000009/R057`, `new_000011/R055`, `new_000053/R022` and `new_000058/R019`. The fixed final-output union cannot recover them merely by changing which existing accepted head output is selected. Broader dense proposals, different supervision or better localization are separate interventions.

## Extras

| Role/head | Formal duplicates | Positive overlap below matching IoU | Zero reference overlap |
| --- | ---: | ---: | ---: |
| reference/one2one | 1 | 17 | 1 |
| reference/one2many | 0 | 22 | 4 |
| candidate/one2one | 0 | 13 | 1 |
| candidate/one2many | 1 | 18 | 8 |

The candidate primary extras comprise thirteen outputs with positive reference overlap below the matching threshold and one with no reference overlap. These are geometric categories and do not label pixels as physical background. Between-model anchor IDs identify lattice positions, not persistent object identity. The public ledger therefore records same-anchor transitions without claiming each lost anchor key means a removed physical false object.

## Minimal next hypothesis

The measured alternate head contains all four lost primary identities and three further recoverable primary misses. That supports a bounded, separate investigation of whether TRAIN-fitted, whole-photograph-calibrated selection can distinguish these additional adequate proposals from alternate-head extras. It does not establish that such a selector will work. A primary-preserving candidate should leave original accepted records unchanged and evaluate all additions, full matching changes, corner availability and extras. If calibration cannot recover a front without the predeclared penalty, the admission rule should abstain.

A reviewed partial-front data treatment remains a separate question. The observed new losses include larger border-truncated fronts, so the next data bank should check visible extent and image-boundary appearance as well as tiny and zero-known-corner examples. No bank labels, unknown points or whole-photo holds are revised by this saved-output analysis.

## Reproduction

```bash
python scripts/diagnose_r139_return_r141.py \
  --repo-root /path/to/dl \
  --native-root /path/to/authenticated/native \
  --archive /path/to/baomai-training-real-r139-diagnostics.zip \
  --output /private/failure-diagnostic.json \
  --public-output /public/failure-diagnostic-public.json
```

The public JSON omits original annotation and selected prediction coordinates. Its private counterpart supports the visual report. Both keep all measured gains, losses, stages, ownership categories and limits.

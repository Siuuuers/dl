# R74: partial-front scores and visible box extent

The remaining misses separate into low-score candidates and unsuitable box extent. Many unmatched outputs already locate the surviving known corner accurately, while their boxes disagree with the visible extent.

This independent replay uses the saved PR158 reviewed-label checkpoint outputs and all decoded R69 proposals under the adopted R73 reference. The completed output has 640/658 matches, 18 misses, 50 unmatched outputs including 14 reference-based duplicates, and 572/583 complete pairs within five pixels. No detector inference, optimizer update, label amendment or threshold search is performed.

## 1. The 18 original-view misses

The fixed original-view candidate pool gives 13 confidence failures and 5 geometry failures. Above the existing score cutoff of 0.25, its maximum one-to-one match count is already 640. Reordering suppression alone therefore has an additional-match upper bound of zero. Across all decoded candidates, the bound rises to 653. Changing scores while retaining those boxes could recover at most 13 fronts, before considering unwanted outputs and corner quality.

The 13 confidence cases contain nine one-corner fronts and four fronts with no known corners. Their highest eligible scores range from 0.00016235 to 0.24624206, with median 0.09796730. All nine known corners are accepted on the highest-score eligible candidate, but only 6/9 are within five pixels. Each of the nine has some eligible candidate with its accepted known corner within five pixels. A score change must therefore distinguish candidate quality as well as raise detection scores.

| Reference | Known corners | First barrier | Greatest raw IoU | Score of greatest-IoU box | Highest eligible score | IoU at that score | Accepted known-corner error at that score |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| new_000008/R007 | 1 | Confidence | 0.818582 | 0.00001047 | 0.24268354 | 0.643673 | 8.09 px |
| new_000008/R033 | 1 | Confidence | 0.918767 | 0.00064549 | 0.00908217 | 0.728300 | 12.96 px |
| new_000008/R034 | 1 | Confidence | 0.850187 | 0.00199913 | 0.09796730 | 0.753018 | 5.96 px |
| new_000009/R054 | 0 | Confidence | 0.719512 | 0.02762221 | 0.02762221 | 0.719512 | No known corner |
| new_000009/R055 | 1 | Confidence | 0.595507 | 0.00620149 | 0.01454296 | 0.510712 | 2.62 px |
| new_000009/R056 | 1 | Geometry | 0.446675 | 0.22104371 | No eligible box | — | — |
| new_000010/R014 | 0 | Confidence | 0.801846 | 0.16027912 | 0.20918462 | 0.773644 | No known corner |
| new_000010/R030 | 1 | Confidence | 0.790265 | 0.00065443 | 0.09514816 | 0.588135 | 1.39 px |
| new_000010/R032 | 0 | Confidence | 0.892660 | 0.23970711 | 0.23970711 | 0.892660 | No known corner |
| new_000010/R033 | 0 | Confidence | 0.890745 | 0.05626077 | 0.10343885 | 0.793215 | No known corner |
| new_000011/R055 | 1 | Geometry | 0.499352 | 0.00070292 | No eligible box | — | — |
| new_000011/R056 | 1 | Geometry | 0.406508 | 0.26188967 | No eligible box | — | — |
| new_000011/R057 | 1 | Geometry | 0.338829 | 0.34908065 | No eligible box | — | — |
| new_000011/R059 | 1 | Confidence | 0.793043 | 0.21310103 | 0.21310103 | 0.793043 | 0.85 px |
| new_000011/R060 | 0 | Geometry | 0.414755 | 0.04324934 | No eligible box | — | — |
| new_000053/R022 | 1 | Confidence | 0.589806 | 0.00008658 | 0.00016235 | 0.549299 | 2.08 px |
| new_000088/R051 | 1 | Confidence | 0.718462 | 0.09676558 | 0.09676558 | 0.718462 | 3.78 px |
| new_000090/R039 | 1 | Confidence | 0.811515 | 0.10358991 | 0.24624206 | 0.593301 | 0.44 px |

The five geometry failures have greatest raw IoU from 0.338829 to 0.499352. All five greatest-overlap boxes are wider and taller than their references. Median width and height ratios are 1.66 and 1.28. Lowering a score cutoff cannot create an eligible box for these fronts. The nearly eligible new_000011/R055 box still has IoU below the fixed 0.50 rule, and its score is also low.

## 2. The 50 unmatched outputs

Of the 36 nonduplicate unmatched outputs, 33 overlap at least one reference and 3 have zero overlap with every reference. Zero-overlap outputs have no designated reference association in the assignment-join file. The greatest-overlap reference is a descriptive geometric relation for the remaining outputs, not evidence of physical ownership or the native assignment owner.

The clearest concentration is 29 nonduplicate outputs whose greatest positive overlap is with a one-corner reference. These concern 16 distinct reference fronts across 7 photographs. In 27/29, the accepted known corner is within five pixels. The same 27/29 count holds before two-view corner averaging. Their median box width is 1.98 times the reference width. Every one has greater horizontal side error opposite the known corner than on its known-corner side, with median absolute errors 25.15 and 1.58 pixels respectively. Seven of the 16 associated reference fronts are currently missed. These repeated outputs are not 29 independent fronts.

All 14 duplicates overlap a reference already assigned to another prediction. Their mutual overlap with the matched output ranges from 0.474437 to 0.699915, below the unchanged suppression threshold above 0.70. In 5/14, the lower-score duplicate has better box IoU to the shared reference. The duplicate label alone therefore does not establish that the higher-score record has better localization.

## 3. The next diagnostic

The smallest useful next step is the frozen current-checkpoint assignment replay on its exact training set, with a separate diagnostic replay of the development photographs. For each selected output anchor, record the actual assigned owner, foreground status, predicted score, constructed target, box-quality component and known-corner component. Keep these native assignments separate from the greatest-overlap reference used above. This distinguishes poor assignment, a low supervision target, underprediction of a useful target, and a quality target that rewards an accurate surviving corner despite poor visible box extent.

A subsequent training change should follow that distinction. The present evidence does not choose a new loss or a new confidence threshold. Preserve misses, total unmatched outputs, their duplicate subset and known-corner outcomes together when comparing an intervention. The same fixed 20 photographs can support this bounded development comparison. They cannot establish generalization to new captures.

## Evidence and reproduction

The [summary](summary.json), [all 18 misses](misses.json.gz), [all 50 unmatched outputs](unmatched.json.gz), [all target traces](targets.json.gz) and [native-anchor join cases](development-join-cases.json) retain exact values. The [validation receipt](validation.json) binds every input and generated numerical artifact. All 40 FP32 arrays pass member and tensor hash checks, and all 1390 native output records reconstruct exactly. Final matching identities, misses, extras and duplicates also reproduce the saved baseline.

From the repository root:

```bash
python scripts/analyze_partial_front_r74.py
```

The script reconstructs the verified original NPZ member from the repository archive parts. An optional `--decoded-npz` path can supply the identical saved member directly. It imports NumPy and Python standard-library modules, with independent decoding, matching and geometry arithmetic.

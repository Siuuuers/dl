# Boundary and inclusion review R102

Completed 1 December 2026. This package applies three registered boundary marks, inspects four distinct requested inclusion cases, resolves two identifier ambiguities as far as the evidence permits, and replays unchanged saved outputs. There are zero model forwards and zero training updates.

## Main results

- The exported R102 reference retains 658 fronts, 1224 known corners and 583 complete-corner fronts. Three x-boundaries change. No row is deleted.
- Original-image review supports retaining `new_000008/R001`, `new_000053/R022` and `new_000055/R023`. The separate-front ownership of `new_000010/R034` remains uncertain, so the existing row is held pending adjudication.
- R036 is not a reference in image 10, which has 34 rows. P036/A10648 maps to R032 and is only a possible interpretation of the request. A14606 is fresh-reference P035, a zero-height prediction at the bottom edge in the same neighbourhood as R034.
- All eight saved output sets reproduce R101 measurements and per-image scores exactly. The three boundary corrections change only the supplied-model outcome: 37 misses / 5 duplicates / 55 other extras becomes 38 / 5 / 56. Its image-56 P021 loses its R015 match. All seven other output sets retain their counts and assignments.
- Historical main QFL remains 20 / 1 / 26. Removing all four requested rows counterfactually gives 17 / 1 / 27 on 654 fronts. Three misses disappear from the reference and one matched output becomes an extra. The unchanged predictions recover no front.
- All 16 exclusion subsets preserve the exact per-front outcomes of the common 654 retained identities in every output set. Stable reference and original prediction identities are retained through rematching.
- All 72 model/image replays over the declared -2/0/+2-pixel boundary grid retain the nominal R102 counts and assignments. This is a discrete transfer check, not a confidence interval.
- A separate positive-area output probe removes three zero-height outputs across three output sets without changing any match. It is not an annotation change or an application default.

## Evidence inventory

| File | Purpose |
| --- | --- |
| `mark-mapping.json`, `mark-mapping.md` | Screenshot registration, source hashes, stroke-centreline extrema and three changed fields |
| `user-marked-*.jpg` | The three supplied marked screenshots, copied without alteration |
| `pixel-observations-before-predictions.json` | Directed original-pixel observations saved before current prediction geometry was opened |
| `inclusion-review.json`, `inclusion-review.md` | Physical inclusion judgments, historical provenance and unresolved identity |
| `summary.json` | Eight output sets under R101 and R102, focus cases and changes |
| `cases.json.gz` | Full per-image scores and stable-ID per-front results under both references |
| `exclusion-scenarios.json` | All 16 subsets, denominators, exact common-cohort state hashes and transitions |
| `sensitivity.json` | Nine image/reference positions and 72 model/image replays |
| `dense-stage-diagnostic.json` | 32 saved-array queries for eight selected cases, two fresh one-to-one models and two references |
| `positive-area-probe.json` | Independently reported output-validity filter and original output identities |
| `validation-code-review.json`, `validation-code-review.md` | Independent implementation and evidence audit |
| `pdf-manifest.json`, `pdf-validation.json` | Compact review PDF source coverage, page map, artifact hash and render review |

The complete interpretation and literature basis are in the [research note](../../research-inclusion-r102.md). The [R102 reference manifest](../../../../data/reviews/fronts-2026-12-01-r102/manifest.json) identifies the only exported label changes. The main Word manuscript retains its source-bound R100/R73 benchmark edition.

## Reproduction

Use a checkout containing this review and the verified PR175 return extracted by `scripts/recover_optimizer_return_r100.py`. The return is pinned to commit `7cff91176c761a871b3221ce5bd8f9057505a14a`. Historical outputs are loaded from the existing R59 archive and R97 selected-QFL cache, with their hashes checked. The R101 baseline is pinned to parent commit `f6662dab095d05a85e5d73772444358d587edd97`.

```bash
python scripts/review_inclusion_r102.py \
  --return-root /absolute/path/to/verified-return
```

By default the driver uses the three archived `user-marked-*.jpg` files in this directory. An optional `--feedback-root` can instead point to an original upload directory containing `444698.jpg`, `444701.jpg` and `444703.jpg`. Both routes verify the same original hashes before applying the marks. The driver writes only the R102 reference and this review's computed evidence, leaving the R101 and training sources intact. It uses the existing full-image scorer and an independent matcher to check every scenario. All boxes, scores, points and output ordering stay fixed in the reference comparisons.

The driver makes 136 dataset-level reference replays, including the two baseline versions and 15 additional nonempty exclusion subsets for eight output sets. The mask-zero subset reuses the already computed R102 result. It makes eight further dataset replays for the separate output-validity probe and 72 one-image replays for boundary sensitivity. Dense-array queries perform no network forward pass.

Do not infer a causal QFL benefit from comparisons among different complete historical recipes or treat these reused development photographs as an independent test set. The present study measures reference effects, physical ambiguity and output validity. It does not establish training-data shortage, training contamination or improved generalization.

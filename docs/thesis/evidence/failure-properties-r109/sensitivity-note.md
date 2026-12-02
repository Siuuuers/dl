# Discrete reference boundary sensitivity

The current model still has **650 matched references, 8 missed references, 2 duplicate outputs and 26 other extra outputs** under the accepted R102 labels and the existing evaluation rules. This calculation changes no model output or accepted label. It measures how the categories respond to a small, explicitly hypothetical change in one reference rectangle at a time.

The two nominal duplicate categories change on the evaluated grid, although their owners remain detected by exactly the same matched predictions. Two current misses also become eligible for already retained outputs on some grid points. Three detected partial controls lose eligibility on some points. Those are changes in measurement, not recognition improvements.

## Fixed method and scope

The [protocol](sensitivity-protocol.json) was written and hashed before the new calculation. Its SHA256 is `036d336ffdca412c65c35d60868b83fd75937d0b62fdeae413d952478bd7756e`. The prior inspection is disclosed: R108 had already reported that the two duplicate/reference overlaps were close to 0.50. This is a retrospective diagnostic, not preregistration or independent validation.

All 658 references were retained, including the 75 partial references and all 583 complete references. Here, partial means fewer than two known lower corners; it is not an estimate of physical occlusion. The twenty photographs include three empty reference images. The supplied model's 678 retained one-to-one predictions were fixed.

For each reference separately, each of its four box coordinates receives an offset from `{-1, 0, +1}` pixels. The Cartesian product has 81 points. Coordinates are clipped to the image rectangle, and identical resulting boxes are evaluated once while their complete point-to-box mapping is retained. All other reference boxes, classes, known corners, prediction boxes, scores, corners, anchors, confidence gates and suppression outcomes stay fixed. The established `pose_scoring.score_image` function performs the same deterministic confidence-ordered matching at IoU at least 0.50.

Before any perturbation scoring, the exact unmodified replay reproduced all twenty saved image score records, all 658 reference identities and matched representatives, all 28 extra identities and categories, and both duplicate-owner sets. Nine serialized reference boxes extend microscopically outside the image, by at most approximately 0.00000576 pixels. Their clipped zero-offset states were checked separately; none changed matching. There was no silent adjustment of the nominal reference set.

The calculation evaluated 53,298 valid grid points through 52,515 unique image matching replays, plus twenty nominal replays. There were no invalid boxes. Clipping affected 1,143 grid points and avoided 783 repeated replays. The recorded execution took approximately 177.23 seconds. There was no model load, forward pass, backward pass, optimizer update, prediction change or persisted label change.

The [independent review](sensitivity-independent-review.json) passed all 53,298 grid mappings, all 52,515 stored-state invariants and IoUs, reconstruction of all 658 reference summaries, and all 28 original-extra histograms. A separately written matcher reproduced 675 states selected under the [frozen review plan](sensitivity-independent-review-plan.json): both duplicate owners, one border control and the first seven nominal misses by reference ID. Maximum independent IoU discrepancy was approximately 5.55e-16. This was an audit selection made after production findings were available. The reviewer did not independently rematch every stored state. Including the separately documented inventory review and its incomplete first attempt, the combined matching-call count was 53,285, within the 53,318 limit.

## Both duplicate categories are sensitive

| Owner | Duplicate anchor | Nominal duplicate/reference IoU | Evaluated grid IoU range | Duplicate / other category, out of 81 points | Owner's matched anchor |
| --- | ---: | ---: | ---: | ---: | ---: |
| `new_000089/R049` | 9861 | 0.510924 | 0.430189–0.598248 | 51 / 30 | 9863, unchanged at all 81 |
| `new_000089/R041` | 9195 | 0.507476 | 0.460862–0.536257 | 34 / 47 | 16998, unchanged at all 81 |

Both predicted boxes in each pair remain present. Their mutual prediction IoUs remain approximately 0.412061 and 0.476309, respectively. Changing a reference rectangle cannot change those prediction-to-prediction overlaps or make the existing suppression rule act. When a duplicate becomes an other-extra, the total number of unmatched outputs is unchanged. The category change must not be described as a removed duplicate or a cleaner detector.

## Five references have coverage sensitivity

| Reference | Nominal state | Matched / missed, out of 81 grid points | Existing output that matches | Distinct valid boxes |
| --- | --- | ---: | ---: | ---: |
| `new_000008/R001` | Missed | 18 / 63 | A14760 | 54 |
| `new_000011/R060` | Missed | 8 / 73 | A9527 | 81 |
| `new_000009/R055` | Detected | 80 / 1 | A10341 | 81 |
| `new_000009/R056` | Detected | 80 / 1 | A10156 | 81 |
| `new_000011/R057` | Detected | 75 / 6 | A9676 | 81 |

For R001, clipping maps eighteen grid points to nine distinct boxes that match. Its already retained A14760 output has score 0.468799 and nominal reference IoU 0.466721; the evaluated IoU range is 0.372273–0.516179. For R060, A9527 has score 0.509869 and nominal IoU 0.439548; its evaluated range is 0.338114–0.552253. Neither output is newly generated or rescued from a confidence threshold. Their nominal categories are other-extra.

This distinction preserves the earlier fixed-reference stage audit. That audit asked why a geometrically eligible candidate failed under the accepted reference. Here, a different already retained output can become geometrically eligible when the hypothetical reference changes.

All six remaining nominal misses stay missed. All 583 complete references remain detected with the same representative. There is no switch from one matched representative to another while retaining detection, and no reference perturbation changes another reference's matched representative. Of the original 28 extras, 24 retain their category under every evaluated one-reference perturbation. The four exceptions are the two duplicates and the two other-extras listed above.

Across the separate one-reference scenarios, whole-cohort matched counts range from 649 to 651 and misses from 7 to 9. These are not simultaneous perturbations of multiple labels, a new performance result, or attainable detector gains.

## What this establishes

The visible extent of a thin or narrow partial front deserves close inspection in the original pixels. A one-pixel boundary displacement represents a larger fractional change for those shapes than for a large rectangle. The findings justify showing raw detail alongside annotations and reporting the identities behind duplicate and other-extra counts.

They do not justify changing labels to improve a score. The accepted label must follow visible physical ownership, with unknown corners left unknown. An uncalibrated sensitivity scale does not measure annotator uncertainty. The observed minimum and maximum IoUs describe only this finite grid and are not bounds over the continuous coordinate region. Gridpoint frequencies are not probabilities. All images remain development evidence.

## Reproduction and complete records

- [Nominal identity gate](sensitivity-nominal.json).
- [Cohort summary, all eight misses, all 28 original extras and both duplicate owners](sensitivity-summary.json).
- [Every reference summary](sensitivity-reference-summary.json.gz).
- [All 81 mappings and every unique matching state, one JSON line per reference](sensitivity-all-cases.jsonl.gz).
- [Execution and original-output hashes](sensitivity-execution.json).
- [Lossless packaging map](sensitivity-packaging.json). The reference summary was gzipped after execution; decompression restores the exact original bytes hashed by the execution record.

The runner is `scripts/probe_reference_sensitivity_r109.py`. Its `freeze` and `run` commands require the repository, the recovered R104 return root, and a fresh output directory. It refuses to overwrite an existing protocol or completed grid results. A reproduction performs the same explicit computation; it does not import a detector or change any production inference setting.

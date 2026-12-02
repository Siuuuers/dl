# R105 saved-output case and suppression investigation

Completed 2 December 2026, Asia/Hong_Kong. This analysis uses the PR181 R104 return at commit `e6a08a907bf674f25ede7ee793621e5311230297`. It makes **zero model forwards, backwards or optimizer updates** and changes no annotations. All results retain the same R102 reference: 658 fronts on 20 development photographs, including 583 complete-corner fronts.

## What the saved stages establish

The [case audit](cases-summary.json) reproduces saved suppression, per-image matching, duplicate ownership, detection totals and complete-pair counts. An independent NumPy reconstruction also reproduces every selected-anchor order in the 40 saved native one-to-many stages and the 40 one-to-one stages. The [validation record](cases-source-validation.json) binds the input hashes and per-image checks. These are saved-array calculations, not new native model execution.

For every front missed by at least one arm/head, the [stage ledger](cases-stage-ledger.json) records its box and corner availability, all relevant stage counts, best eligible scores, selected candidates and their suppressors. Seventeen distinct reference identities enter this union, and all four arm/head outcomes are inspected for each.

| Starting weights and output | Misses | Eligible geometry, no score above 0.25 | Native preclip suppression | Additional postclip suppression |
| --- | ---: | ---: | ---: | ---: |
| Supplied, one-to-one | 8 | 7 | 0 | 1 |
| Supplied, one-to-many | 4 | 3 | 0 | 1 |
| Generic, one-to-one | 13 | 11 | 0 | 2 |
| Generic, one-to-many | 11 | 8 | 2 | 1 |

Every observed miss has at least one dense box with IoU at least 0.50 against its reference. No above-cutoff miss is attributed to top-300 truncation or final matching conflict. This describes the immediate fixed-output bottleneck. A low-scoring dense box does not prove that the model recognizes the cassette, that its score can safely be raised, or that lack of data is irrelevant to learning.

The supplied one-to-one misses are `new_000008/R001`, `R007`, `R033`, `new_000011/R055`, `R060`, `new_000053/R022`, `new_000087/R048` and `new_000089/R048`. All are partial-reference fronts: one has no known corners and seven have one. All 583 complete-corner fronts are detected. The particularly weak `new_000053/R022` has maximum eligible one-to-one score about 0.000354. The larger `new_000087/R048` reaches about 0.238186, just below the unchanged operating cutoff. These are different score regimes, despite sharing the same final missed status.

## A head switch is a measured trade-off

For the supplied-start model, switching from one-to-one to one-to-many gains exactly four fronts and loses none: `new_000008/R033`, `new_000011/R055`, `new_000087/R048` and `new_000089/R048`. Misses fall from 8 to 4, duplicates rise from 2 to 5 and other extras rise from 26 to 33. Five-pixel complete-pair success falls from 573/583 to 569/583, while ten-pixel success remains 582/583.

For the generic-start model, the head switch gains `new_000010/R034`, `new_000011/R058` and `R060`, but loses `new_000011/R056`. It therefore gives three gains and one loss, rather than two unqualified recoveries. Misses change from 13 to 11, duplicates from 0 to 2 and other extras from 30 to 43. The full [head-change identities](cases-summary.json) preserve corner exchanges too. Each head has a different decoded prediction set and native output path, so this is not an NMS-only experiment.

The supplied one-to-one model's two duplicate owners are `new_000089/R041` and `R049`. Both owners remain detected by generic one-to-one. Unlike the earlier R98 example, this candidate's zero-duplicate result is not obtained by losing those two owners. Its eight detection losses and three gains still produce a worse aggregate miss count. These separate facts should both remain visible.

## What remains among the 26 supplied-primary other extras?

All 26 have positive-area boxes and occur on nonempty reference images. Four touch an image boundary. Their maximum box IoU against any annotated front is exactly zero for 9 outputs, between 0 and 0.10 for 3, from 0.10 to below 0.25 for 2, and from 0.25 to below 0.50 for 12. The [extra ledger](cases-extra-ledger.json) preserves every box, score, anchor and overlap descriptor.

Five currently missed fronts are the maximum-overlap reference of an other extra with IoU at least 0.25: `new_000008/R001`, `new_000011/R055`, `new_000011/R060`, `new_000087/R048` and `new_000089/R048`. This coexistence of a low-score eligible box and a retained inadequate-extent box makes an indiscriminate score increase an incomplete response. Maximum overlap alone does not establish physical ownership, a particular background material, an annotation error or a TIDE error category. It supports a focused original-image extent review, with the R048 case below providing one inspected example.

## One genuine suppression failure

![Original pixels and saved boxes for new_000089/R048](cases-suppression-example.png)

**Figure R105.C1.** The left panel shows unenhanced original pixels. The right panel adds the unchanged R102 box, its one known corner, and two saved supplied-start one-to-one predictions. Only the visible cassette region is the target. The broad prediction extends across the gripper. This is a bounded visual interpretation of this crop, not a new annotation decision. The [figure source record](cases-suppression-example-source.json) preserves the original-image hash, crop coordinates and exact plotted values.

For `new_000089/R048`, anchor A9381 has score 0.377154 and reference IoU 0.591031. It would satisfy the operating score and box-overlap conditions. Anchor A17089 scores higher at 0.496279, but its broader box has reference IoU only 0.419749 and remains an unmatched extra. Their mutual IoU is 0.664439, so the existing hard-NMS stage removes A9381. A still better-extent candidate, A9382, reaches reference IoU 0.742405 but scores only 0.240344.

The observed issue is score ordering relative to the required visible extent. It does not show that the current training targets explicitly request the wrong ordering, or identify a historical training update that caused it.

## Three separate fixed-output diagnostics

The [declared protocol](cases-diagnostic-protocol.json) fixes three comparisons before their execution. All use the existing score cutoff, all 658 references and unchanged matching and corner rules. There is no threshold sweep, cross-head fusion or reference-conditioned selection.

The score-decay intervention follows the linear Soft-NMS form introduced by N. Bodla, B. Singh, R. Chellappa and L. S. Davis, [“Soft-NMS — Improving Object Detection With One Line of Code,” ICCV 2017, pp. 5561–5569](https://openaccess.thecvf.com/content_iccv_2017/html/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.html). This project keeps its own operating cutoff and substitutes only the additional suppression stage. The paper motivates the test, while the saved cassette outputs determine its result.

1. Omit the additional postclip NMS from native one-to-one output.
2. Replace only that stage by linear Soft-NMS at the existing IoU threshold 0.50: after selecting the highest current score, multiply overlapping remaining scores by `1 - IoU`, then retain scores strictly above 0.25.
3. Separately remove only nonpositive-area boxes from the original baseline final output.

| Starting weights | Output procedure | Misses | Duplicates | Other extras | Complete pairs within 5 / 10 pixels |
| --- | --- | ---: | ---: | ---: | ---: |
| Supplied | Original hard NMS | 8 | 2 | 26 | 573 / 582 |
| Supplied | Omit additional NMS | 7 | 95 | 41 | 573 / 582 |
| Supplied | Linear Soft-NMS | 8 | 2 | 26 | 573 / 582 |
| Supplied | Positive area only | 8 | 2 | 26 | 573 / 582 |
| Generic | Original hard NMS | 13 | 0 | 30 | 560 / 583 |
| Generic | Omit additional NMS | 11 | 171 | 39 | 560 / 583 |
| Generic | Linear Soft-NMS | 13 | 0 | 30 | 560 / 583 |
| Generic | Positive area only | 13 | 0 | 28 | 560 / 583 |

Every corner entry uses all 583 complete pairs. Full gains, losses, changed matched anchors and unmatched outputs are in [the diagnostic result](cases-diagnostics.json).

Omitting the extra NMS recovers the supplied model's R048 miss, but adds 93 duplicates and 15 other extras. The generic model recovers `new_000008/R001` and `new_000010/R034`, but adds 171 duplicates and nine other extras. Neither omission loses a previously detected front. The duplicate cost supports retaining the existing extra suppression stage under this operating policy.

The predefined linear Soft-NMS rule returns **exactly the same output records as the original hard-NMS baseline in both arms**, not merely identical aggregate counts. In the illustrated case, A9381's score becomes `0.377153933 × (1 - 0.664438740) = 0.126558249`, below 0.25. The [complete decay trace](cases-soft-nms-trace.json) retains its score change and every other selection. This rejects this particular fixed substitution as a useful improvement on this return. It does not establish that every Soft-NMS variant or threshold would behave identically.

Positive-area filtering removes two generic zero-height outputs: A136 in `new_000008` and A58 in `new_000056`. All matched-reference identities, matched anchors and corner outcomes remain unchanged. The supplied output already has positive area throughout. This is output validity cleanup, not evidence of better learned recognition, and it does not reverse the initialization comparison.

## Practical implication and reproduction

Keep the current supplied-start one-to-one hard-NMS result as the main operating comparison for this return. One-to-many remains a measured alternative with four additional detections and more extras. The current saved outputs provide a concrete visible-extent/ranking case, but neither removing NMS nor this Soft-NMS substitution solves it economically. A further training proposal needs a narrower justification than assuming that all remaining misses lack usable geometry.

Run from the repository root with the verified extracted PR181 evidence and the verified originals:

```bash
python3 -B scripts/audit_initialization_cases_r105.py \
  --return-root /path/to/verified-pr181-return \
  --image-root /path/to/verified-original-images
```

Omit `--image-root` to reproduce the numerical audit without generating the figure. The original image used here is `new_000089.png`, bound to the staged source hash. The PNG was individually inspected for legible labels, unclipped axes and unchanged source-coordinate overlays. No application defaults, model selection or annotations are automatically changed.

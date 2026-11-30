# PR168: what the missed fronts actually tell us

## Decision

The R94 half-BCE/QFL candidate is worse for recall at the prespecified **confidence > 0.25** rule. Its one-to-one output loses nine previously matched fronts and recovers none. All nine losses still have an eligible box in the native top300; their scores fall below the cutoff.

However, the candidate is **not worse at every operating point**. A retrospective confidence curve reaches 22 misses / 0 duplicates / 27 other extras, compared with the paired control's published 24 / 1 / 27. This result is worth retaining, but it still loses the protected front `new_000010/R033`. The two models' curves cross, and these are repeatedly inspected development images. **Keep the selected model and inference recipe unchanged.** Do not equate the fixed-cutoff failure with complete loss of useful ranking, or equate a tuned aggregate gain with preservation of every important front.

The next training hypothesis remains the already recorded **one-to-one native-background exponent-one** candidate. The present result satisfies the earlier condition for considering it; it does not demonstrate that it will work. First preserve the distinction between confidence gating, missing geometry, and postprocessing, and carry the individual protection cases into that experiment.

## 1. Evidence and comparison

This analysis reconstructs [PR168](https://github.com/Siuuuers/dl/pull/168) at immutable return commit `42a109b87e1d0f1c45855a00b17a714227ea35f2`. It verifies the six evidence wrappers, their members, the complete 94,512,603-byte archive, and its 506 inventoried files. It checks 1,080 paired consumed batches and exactly replays all 160 image/reference/head/arm scoring records. Forty one-to-one native top300/score/coordinate selections are independently reconstructed from saved arrays. No model forward or optimizer update is performed.

The evidence records two completed 30-epoch arms with 80 optimizer updates and 4,260 image presentations each, using the same initializer, sample order, consumed augmentation tensors, and runtime. The T4 return evaluates and packages verified completed-arm backups; it should not be described as a newly repeated T4 training experiment. The executable source is `e480f316ce85b950a07a073444db7b5cbf93d01d`.

The control uses exponent-two QFL in both heads. The candidate changes only **actual native one-to-one background** to half BCE plus half QFL. Assigned foreground, including foreground with zero quality target, retains QFL. The assignment algorithms, normalization, branch schedule, and geometry objectives are unchanged; the actual assignments can change as model parameters diverge. See the [original protocol](evidence/one2one-background-r94/protocol.json) and [loss implementation](../../scripts/one2one_background_r94.py).

### Prespecified cutoff: primary R73 reference

| Head | Arm | Misses | Duplicate extras | Other extras | Complete pairs returned / eligible | Pairs within 5 px |
|---|---|---:|---:|---:|---:|---:|
| One-to-one | Fresh paired control | 24 | 1 | 27 | 582 / 583 | 567 |
| One-to-one | Half-BCE/QFL candidate | 33 | 0 | 20 | 582 / 583 | 567 |
| One-to-many | Fresh paired control | 20 | 0 | 42 | 583 / 583 | 567 |
| One-to-many | Half-BCE/QFL candidate | 21 | 0 | 41 | 583 / 583 | 567 |

R50 sensitivity gives one-to-one 21 / 1 / 28 versus 30 / 0 / 21, with the **same nine lost identities**. These reference versions score the same photographs and predictions; they are not independent test sets. Do not compare candidate33 to the historical QFL21 as though that were its paired control.

### The corner denominator hides the loss concentration

| Known reference corners | R73 fronts | Control matched | Candidate matched |
|---|---:|---:|---:|
| 0 | 18 | 13 | 9 |
| 1 | 57 | 39 | 34 |
| 2 | 583 | 582 | 582 |

All nine losses have zero or one known reference corner. Within5px and within10px complete-pair **identity sets** are unchanged, not just the totals. Corner availability is an annotation property, not an automatic visual occlusion label or a runtime detection filter. The sole missed two-known-corner front remains `new_000053/R002`.

## 2. Every new one-to-one loss is immediately score-gated

For each missed reference, the audit asks in order: does any of the 19,320 decoded boxes meet reference IoU≥0.50; does one survive native top300; does one exceed0.25; does one survive postclip suppression; and does final greedy matching assign it to this front? These are pipeline diagnostics using the frozen project matcher, rather than a replacement metric.

| Newly lost front | Known corners | Control matched score | Candidate highest score with IoU≥0.50 | Candidate witness IoU |
|---|---:|---:|---:|---:|
| `new_000008/R007` | 1 | 0.2764 | 0.1394 | 0.6296 |
| `new_000008/R035` | 1 | 0.3619 | 0.2175 | 0.7720 |
| `new_000010/R014` | 0 | 0.2847 | 0.2153 | 0.7548 |
| `new_000010/R033` | 0 | 0.2943 | 0.0581 | 0.7159 |
| `new_000011/R058` | 0 | 0.2808 | 0.2047 | 0.6105 |
| `new_000056/R016` | 0 | 0.3833 | 0.2245 | 0.9187 |
| `new_000087/R048` | 1 | 0.2869 | 0.1644 | 0.8568 |
| `new_000089/R042` | 1 | 0.3890 | 0.1989 | 0.7774 |
| `new_000090/R040` | 1 | 0.3799 | 0.2265 | 0.8496 |

The candidate witness is in top300 in every row. This establishes the immediate failure at the confidence gate, but not the training-time cause of its score. The table does not assume the same anchor is best in each arm: for `new_000010/R033`, the preferred eligible anchor changes from11129 to11128.

The verified photograph crops show a concentration in exposed partial fronts and image boundaries. The nine boxes are approximately 16–37 px high and 33–149 px wide. Three touch an image boundary; the others are visible around or through a foreground object. The [contact sheet](evidence/r94-return-misses/new-misses-contact-sheet.png) shows the actual source photographs and annotated visible-front extent. Appearance alone does not prove why the new objective lowered these scores.

### A reduced duplicate count can conceal losing the object

The control's duplicate anchor10969 overlaps `new_000010/R033`, whose useful matched anchor is11129. In the candidate at0.25, **the entire front is absent**. Calling that duplicate “fixed” would hide the accompanying miss.

The historical useful-background protection set changes from17/18 matched to15/18. Its two newly lost identities are `new_000010/R033` and `new_000011/R058`; `new_000089/R049` was already absent in the fresh control. The original six recovery identities change from1/6 to0/6. These are historical set memberships: this return does not provide fresh per-anchor native foreground masks, so it does not establish the current assignment status of those anchors.

## 3. The remaining miss types require different remedies

| Earliest unavailable stage, R73 one-to-one | Control | Candidate |
|---|---:|---:|
| Eligible top300 box exists, but score does not exceed0.25 | 19 | 28 |
| No raw box reaches IoU0.50 | 2 | 2 |
| Eligible raw geometry exists only outside native top300 | 2 | 2 |
| Eligible above-cutoff box removed by postclip suppression | 1 | 1 |
| Final matching competition | 0 | 0 |
| **Total misses** | **24** | **33** |

The five non-confidence categories have the same identities in both arms:

- **Geometry:** `new_000011/R057` and `R060`. Candidate maximum raw IoUs are 0.4829 and 0.4651. Their visible reference fronts measure about 15.5×12 px and 26×12 px; the best decoded boxes extend too far vertically. R057 already has an emitted box with score 0.2967. Thus “no eligible geometry” does not mean no proposal exists. Lowering the cutoff cannot make their present boxes meet the frozen matching requirement.
- **Top300:** `new_000009/R055` and `new_000053/R022`. Their highest eligible scores are approximately0.0000204 and0.0000020. Their full-anchor geometry is a diagnostic bound, not evidence of a useful deployable detection. Raising top-K would also admit many weak outputs and is not established as a remedy.
- **Suppression:** `new_000009/R056`. Anchor 10155 has score 0.2628 and reference IoU 0.6004, but anchor 10156 has the higher score 0.5901 and reference IoU only 0.4311. Their mutual IoU is 0.5917, so the postclip rule suppresses the better box. The suppressor remains an other extra, not a matched neighbor or duplicate. Both concern the same tiny visible front: this is a concrete quality-ranking/suppression failure, rather than evidence that two real cassettes require a general crowded-object NMS remedy.

R50 has19 versus28 confidence-limited misses and the same two geometry misses. The three added R73 identities account for the top300 and suppression categories. Full rows and witness predictions are in [misses.json.gz](evidence/r94-return-misses/misses.json.gz), with a readable [CSV](evidence/r94-return-misses/misses.csv).

## 4. Completed experiment: exact confidence sensitivity

The saved top300 candidates support an offline experiment without new inference. For each attainable score event, the audit preserves the native pool and ordering, recomputes postclip suppression and official matching, and reports misses, duplicate extras, other extras, and complete-corner counts. It uses an immediately lower **FP32-representable** cutoff, so strict native `>` comparisons include the intended score group. All selected operating points are independently replayed across the full image set.

This is retrospective **operating-point sensitivity**, not evidence that scores are calibrated probabilities. The 0.25 primary result remains unchanged.

| R73 one-to-one operating point | Misses | Duplicates | Other extras | Status |
|---|---:|---:|---:|---|
| Control, cutoff0.25 | 24 | 1 | 27 | Prespecified |
| Candidate, cutoff0.25 | 33 | 0 | 20 | Prespecified |
| Candidate, cutoff0.13 in native FP32 | 23 | 0 | 27 | Rounded development sensitivity |
| Candidate, cutoff0.12849922478199005 | 22 | 0 | 27 | Retrospective event under control's separate extra limits |
| Control, cutoff0.24793115258216858 | 23 | 1 | 27 | Control's best event under the same limits |
| Control, cutoff0.27641230821609497 | 24 | 0 | 24 | Fewest extras while retaining its published miss count |

**Do not round the exact event to literal0.1285 and expect the same output.** That value lies above the decisive score. The ordinary0.13 sensitivity is reported separately to show the one-front boundary dependence.

The [curve figure](evidence/r94-return-misses/confidence-tradeoff.png) shows why neither model should be called uniformly superior. With at most24 total extras, the best control point has24 misses while the best candidate point has25. With at most27 total extras, the candidate reaches22 misses while the control reaches24. The different budget comparisons answer different operational questions; total extras also do not replace separate duplicate/other reporting.

### The promising lower-cutoff point still exchanges protected identities

Relative to the control at0.25, candidate cutoff0.12849922478199005:

- Gains `new_000055/R023`, `new_000089/R043`, and `new_000089/R049`.
- Loses `new_000010/R033`.
- Preserves the complete-pair within5px and within10px identity sets.
- Keeps17/18 historical useful-background matches, **but exchanges which member is missing**.

The matched zero-known-corner group falls13→12, the one-known-corner group rises39→42, and the complete group remains582. The net count gain therefore does not satisfy a protection rule requiring all previously useful protected fronts to remain matched.

The same comparison on R50 yields19 / 0 / 28 versus21 / 1 / 28, with the same gains and loss. This is annotation sensitivity, not an independent confirmation.

There is at least one local ranking improvement: for `new_000089/R049`, the control ranks anchor9864 (IoU0.6587, score0.2426) just above9863 (IoU0.8647, score0.2405); the candidate prefers9863 (IoU0.8663, score0.1285) over9864 (IoU0.6576, score0.0722). Thus a uniform confidence rescaling is not a complete description of the treatment. This observation is case-specific, not a general ranking guarantee.

## 5. Which papers address the observed problems?

| Primary paper | Relevant mechanism | Application here |
|---|---|---|
| [Bolya et al., TIDE, ECCV2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf), §2.2 | Separates localization, duplicate, background, and residual miss errors | Motivation for the stage/identity audit. This project keeps its own matcher and counts; it does not claim a full TIDE implementation. |
| [Lin et al., Focal Loss, ICCV2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf), §3 | Prevents numerous easy negatives from dominating dense-detector loss | Motivation for preserving smooth down-weighting of very-low-score background anchors. |
| [Li et al., Generalized Focal Loss, NeurIPS2020](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf), §3 | QFL uses continuous quality targets and a prediction–target focal factor | A low score can reflect quality-target/ownership issues as well as semantic recognition. Inspect the actual native target; do not assume it equals plain IoU. |
| [Wang et al., YOLOv10, NeurIPS2024](https://arxiv.org/html/2405.14458v2), §3.1 | Consistent one-to-many and one-to-one assignment metrics | Motivation for examining selected owners and alternative useful anchors. The installed Pose26 implementation must be audited directly; it is not established by the older architecture paper. |

These sources motivate mechanisms and diagnostics. Their benchmark improvements do not establish an improvement on this dataset.

## 6. Recommended next experiment

### A. Carry forward the score/identity finding

Keep both fixed0.25 results and the exact sensitivity curves. Do not select a deployment cutoff by inspecting these20 photographs alone. If a subsequent experiment uses a different fixed cutoff, declare it before its evaluation and show both models' curves as a secondary check. Inspect `new_000010/R033` specifically: its best eligible score falls to0.0581, much farther than the other newly lost fronts.

A targeted frozen-checkpoint assignment diagnostic can log native foreground status, assigned owner, soft quality target, candidate score, reference IoU, and the replacement owner's score for the nine lost identities and the historical useful-background set. It requires no optimizer updates. This would test the assignment/background-conflict explanation rather than inferring it from historical membership. It is not an inference-time label-dependent filter.

### B. Run the previously specified exponent-one alternative as one controlled comparison

For actual native background, with \(p=\sigma(z)\) and \(B(p,0)=-\log(1-p)\):

\[
L_{\mathrm{control}}=p^2B(p,0),\qquad
L_{\mathrm{R94}}=\tfrac12(1+p^2)B(p,0),\qquad
L_{\mathrm{next}}=pB(p,0).
\]

Keep assigned foreground QFL unchanged, including foreground with zero soft target. Use the actual native foreground mask, never `target == 0` as a substitute. Keep the one-to-many objective, geometry objectives, branch schedule, normalizer, initializer, data, augmentation order, optimizer, budget, final-checkpoint rule, and primary inference policy paired and fixed.

The original [bounded follow-up note](research-next-hypotheses-r94.md) already specifies this conditional experiment. Its scalar derivative analysis explains the hypothesis: for very small background scores, the logit derivatives scale as approximately 3p³ for QFL, p/2 for the half mixture, and 2p² for exponent one. Exponent one therefore reduces the half mixture's pressure on very easy negatives. **It is not uniformly between the other gradients**; at p=0.5 it can exceed the half mixture. Scalar derivatives do not predict clipped AdamW parameter updates or detection gains.

Success must concern outcomes: fewer missed fronts and/or undesirable outputs without sacrificing the protected true matches, with corner results reported separately. Preserve the zero-known-corner and one-known-corner cohorts and all gain/loss identities. If only the scalar budget improves, or the same protected front is still lost, do not promote the candidate. No exponent sweep, new label policy, or fusion change is included in this proposal.

### C. Keep the smaller geometry/suppression cases separate

The two geometry misses need an extent/ownership analysis; confidence changes alone cannot fix them. The suppression case needs its actual competing-box relationship recorded. Earlier crop/context, scale/enhancement, Soft-NMS, and cross-head fusion experiments already exist; a generic rerun is lower priority than a test tied to one of these concrete remaining mechanisms.

The selected PR35 model remains unchanged. A later independent capture/session evaluation would be needed to establish generalization; the present work makes no such claim.

## Reproducibility and limits

The [evidence README](evidence/r94-return-misses/README.md) provides inputs, commands, and files. The [analysis script](../../scripts/analyze_r94_return_misses.py) requires NumPy and uses the pinned project scoring helpers. It verifies archived source hashes and local runtime helpers; the later Drive-mount notebook generator is explicitly excluded from local equality because it is packaging-only and never used in this audit.

One-to-many native torchvision NMS is **not rerun** locally. That head's replay starts from hash-verified native saved rows and exactly checks subsequent suppression, matching, duplicate ownership, and all metrics. No checkpoint pickle is loaded or model bytes reverified. The confidence experiment concerns one-to-one only, whose native top300, score selection, and coordinate conversion are replayed from all decoded tensors.

These limits do not prevent the nine new score-gated losses or the one-to-one confidence curve from being checked. They prevent stronger claims about native training assignment, causal gradient mechanisms, independent generalization, or model promotion.

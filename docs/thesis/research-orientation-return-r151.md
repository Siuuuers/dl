# R151 — Orientation recovery with regressions elsewhere

31 December 2026, Asia/Hong_Kong.

## Decision

The R150 experiment is complete. Its fixed rotation mixture substantially
recovers the previously dominant tilted photograph, but increases total
extras and worsens the aggregate result on the other 29 photographs. It
**fails the predeclared joint-improvement criterion and is not promoted**.

The next measurement is now also complete: one fixed analysis of all saved
decoder arrays, with no new detector forward, model load, training update,
image decode or threshold search. This analysis localizes most remaining
primary misses to the confidence gate and most of the extra-count increase
to boxes with zero overlap with the annotated fronts. It does not establish
that those boxes are physical background or that a lower threshold would
be safe. The simple accepted-output interface stays in place.

The [returned receipt](evidence/orientation-training-r150/colab-result-receipt.json)
comes from [PR227](https://github.com/Siuuuers/dl/pull/227). The
[R151 results](evidence/orientation-return-r151/results.json) contain every
fixed head, arm and subgroup. The [evidence index](evidence/orientation-return-r151/README.md)
gives the scripts, protocol, independent checks and reproduction commands.

## 1. The controlled treatment and its primary outcome

Both arms warm-start from the same R144 final EMA weights, with fresh
optimizer, scheduler, scaler, EMA tracker and head-loss schedule. Each
receives 35 complete passes over F113, or 3,955 source presentations,
1,995 batches and 76 optimizer updates. The reference always receives the
centered zero-angle canvas. The candidate receives the fixed source-phase
−20°/0°/+20° mixture. Original source scale, 1472-square canvas, membership,
nonrotation draws and optimization budget are paired.

After both arms finish, their final models are exported on the same 30
original C photographs. The established confidence, point availability,
box matching and suppression rules remain unchanged. All 910 annotated
fronts remain in the principal denominator. No DEV scoring is added.

| Primary output | Matched fronts | Misses | Total extras |
|---|---:|---:|---:|
| Contemporary zero-canvas reference | 817 | 93 | 66 |
| Fixed rotation candidate | 863 | 47 | 117 |
| Candidate minus reference | +46 | −46 | +51 |

The declared criterion requires neither misses nor total extras to increase,
with at least one decreasing. The candidate therefore fails. No numerical
exchange rate between a miss and an extra is invented after seeing this
result. The alternate head also trades recall for extras, changing from
67 misses / 104 extras to 44 / 195. It does not provide an escape from the
adverse primary comparison.

Historical R144 remains a separate **79 misses / 49 extras** comparator on
this same C30 collection. The new reference is itself worse than that
historical result by 14 misses and 17 extras. The candidate has 32 fewer
misses but 68 more extras than R144. That comparison reuses authenticated
historical aggregates. R144 is not rerun in the new runtime, and no new
cross-runtime numerical parity or historical reference-identity join is
claimed. The new pair controls the implemented rotation treatment against
its contemporary reference, not every difference from R144.

## 2. The gain is concentrated, while the regressions are broader

| Predeclared primary subset | Fronts | Reference misses / extras | Candidate misses / extras |
|---|---:|---:|---:|
| Dominant tilted photograph | 60 | 58 / 2 | 3 / 4 |
| Other 29 photographs | 850 | 35 / 64 | 44 / 113 |
| All 30 photographs | 910 | 93 / 66 | 47 / 117 |

The dominant photograph supplies a 55-miss reduction. Nine additional
misses elsewhere partly offset that recovery, leaving the global reduction
of 46. Calling the overall effect a uniform improvement would conceal the
opposing effects.

Reference identities reveal more turnover than the net count alone. The
candidate gains 65 matched fronts and loses 19. There are 798 fronts matched
by both arms and 28 matched by neither. The dominant photograph contributes
55 gains and no losses. The other 29 contribute ten gains and all nineteen
losses. Prediction anchors from different checkpoints are not treated as
the same physical output.

The other-29 aggregate also does not mean that every photograph worsens.
Under the fixed two-count comparison, five photographs jointly improve,
eighteen jointly deteriorate, four have opposite-direction tradeoffs and
two are unchanged. Joint deterioration means neither count improves and
at least one worsens. Nine of those eighteen photographs are strictly
worse on both counts. Three of the five jointly improved photographs are
strictly better on both. The dominant photograph is itself a tradeoff
because its extras increase by two.

## 3. Most misses occur at the confidence gate

The analysis uses all 19,320 saved anchors per image and head. A reference
has adequate box support when a valid, mapped box has IoU at least 0.50
with it. The nested stages then apply the unchanged score rule, retained
primary top-300 pool, native selection and final postclip suppression.
Every official miss is assigned to the first stage where adequate support
is absent. A final-support-but-unmatched category is retained for ownership
competition, even where its count is zero.

| First absent primary support stage | Reference misses | Candidate misses |
|---|---:|---:|
| No adequate valid raw box | 0 | 2 |
| Adequate raw box, but no adequate score strictly above 0.25 | 90 | 41 |
| Retained top-300 or native selection | 0 | 0 |
| Postclip suppression | 3 | 4 |
| Final support present but reference left unmatched | 0 | 0 |
| Total | 93 | 47 |

This is a support decomposition, not a proposal-recovery policy. It uses
the reference boxes to identify adequate geometry. An adequate low-scoring
box is not a deployable choice unless it can be distinguished from the
low-scoring confusers without consulting those references.

The corresponding maximum one-reference/one-anchor capacities are:

| Primary stage | Reference | Candidate |
|---|---:|---:|
| Valid raw boxes, without a score gate | 910 | 908 |
| Score strictly above 0.25 | 820 | 867 |
| Primary top 300 | 820 | 867 |
| Native output | 820 | 867 |
| Final output | 817 | 863 |

For these primary results, the number of references with any support equals
the maximum matching capacity at each stage. This rules out a shared-anchor
capacity shortfall in these summaries, while leaving the official fixed
greedy scorer as the actual evaluation rule. Separate maximum matchings
at different stages do not define a nested set of chosen identities.

The gained and lost cohorts sharpen the interpretation. All 65 newly matched
references already had adequate raw geometry in the reference arm. Sixty-four
lacked adequate score-qualified support there, and one lost support during
postclip suppression. Of the nineteen lost references, the candidate still
has adequate raw geometry for eighteen. Fifteen lose support at the score
gate, three at postclip suppression and one has no adequate raw box.

In the dominant photograph, both raw pools can support all sixty references.
The reference has only two score-qualified matches and the candidate has
fifty-seven. None of its remaining three candidate misses arises at
postclip suppression. Across the other 29, candidate miss support is absent
at confidence for 38 references, postclip suppression for four and raw
geometry for two.

These measurements direct attention toward discrimination and preservation
of scores on existing scenes. They do not prove an internal learning cause.
Changing suppression alone cannot address the forty-one confidence-gated
candidate misses or restore the two absent adequate boxes. Even the four
suppression cases are diagnostic opportunities, not four guaranteed safe
recoveries.

## 4. The extra-count increase is mostly in zero-overlap outputs

Every final extra is retained and partitioned by the unchanged scorer and
its geometric relationship to the annotated fronts.

| Primary extra class | Reference | Candidate | Change |
|---|---:|---:|---:|
| Invalid mapped geometry | 0 | 0 | 0 |
| Scorer-defined duplicate | 2 | 1 | −1 |
| Valid other extra, positive maximum IoU below 0.50 | 25 | 34 | +9 |
| Valid other extra, zero overlap with every reference | 39 | 82 | +43 |
| Total extras | 66 | 117 | +51 |

All zero-overlap primary extras occur outside the dominant photograph.
Their class increases by 43, while duplicate extras decrease by one.
This makes an explanation based only on inadequate duplicate suppression
or slightly enlarged matching boxes incomplete.

Zero overlap is relative to the current annotations. It does not certify
background, a hallucinated cassette or a missing annotation. Establishing
which visible material produced these outputs requires a separate pixel
review. An area ratio to a reference is reported only when overlap is
positive. No arbitrary reference owner is assigned to a zero-overlap box.

Candidate zero-overlap extras have confidence scores from approximately
0.2508 to 0.5812, with median 0.3118. Their scores are not confined to one
infinitesimal interval above the threshold. This still does not establish
the result of any changed threshold. No threshold sweep, score calibration
fit or extra-removal policy is tested or selected here.

The fixed-cutoff result also does not rule out a better tradeoff from a
separately calibrated global cutoff. A larger accepted count is not, by
itself, proof of intrinsically worse score ranking. Evaluating an attainable
score frontier and selecting an operational cutoff are separate questions.
Choosing that cutoff from C30 labels would add developmental selection and
would not convert this study into independent validation.

![Primary miss and extra decomposition](evidence/orientation-return-r151/r151-results.png)

## 5. Corner recovery and corner precision are different outcomes

The candidate returns more endpoints because it detects more fronts. It
does not preserve the accuracy distribution of the endpoints already
available in both arms.

| Primary secondary measure | Reference | Candidate |
|---|---:|---:|
| Available known endpoints, of 1,659 | 1,524 | 1,616 |
| Available complete pairs, of 772 | 718 | 762 |
| Complete pairs within 5 px, of 772 | 646 | 635 |
| Complete pairs within 10 px, of 772 | 708 | 736 |
| Conditional median endpoint error, px | 1.787 | 2.181 |
| Conditional endpoint p95, px | 5.484 | 7.201 |

The primary availability change comprises 115 gained and 23 lost endpoints.
All known endpoints on matched primary fronts pass the separate point
availability rules in both arms. This does not generalize automatically to
the alternate head, where one candidate endpoint on a matched one-known
front is unavailable.

On the exact **1,501 common primary endpoints**, mean error increases from
2.342 to 2.758 px, median from 1.769 to 2.078 px and p95 from 5.395 to
6.804 px. The mean paired change is +0.416 px and the median paired change
is +0.260 px. Of these endpoints, 611 improve and 890 worsen. This is a
paired population, so the degradation is not solely a change in which
newly recovered endpoints enter the conditional summary.

Only three of these common endpoints belong to the dominant photograph.
All three improve. In the other 29 photographs, 608 of 1,498 common
endpoints improve and 890 worsen. Their mean error changes from 2.323 to
2.747 px, with a median paired change of +0.263 px. Newly available
endpoints form a different cohort and remain separately reported.

Five pixels is the user's descriptive accuracy checkpoint, not an
application tolerance. It is not a separate adoption veto. The primary
miss/extra criterion already fails. No endpoint, front or photograph is
treated as an independent recording for a significance claim.

## 6. What remains unknown

The candidate's remaining primary misses comprise fourteen of twenty-three
zero-known-corner fronts, twenty-three of 115 one-known fronts and ten of
772 two-known fronts. Thus 37 of its 47 misses occur in the 138 references
without a complete annotated pair. This association is important for a
visible-front task, because such fronts must remain eligible. It does not
measure physical occlusion severity or establish missing annotation quality.

Nor does R150 show that data shortage is the cause. Both arms use the same
source collection, with no intervention on the number of independent
scenes. The candidate uses 1,319 zero-angle presentations and 2,636 rotated
presentations, whereas the reference uses 3,955 zero-angle presentations.
Equal source exposure does not mean equal original-orientation exposure.

The implemented mixture jointly changes orientation, interpolation,
positions and approximate enclosure targets. R148 established target
retention mechanics and R149 provided a sampled visual qualification.
Neither makes the rotated targets exact. Kalra et al. explain why rotating
an axis-aligned box introduces target ambiguity in detection [1]. R150
does not isolate target construction, and therefore does not show that
enclosure ambiguity caused these regressions. Their ellipse approximation
and Rotation Uncertainty loss are not implemented here.

Chen, Dobriban and Lee describe augmentation under approximate invariance
as involving bias as well as variance effects [2]. That motivates testing
a transformation policy rather than assuming it must help. It is not a
fitted explanation of this detector. Kirichenko et al. show that aggregate
augmentation results can conceal heterogeneous effects and that annotation
ambiguity can change their interpretation [3]. Their experiments concern
multiclass image classification. They motivate examining gains, losses and
extras here, without establishing the same mechanism in a one-class pose
detector.

## 7. Research priority and thesis contribution

The immediate inference recommendation is to retain the existing model and
output rules. This result does not justify a second detector, helper,
review-output group, test-time angle search or larger architecture.

The next useful evidence, if further improvement work is pursued, is a
bounded visual review of the zero-overlap extra class and lost-reference
cases. It should distinguish supported background/confuser regions,
poorly located outputs, omitted visible fronts and unresolved cases before
turning any example into new negative supervision. A geometric extra must
not silently become a training background label. The existing footage
constraint remains in force.

Only after that review identifies a correctable supervision or discrimination
problem would another separately frozen training comparison be justified.
The present data do not select a new angle frequency, loss coefficient,
threshold or architecture. Continuing to tune those settings on reused C30
would accumulate additional developmental selection. No new GPU notebook
is required by this completed phase.

There is already a coherent, bounded thesis result: a diagnosed orientation
weakness motivated a controlled treatment, that treatment recovered the
dominant failure scene, and saved-output analysis exposed its costs
elsewhere. A negative adoption decision is useful evidence. Perfection on
every reused photograph is not a condition for writing the thesis. Keep
the main narrative concise and the full diagnostic ledgers in research
evidence. The source-bound rendered R100 manuscript remains unchanged.

## 8. Verification and limits of verification

The independent archive audit verifies the exact 102,406,090-byte ZIP,
its CRCs, all 143 inventory-covered members and all 141 frozen source-file
hashes. It checks twelve run receipts and consumed traces, both measured
35-pass schedules, all 1,995 paired measured batches, pilot pairings,
recorded post-native target retention and the two restart boundaries for
each arm. All sixty exported NPZ files contain the expected 120 finite
FP32 decoder arrays of shape 1 × 11 × 19,320, with matching numerical
digests and recorded input/runtime equality across the pair.

The restart audit compares recorded component digests and consumed traces.
The diagnostic archive omits raw optimization states and model files, so
the audit does not recompute component digests from those tensors or rerun
GPU training. Reference and candidate receipts record resumption after
passes 27 and 25. Their wall-time fields cover the final process segments
and are not treated as total training durations. Planned fresh-run work
is not substituted for a reconstructed count of every interrupted attempt.

The separate numerical analyzer authenticates all thirty original label
files, verifies 26,164 mapped proposal rows exactly, cross-checks 182,429
retained scalar IoUs and replays all 120 photo/arm/head score, reference
ownership and ordered endpoint snapshots exactly. Its protocol was frozen
before inspecting the private arrays, after the public aggregate outcome
was already known. It is explicitly post hoc.

An independent semantic review checks the new decomposition against the
existing scorer and tests maximum matching against exhaustive enumeration
of all 4,096 bipartite graphs with three references and four anchors.
Four targeted software tests check matching, coordinate/availability
boundaries, strict threshold semantics and extras with invalid or zero
overlap. These checks do not turn the reused C30 photographs into an
independent evaluation cohort.

The first replay attempt halted on integer dictionary keys becoming strings
in saved JSON for an invalid-box reason map. Canonical JSON comparison
resolved that representation mismatch. The same fixed arrays and rules
were replayed, with no scoring change, new forward or outcome-selected
protocol amendment.

## References

[1] A. Kalra, G. Stoppi, B. Brown, R. Agarwal and A. Kadambi,
“Towards Rotation Invariance in Object Detection,” ICCV, 2021.
[Author paper](https://arxiv.org/abs/2109.13488).

[2] S. Chen, E. Dobriban and J. H. Lee, “A Group-Theoretic Framework for
Data Augmentation,” JMLR, vol. 21, no. 245, pp. 1–71, 2020, especially
Section 6 on approximate invariance.
[Primary source](https://jmlr.org/papers/v21/20-163.html).

[3] P. Kirichenko, M. Ibrahim, R. Balestriero, D. Bouchacourt,
S. R. Vedantam, H. Firooz and A. G. Wilson,
“Understanding the detrimental class-level effects of data augmentation,”
NeurIPS, 2023.
[Primary source](https://proceedings.neurips.cc/paper_files/paper/2023/hash/38c05a5410a6ab7eeeb26c9dbebbc41b-Abstract-Conference.html).

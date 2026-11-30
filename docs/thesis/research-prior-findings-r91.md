# Earlier findings under the detection priority (R91)

## Decision and scope

The earlier work contains useful detection trade-offs, but the revised priority does not turn every previously rejected recipe into an improvement. Misses, duplicate extras and other extras are the primary vector. A count-level improvement means that none of the three increases and at least one decreases. A decline in five-pixel corner success is no longer an automatic veto. An increase in one of the three primary counts still needs to be reported, and a net gain can conceal loss of a previously detected front. The user has not specified an exchange rate between these errors. [Current requirements](requirements.md)

The historical audit motivated a **new cached comparison of the existing one-to-one and one-to-many heads on the exact native/QFL checkpoints returned in PR165**. That transfer is now complete without another model forward. It repeats a known method on the checkpoint pair that now matters. It exposes another useful complete-recipe trade-off, but does not establish a universal winner or eliminate duplicates simply by selecting the one-to-one head. The original-view results and their limits are in Section 2.4.

Keep the demonstrated corner-agreement filter as a fixed comparator. Do not reopen crop inference, which the user already set aside. Constant branch weighting remains an informative detection candidate with mixed replication. The enhancement, partial-weighting and Soft-NMS records supply no reason for an immediate broad parameter search. The choice of any later training treatment should follow the actual QFL ownership, target and geometry findings.

The historical source audit uses files at repository commit [`43a24b58bed84f9ebe020e7b29ac3546b9bde370`](https://github.com/Siuuuers/dl/tree/43a24b58bed84f9ebe020e7b29ac3546b9bde370). It does not independently rerun the historical neural networks or their complete archives. Links identify the recorded outcomes and their existing verification receipts. Section 2.4 adds the new PR165-cache head comparison performed during R91, with its execution scope explicit. This note does not infer recognition gains from frozen gradients.

## 1. Keep the comparisons separate

Every row below uses the same familiar collection of twenty development photographs, but the models, annotation versions, confidence gates and input recipes differ. The rows are not independent tests and cannot be pooled into one leaderboard.

| Family | Training population or checkpoint | Evaluation population | Detection gate and relevant output rule |
| --- | --- | --- | --- |
| R49/R50 Soft-NMS, R51 partial classification and R53 enhancement/scale | PR137 research checkpoint for inference. R51 trains a paired classification intervention on 142 photographs and 3,999 fronts | R50 has 654 fronts and 583 complete pairs. Other references are separately reported | Confidence strictly above 0.13, box match IoU at least 0.50, native and postclip overlap setting 0.70 |
| R62 reflected-anchor reversal | Earlier proposed-method checkpoint, from the annotation-reference archive | R50, 654 fronts and 583 complete pairs | Confidence above 0.25. Reverse which view supplies detection boxes and scores while retaining mutual association and equal corner averaging |
| R68 reflected union | Reviewed-label PR158 checkpoint, with other models separately retained | R67 has 658 fronts and 583 complete pairs. Its boundary is not silently renamed R73 | Confidence above 0.25. Add reflected detections without an existing mutual box partner, then the fixed postclip suppression |
| R71 crops and R75 existing heads | Reviewed-label PR158 checkpoint with a fresh CPU control | Corrected R73, 658 fronts and 583 complete pairs | Confidence above 0.25 and the common postclip suppression. Head comparison uses each native decode/selection path |
| R76/R77 branch weights | 137 photographs, 3,784 reviewed fronts, paired seeds 46 and 47 | Corrected R73, 658 fronts and 583 complete pairs | Confidence above 0.25, established one-to-many inference and optional equal corner averaging |
| R78/R81 gains and curves | The four completed branch-weight checkpoints | Corrected R73, 658 fronts and 583 complete pairs | Same fixed inference for each checkpoint, with image transformation as the treatment |
| Original QFL pair and its current recipe replay | Paired native/QFL training on 142 photographs and 3,999 fronts | Original R50 and explicitly rescored corrected R73. These are versions of the same photographs | Confidence above 0.25. Both unchanged and fixed filtered recipes retained |

Sources: [Soft-NMS result](../front-diagnosis-r51.md), [partial classification](../partial-classification-r51-results.md), [R53 results](r53-results.md), [reflected anchor](evidence/reflected-anchor/README.md), [reflected union](evidence/partial-detection-r68/README.md), [head result](evidence/current-heads-r75/results.md), [two branch-weight seeds](branch-schedule-results-r77.md), [R81 return](evidence/spatial-value-probe-r81-return/README.md), and [current QFL recipe replay](evidence/detection-priorities-r90/README.md).

For the tables below, **M/D/O means misses / duplicate extras / other extras**. Total extras equal D + O. This prevents counting the duplicate subset twice in the primary vector. A changed duplicate category can also arise from rematching or a reference amendment, so case identities remain necessary.

## 2. Findings that deserve a revised interpretation

### 2.1 Constant branch weighting has a real first-seed detection benefit

The candidate keeps the one-to-many training weight at 0.8 instead of decaying it to 0.1. The one-to-one weight remains complementary. Both arms still use one-to-many inference. This changes the training schedule, not which inference head is selected.

| Paired seed | Native M/D/O | Constant-weight M/D/O | Two-view five-pixel successes, native to candidate | Interpretation under the current priority |
| --- | --- | --- | --- | --- |
| 46 | 18 / 15 / 36 | 16 / 12 / 34 | 573 to 570, of 583 | All three detection counts improve. The five-pixel decrease alone no longer excludes this result |
| 47 | 15 / 14 / 40 | 16 / 11 / 41 | 571 to 573, of 583 | Duplicates decrease again, but misses and other extras each increase by one |

The first pair gains two partial fronts without losing a match. The second gains none and loses `new_000090/R039`. Its native match has confidence 0.262405 and reference IoU 0.613497. The candidate's best retained overlap is only 0.456579 despite confidence 0.738623. That loss is a measured visible-extent problem in the retained outputs, not evidence that a further confidence increase will recover it. The two seeds share the initializer and differ in recorded training order and augmentation tensors. The comparison therefore examines two randomized conditions with one initializer.

The first return is PR159 at `31cad55b89772ac4ca4ad46e63b0c1655b6ce022`, with training source `0d1987eabac059ae740fa4bb0ccc3dd0a0cdbbed`. The second is PR160 at `f81fa28d41b189cb961467558190c193ca5cf72c`, with training source `4587a24b1b94d8668f2665a6a26a73e29b57d293`. [Seed 46](branch-schedule-results-r76.md), [seed 47 and independent receipts](evidence/branch-schedule-r77-return/README.md).

**What would be new:** a mechanism-supported schedule change or a separately declared further replication. Repeating the same two archived comparisons is verification. Selecting the best checkpoint across seeds would not isolate the treatment. The existing two seeds already falsify the claim that constant weighting gives a repeated improvement in all three detection counts.

The later classification-strength pair needs the same reinterpretation. Under corrected R73, its unfiltered seed-46 M/D/O improves from 18/13/37 to 17/13/35 despite fewer five-pixel successes. Seed 47 changes 15/14/40 to 16/14/40. That second pair is worse in misses and unchanged in the other two counts. The absence of repeatability therefore persists even after the five-pixel veto is removed. These 137-photo native-BCE gain pairs are distinct from the 142-photo QFL pair. [Verified classification-strength returns](classification-gain-results-r89.md), [detection-priority interpretation](research-detection-priorities-r90.md#2-the-clarification-changes-which-existing-recipes-deserve-attention).

### 2.2 Applying the fixed corner rule to branch-weight models is already recorded

The manuscript's Section 7.17 records the transfer below. Each arrow compares the same checkpoint before and after the existing rule. It requires overlap above 0.60, two accepted corners in each prediction and corresponding corner distances at most five pixels. The five-pixel agreement parameter is distinct from the now-secondary evaluation tolerance.

| Seed and schedule | Misses | Duplicates | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: |
| 46 native | 18 to 18 | 15 to 13 | 36 to 33 | 51 to 46 |
| 46 constant | 16 to 16 | 12 to 10 | 34 to 32 | 46 to 42 |
| 47 native | 15 to 15 | 14 to 12 | 40 to 35 | 54 to 47 |
| 47 constant | 16 to 16 | 11 to 10 | 41 to 36 | 52 to 46 |

The recorded comparison preserves every matched target, matched-output identity and known-corner measurement. Box-only suppression at 0.60 loses one partial front in the first three rows. This supports keeping the corner condition as a comparator, but does not make it a universal identity test. It previously lost a useful target on the supplied-label model.

**Evidence distinction:** these four later transfers were recovered from the newer manuscript. The R86 handoff explicitly reports that the final raw return for this stage is absent from the published tree, although the source protocol and manuscript result exist. They are not newly replayed measurements here. The earlier QFL corner-rule replay has its own published cached evidence. [Recovered report](report.md#717-repeating-the-corner-agreement-rule), [R86 evidence boundary](research-next-step-r86.md), [QFL output replay](evidence/qfl-output-review-r87/README.md).

**What would be new:** testing a genuinely different checkpoint or an independently justified relation between predictions. Recomputing this exact four-model matrix is restoration of reproducible evidence, not a new hypothesis. A recovered target loss would falsify the recorded preservation claim and require investigation before using the table.

### 2.3 Existing one-to-one heads are a relevant transfer with a known recall cost

Two earlier experiments already tested this idea. Their different outcomes are a reason to compare the actual current checkpoints, not to call one-to-one inference an untried duplicate cure.

| Experiment | Reference and gate | One-to-many M/D/O | One-to-one M/D/O | Measured cost |
| --- | --- | --- | --- | --- |
| PR121 head probe | Older R36 reference, confidence above 0.13 | 15 / 31 / 63 | 16 / 37 / 30 | One more miss and six more duplicates despite fewer total extras |
| R75, PR158 checkpoint | Corrected R73, confidence above 0.25 | 18 / 14 / 36 | 22 / 2 / 15 | Two partial fronts gained and six lost |

R75 used 40 shared full-model forwards across original and reflected views, with no training. Both paths retain the common postclip suppression. Its one-to-one output is therefore not an entirely suppression-free pipeline. It detects every complete-pair reference but loses four net incomplete-front matches. Original-view five-pixel success rises from 570 to 572, while the established two-view version falls from 572 to 570. Both output modes lose one ten-pixel success. Combining the best coordinate metric from one mode with the detection result from another would invent a recipe that was not measured.

The R75 notebook executed at source `ee95e65c2dbe9e6e8a65bceccc707b1a22781898`. Its result archive SHA-256 is `350022644a8ee93f15dfc9a9d284a22ec598f458ba0925a0a059717b04709a75`. The published independent replay starts from saved native predictions and reconstructs the downstream comparison. It does not independently reimplement the native top-k or NMS kernels. [Historical head review](../front-review-r37.md), [R75 protocol](research-current-heads-r75.md), [R75 completed result](evidence/current-heads-r75/results.md).

### 2.4 The current native/QFL head transfer is now completed

The PR165 cache contains all original-view decoded rows and native FP32 scores for both heads. The new replay selects the one-class top 300 before applying the strict 0.25 confidence gate. On all forty one-to-one image/model pools, fewer than 300 scores exceed the cutoff, with a maximum of 66. There are no score ties among the retained candidates. The selection is therefore unaffected by the cap or an unresolved above-cutoff ordering. The replay then compares the existing postclip rules at 0.70 and 0.50 without a threshold search.

| Current checkpoint and original-view recipe | Misses | Duplicates | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: |
| Native, established one-to-many and 0.70 postclip | 21 | 4 | 44 | 48 |
| Native, one-to-many and additional 0.50 suppression | 26 | 0 | 25 | 25 |
| Native, one-to-one top 300 and confidence only | 33 | 20 | 21 | 41 |
| Native, one-to-one and 0.70 postclip | 33 | 3 | 19 | 22 |
| Native, one-to-one and 0.50 postclip | 34 | 0 | 19 | 19 |
| QFL, established one-to-many and 0.70 postclip | 15 | 17 | 65 | 82 |
| QFL, one-to-many and additional 0.50 suppression | 19 | 0 | 41 | 41 |
| QFL, one-to-one top 300 and confidence only | 20 | 50 | 33 | 83 |
| QFL, one-to-one and 0.70 postclip | 20 | 9 | 30 | 39 |
| QFL, one-to-one and 0.50 postclip | 21 | 1 | 27 | 28 |

All rows use corrected R73's 658 fronts. The [complete matrix](evidence/qfl-assignment-r91/head-matrix.csv) separately includes the R50 rows. The [cache analysis](evidence/qfl-assignment-r91/cache-analysis.json) and [case ledger](evidence/qfl-assignment-r91/head-cases.json.gz) preserve the full result. The one-to-many control already includes native NMS, while the one-to-one selection does not. These are complete head recipes with their prescribed native paths, not an isolated comparison of adding the same suppression operation to identical starting pools.

Within QFL, one-to-one with 0.70 postclip gains three references and loses eight relative to the established one-to-many recipe. It reduces duplicates from seventeen to nine and other extras from sixty-five to thirty, but increases misses from fifteen to twenty. Selecting one-to-one without postclip suppression leaves fifty duplicates, directly falsifying a one-output-per-front guarantee for this checkpoint and gate.

At 0.50, the two QFL head recipes remain incomparable by the three-count vector. One-to-one has two more misses and one more duplicate, but fourteen fewer other extras than one-to-many. It gains four references and loses six. The new recipe is not a replacement justified by the within-QFL comparison alone.

There is nevertheless a concrete complete-recipe improvement against the unchanged native control. QFL one-to-one plus 0.50 postclip gives M/D/O of **21/1/27**, against native unchanged **21/4/44**. Its identical total miss count consists of four gains and four losses:

- Gains: `new_000009/R051`, `new_000010/R014`, `new_000010/R033`, `new_000089/R043`.
- Losses: `new_000010/R031`, `new_000055/R023`, `new_000056/R015`, `new_000090/R049`.

This preserves neither every former target nor the isolated training contrast. It joins the previously measured QFL one-to-many plus 0.50 recipe, 19/0/41, as a different detection trade-off. Neither QFL recipe dominates the other.

The implementation is a NumPy reconstruction from the returned cache, not another execution of native Torch top-k or full end-to-end inference. No weights are loaded and no model forward or optimizer update is added. A separate selection check, without importing the new analysis implementation, reconstructs all eighty branch/image coordinate arrays, verifies forty archived operating-output arrays and reproduces all two hundred image/recipe anchor lists using independent ordinary-IoU suppression arithmetic. The one-to-one above-cutoff pool contains no nonpositive clipped boxes. Reflected one-to-one outputs are absent, so this comparison uses original-view corners only. Its endpoint measurements must not be presented as new two-view complete-pair results. [Analysis implementation](../../scripts/analyze_qfl_cache_r91.py).

## 3. Recall methods whose costs remain under the revised objective

| Completed method | Named reference and baseline | Baseline M/D/O | Candidate M/D/O | What the record already establishes |
| --- | --- | --- | --- | --- |
| Partial-positive classification factor two, PR146 | R50, paired native BCE control at confidence above 0.13 | 15 / 13 / 71 | 11 / 23 / 89 | Four recoveries without lost matches, ten additional duplicates and eighteen additional other extras |
| Reflected detection anchor, R62 | R50, earlier proposed two-view method at confidence above 0.25 | 18 / 5 / 46 | 15 / 10 / 33 | Eight gains and five losses, with fewer other extras but five more duplicates |
| Add unmatched reflected boxes, R68 | R67, reviewed-label PR158 model at confidence above 0.25 | 18 / 13 / 37 | 10 / 18 / 42 | Eight partial-front gains, no lost matches, five more duplicates and five more other extras |
| Original-scale additional crops, R71 | Corrected R73, fresh CPU PR158 control | 18 / 14 / 36 | 17 / 11 / 40 | One fewer miss and three fewer duplicates, but four more other extras |
| Enlarged additional crops, R71 | Same corrected R73 control | 18 / 14 / 36 | 17 / 44 / 62 | Two gains and one loss, with thirty additional duplicates and twenty-six additional other extras |

The R51 classification trial only doubles foreground BCE terms assigned to fronts with fewer than two known corners. It preserves native targets, assignments and the unweighted target-sum normalizer. It is not a background-only BCE/QFL mixture. Its immutable return is PR146 at `b7f64852e3de2a3ac8299783065ad56c03e0dea6`, executed from `da5a67d4bec8171246c56c6b03b34ee20fc519e0`. The saved return does not contain the complete new decoded trace, so older PR137 miss-stage labels cannot be applied to its candidate. [Completed R51 comparison](../partial-classification-r51-results.md).

The reflected-anchor experiment uses exactly the same averaged corners for all 583 complete pairs. Its detection difference comes from the selected view's boxes and scores. This remains a legitimate transfer candidate to a new checkpoint, but the old outcome does not dominate its control. A current anchor comparison with the same fixed filter would be new. Reversing the old archive again would reproduce an existing result. [Anchor evidence](evidence/reflected-anchor/README.md).

The R68 union already distinguishes a mutual **box** partner from an accepted **corner** pair. A reflected box whose corner association is unavailable can still have a mutual box partner. It is therefore wrong to add every `reflected_pair_unavailable` row as a new object. One documented missed front has a reflected box with eligible reference overlap, but that box is already paired to a higher-scored original box and would be suppressed by their high mutual overlap. The union rule cannot recover that case merely by renaming the association state. R68 executed at `0e1f545a2cf33022b86bf316866b08cacfa55477`. [Union method and cases](research-partial-detection-r68.md), [completed 40-row replay](evidence/partial-detection-r68/README.md).

The old crop findings remain useful negative and mixed evidence. Targeted local verification removed only one extra and one duplicate from the reviewed-label control, while the simpler corner rule removed six extras without local inference. The tighter crop removed none. Under the user's recorded instruction, crop inference is not reopened. [R71 comparison](research-crop-context-r71.md), [R72 targeted verification](research-targeted-crop-r72.md), [R73 boundary and crop result](research-boundary-context-r73.md), [scope decision](requirements.md).

## 4. Filters already tested, including their stage-specific effects

### 4.1 Soft-NMS has a small historical positive result, with narrow relevance

At confidence above 0.13, linear Soft-NMS at overlap above 0.70 changes R50 misses/extras/duplicates from 15/84/13 to 15/83/12. M/D/O therefore improves from 15/13/71 to 15/12/71. Every match remains the same. This is a genuine modest detection improvement, not a recovery of missed fronts.

The single final deletion is `new_000090`, anchor 10313, hard postclip output P060, with score approximately 0.13649. That score is below the current 0.25 gate. The old benefit therefore cannot be assumed to survive a transfer to today's setting. The new checkpoints can of course have different candidates and scores.

Before postclip suppression, Soft-NMS increases R38 unmatched outputs from 93 to 106 and duplicates from 22 to 34. It adds fourteen proposal identities and removes one. The unchanged postclip rule then removes all fourteen additions. No missed front is recovered even before that rule, so removing the postclip step would not reveal a hidden recall benefit in this experiment. PR144 subsequently returned byte-identical decoded tensors and prediction/trace objects to PR143. [Detailed result and anchor identities](../front-diagnosis-r51.md), [fixed algorithm](../diagnosis-r49.md), [repeat-return record](../diagnosis-r50.md).

**A new test would require** applying the same defined algorithm to the current raw candidate pool with a reproducible native control, at the current gate, and preserving attached keypoints and anchor identities. Repeating PR143's same tensors is not a new experiment. The existing result supplies only a weak reason to prioritize this transfer, particularly when the unwanted current outputs do not overlap competing outputs strongly enough for the fixed rule to act.

### 4.2 Contrast and scale contain trade-offs beyond five pixels

The R53 comparison uses the PR137 checkpoint with SHA-256 `222bf3c91a651183047a10eb1a50e16ae8fe999f15372afe005bfca2d0b157f9`, confidence above 0.13 and the R50 reference. It is not the later QFL or reviewed-label checkpoint.

| R53 recipe | Misses | Duplicates | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: |
| Identity, 1280 | 15 | 13 | 71 | 84 |
| Fixed Lab-L CLAHE | 14 | 22 | 63 | 85 |
| Full image at 1600 | 16 | 17 | 60 | 77 |
| Identity plus CLAHE outputs, fixed fusion | 12 | 23 | 79 | 102 |
| Identity plus 1600 outputs, fixed fusion | 10 | 28 | 96 | 124 |

CLAHE gains one net detection but adds nine duplicates. Enlarging the full image reduces other extras but loses one net match and adds four duplicates. Their output unions recover additional fronts at a substantial extra-output cost. These are measured fixed fusion rules, not annotation-informed success unions. Full-image interpolation also supplies no newly captured scene detail.

The inference returns are PR149 at `343f8d759ccaba671fa38ad4e9674d75a1bb5ba7` and PR150 at `e8a70f67cba1bf99e2d8a7bce9c93b5d4d7996b2`, both using source `7b36e23dbbc24769f92a88cb93ae44acfc0406c5`. [R53 results](r53-results.md), [cached fusion and all references](evidence/cached-fusion-results.md).

The later four-checkpoint studies do not hide a repeated detection winner that was excluded only by the five-pixel requirement. Darkening to gain 0.8 reduces duplicates in every checkpoint, but loses three to six existing matches. Brightening to 1.2 gives no net detection gain. The R81 global/local curves also fail to improve the primary vector against their own unchanged controls. For example, seed-46 native global enhancement changes M/D/O from 18/15/36 to 18/13/37. Local enhancement changes it to 16/16/38. The former trades one more other extra for two fewer duplicates. The latter trades more duplicate and other extras for two recovered partial fronts. [All twelve gain rows](intensity-probe-r78.md), [all twelve curve rows and independent return](evidence/spatial-value-probe-r81-return/README.md).

Another image filter would be a new hypothesis only if it addresses a measured degradation or predicts a specific changed failure. Repeating CLAHE, global brightening, or the fixed curve under a new name would not answer a new question. A more appealing rendering is not evidence of improved cassette recognition or measured physical illumination.

## 5. Loss and annotation findings to carry forward

Several attractive ideas already have direct local evidence. They should guide a new intervention rather than be omitted from its motivation.

| Idea or finding | Existing measurement | Consequence for a new experiment |
| --- | --- | --- |
| More partial-target emphasis | Partial-image sampling already completed. The earlier partial-box factor-two trial changed frozen666 misses 36 to 35 and extras 108 to 111, with an adverse second-seed screen. Later classification-only weighting has the explicit costs above | Another blanket partial multiplier is a repeat unless its mechanism and changed population are specified |
| Remove known-corner quality from assignment | In the earlier frozen 3,999-front replay, every training front receives assignment. Box-only replay lowers mean one-corner targets from 0.6262 to 0.4658 in native and approximately 0.644 to 0.477 in QFL | This is counterfactual assignment evidence, not trained recognition. Do not assume box-only assignment improves partial-front scores |
| Half-CIoU/half-NWD geometry mixture with unchanged L1 | The completed local derivative comparison weakens mean correction at the side opposite the known corner by 15.15% in training and 15.45% in development. Every assigned missed-case selector has weaker total corrective projection | The fixed mixture did not pass its mechanism check. A different extent loss needs a new, owner-correct comparison before training |
| Increase existing normalized-L1 gain from 1.5 to 6.0 | A separate retrospective derivative check increases mean opposite-side correction by 1.62% in training and 1.42% in development. Nearly aligned-edge gradients also rise by 1.08% and 1.04%. Horizontal allocation barely changes | This fixed multiplier has already been examined and was not selected. Another generic stronger-L1 proposal must acknowledge this result |
| Repulsion against another target | Of 455 overwide assigned one-corner training candidates, 117 receive corrective opposite-side signal, two adverse signal and 336 fall below the derivative tolerance. Only six of 25 one-corner other-extra selectors receive corrective signal. All three selected assigned geometry misses receive exactly zero signal there | This is not a general remedy for overwide boxes. Its same-target exclusion also prevents treating it as a direct cure for repeated predictions of the same front |
| Reviewed training annotations | On R50, replacing the training labels changes misses/extras/duplicates from 47/85/6 to 15/51/13. Nonduplicate extras fall 79 to 38, but duplicates rise seven. Both older references favour the original-label arm | Physical annotation policy matters. This package comparison does not isolate each amendment or prove the reference correct |
| Clarified visible extent | The frozen training-label intervention did not implement every subsequently clarified boundary definition | A demonstrated mismatch on a training-eligible image justifies a bounded review. A poorly matched development output must not automatically become a background training label |

Sources: [prior-trial register](research-next-models.md#5-earlier-experiments-that-must-not-be-repeated-under-a-new-name), [assignment/extent investigation](research-partial-front-r74.md), [completed current assignment result](current-assignment-results-r74.md), [repulsion result](evidence/occlusion-intrusion-r79/README.md), [training-label result](training-label-results.md), and [accepted boundary definition](research-boundary-context-r73.md). These local derivatives are not complete network-parameter updates or evidence of a completed retraining outcome.

The most persistent descriptive geometry finding is an overextended side opposite a useful known corner. On the four branch-weight checkpoints, 27 to 34 nonduplicate extras have greatest overlap with a one-corner reference. Their median predicted-to-reference width ratios are 1.95 to 1.97, against 1.02 to 1.04 for matched outputs in that group. Nearest evaluation overlap is not necessarily the native training owner. The returned assignment cache makes it possible to check that distinction on the actual QFL pair instead of transferring owners from another model. [Size and brightness audit](size-brightness-r78.md), [QFL diagnostic scope](research-detection-priorities-r90.md#3-first-new-measurement-connect-qfl-errors-to-actual-native-supervision).

## 6. Minimal next decision and falsification

1. **Interpret the returned native/QFL assignments before choosing a new loss.** Separate native background, foreground alternatives for the same front, wrong-owner supervision and inadequate visible-box geometry. A final evaluation extra is not automatically native background. A target above 0.25 can support a score above the operating gate even when the output is redundant under evaluation.
2. **Use the completed head transfer rather than request another run.** On the exact native/QFL pair, its original-view outcomes repeat the risk identified by earlier experiments: fewer extras can accompany lost partial fronts. The new QFL one-to-one plus 0.50 recipe improves counts against unchanged native but trades more misses and one duplicate for fewer other extras against the filtered QFL one-to-many recipe. Keep both results and their changed identities visible without automatic promotion.
3. **Retain the existing complete-recipe comparison.** On corrected R73, QFL plus additional 0.50 suppression gives 19 misses, zero duplicates and 41 other extras, against unchanged native's 21, four and 44. It gains four references and loses two. Against native with the same 0.50 rule it has seven fewer misses and sixteen more other extras. This demonstrates a useful recipe trade-off while keeping the training-effect comparison honest. [Current replay](evidence/detection-priorities-r90/README.md).
4. **Choose at most one subsequent mechanism experiment.** Weak rejection of genuine native background supports evaluating a background-specific loss change. Positively supervised alternatives call for evidence about selection or target construction. Extent errors call for owner-correct geometry and label-policy checks. The old partial-weighting, box-only assignment, NWD and repulsion results constrain those choices. No former result establishes that another scalar quality loss alone guarantees uniqueness.

When one primary count improves while another worsens, report the trade-off instead of reclassifying the outcome using five-pixel success. Conversely, an improvement with no worsening of the primary vector should remain visible even when a secondary corner threshold gets worse. In either case, keep the identities of recovered and newly missed partial fronts, known-corner availability, invalid outputs and empty-image results. Ordered future frames offer a separate route, but the existing photographs are not a verified temporal sequence and should not be sorted by filename to manufacture one.

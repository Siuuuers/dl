# The next experiment for missed and unmatched cassette detections

29 November 2026, Asia/Hong_Kong.

## Decision

Run the already specified native classification-strength comparison. The two [seed-46](../../notebooks/baomai_classification_gain_r85_seed46.ipynb) and [seed-47](../../notebooks/baomai_classification_gain_r85_seed47.ipynb) notebooks now contain the complete four-cell workflow and pin their executable source to `efc690a470b234c0e6acffaa2c7f986b53408dcb`. The treatment is `cls=0.5` versus `cls=1.0`. It changes the strength of the existing classification task relative to box and corner learning, with the same full-image inference afterwards.

The hypothesis is that stronger native score learning may improve the joint balance of missed fronts and unwanted outputs. It is not an established explanation of the errors or a guaranteed duplicate remedy. The [experiment definition](research-classification-gain-r85.md) and [frozen protocol](evidence/classification-gain-r85/protocol.json) specify the data, controls and evaluation. No new classification-strength training result is available.

## Recovered progress and evidence status

The latest saved Word manuscript was newer than the repository manuscript. Its Sections 7.16–7.18 record the completed four-checkpoint proposal trace, transfer of the corner rule and current score-target diagnostic. These sections, their tables and references have been recovered into the manuscript source. The [source-recovery record](evidence/report-r86/source-recovery.json) identifies the exact Word bytes and every recovered change.

This recovery preserves earlier results rather than rerunning them. The complete R82 and R84 return archives and their independent verification records were not found in the published branches or the searched files. The current report's numerical claims about those runs are therefore inherited manuscript results, not newly independently verified execution results. In contrast, the R81 baseline archive and the frozen R84 selectors are present. The [count reconciliation](evidence/handoff-r86/published-state-audit.json) independently checks their arithmetic and case continuity without model calls.

| Work | What is available now | Status to use |
| --- | --- | --- |
| Spatial enhancement, R81 | Complete return, original predictions and independent replay | Completed and reproducible from published evidence |
| Four-model proposal trace, R82 | Protocol, runner, notebook, frozen later selectors and recovered report | Completed in the recovered report, final raw return absent |
| Four-model corner-rule transfer, R82 | Fixed rule, protocol and recovered report | Completed in the recovered report, final raw return absent |
| Older objective replay, R83 | Replay implementation and protocol within that script | Method recoverable, numerical return absent |
| Current score targets, R84 | Protocol, selectors, notebook and recovered report | Completed in the recovered report, final raw return absent |
| Native classification strength, R85 | Protocol, scripts, prior CPU guards and two delivered notebooks | Prepared, no full training or recognition result |

The original R84 preparation note is retained as preparation history. It does not override the newer manuscript's recorded execution. The missing returns should be attached if recovered, with their existing checksums and source pins. Neither missing records nor favorable prose are substitutes for those bytes.

## What the current controls show

All four rows below use the same 20 development photographs and corrected 658-front reference. Corner counts use the established original/reflected two-view average, with 583 fronts that have two known lower corners. Detection counts are identical across the original and two-view outputs. These numbers are available in the complete [R81 unchanged-image return](evidence/spatial-value-probe-r81-return/README.md) and were reconciled against its per-image and per-front records.

| Seed and branch schedule | Missed fronts | All extras | Duplicates within extras | Other extras | Both corners within 5 px | Within 10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 46, native decay | 18 | 51 | 15 | 36 | 573/583 | 583/583 |
| 46, constant one-to-many weight | 16 | 46 | 12 | 34 | 570/583 | 583/583 |
| 47, native decay | 15 | 54 | 14 | 40 | 571/583 | 583/583 |
| 47, constant one-to-many weight | 16 | 52 | 11 | 41 | 573/583 | 583/583 |

Across these repeated checkpoint observations, 52 of 203 extras are duplicates. The remaining 151 are other unmatched outputs, not automatically background. All misses belong to the 75 fronts with zero or one known corner. Thus a perfect ten-pixel complete-pair count can coexist with missed partial fronts.

The frozen R84 selectors record 44 confidence-stage losses, 18 geometry-stage losses and three native-suppression losses among 65 missed-front/checkpoint observations. The distinct missed-reference set contains 20 fronts. The [reconciliation script](../../scripts/audit_thesis_handoff_r86.py) checks those identities against the archived original-view misses and reconstructs the stage totals from the stored selectors. It does not replay the absent decoded arrays, so it does not independently establish the causal stage assignment.

These observations prioritize confidence and visible-box extent. They give little scope for another suppression-only recovery experiment on the fixed current candidate pools. Removing extras and recovering missed fronts remain distinct objectives.

## Why duplicates and unmatched outputs need different explanations

The actual scorer visits predictions in descending object confidence and gives each an unused same-class reference at IoU at least 0.50. A reference without a match is missed. A prediction without a match is extra. An extra is counted as a duplicate when it overlaps an already matched reference at IoU at least 0.50.

The accounting identity is therefore `extras = duplicates + other extras`. An overwide box on a real front can be an other-extra, and it can leave that front missed at the same time. Those are two metric consequences of one localization problem. An extra's relationship to the image must be checked before calling it rack, gripper or background.

TIDE separates duplicate, localization, background and missed-object effects [1]. This project uses a related diagnostic distinction, rather than claiming to implement TIDE's complete AP-oracle analysis. Its single cassette class also makes cross-class confusion less relevant. Prediction-to-prediction NMS overlap and prediction-to-reference evaluation overlap are different comparisons. A prediction can survive the first and still count as a duplicate in the second.

## Why classification strength is a coherent next test

For a score logit `z`, probability `p = sigmoid(z)` and detached native soft target `q`, binary cross-entropy has derivative `p - q` [2]. Including the current batch multiplier `B`, branch weight `w`, classification gain `c` and target-sum denominator `D` gives

\[
\frac{\partial L_{\mathrm{cls}}}{\partial z}
=\frac{Bwc}{D}(p-q).
\]

At fixed outputs and targets, changing `c` from 0.5 to 1.0 doubles that derivative. When `p < q`, gradient descent raises the score. When `p > q`, it lowers the score. Both foreground and background classification terms are scaled, so this comparison differs from the earlier partial-positive-only weighting experiment.

The recovered current diagnostic reports upward native pressure on 40 of 44 selected confidence-rejected candidates, downward pressure on 154 of 203 extras and upward pressure on 49 extras. The upward group contains 22 of 52 duplicates. These are the manuscript's existing diagnostic findings, with the evidence availability qualification above. They explain both the rationale and the possible adverse effect of stronger classification.

TOOD aligns classification and localization through instance-normalized quality targets [3]. A low absolute prediction can coexist with a high native target because normalization preserves relative alignment within a front. This does not itself establish a broken assignment. The project already uses a pose-specific target incorporating box and known-corner agreement, so replacing it with a generic box-only target is a separate hypothesis.

Quality Focal Loss changes how strongly score errors are weighted, but its fixed-target minimum remains `p = q` [4]. Consequently, changing modulation alone does not repair an unsuitable target. The completed cassette QFL comparison already found six fewer misses but 34 more extras, including 13 more duplicates. That measured trade-off is more relevant than the paper's improvement on a different benchmark.

VarifocalNet weights positive and negative examples asymmetrically [5]. Applying that weighting to the current pose-aware targets is an adaptation, rather than a transfer of the whole detector. The recovered diagnostic's mixed derivative effects do not support adding this alternative as another training arm now. GradNorm concerns gradients on shared parameters and adaptive task weighting [6]. It provides broader context, but a single native gain comparison is the smaller experiment. Summing derivatives of different logits does not establish cancellation of network-parameter gradients because their parameter Jacobians differ.

## A remaining blind spot in the derivative interpretation

The direction of a score correction does not say whether the output will cross the operating threshold. With a fixed threshold of 0.25, consider an illustrative extra with `p = 0.80` and `q = 0.60`. Its derivative lowers the score, but convergence to that fixed target would still leave it above the cutoff. Conversely, raising a missed candidate toward a target below the cutoff would not recover it through that score change alone. These values illustrate the mathematics and are not measured cassette cases.

A useful cached follow-up is to count whether each actual target lies on the useful side of the confidence cutoff, separately from the derivative's sign. This requires the genuine current assignment cache. It should be calculated from that cache when recovered, without another forward pass. The result would describe fixed-target feasibility, not predict training, because future targets, assignments, boxes and suppression decisions change together. No new training coefficient or target rule is selected from this observation.

## How the prepared comparison will be judged

Each seed has a fresh control and candidate trained from the same supplied initializer for 30 epochs. Both use the same 137 photographs, 3,784 reviewed fronts, 13 empty training photographs, image order, augmented input batches and native branch schedule. The final checkpoint is evaluated. The budget is 1,050 batches, 4,110 image presentations and 78 expected optimizer updates per full arm. A short resource trial is separate, and its weights are discarded.

Run seed 46 first, then use the predeclared seed 47 pair to examine repeatability. Keep all outcomes. Within each pair, report missed fronts, all extras, duplicates, both-corner successes at five and ten pixels, known-corner strata, empty-image outputs and the identities of gained, lost or rematched fronts. Keep the reviewed primary reference and the three earlier reference versions separate. The corner-agreement output filter is not added to the treatment, so its effect cannot be mistaken for a training gain.

A favorable result should improve the joint recognition trade-off without hiding a loss of partial fronts or corner accuracy. If the candidate lowers extras while raising misses, report that trade-off directly. If the seeds disagree, do not choose the favorable seed and call it a general improvement. These repeatedly used development photographs support a bounded development conclusion. Independent captures remain a later extension when available.

## What to keep simple

Retain original pixels and full-image inference. Global gains, selective enhancement, larger full-image inference, several crop comparisons, ordinary and soft suppression, local corner models, the alternative prediction head and several loss mechanisms already have measured outcomes. Their limitations narrow the next choice. Repeating them without a new mechanism would add experiment count without resolving the current question.

The camera moves with the arm, the rack stays nearly level, and the user has confirmed that ordered consecutive frames are available to the recognition program. The user wants recognition quality to guide the work and has excluded capture timing relative to arm movement from the decisions we need to make. The prepared comparison evaluates the existing full-image detector. Any later temporal recognition comparison would need verified sequence data and its own controlled evaluation, since sequence availability does not establish temporal order in the current development collection.

## Primary references

[1] D. Bolya, S. Foley, J. Hays, and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” ECCV, 2020. https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf

[2] PyTorch, “BCEWithLogitsLoss.” https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html

[3] C. Feng, Y. Zhong, Y. Gao, M. R. Scott, and W. Huang, “TOOD: Task-Aligned One-Stage Object Detection,” ICCV, 2021, pp. 3510–3519. https://openaccess.thecvf.com/content/ICCV2021/html/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.html

[4] X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” NeurIPS, 2020. https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf

[5] H. Zhang, Y. Wang, F. Dayoub, and N. Sünderhauf, “VarifocalNet: An IoU-Aware Dense Object Detector,” CVPR, 2021, pp. 8514–8523. https://openaccess.thecvf.com/content/CVPR2021/html/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.html

[6] Z. Chen, V. Badrinarayanan, C.-Y. Lee, and A. Rabinovich, “GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks,” ICML, PMLR 80, 2018, pp. 794–803. https://proceedings.mlr.press/v80/chen18a.html

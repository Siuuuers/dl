# Corrected training labels improve detection in the returned paired run

3 December 2026, Asia/Hong_Kong.

## Finding and decision

The completed [PR191 return](https://github.com/Siuuuers/dl/pull/191) supports a measured detection improvement from the combined two-file TRAIN annotation treatment under this initializer, recipe, seed and development cohort. Primary one-to-one inference changes from **11 misses, 3 duplicate extras and 18 other extras** in the fresh control to **10 misses, 0 duplicate extras and 15 other extras** in the amended-label model. Two fronts are gained and one is lost. All 583 complete-corner fronts remain detected.

The improvement is not uniform across corner measurements. More complete pairs meet the fixed 5-pixel and 10-pixel criteria, while typical endpoint distance increases. A common-endpoint comparison confirms that this adverse change is not merely a different availability denominator. Preserve both findings when considering model selection.

Keep the corrected TRAIN release and the existing architecture, loss and inference rules for the next research comparison. These results do not require a larger model or a new loss. The [evidence index](evidence/training-label-return-r114/README.md) contains the independent training and numerical audits, every remaining miss and extra, original-pixel panels, and a completed bounded score/geometry experiment. The separately validated R100 manuscript remains source-bound. No application checkpoint is automatically promoted.

## The comparison is valid within its declared scope

The return is pinned to commit `b8afadf45667d936866471ad812a8bdc502f7b69`. All 12 public files match their Git blob identities. All 10 wrapped payloads verify, and all 506 inventoried archive members match their recorded sizes and SHA-256 values. Both final model binaries also verify. The analysis uses the actual archived training labels and output arrays rather than PR prose alone.

Independent inspection confirms that both arms completed 200 epochs, 7200 training batches, 28400 image presentations and 463 optimizer updates. Every one of the 142 training photographs appears exactly 200 times. All 7200 paired batch records have identical image order and augmented image tensor descriptions. All 28000 presentations of the 140 untreated photographs have identical class, box and keypoint tensor descriptions. The same 879-tensor initialization is used in both arms. All 111 archived runtime source snapshots match the reviewed source.

Only the declared labels differ. Image 41 R009 remains a genuine separate front with its reviewed right extent. Image 114's old R007 cap is represented within its existing R008 owner. Training front count changes from 3999 to 3998, with all 7259 known corner labels preserved. This remains a combined two-file treatment, so its two corrections cannot be assigned separate effect sizes.

The actual accelerator was an **NVIDIA L4**. The control took 109.37 minutes and the candidate 109.55 minutes in the runner's full-training scope, approximately **3 hours 38 minutes 55 seconds** together. That scope includes trainer/model setup and native finalization. Notebook installation, downloads, dataset staging, final offline evaluation and packaging are outside that sum. The returned final models are fixed epoch-200 native EMA checkpoints. An inert storage reader reconstructs their parameter and buffer hashes without executing model code, and those hashes agree with the final evaluation states.

The historical supplied-start result, 11/1/22, is context. The causal comparison here is the new control, 11/3/18, against the equally run candidate. Differences from the historical control cannot be assigned to one runtime detail from this evidence.

## Detection and corner outcomes

The unchanged offline reference contains 666 fronts, 1226 known corner slots and 583 complete pairs on 20 development photographs. Native training validation uses the common historical 664-front labels over those same photographs. The two label references are not independent datasets.

| Primary one-to-one measure | Fresh control | Corrected-label candidate |
| --- | ---: | ---: |
| Matched fronts | 655 / 666 | 656 / 666 |
| Missed fronts | 11 | 10 |
| Duplicate extras | 3 | 0 |
| Other extras | 18 | 15 |
| Total extras | 21 | 15 |
| Final outputs | 676 | 671 |
| Complete fronts detected | 583 / 583 | 583 / 583 |
| Partial fronts detected | 72 / 83 | 73 / 83 |
| Complete pairs within 5 pixels | 567 / 583 | 570 / 583 |
| Complete pairs within 10 pixels | 582 / 583 | 583 / 583 |
| Available known endpoints | 1212 / 1226 | 1213 / 1226 |
| Conditional endpoint median, pixels | 1.596656 | 1.805764 |
| Conditional endpoint p95, pixels | 3.776278 | 3.853550 |
| Outputs in the three empty photographs | 0 | 0 |
| Invalid outputs | 0 | 0 |

At the fixed 5-pixel criterion there are eight complete-pair gains and five losses. The only 10-pixel gain is image 8 R017, with no corresponding loss. The full identities are retained in [summary.json](evidence/training-label-return-r114/summary.json).

Secondary one-to-many results move from **8/3/28 to 7/1/24**, with complete-pair success changing from 570 to 571 at 5 pixels and 582 to 583 at 10 pixels. Empty-image outputs fall from two to one. Its detection gains are image 8 R036 and image 9 R057, with image 8 R001 lost. This is supportive secondary evidence from the same two models and images, not an independent replication or a reason to change the primary head.

### Compare the same endpoints

There are **1211 reference/slot identities available in both primary arms**. On exactly that set:

| Common-endpoint measure | Control | Candidate |
| --- | ---: | ---: |
| Median error, pixels | 1.596637 | 1.805324 |
| p95 error, pixels | 3.756217 | 3.855283 |
| Mean error, pixels | 1.798597 | 1.943824 |

Errors decrease for 503 endpoints and increase for 708. The mean paired increase is 0.145227 pixels and the median paired increase is 0.116341 pixels. These are descriptive distances on reused development images, not independent endpoint trials or an application tolerance judgment. Two endpoint slots become available in image 56, while the lost image 8 R033 detection removes its known left endpoint.

The result is coherent: moving a few worst pairs across a threshold can improve success counts while many already accurate endpoints become slightly less accurate. Neither summary should replace the other. Preserved corner annotations also do not imply unchanged corner supervision, because native assignment and pose normalization depend on target-box area.

## Which fronts changed

| Current reference | Control | Candidate | Saved dense evidence |
| --- | --- | --- | --- |
| Image 8 R036 | Missed | Detected | Best eligible score rises from 0.228331 to 0.257128, above the strict 0.25 cutoff. The best eligible dense anchor is 14368 in both arms. |
| Image 10 R034 | Missed | Detected | Best eligible score rises from 0.235231 to 0.319483. The best anchor changes from 14448 to 14447. |
| Image 8 R033 | Detected | Missed | Best eligible score falls from 0.252495 to 0.130620. Adequate dense geometry remains, but no eligible box clears the cutoff. |

“Eligible” means box IoU at least 0.50 with that fixed reference. The table compares each arm's best eligible proposal, which is not always the same anchor. An anchor identifies a dense prediction location and level, not a permanent physical object identity.

![Both gains and the new loss, using the original pixels](evidence/training-label-return-r114/visual/detection-transitions-original-pixels.png)

The panels show final outputs. An overlapping final extra may be displayed beside a missed reference. It is not necessarily the best eligible dense proposal in the table above.

## The ten remaining misses have three different failure stages

The saved-array audit covers all 666 references in both arms. Every returned primary native stage, selected anchor, mapped record and final score is reproduced exactly before analysis. The candidate has eight score-gated misses, one postclip-suppression miss and one reference with no eligible dense box. None of its misses first fails at top300 selection or final matching competition. The control has nine score-gated misses and one case in each of the other two categories.

| Candidate missed reference | Earliest failure | Highest score among eligible boxes | IoU of that box |
| --- | --- | ---: | ---: |
| Image 8 R001 | Postclip suppression | 0.355513 | 0.545346 |
| Image 8 R007 | Score cutoff | 0.160821 | 0.712864 |
| Image 8 R033 | Score cutoff | 0.130620 | 0.666435 |
| Image 11 R055 | Score cutoff | 0.228198 | 0.518224 |
| Image 53 R022 | Score cutoff | 0.001968 | 0.645256 |
| Image 58 R019 | Score cutoff | 0.102059 | 0.741241 |
| Image 58 R020 | Score cutoff | 0.168612 | 0.512783 |
| Image 86 R057 | Score cutoff | 0.232288 | 0.626032 |
| Image 87 R048 | Score cutoff | 0.214088 | 0.909642 |
| Image 88 R057 | No eligible geometry | None | Maximum over all boxes is 0.464279 |

All ten have fewer than two known corners, comprising two zero-corner and eight one-corner fronts. Corner availability is an annotation property, not a measured occlusion fraction or a causal explanation. The [complete miss panel](evidence/training-label-return-r114/visual/candidate-ten-misses-original-pixels.png) preserves all ten rather than replacing the no-geometry case with a convenient anchor.

### One ranking error produces both a miss and an extra

For image 8 R001, anchor 239 has score 0.355513 and reference IoU 0.545346. It passes the score cutoff and qualifies geometrically. Anchor 14759 has a higher score, 0.413813, but reference IoU only 0.468026. Their mutual overlap is 0.791419, so the fixed 0.50 suppression rule retains the higher-scored, ineligible box and removes the eligible one. The survivor is an “other” extra, and the reference is missed.

This is a measured ranking/suppression mechanism in this saved output. It does not establish why training produced that ordering, whether a different loss would correct it, or that the surviving box has a distinct physical owner. Native assignment quality is not simply the evaluator's raw box IoU.

![The eligible proposal is suppressed by the higher-scored extra](evidence/training-label-return-r114/visual/suppression-linked-miss-extra-original-pixels.png)

### A global confidence increase cannot solve the tradeoff

The gained image 8 R036 has no eligible box scored above 0.257128. Keeping it requires a cutoff below that value. Removing the image 8 R001 extra by confidence alone requires a cutoff at least 0.413813. A single cutoff cannot satisfy both inequalities. This follows directly from the retained scores, without a threshold sweep.

Likewise, lowering confidence cannot create eligible geometry for image 88 R057. The score-gated rows also span approximately 0.002 to 0.232, so they are not all slight threshold misses. These facts motivate separating score learning, competing visible extents and geometry coverage instead of making one global threshold change.

## What happened to the duplicates and other extras

All three reference owners of the control's formal duplicates remain detected in the candidate. The same three dense-anchor locations now produce boxes removed by the existing postclip suppression rule. Their mutual overlap with their suppressors is 0.741842 for image 86 anchor 17008, 0.510113 for image 89 anchor 9195 and 0.504072 for image 89 anchor 9861. Two are close to the fixed boundary, so zero duplicates should not be called a robust physical deduplication guarantee.

This check establishes that those same-anchor outputs are absent from the candidate's final list. It does not track physical object identity across independently trained models. Two same-anchor boxes also change their reference-overlap category. The full [fate records](evidence/training-label-return-r114/summary.json) retain those geometry changes.

The candidate still produces **15 other extras**, including four in image 8 and three in image 88. Every one appears in the [original-pixel panel](evidence/training-label-return-r114/visual/candidate-fifteen-extras-original-pixels.png) and [numeric inventory](evidence/training-label-return-r114/actual-extras.json). An “other” extra can be a misplaced or incomplete representation of already annotated material. Its evaluator category does not prove that it is background, a separate cassette, or an annotation error.

## Completed experiment: exchange scores and geometry

The [R114 protocol](evidence/training-label-return-r114/protocol.json) was frozen before either hybrid outcome was computed. It specifies exactly two conditions across all 20 photographs, with no model execution or threshold search. One condition combines candidate box/keypoint outputs with control scores. The other combines control box/keypoint outputs with candidate scores. Keypoint confidence travels with keypoint geometry. Each uses the score donor's stored native top300 pool and ordering, followed by the unchanged inverse letterbox, score cutoff, clipping, suppression and matcher.

Both original combinations must reproduce the archived native stages and final outputs exactly before either hybrid is scored. Common input hashes and the same 19320-anchor topology are checked. Keeping the donor's stored pool preserves native tie ordering rather than introducing a new sort implementation.

| Geometry and keypoints | Scores | Misses | Duplicates | Other extras | Complete pairs within 5 px |
| --- | --- | ---: | ---: | ---: | ---: |
| Control | Control | 11 | 3 | 18 | 567 / 583 |
| Candidate | Control | 11 | 0 | 17 | 566 / 583 |
| Control | Candidate | 10 | 4 | 17 | 564 / 583 |
| Candidate | Candidate | 10 | 0 | 15 | 570 / 583 |

All detection identities follow the score donor in these two particular swaps. Candidate geometry with control scores restores the lost R033 but loses both candidate gains. Control geometry with candidate scores retains both gains and the same loss. Adequate geometry therefore already exists for these three transitions in both models at the relevant selected locations.

The extra-output behavior is different. Candidate geometry yields zero formal duplicates with either score set. Candidate scores on control geometry yield four duplicates rather than zero. Both hybrids have worse 5-pixel complete-pair success than the actual candidate. Geometry and score ordering jointly determine which proposals survive and which corners represent a front.

These are synthetic output interventions, not two newly trained models. The effects need not add, and aligned anchor indices do not establish aligned physical ownership. The result supports a narrow output-level explanation of this pair. It does not isolate the training effect of either individual annotation edit or justify deploying a hybrid.

## Literature and the next useful research decision

TIDE motivates separating missed objects, localization failures and duplicates rather than interpreting one pooled accuracy number [1]. The present audit uses the project's frozen scorer and dense-stage evidence, not a TIDE oracle or a new TIDE benchmark. Its main practical consequence is that a suppression miss and a no-geometry miss need different investigations.

Generalized Focal Loss explains a joint classification/localization-quality representation with continuous targets [2]. It supports asking whether useful geometry receives appropriate scores. It does not mean this model's score is a calibrated probability of physical ownership, or that raw evaluation IoU is its native training target. Before proposing a quality or ranking loss change, inspect assignment and target quality at the current frozen checkpoint for the competing proposals. This would be a local diagnostic with controlled normalization mode and batch context, not a reconstruction of historical training assignments. If target ordering is already appropriate, the question is how learning and competing gradients realize it. If target ordering favors the wrong visible extent, increasing the same gradient can reinforce the problem.

Research on benchmark variance explains why a controlled pair and evidence across random seeds or data samples are different claims [3]. The current pairing controls actual consumed image pixels, which strengthens this specific comparison. It still uses one seed and repeatedly examined development photographs. The next meaningful GPU use would be a separately frozen second paired seed with the same corrected-versus-original labels and fixed final-epoch rule. That would test seed sensitivity without introducing another intervention. It would cost roughly another comparable pair, using the measured L4 cost as a planning estimate rather than a guarantee. It is a proposed confirmation, not an already prepared or executed notebook.

No additional GPU notebook is needed to complete this return analysis. Before any new loss experiment, retain the corrected labels, the complete error vector, the corner tradeoff, all ten remaining misses and all fifteen extras as the current evidence. Do not combine threshold tuning, augmentation changes and new losses in the next comparison. A fresh acquisition cohort would eventually address scene generalization, but its availability is not assumed here.

## A supervision detail that deserves preservation

Image 114 appears in all 200 epochs, but its consumed labels differ in 189 presentations. The complete traces show 122 presentations with one fewer candidate row, 67 with equal row counts but differing boxes, and 11 with identical class/box/keypoint tensor descriptions. Those eleven still contain 20–22 rows. They are not missing image exposures or evidence that the overlay was ignored.

The amended cap and front touch the top boundary. The pinned augmentation code transforms, clips and filters boxes, so loss of a particular annotation difference after transformation is plausible. The return does not retain affine matrices or original-row survival masks, so no exact per-row clipping explanation is asserted. This distinguishes source-label correctness from the supervision that survives each augmentation. The evidence does not justify disabling augmentation or oversampling the two amended images.

## Sources

[1] D. Bolya, S. Foley, J. Hays and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” ECCV, 2020. [Primary paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf).

[2] X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” NeurIPS, 2020. [Primary paper](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf).

[3] X. Bouthillier et al., “Accounting for Variance in Machine Learning Benchmarks,” MLSys, 2021. [Primary paper](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf).

Project measurements and source facts are supported by the [pinned return and independent audit](evidence/training-label-return-r114/README.md), the [R113 preparation](research-training-labels-r113.md) and the [unchanged TRAIN overlay](../../data/reviews/training-fronts-2026-12-03-r113/manifest.json). The source-level area and assignment distinctions are documented against the pinned native implementation in the R113 study.

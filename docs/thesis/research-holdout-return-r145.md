# R145: concentrated recovery support and an orientation coverage gap

30 December 2026, Asia/Hong_Kong.

**Follow-up completion:** [R146](research-orientation-sensitivity-r146.md) now executes the separately declared fixed orientation panel. It finds primary corner-pair sensitivity across all six occupied F photographs, with native/canvas controls and no training or deployment change. The unexecuted next-study language below records the original R145 stage, which itself remains a zero-forward analysis.

## Decision

The R144 experiment returned in [PR223](https://github.com/Siuuuers/dl/pull/223) is complete. Its proposal count initially looks encouraging: 52 unambiguous useful alternate proposals occur in six detector-excluded photographs. R145 reproduces that census from authenticated original files and finds that **46 of the 52 proposals belong to one photograph**. The larger count does not establish broad supervision for another helper.

Three fixed cached-output controls are now measured. Primary gives **79 misses / 49 extras**; alternate alone gives **32 / 67**; primary plus every eligible alternate residual gives **24 / 82**. Neither alternative jointly reduces misses and extras. On the other 29 photographs, the union recovers only six fronts while adding thirty extras. No output policy is promoted.

The strongest new diagnostic is a scene-wide primary-confidence failure associated with an observed orientation coverage gap. On the dominant photograph, 56 of 57 primary misses have adequate geometry in the saved primary top-300 pool, but all their best adequate scores are below or equal to 0.25. A separate, explicitly post hoc source-label analysis finds a median annotated lower-edge angle of **+22.07°**, outside the **−10.82° to +9.18°** range of detector-fitting photograph medians. This supports investigating orientation sensitivity before launching more helper fits. It does not prove a cause or establish a successful correction.

The complete aggregate evidence is in [results.json](evidence/holdout-return-r145/results.json), with [reproduction instructions](evidence/holdout-return-r145/README.md), the [fixed replay declaration](evidence/holdout-return-r145/protocol.json), and a [figure](evidence/holdout-return-r145/r145-results.png). Private archive contents, photograph identities and per-proposal records remain outside public Git.

## 1. What completed in R144

The returned run used the predeclared generic initializer, F113 detector-fitting photographs and C30 excluded photographs. F has 3,131 fronts and ten empty photographs; C has 910 fronts and three empties. The accepted global TRAIN/DEV release was not changed. The full experiment completed its fixed 200-pass trajectory on an NVIDIA L4, followed by thirty original-view FP32 CPU forwards for both native heads. It performed no helper fit, threshold search or scoring on the familiar twenty DEV photographs.

The committed trajectory contains **5,800 training batches, 22,600 image presentations, 2,000 empty-image presentations and 373 optimizer updates**. These are logical trajectory counts, not the total physical work across interrupted, rejected or repeated attempts. The final successful attempt restored after pass 56 and completed the remaining 144 passes: 4,176 batches, 16,272 presentations and 261 updates. The diagnostic receipts retain the rejected pass-57 restore and the recovery chronology. The recorded continuation proof compares fourteen FP32 state components at boundaries 1→2 and 3→4 on the same runtime.

R145 independently authenticates the 5,339,887-byte native diagnostic ZIP and all 89 inventory entries. It verifies source and receipt bindings, original C label bytes and the entire deterministic R144 census. It does not deserialize model tensors, rehash the full private model archive, repeat training, or independently rerun the GPU continuation proof. Recorded model/state digests remain provenance bindings with those limits.

The final checkpoint SHA256 recorded in the receipts is `0cfddbd2ea6b75388875894ca74c28163521929c0fe773ed1a94d95f41ca74df`. Native diagnostics SHA256 is `ed7e06f295f906d8af3936e9d9d039e1c35295643c63a1a4e0ead4589e6d8ea7`. The source implementation remains pinned to `6c516f8d670c0a94d3bbb103df895c6bdfe50e10`.

## 2. Fixed controls and their limits

The R145 declaration was written after inspecting the R144 aggregate return and before the new control replays. It fixes three controls using the saved predictions, strict score >0.25, reference matching IoU≥0.50 and the existing residual conflict rule. It makes no additional suppression or score changes. The original primary and alternate native output paths are retained.

| Cached-output control | Matched fronts | Misses | Duplicate extras | Other extras | Total extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary one-to-one | 831 | 79 | 4 | 45 | 49 |
| Alternate one-to-many alone | 878 | 32 | 5 | 62 | 67 |
| Primary plus all 88 eligible residuals | 886 | 24 | 6 | 76 | 82 |

These are three measurements of the same C30 collection and the same R144 checkpoint. They are not directly comparable to R127's 7/19, optional R133's 7/18 or the R139 paired 10/19→12/14 result on 666 DEV fronts. R144 also changes initialization, training membership and update budget relative to earlier detectors. It is not a causal estimate of the effect of excluding photographs.

Alternate alone gains 56 reference identities but loses nine previously detected primary references. It loses nine previously available endpoints. Counting only the net 47 additional true positives would conceal those losses. The heads have distinct prediction owners even when their anchor indices happen to be numerically equal.

The union gains 55 references and preserves all 831 original matched identities, their owners and all 1,538 previous endpoint errors in this particular replay. Its 55 gains equal the individual useful opportunities including three ambiguous-owner proposals; the conservative supervised-positive count remains 52. The union is not a reference-selected oracle: it includes all 88 eligible residuals, including the 33 that add extras. No general monotonicity guarantee follows from this observed identity preservation.

Empty-photo outputs are one for primary, zero for alternate and one for union. Those observations remain part of the full result.

## 3. Why 52 examples do not imply broad support

The sorted positive counts by photograph are **46, 2, 1, 1, 1, 1**. The largest share is 46/52 = **88.46%**. Negative counts are **5, 5, 4, 3, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1**, spread across fourteen photographs. All three ambiguous proposals occur in the dominant positive photograph.

For nonzero counts n_i, the descriptive count-concentration equivalent is

\[
C = \frac{(\sum_i n_i)^2}{\sum_i n_i^2}.
\]

It is **1.273** for useful positive proposals and **10.178** for negatives. This says how unevenly proposal counts are distributed over photographs. It is not an effective independent sample size, a confidence interval or evidence of recording independence. All `new_*` sources still share one video.

The dominant photograph was selected after seeing proposal counts. Removing it is a descriptive sensitivity analysis, not permission to exclude it from the official denominator.

| Subset | Primary misses / extras | Alternate misses / extras | Union misses / extras |
| --- | ---: | ---: | ---: |
| Dominant photograph: 60 fronts | 57 / 3 | 8 / 5 | 8 / 6 |
| Other 29 photographs: 850 fronts | 22 / 46 | 24 / 62 | 16 / 76 |
| All 30 photographs: 910 fronts | 79 / 49 | 32 / 67 | 24 / 82 |

Thus a large part of the apparent benefit addresses a single scene-wide failure. Across the remainder, alternate alone has both more misses and more extras than primary; union trades six recoveries for thirty additional extras. This is a reason to investigate the specific failure mechanism before training a general selector.

The unambiguous opportunities contain 41 fronts with two known corners, nine with one and two with none. Their individual opportunity coverage is 41/51, 9/19 and 2/9 of primary misses in those annotation groups. Known-corner count is an annotation property, not a measured occlusion percentage. These figures do not show adequate coverage of the hardest partial appearances.

## 4. Confidence, localization and input identity

For each missed reference g in the dominant scene, the saved-pool diagnostic computes

\[
s^*(g)=\max_{p:\operatorname{IoU}(p,g)\ge0.50} s(p)
\]

over the recorded primary top-300 proposals. Fifty-six of 57 misses have such a proposal. Their maximum adequate scores range from **0.038106 to 0.248462**, with median **0.093302**. None crosses the unchanged strict 0.25 cutoff. The remaining reference's greatest IoU in that saved primary pool is **0.324566**. The full 19,320-anchor arrays are represented by trace hashes and shapes, not retained as numerical arrays here; absence in the saved pool cannot establish absence throughout the full decoder.

Only six primary outputs exceed the cutoff; all six survive the existing postclip stage. Therefore that stage does not explain this scene's 57 primary misses. The native and final alternate pools each geometrically cover the same 49 of those missed references, and those opportunities survive primary-conflict eligibility. This isolates a score/coverage discrepancy without claiming a safe lower-threshold solution.

The original photograph was retrieved from its authenticated existing repository source and inspected. A separate [input reconstruction](evidence/holdout-return-r145/original-input-check.json) verifies its encoded bytes, dimensions and typed RGB digest, then recreates the exported 1×3×736×1280 FP32 input exactly: no resize, eight rows of value 114 above and below, RGB channel order and division by 255. The resulting tensor SHA256 equals the retained export trace. No model is imported or executed. This check supports the recorded input path for this one photograph; it does not identify why the network assigns low scores.

## 5. Post hoc orientation coverage analysis

After selecting the dominant photograph from the residual census and inspecting its original pixels, R145 added a source-only orientation check. It is explicitly exploratory and post hoc; it was not part of the original fixed-control declaration. All 143 original label files are authenticated. For each of the 3,430 fronts with both corners annotated, it computes the original-image projected lower-edge angle

\[
\theta_{\mathrm{deg}}=\frac{180}{\pi}\operatorname{atan2}\bigl(720(y_R-y_L),\;1280(x_R-x_L)\bigr).
\]

Normalized coordinates are scaled before computing the angle. Unknown corners are not inferred. This is a projected edge orientation; it is not a direct camera-roll or physical 3-D pose measurement.

The dominant photograph has 46 measurable edges, with median **+22.0664°**, IQR **21.1927°–23.6623°** and range **20.0564°–32.0054°**. It has the largest signed photograph median among all 130 nonempty measurable source photographs. The 103 measurable F photographs have medians from **−10.8198° to +9.1849°**. The nearest F photograph median is 12.8815° away; even the largest individual measured F edge is **+11.1261°**. See the [post hoc aggregate](evidence/holdout-return-r145/orientation-posthoc.json).

This establishes a source-label orientation coverage gap for the known-corner subset of this experimental split. The recipe includes horizontal flipping (`fliplr=0.5`), which can reverse signed edge angles; this source-label census is not a measured distribution of augmented training inputs. It is consistent with orientation-linked confidence failure, but perspective, appearance, crowding, other scene characteristics and their interactions remain alternative explanations. One selected scene cannot separate them causally.

The earlier [R127/R128 comparison](research-rotation-return-r128.md) already tested added random training rotation of ±5° versus zero on a different training/evaluation contract. Primary improved 9/26→7/19 when added rotation was removed; the alternate result changed 8/38→8/42. This remains a completed result. A +22° excluded scene does not invalidate it or justify reversing the setting globally. A bounded wider-orientation study would ask a different question and must retain the familiar near-horizontal cases as part of its tradeoff assessment.

## 6. Recovered boxes still need accurate corners

| Control | Available complete pairs / 772 | Pairs within 5 px | Pairs within 10 px | Available endpoints / 1,659 |
| --- | ---: | ---: | ---: | ---: |
| Primary | 721 | 646 | 710 | 1,538 |
| Alternate | 765 | 658 | 744 | 1,628 |
| Union | 765 | 651 | 744 | 1,635 |

Union adds 44 complete pairs, but only five of the newly available pairs meet the five-pixel condition and 34 meet the ten-pixel condition. It preserves old errors while adding more difficult measurements. Consequently its conditional endpoint p95 rises from **5.758 to 7.001 pixels**. This is a changing measured population, not deterioration of any old retained endpoint.

On the dominant photograph, union supplies 43 complete pairs but only five meet five pixels. Detection recovery and accurate corner recovery are separate objectives. Any orientation experiment must report both, with missing endpoints and unchanged denominators retained.

After union, 24 references remain missed: twenty have adequate geometry only in other saved primary top-300 proposals, two only in alternate proposals barred by the existing primary-conflict rule, and two have no adequate geometry in the retained pools. These are fixed-pool support categories, not exhaustive causal labels or evidence that no better candidate can exist.

## 7. Next bounded hypothesis

**Investigate orientation sensitivity of the frozen detector before another helper fit or long training run.** The working hypothesis is that bringing the visible scene geometry nearer the observed F-source orientation range changes primary confidence and corner accuracy. A useful falsifying result would be little or no response despite exact transform verification, or improvement only through permissive box enclosures without accurate original-coordinate corners.

A later phase should choose a TRAIN panel from source information, declare one small symmetric set of input rotations for every panel photograph, preserve the original-view and same-canvas zero-angle controls, and report every view. The zero-angle canvas control helps expose padding/resize effects. First ask whether the primary-versus-alternate sensitivity can be reproduced across multiple existing scene contexts. Invert keypoint transforms exactly. Preserve the actual visible-front target and explicit crop/unknown-corner rules. Rotating an axis-aligned box and enclosing it again changes its geometry; increased box overlap alone must not be mistaken for improved physical localization. No per-photo reference-aware selection of a best view can be deployed or reported as a learned improvement.

Kalra et al. document label ambiguity under rotation and show that naively enclosing rotated axis-aligned boxes can degrade object detection [6]. That supports verifying transformed visible-front targets here; it does not justify an ellipse assumption for these cassettes or establish a benefit from their proposed loss.

This is a proposed diagnostic, not an executed R145 treatment or a ready inference helper. It can first be attempted with the authenticated frozen checkpoint on CPU; the completed R145 work requires no new Colab notebook. A new training notebook is warranted only if the next diagnostic supports a precise training contrast with verified geometry and a fixed evaluation contract. Improving orientation coverage during training could retain the current single-detector inference interface.

Cross-fitted helper supervision remains a conditional later option. The documented stacking principle uses predictions made when a sample was excluded from base-model fitting [1]. However, two additional half-data detectors would also change training size and optimization exposure. More examples from one photograph would not resolve the concentration found here. Whole dependent groups should remain together [2], and a common final inference detector would be required for a fair helper comparison. C and DEV have already informed research design, so subsequent results remain development evidence [3].

## 8. Contribution and limits for the thesis

R145 supplies a complete negative and diagnostic result: this detector-excluded return contains more useful proposals than the earlier detector-in-sample cohort, but that count is dominated by one scene and initialization, membership and budget are confounded; naive head substitution and union exchange misses for extras; most missed geometry in that scene is already present below the score cutoff; and recovered detections often lack precise corners. Error decomposition from saved outputs follows the motivation of TIDE [4], but this study uses the project's fixed identity/corner scorer rather than TIDE's AP decomposition.

The existing dual-head model makes the discrepancy observable. Dual assignment methods distinguish one-to-many supervision and one-to-one end-to-end predictions [5]; that literature does not guarantee equal confidence or cassette performance between this project's two heads. The pinned project implementation, not changing library defaults, defines the measurements.

The thesis already has sufficient material for a coherent account of controlled improvements, adverse follow-ups and remaining mechanisms. It need not claim that every miss or extra has been eliminated. This return identifies a stronger next hypothesis while preserving the tested boundaries: one seed, reused same-recording development data, a post hoc scene analysis, incomplete corner visibility, generic-pretraining uncertainty, and no independent-recording confirmation. The validated source-bound R100 manuscript remains its historical edition.

## References

1. scikit-learn 1.8, [StackingClassifier](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.StackingClassifier.html). Cross-validated base predictions and the same-data prefit warning.
2. scikit-learn 1.8, [Cross-validation: evaluating estimator performance](https://scikit-learn.org/1.8/modules/cross_validation.html). Group and temporal dependence, and the role of cross-validated predictions.
3. Cawley, G. C., and Talbot, N. L. C. (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/papers/v11/cawley10a.html). JMLR 11, 2079–2107.
4. Bolya, D., Foley, S., Hays, J., and Hoffman, J. (2020). [TIDE: A General Toolbox for Identifying Object Detection Errors](https://arxiv.org/abs/2008.08115). ECCV.
5. Wang, A., et al. (2024). [YOLOv10: Real-Time End-to-End Object Detection](https://arxiv.org/abs/2405.14458). NeurIPS. Used for the dual-assignment principle, not as an assertion that this project reproduces that architecture or benchmark.
6. Kalra, A., Stoppi, G., Brown, B., Agarwal, R., and Kadambi, A. (2021). [Towards Rotation Invariance in Object Detection](https://arxiv.org/abs/2109.13488). ICCV. Rotation-label ambiguity motivates geometric controls; its method has not been implemented or tested here.

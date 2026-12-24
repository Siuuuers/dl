# R131: visible-front shape and the next real-data hypothesis

24 December 2026, Asia/Hong_Kong.

## Decision

Focus the next experiment on **reviewed real partial-front appearances at a fixed operating point**. Existing results are sufficient to choose this intervention; another threshold, neighbour-size or native-assignment replay is not a prerequisite. They are not sufficient to conclude that inadequate data is the sole cause of the remaining errors.

The immediate work is data qualification. The twelve existing R130 held identities remain held. A new deterministic six-photo sample makes progress through the larger unreviewed pool while those particular ownership questions await better evidence. This is a bounded visual screen, not a new accepted TRAIN release. No detector, native training loader, loss or optimizer runs in R131.

The proposed thesis question is:

> Can a small, completely reviewed set of real partial-front appearances improve detection of visible cassette fronts without increasing total extras, while keeping the model, loss, inference policy and training budget fixed?

This is a testable data intervention. It does not assert that partial examples are absent, promise that more examples will help, or change the task to hidden-object reconstruction.

## 1. What the user's shape illustration clarifies

**R132 correction, 24 December 2026:** The [completed source trace](evidence/shape-trace-r132/README.md) identifies TRAIN `new_000080`, row 8, shown in our R130 C01 proposed review. The cyan rectangles are saved annotations, not detector outputs. Row 12's upper box edge crosses row 8's enclosing rectangle; it does not split that front. The initial pending-source and possible-split interpretation below records the earlier state and is superseded. No additional explanation of the cassette shape or one-front confirmation is required.

The [original attachment](evidence/front-shape-r131/user-shape-reference.jpg) is retained byte-for-byte with [provenance and interpretation](evidence/front-shape-r131/provenance.json). The orange marks appear to outline one sloping, roughly four-sided front across portions of two cyan rectangles. The one-front interpretation has been asked of the user and is pending confirmation in this record. The source photograph, crop transform and meaning of the cyan rectangles are unknown.

The illustration usefully distinguishes three objects:

| Object | Meaning for the current task |
| --- | --- |
| Visible frontal material | Determines which surface belongs to the target. A boundary may slope in image coordinates. |
| Axis-aligned visible box | Encloses the supported visible extrema. Its rectangle corners need not be physical cassette corners. |
| Lower physical corner keypoints | Mark the actual two lower front corners when locatable, in the fixed left/right slots. Unknown corners remain unknown. |

The thick strokes and enlarged crop are qualitative guidance, not transferable pixel coordinates. The image does not establish that two existing source identities should be merged, that either cyan rectangle is ground truth, or that a particular R130 held upper surface belongs to the front. No accepted annotation is changed from this attachment alone.

The four upper-bound holds were compared with the new illustration: `frame_0074:source:033`, `frame_0074:source:036`, `frame_0128:source:035` and `frame_0280:source:001`. The obscured junctions and raised-tab ownership remain unresolved. The other eight held identities also retain their prior status. This is not a new requirement to obtain human approval for every ordinary label; it preserves specific unresolved material-ownership questions.

Equal physical format and dimensions remain confirmed. They do not make visible image boxes equal. Projection, pose, truncation and occlusion affect visible extent. In particular, a shape prior can help interpret material continuity without authorizing a full-size replacement for a fragment.

[Li and Malik's amodal segmentation paper](https://arxiv.org/abs/1604.08202) defines a different target that includes hidden portions. That distinction is useful terminology here. The current application still returns identifiable fronts visible in the current image, not amodal extents. A segmentation model or rotated-box head would change representation and annotation work; this drawing alone is not evidence that either would improve the current task.

## 2. What is established, and what remains a hypothesis

The [R128 return](research-rotation-return-r128.md) and [R129 diagnostic](research-size-occlusion-r129.md) already establish the following for the zero-added-rotation seed-47 candidate:

| Observation | Supported conclusion | Not established |
| --- | --- | --- |
| 659/666 fronts detected, including 583/583 with two known corners and 76/83 with fewer than two | Current misses concentrate in the incomplete-corner group | Corner availability is not an occlusion percentage or an independent cause |
| All seven misses have decoded boxes meeting the fixed IoU criterion, but no eligible score above 0.25 | Their first failing stage is score admission | The network already recognizes every front reliably, or calibration is the cause |
| Score >0.10 changes 7 misses / 19 extras to 2 / 101 | Five recoveries cost 82 additional extras | A useful lower operating threshold |
| Recovered fragments are often smaller relative to prediction-derived neighbours than extras | A typical full-size rule is not a justified next discriminator | Every possible appearance/context feature is useless |
| TRAIN contains 465 one-known and 136 zero-known fronts | Partial-corner examples already exist | They adequately cover each difficult appearance or independent capture condition |

The useful unknown is **coverage of discriminative appearances**, not merely the number of photographs. Repeating almost identical complete fronts need not supply the missing distinction between an identifiable partial front and a similarly bright rack, gripper or other cassette surface. This is the hypothesis to test, not a measured causal explanation.

The score also needs the right interpretation. [Generalized Focal Loss](https://papers.nips.cc/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html) combines classification with localization quality. The project already uses QFL; its native normalized pose-quality target is not simply evaluation IoU or a calibrated probability that cassette material exists. Earlier R106/R116/R120 studies investigated this mechanism. Another loss is not justified merely because an eligible proposal has a low score.

## 3. A concrete six-photo screen from existing real data

The [selection protocol and manifest](evidence/real-sample-r131/README.md) exclude all twelve previously reviewed white-box photographs, including the five already in TRAIN. The remaining 308 records are ordered by numeric filename suffix. Six fixed midpoint ranks are selected:

`floor((2*j + 1) * 308 / 12)`, for `j = 0,...,5`.

| Zero-based rank | Selected photograph |
| ---: | --- |
| 25 | `frame_0035` |
| 77 | `frame_0107` |
| 128 | `frame_0166` |
| 179 | `frame_0223` |
| 231 | `frame_0287` |
| 282 | `frame_0356` |

Selection does not use detector predictions, missed-case similarity, source corner counts or pixel inspection. Intake object totals were visible during metadata work but are not inputs to the rank formula. The protocol is frozen before selected pixels and source TXT contents are reviewed. This is systematic filename coverage, not random sampling or proof of six independent recordings.

Every selected original and source label is bound to the retained November intake and upstream commit `9a6bf2432582af517d789c94eab2ac27e03a304b`. Exact image hashes are disjoint from the current 142 TRAIN and 20 DEV originals. Exact disjointness does not establish session independence or rule out near-duplicate frames. The six are already available photographs, not new captures.

The source labels are starting proposals. Their object/visibility totals are labelled as unreviewed metadata, and are not new accepted counts. A complete-photo review must account for every identifiable front, ambiguous identity and visible corner before any training export. Dropping unresolved occupied rows would turn visible targets into unlabelled background.

The [visual screen](evidence/real-sample-r131/visual-screen.json) finds two photographs dominated by exposed-front/viewpoint context (`0035`, `0107`) and four with useful image-edge or gripper-overlap review regions (`0166`, `0223`, `0287`, `0356`). These are qualitative review opportunities, not accepted partial-object counts or an occlusion prevalence estimate. The source TXT files contain 225 unreviewed rows: 205 with two known corners, twelve with one and eight with none. Those twenty incomplete-corner source rows are not twenty newly qualified training examples. The screen does not resolve all source labels or qualify any photograph for training. Keep the original twelve holds separate from this new sample. Further sampling is not automatic: first review this fixed small batch and decide whether it supplies useful, supportable variation.

## 4. Papers that change the experiment design

### Copy-Paste: maintain the targets as well as the pixels

[Ghiasi et al., CVPR 2021](https://arxiv.org/html/2012.07177v2) report successful random object pasting in instance segmentation. Their method updates partially occluded masks and boxes and removes fully occluded objects. This supports treating augmentation as a transformation of both the image and the target. It does not validate a particular cassette composite or the current two-corner pose labels.

For visible target material S and a pasted occluder mask M, the intended box is `bbox(S minus M)`. The old bounding rectangle alone does not supply S. Its intersection with M therefore cannot decide the new target box. A covered physical corner becomes unavailable; it does not move to the occluder boundary. An identifiable remaining fragment keeps its identity even if its visible pieces disconnect.

### Context: an empirical question, not a universal realism rule

[Dvornik, Mairal and Schmid, ECCV 2018](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/NIKITA_DVORNIK_Modeling_Visual_Context_ECCV_2018_paper.php) found that appropriate placement context mattered in their object-detection setting. Ghiasi et al. obtained gains with random placement in a different setting and found similar performance without blending. These are different studies, not a controlled comparison isolating one cause.

The thesis should therefore **not claim that synthetic images must look photorealistic to be useful**. C01 remains excluded from our particular gripper treatment because its added slab and termination do not represent that chosen intervention cleanly. Its seam has not been shown experimentally to reduce recognition. A later synthetic study can test transfer from a declared occluder policy on unchanged real photographs, separately from real-image additions.

### Label review: predictions prioritize questions, not truth

[ObjectLab, Tkachenko et al., 2023](https://arxiv.org/html/2309.00832v1) distinguishes overlooked, misplaced and misclassified detection labels, and uses out-of-sample predictions to prioritize review. This is useful support for a structured review process. R131 does not implement ObjectLab, perform its cross-validation, or treat current model overlays as independent proof that an annotation is wrong. The new six-photo selection deliberately uses source order rather than current DEV successes or failures.

### Confusing examples: retain real positives in the same photograph

[Online Hard Example Mining, Shrivastava et al., CVPR 2016](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html) motivates attention to difficult examples. A manually reviewed whole-photo treatment would be an adaptation of that reasoning, not an OHEM reproduction. It must not label all current unmatched predictions as physical background: some extras may represent a real front with the wrong extent, a duplicate or an ambiguous reference. Their formal scoring category and physical explanation are different fields.

## 5. One main experiment, with two conditional follow-ups

| Hypothesis | Smallest useful treatment | Evidence that would support it | What a negative or mixed result means |
| --- | --- | --- | --- |
| **H-real: qualified real partial appearances improve discrimination** | One frozen set of completely reviewed real photographs; unchanged model/loss/inference | Fewer misses without more total extras on the same real evaluation reference; report all gained and lost identities | This particular set and budget did not give the desired joint improvement; it does not refute all data improvement |
| H-occlusion: a small labelled occluder bank transfers to real cases | A separate fixed TRAIN-only composite treatment with complete visible-front/corner labels | A benefit on unchanged real photographs, not only on synthetic stress images | Better synthetic performance alone is insufficient evidence of useful real transfer |
| H-context: identified confusing structures need better negative-context coverage | A separate reviewed TRAIN whole-photo treatment, only after their physical ownership is established | Fewer total extras with the miss count and corner tradeoff retained | Fewer extras caused simply by suppressing more true fronts is a tradeoff |

H-real is the current priority. Neither conditional treatment is bundled into it. Do not also change the score cutoff, loss, architecture, lighting, resolution or suppression rule. Existing HSV already changes brightness; a local-shadow intervention would need a separate rationale and experiment.

For H-real, first freeze the qualified image identities, complete source labels and any exclusion reasons. Then choose an explicit equal-compute exposure schedule, retaining the established initialization, zero added rotation, model/loss and final-checkpoint rule. Record actual image presentations, minibatches and optimizer-update indices. Adding images while preserving an epoch count does not by itself preserve either compute or old-image exposure. An equal-budget comparison reallocates some exposure to new material; describe that intervention honestly rather than claiming old-image exposure is unchanged.

A short native pilot must exercise every newly admitted label case and verify actual transformed targets before a full run. Exact same-image pairing requirements apply only where source identity and treatment permit them; intentional new-image content is not a pairing failure, and unrelated changes must still be detected. A new notebook becomes useful after the accepted treatment and schedule are concrete. R131 does not supply a training-ready notebook or claim native execution.

Primary reporting remains the vector `(misses, total extras)`, including duplicates. Report partial-corner and complete-corner groups, exact recovered/newly missed identities, corner availability and common-endpoint errors as secondary outcomes. A useful joint improvement lowers at least one primary count without increasing the other; otherwise retain the tradeoff explicitly. Do not introduce an arbitrary error exchange rate or revive an obsolete automatic corner-preservation veto.

## 6. Thesis contribution and stopping rule

A suitable working chapter title is **“Data and target consistency for partially visible cassette-front detection.”** It connects the visible-front target, failure-stage analysis, data qualification and a controlled intervention without requiring a new network component.

The contribution can include negative findings: the tested score relaxation trades five recoveries for 82 extras; typical-size compatibility does not isolate true fragments; a qualitative shape illustration does not automatically become a label correction; and synthetic usefulness must be measured rather than decided from appearance alone. Those findings restrict the next design choices and make a small positive or negative data experiment interpretable.

Stop broad brainstorming for now. Finish the bounded real-image review, fix one treatment and run one matched comparison when it is ready. If that treatment is mixed or null, report the result before selecting the separately motivated next hypothesis. Do not expand to a menu of architectures simply because the current seven misses remain.

All twenty DEV photographs and 106 of 142 TRAIN photographs share a confirmed source video; other origins and the six selected photographs' recording lineage remain unresolved. The initializer was selected using DEV. Current and future comparisons on this reference are development evidence, not independent-recording generalization. Keep a future new-recording evaluation separate from useful training material. The source-bound R100 manuscript remains its historical validated edition.

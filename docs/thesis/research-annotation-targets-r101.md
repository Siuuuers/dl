# R101: annotation corrections and fixed-output evaluation

1 December 2026. Companion to the missed/unmatched review PDF.

## Decision and scope

The user's orange boundary marks and purple corner marks identify corrections to the reference annotations. The useful first experiment is therefore to replay saved predictions against a separately versioned reference. It changes what the evaluation asks the existing predictions to match; it does not change what any network has learned.

The target remains `baomai-visible-front-v1`: one identifiable visible embedding-cassette front, the smallest axis-aligned rectangle enclosing its own visible material, and each actual lower-front corner only when its location is identifiable. The [operating definition](../annotation-definition.md) and [annotation policy](../annotation-policy.md) already specify this target. A receding upper plane, tray, rack, gripper, hand or neighbouring cassette does not supply the front's extrema. A rectangle can contain an occluder between genuinely visible pieces of one front, but that geometric possibility is not evidence that a particular apparent piece belongs to the same front.

The old R73 reference, historical results and R100 evidence remain frozen. The amendment is stored separately in [the R101 review directory](../../data/reviews/fronts-2026-12-01-r101/). The affected cases are development photographs already inspected during modelling, so this is a reference-sensitivity study on reused development data, not an independent generalization test.

## Human review and coordinate provenance

The marked sheet is a resized, cropped rendering of selected original-image regions. Its strokes identify intended boundaries and landmarks, but their displayed pixel coordinates are not automatically the original photograph's coordinates. Registration must use the saved panel geometry; original images are then inspected for the intended material boundary and point identity. The mark centre and stroke width have finite precision. Extra decimal places in normalized YOLO rows do not demonstrate equivalent physical accuracy.

The registered and checked transcription is:

| Original image and row | Changed fields in original-image pixels | Meaning |
| --- | --- | --- |
| `new_000010/R032` | Left box edge to x = 693 | Exclude the region to the left that the new review does not identify as this visible front. |
| `new_000010/R013` | Top box edge to y = 428; right edge to x = 755; left lower corner to (601, 459) | Correct visible extent and record the newly identified left landmark. |
| `new_000053/R002` | Right lower corner to (634, 39) | Correct the existing observed right landmark. |
| `new_000008/R034` | Top box edge to y = 453; bottom edge to y = 487 | Correct the visible vertical extent of the frame-truncated front. |

The [machine-readable review manifest](../../data/reviews/fronts-2026-12-01-r101/manifest.json) records the original and amended coordinates, source rows, image/label hashes and sensitivity fields. Four rows in three images change. Unmarked fields are retained. The marks do not authorize inferring missing hidden corners, removing difficult fronts, or relabelling all similar-looking examples automatically.

The earlier R100 interpretation of R032 as disconnected visible cassette material spanning the old wide rectangle is withdrawn. The new boundary instruction indicates a narrower visible front. Consequently, the old reference width, training-neighbour count calculated from that width, and the description of a nearby prediction as a fragment-only extent error cannot establish that physical interpretation. They remain reproducible measurements against the old reference. The [dated R100 addendum](research-failure-properties-r100.md#r101-addendum-1-december-2026) preserves this distinction.

## What the literature supports

CityPersons explicitly distinguishes a full-body, or amodal, box from a tight box enclosing visible material [1]. That distinction supports stating the cassette target clearly; it does not make a pedestrian full-body convention appropriate here. The present corrections apply the existing visible-extent target and do not introduce hidden-extent completion or segmentation.

Noise-Aware Evaluation of Object Detectors studies how uncertain box coordinates affect detector evaluation, with particular sensitivity for small objects and strict overlap criteria [2]. It motivates reporting reference sensitivity. Its alternative metric is not adopted here, and no measured cassette annotation-error distribution is available from which to calculate a statistical confidence interval.

ObjectLab uses detector predictions to prioritize suspected missing, misplaced or incorrectly classified annotations for human review [3]. This supports using missed/unmatched case sheets as a review queue. Model disagreement alone does not identify the true physical boundary, and an error-directed queue does not estimate the prevalence of annotation problems across the dataset.

The official COCO format distinguishes unlabelled, labelled-but-hidden and labelled-visible points [4]. The cassette implementation accepts only flags 0 and 2. An unavailable point stays `0 0 0`; it does not erase an identifiable front or create an ignored object. Point availability and coordinate placement therefore require separate records. The project has no per-instance ignore state, and a new visibility flag would not automatically make inferred coordinates weak supervision.

## Replay and interpretation

The comparison holds each saved prediction set, its scores, score threshold, suppression output and matching rule fixed. First reproduce its old-reference totals. Then rerun matching for each complete affected image against the amended reference. The confidence-ordered one-to-one matcher can change the ownership of neighbouring predictions after one box changes, so updating a single IoU or subtracting one error by hand is insufficient. Any pre-existing invalid output must receive the same treatment in both reference versions.

The resulting evidence is recorded in [summary.json](evidence/annotation-review-r101/summary.json), [cases.json.gz](evidence/annotation-review-r101/cases.json.gz) and [sensitivity.json](evidence/annotation-review-r101/sensitivity.json). All eight saved output sets reproduce their original R73-reference results exactly before the amendment. The replay performs zero model forwards and zero training updates.

A formerly unmatched prediction can become a match after a reference correction. That demonstrates dependence on the annotation; it is not a recovered detection caused by training. Likewise, an old score-gate diagnosis may cease to describe a case once the relevant box extent changes. Old and amended categories must be named with their reference versions.

If a corner becomes available, report the revised visible-point denominator. A new known corner does not necessarily create a complete two-corner front. Complete-pair denominators and counts should be reported explicitly, with the unchanged-availability subset retained when needed for comparison. Moving a point and changing its availability are distinct interventions.

For the coordinate sensitivity check, perturb only the amended sides or points within a stated envelope and rerun whole-image matching and endpoint scoring. The chosen envelope is visible in the evidence, along with whether each classification survives it. This is a deterministic sensitivity analysis of the annotation transcription, not a confidence interval, a new training result, or proof of human repeatability. It must not search for coordinates that make a preferred prediction cross IoU 0.5 or the five-pixel criterion.

## Completed findings

The nominal amendment preserves all 658 fronts and all 583 complete-corner fronts. R013 gains its observed left corner but its right corner remains unavailable, so the total known-corner count increases from 1223 to 1224 without changing the complete-pair denominator. The following comparison uses R73 and R101 throughout; it must not be substituted into a benchmark using another reference.

| Saved output set | Misses / duplicates / other extras, R73 | Same counts, R101 | Complete pairs within 5 px, R73 to R101 |
| --- | ---: | ---: | ---: |
| Supplied detector | 37 / 5 / 55 | 37 / 5 / 55 | 555 to 554 |
| Adapted detector | 21 / 5 / 45 | 21 / 5 / 45 | 566 to 565 |
| Adapted with reflected-corner averaging | 21 / 5 / 45 | 21 / 5 / 45 | 569 to 569 |
| Historical main QFL | 21 / 1 / 27 | 20 / 1 / 26 | 565 to 565 |
| Fresh R98 reference, one-to-one | 24 / 1 / 27 | 23 / 1 / 26 | 567 to 567 |
| Fresh R98 candidate, one-to-one | 29 / 0 / 23 | 29 / 0 / 23 | 567 to 567 |
| Fresh R98 reference, one-to-many | 20 / 0 / 42 | 21 / 0 / 43 | 567 to 566 |
| Fresh R98 candidate, one-to-many | 21 / 0 / 42 | 22 / 0 / 43 | 567 to 566 |

The detection changes all concern `new_000010/R032`. Under the amended extent, saved prediction P036 becomes its match in the historical main QFL and fresh one-to-one reference, removing one miss and one other extra from each. Conversely, both one-to-many branches lose their former P034 match, adding one miss and one other extra. The fresh one-to-one candidate still misses this front. Thus neither a single favourable count nor the former description of P036 as an undersized fragment establishes the physical correctness of a box. Both favourable and adverse consequences of the human boundary correction are retained.

The historical main QFL now matches 638/658 fronts (96.96%), including 55/75 partial fronts (73.33%) and all 583 complete-corner fronts. These are amended-reference results, not a newly trained improvement. Under R101, the fresh one-to-one candidate detects six fewer fronts than its reference and gains none; R032 is the added difference. The previously reported five-loss R73 comparison remains valid for its frozen reference.

The moved right corner of `new_000053/R002` accounts for every nominal five-pixel pair change in the table. The supplied detector, adapted single view and both one-to-many branches now exceed five pixels on that pair; their maximum corner errors are approximately 5.09, 5.14, 5.26 and 5.26 pixels respectively. The main QFL and reflected-average outputs remain within five pixels at about 4.41 and 4.38 pixels. Both fresh one-to-one outputs still miss its box. All eight ten-pixel complete-pair counts remain unchanged. These near-threshold errors make coordinate sensitivity more informative than declaring the moved point an unqualified improvement.

### Discrete coordinate sensitivity

Every amended scalar coordinate is offset by -2, 0 or +2 original-image pixels, while availability flags and unmarked fields remain fixed. All Cartesian combinations are tested within each changed image: 9 positions for image 8, 243 for image 10 and 9 for image 53. The resulting 261 image/reference positions are replayed for all eight saved output sets, giving 2088 image/model evaluations. Per-image metric extrema combine independently across images.

All detection counts and all reference/prediction match assignments remain identical across this grid. All ten-pixel pair counts also remain fixed. The five-pixel count can change by one pair: supplied 554–555, adapted 565–566, reflected-average 568–569, historical main QFL 564–565, and each one-to-many branch 566–567. Both fresh one-to-one counts remain 567 because neither detects the altered complete-corner front.

The supported conclusion is specific: the detection reclassification survives this declared discrete coordinate envelope, while the exact five-pixel success of one pair depends on its corner placement. The grid is neither an exhaustive continuous bound nor measured annotator variance. It does not justify choosing a favourable point from the envelope. The nominal reference remains the human-mark transcription; the range communicates its evaluation sensitivity.

## Corrected residuals and next review priorities

The [R101 residual profile](evidence/annotation-review-r101/residual-profile.json) does not support dismissing all remaining misses as tiny. The main QFL misses 7 of 11 partial fronts with a shorter box side at most 16 pixels, but also 13 of 64 above that cut. Even among the 59 above-cut partial fronts whose boxes do not touch the image border, 11 are missed. The fresh reference misses 22 partial fronts and 1 complete-corner front, while its candidate misses 28 partial and 1 complete-corner front. These are descriptive reference-box strata, not measured visible surface areas, physical detectability limits or evidence of a training-data shortage.

Among the main QFL's 26 other extras, 23 overlap a reference box. Of these, 21 have their greatest overlap with a partial front, and 14 of those 21 are more than 1.5 times that reference's width. Greatest overlap is an association, not verified ownership or a causal diagnosis. Prioritize original-image review of the above-cut partial misses and these wide extras, checking which visible material and neighbouring boundaries belong to each front. Use the same explicit failure stages when supported by cached evidence. The amended R034 box has not received a new historical-QFL dense-stage trace, so its former stage must not be assumed unchanged.

Include an independently selected set of unmarked matched controls with comparable size and partial visibility. The error-directed case sheet alone cannot estimate dataset-wide label-error prevalence. Record boundary ownership, truncation and corner availability separately, and keep all small fronts in the evaluation. A second reviewer should inspect original images with predictions hidden when practical. A later repeat by the same reviewer measures within-reviewer repeatability instead of inter-rater agreement.

## Next controlled experiment and thesis placement

The next training experiment becomes useful only if a specific residual hypothesis survives that review. A training-label comparison should hold photographs, initialization, architecture, training settings, budget and evaluation reference fixed. If additional coverage is needed, count independent photographs or capture sessions as well as annotated rows. The current edits do not themselves establish a data shortage, a camera cause, or a need for a new loss or architecture.

The thesis can remain concise. In Methodology, identify the reference version and link box extent and corner availability to the observable target. In Experimental Results, add a short fixed-output sensitivity comparison after the existing annotation-reference result, with explicit denominators. In Discussion, explain that correcting a reference can reclassify a miss/extra pair without improving the model. The full case ledger, mapping details, sensitivity results and review PDF belong in the reproducibility material. No Word file or main thesis source is changed by this companion note.

## References

[1] S. Zhang, R. Benenson and B. Schiele, “CityPersons: A diverse dataset for pedestrian detection,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition*, 2017, pp. 3213–3221. [Primary paper; annotation protocol on p. 4](https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhang_CityPersons_A_Diverse_CVPR_2017_paper.pdf#page=4).

[2] J. Murrugarra Llerena and C. R. Jung, “Noise-aware evaluation of object detectors,” in *Proc. IEEE/CVF Winter Conf. Applications of Computer Vision*, 2025. [Primary CVF record and open-access paper](https://openaccess.thecvf.com/content/WACV2025/html/Llerena_Noise-Aware_Evaluation_of_Object_Detectors_WACV_2025_paper.html). The CVF open-access version is pp. 9304–9313; the project's bibliography separately records publisher pagination and DOI.

[3] U. Tkachenko, A. Thyagarajan and J. Mueller, “ObjectLab: Automated diagnosis of mislabeled images in object detection data,” 2023, arXiv:2309.00832. [Author manuscript](https://arxiv.org/abs/2309.00832).

[4] COCO Consortium, “Data format: Keypoint detection,” accessed 1 December 2026. [Official format specification](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/format-data.htm).

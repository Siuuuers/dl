# R110: marked cassette amendments and unchanged-model replay

2 December 2026, Asia/Hong_Kong. **The supported reference corrections change the supplied-start primary result from 8 misses / 2 duplicates / 26 other extras to 6 / 2 / 19. No model learned or predicted anything new.** The revised reference has 663 fronts instead of 658. The supplied detector already detects all five added or restored fronts. Three object-identity questions remain open and receive no speculative change.

The [evidence index](evidence/annotation-amendments-r110/README.md) links the original marks, fixed amendment mapping, protocol, full replay, independent reviews and PDF companion. The [R110 reference](../../data/reviews/fronts-2026-12-02-r110/manifest.json) is an evaluation release; the 142 training photographs and their 3999 labels are unchanged. Keep the R100 Word manuscript and its historical reference version intact until a coherent manuscript revision is rendered.

## 1. What the user identified

The uploaded `amend.zip` contains 16 marked screenshots from the R109 atlas, spanning eight original development photographs. Purple outlines identify visible boundaries; arrows identify small visible pieces. The review must establish which physical front owns each piece before editing a box or creating an instance. A prediction can be a useful review cue without certifying its own label.

All screenshots were mapped to their exact original 1280 by 720 RGB PNGs. The root and an independent reviewer inspected the marks and native pixels without seeing scores calculated under the new coordinates. The mapping was then hashed and frozen before replay. The first screenshot marks neighbouring R003, although its atlas page focuses on R001. U07 and U08 mark the same bottom-edge cassette; they contribute one restored object, not two.

The existing target remains `baomai-visible-front-v1`: the smallest axis-aligned rectangle enclosing the identifiable front's own visible material, including its frontal rim, lip or cap. A hand, gripper, rack, neighbour or receding upper plane does not define additional frontal material. A rectangle can include occluder pixels between visible portions of the same front, but that possibility does not establish ownership. Hidden lower corners remain exactly `0 0 0`.

## 2. Supported corrections and retained questions

### Six existing boxes

Only the listed scalar coordinates change. Every existing corner, other box scalar and unmarked reference row is preserved, apart from the coupled normalized centre/size tokens needed to serialize a changed axis.

| Mark | Existing reference | Accepted change in original pixels | Physical basis |
| --- | --- | --- | --- |
| U01 | new_000008/R003 | ymax 25.67 to 16 | Full native view resolves the sloped lower boundary beyond the screenshot crop; the old box includes material below that front. R001 stays fixed. |
| U02 | new_000008/R007 | xmin 1200 to 1205 | Exclude the inter-cassette dark boundary to the left of the marked face. |
| U04 | new_000089/R048 | xmin 798 to 759; ymin 442 to 436 | Include the arrowed owned rim above the gripper and the visible body in one existing front. |
| U10 | new_000011/R060 | xmin 686 to 683; ymin 463 to 459; xmax 712 to 724 | Include the thin upper rim extending beyond the lower body. |
| U11 | new_000056/R014 | ymin 624 to 615; xmax 534 to 540 | Include the marked visible cap and its extent at the finger boundary. |
| U14 | new_000088/R043 | xmax 661.06 to 620 | Native review distinguishes the upper R042 face and separator from gripper material beside R043. |

Exact parent values and serialization differences are retained in the reference manifest. Rounded table values describe the changes; they do not imply subpixel physical certainty.

### Five added or restored instances

| Mark | New/current stable ID | Visible box [xmin, ymin, xmax, ymax] | Known lower corners |
| --- | --- | --- | --- |
| U07 and U08 | new_000008/R036 | [995, 703, 1079, 720] | Neither; frame truncation and occlusion |
| U06 | new_000008/R037 | [934, 632, 969, 669] | Neither; occluder intersections do not establish semantic corners |
| U13 | new_000086/R057 | [504, 597, 516, 620] | Left [505, 617] only |
| U15 | new_000088/R057 | [507, 594, 519, 617] | Left [508, 614] only |
| U16 | new_000089/R055 | [674, 482, 730, 496] | Neither |

The bottom-frame R036 revises an R26 ownership hold; earlier reviewed R4/R17/R23 labels had already placed it near this extent. The two rack-side R057 instances revise case-specific user exclusions recorded in R38. Those historical records did not prove that the fragments were background and did not establish a minimum-size rule. Present user identification and fresh native-pixel review support restoration. These decisions and their predecessors remain in the [bounded lineage receipt](evidence/annotation-amendments-r110/bounded-label-lineage.json).

Dedicated corner review supports the two left endpoints: the visible face's left edge turns into a short lower edge before the finger boundary. The old R37 points corroborate the location, but the restored integer coordinates were reviewed afresh. Right corners stay unknown. The initial independent review conservatively marked both endpoints unknown; its dated follow-up documents the additional evidence and preserves the initial receipt.

The resulting totals are 20 photographs, 663 fronts, 1226 known corners, 583 complete pairs and 80 partial fronts. Partial means fewer than two known reference corners; it is not a measurement of hidden area. Five added fronts comprise three with no known corner and two with one known corner. No current reference is deleted.

### Retained and unresolved marks

U05's broad R041 box is retained because the arrow identifies an owned strip above the gripper. Shrinking to the left visible body would omit that material. The following three identity questions remain explicit:

| Mark | Question | Current handling |
| --- | --- | --- |
| U03, new_000008/R033 | Does the marked upper material belong to R033 or another front? | Preserve R033; do not expand or append a guessed instance. |
| U09, new_000009/R054 | Is the narrow strip below R054 a separate cassette or its lower continuation? | Preserve R054; no clear native-pixel dividing edge was resolved. |
| U12, new_000058 | Do the dark upper and pale middle regions denote one cassette or separate fronts, and does the lower cross indicate exclusion? | Preserve existing rows; do not translate three drawn regions into three objects. |

Unresolved regions are not certified background. The current format has no evaluation or training ignore state; recording a question does not silently remove associated outputs from scoring. The PDF shows these questions with their original pixels.

## 3. What the unchanged predictions now measure

All four R104 output sets were replayed over whole photographs using the established confidence order, inclusive matching IoU 0.50 and corner availability rules. Output membership, native anchor IDs, confidence values, keypoints and suppression are unchanged. The historical adapter retains two generic one-to-one zero-area outputs as other extras; no positive-area filter is introduced into this comparison.

| Initializer and head | R102 misses / duplicates / other | R110 misses / duplicates / other | R110 matched fronts | Complete pairs within 5 / 10 px |
| --- | --- | --- | --- | --- |
| Supplied cassette, one-to-one | 8 / 2 / 26 | **6 / 2 / 19** | 657 / 663 | 573 / 582 of 583 |
| Supplied cassette, one-to-many | 4 / 5 / 33 | **4 / 4 / 29** | 659 / 663 | 569 / 582 of 583 |
| Generic pose, one-to-one | 13 / 0 / 30 | **18 / 0 / 30** | 645 / 663 | 560 / 583 of 583 |
| Generic pose, one-to-many | 11 / 2 / 43 | **15 / 2 / 42** | 648 / 663 | 569 / 582 of 583 |

Every complete front remains detected, and all four complete-pair success counts are unchanged. The supplied primary detects 74/80 partial fronts (92.5%) and 657/663 total fronts (99.10%). These are development measurements under the revised reference, not independent-test accuracy.

### Why the supplied primary improves

Two existing misses become matches: new_000011/R060 is matched by A9527, and new_000089/R048 by A17089. All five added/restored fronts are also matched. No existing reference loses detection. Thus 650 old matches + 2 newly accepted existing matches + 5 added-reference matches = 657 matches; 8 old misses - 2 = 6 misses. The unchanged 678 returned outputs now leave 21 total extras, divided into 2 duplicates and 19 other extras.

The new_000088/R043 correction changes the matched representative from broad A16998 to narrower A9195. A16998 becomes an other extra. The object remains detected, and this swap removes no output or extra by itself. The two formal duplicates remain A9195/R041 and A9861/R049 in new_000089.

This also revises one interpretation of the R109 atlas. A17089 was called a broad suppressor relative to the old R048 reference. Once the user-identified visible rim is included, that already returned box matches R048. The former R102 suppression-associated miss is no longer a miss under R110. It should not be used as an unchanged failure to motivate a new suppression remedy.

### Why the generic results worsen

The generic primary loses the existing R043 match after its visible width is corrected. It detects one of the five additions, new_000089/R055, and misses the other four. Consequently 13 old misses + 1 existing loss + 4 new misses = 18. The added match offsets the lost match, so total matches and total extras stay unchanged. Its R048 representative also changes, without losing that front.

The supplied one-to-many head detects four additions and gains R060 but misses new_000088/R057. Its miss total stays four. One old duplicate becomes an other extra, which changes the subtype without removing a box. The generic one-to-many head loses R043 and misses three additions, giving 11 + 1 + 3 = 15 misses. Its changed R048 representative also moves that partial front's known-corner error from approximately 3.58 to 6.34 pixels: it crosses the 5-pixel criterion while staying within 10 pixels. These adverse and neutral outcomes are retained, rather than selecting labels by their effect on one detector.

## 4. Thin-front sensitivity

The fixed protocol checks each of 30 amended/new box scalar coordinates at offsets -2, 0 and +2 pixels, one scalar at a time. All other labels, corners, predictions and scoring settings stay fixed. This requires 360 image matching replays across four output sets. It is a bounded sensitivity calculation, not measured annotator disagreement, a probability distribution or an exhaustive joint-error bound.

Two new narrow fronts affect supplied-primary coverage: new_000086/R057 loses its match for four separately perturbed -2-pixel edge settings, and new_000088/R057 loses its match when its right edge moves left by two pixels. Each such single-coordinate setting changes the primary result to 7 / 2 / 20. Nominal coordinates remain frozen; no favourable perturbation is selected.

The supplied one-to-many R057 in image 88 becomes matched under two single-edge settings. The generic primary changes one output from other to duplicate when the new image-89 R055 top moves upward by two pixels, without changing detection. All other inspected scalar settings preserve the relevant reference assignments and categories. The [saved sensitivity evidence](evidence/annotation-amendments-r110/sensitivity.json.gz) retains every setting, including clipped frame-edge offsets.

A simple geometric derivation explains the scale dependence. For equal-width boxes of height h shifted vertically by d < h, IoU = (h - d)/(h + d). A one-pixel displacement gives 0.60 at h = 4 but approximately 0.951 at h = 40. This idealized illustration does not diagnose a specific sensor or annotation error. Display enlargement cannot restore uncaptured detail, and box height is not physical thickness without calibration.

## 5. Training decision and next investigation

The [membership audit](evidence/annotation-amendments-r110/training-membership-audit.json) verifies that all 20 atlas originals, including the eight marked photographs, belong to the actual R104 validation directories and not its 142-image TRAIN cohort. It checks 324 returned TRAIN/VAL label copies, exact original-image hashes and empty staged TRAIN/VAL image-byte overlap. It does not establish the supplied initializer's complete prehistory or independent scenes.

These evaluation corrections cannot teach a model. R104 already completed 200 epochs and 463 updates per arm, using two different pretrained initializers with fresh optimizer/scheduler states. A fresh run is not synonymous with random initialization. Repeating the unchanged training recipe would not isolate any effect of the present corrections.

The next sequence is therefore to resolve the three physical-identity questions, retain the corrected common reference, inspect residual errors, and review actual TRAIN examples under the same target rule. The existing TRAIN questions new_000041/R009 and new_000114/R007 remain separate from this development amendment. Only a frozen TRAIN-label change justifies a labels-only learning comparison. Both old-label and new-label arms should share initializer, images, seed, order, augmentation, loss, schedule and budget. A short paired continuation can screen an amendment; a single continued candidate versus an uncontinued old model confounds labels with extra optimization.

The primary residual misses are new_000008/R001, R007 and R033; new_000011/R055; new_000053/R022; and new_000087/R048. Nineteen other extras include the unresolved image-9 and image-58 regions, so that count must not be translated into nineteen physically verified false objects. The current two duplicate pairs remain valid study targets after reference correction. Any future score or suppression intervention must retain misses, total extras, duplicate subtypes and corner outcomes together.

### Saved dense proposals for the six residual misses

A separately [frozen six-reference protocol](evidence/annotation-amendments-r110/residual-stage-protocol.json) rechecks the current R110 boxes against the saved primary dense arrays and selection traces. It includes the amended R007 extent, rather than assuming its older stage diagnosis transfers unchanged. The [result](evidence/annotation-amendments-r110/residual-stage-review.json) finds:

| Residual reference | Maximum dense box IoU | Highest score among boxes with IoU at least 0.50 | That highest-score box's IoU | Eligible boxes above score 0.25 |
| --- | --- | --- | --- | --- |
| new_000008/R001 | 0.902602 | 0.216269 | 0.639764 | 0 |
| new_000008/R007 | 0.962923 | 0.037443 | 0.741742 | 0 |
| new_000008/R033 | 0.891229 | 0.132410 | 0.624858 | 0 |
| new_000011/R055 | 0.743381 | 0.204949 | 0.552112 | 0 |
| new_000053/R022 | 0.759695 | 0.000354481 | 0.697240 | 0 |
| new_000087/R048 | 0.884868 | 0.238186 | 0.884868 | 0 |

The maximum-IoU proposal is generally different from the highest-scoring eligible proposal. All six retain eligible dense geometry, but none has an eligible box above the strict score gate of greater than 0.25. Five highest-scoring eligible proposals are in the saved top-300 pool; neither eligible image-53/R022 proposal reaches that pool. Therefore the score gate is a sufficient blocker for all six, with an additional pool exclusion for R022. No eligible native output is subsequently lost to postclip suppression in these six cases.

This is saved-stage diagnosis across four source images and their 19,320 dense anchors each. It supplies no model execution, new training cause or justification for lowering the confidence threshold. The remaining investigation concerns why these geometrically useful partial proposals receive low scores, while preserving the full output-quality trade-off. It should follow ownership resolution and use the current reference rather than the former suppression-associated R048 miss.

The [focused literature note](evidence/annotation-amendments-r110/literature-note.md) links ObjectLab's review prioritization, Ma et al.'s separate training/evaluation annotation comparisons, He et al.'s initialization limits, and CrowdHuman's explicit visible/full/ignore fields. Their findings support these distinctions; they do not supply a cassette-specific minimum size or prove that a new loss will improve this detector. Tiny identifiable fronts are retained. Removing a real TRAIN row does not create an ignore region and can expose its location to negative classification supervision.

## 6. Reproducibility and limits

The frozen replay protocol binds the attachment receipt, amendment mapping, parent labels, saved outputs and exact source snapshots before revised scoring. The nominal gate exactly reproduces all 80 R102 per-image records, 2632 reference cases and four aggregate records. The implementation independently checks every executed match/category/corner result. The recorded production work is 80 old-reference image scores, 80 revised scores and 360 sensitivity scores, completed in approximately 6.21 seconds after preparation. No model load, forward, backward, optimizer update, training-label change or prediction change occurs.

A separate reviewer verifies all 16 uploaded images, all 20 original image hashes, the six edited rows, five appended rows and 652 byte-identical remaining rows. Its standalone implementation computes exactly 80 R110 image scores once and agrees on all 2652 reference cases, assignments, duplicate owners, extra categories and corner outcomes. All 2737 saved prediction records and anchor IDs equal the original R104 return. The [independent receipt and explanation](evidence/annotation-amendments-r110/independent-replay-review.md) preserve the full checks and eight state-changing sensitivity records.

The 21-page PDF is generated from unchanged source pixels with vector overlays. All 21 rendered pages were visually inspected, and 48 lossless embedded image/crop hashes were verified. The [PDF delivery receipt](evidence/annotation-amendments-r110/pdf-delivery.json) binds the final file, generator, coverage and review records. The protocol, full outcomes and unresolved cases remain reviewable in the draft research record. The R102 and earlier references are preserved. No model is promoted and no new GPU notebook is required for this completed amendment replay.

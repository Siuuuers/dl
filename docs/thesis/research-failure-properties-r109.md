# R109: current failure pixels, geometry and reference sensitivity

2 December 2026, Asia/Hong_Kong. **Completed original-image and saved-output diagnostic; no new detector training or inference.**

The current supplied-start detector remains at **8 misses, 2 duplicate extras and 26 other extras** on the accepted R102 reference. R109 delivers a detailed visual atlas of every one of those 36 error entries, compares the missed partial fronts with detected partial fronts, and completes a fixed one-pixel reference-boundary sensitivity over all 658 fronts. The work identifies measurement and target-extent issues without claiming that a changed error category improves the detector.

The main practical finding is that neither a common darkness explanation nor a duplicate-only suppression change fits the whole evidence. The missed cases combine image-boundary truncation, gripper-adjacent visible fragments, low scores for eligible extents, and one suppression loss. Both nominal duplicate subtypes are sensitive to small hypothetical reference changes, while the corresponding extra boxes remain present. The next useful model diagnostic should compare competing extents and their scores under matched inference conditions.

Start with the [evidence index](evidence/failure-properties-r109/README.md), [appearance results](evidence/failure-properties-r109/appearance-summary.json), [boundary-sensitivity note](evidence/failure-properties-r109/sensitivity-note.md) and [primary-literature review](evidence/failure-properties-r109/literature-note.md). The separately delivered `cassette-failure-properties-r109.pdf` is a 49-page review companion, not a revision of the source-bound R100 Word manuscript.

## 1. Exact scope and delivered visual evidence

The analysis retains the same 20 development photographs, 658 R102 front references, 1224 known corners, 583 complete-corner fronts and 75 partial fronts. The current corner-availability strata are 17 zero-known, 58 one-known and 583 two-known fronts. Here, partial means fewer than two known lower corners. It is not a measured percentage of occlusion, and an unknown corner is not evidence that the front is absent.

All 20 original 1280 × 720 RGB PNGs were recovered from a verified local cache. Their encoded SHA-256 values agree with the R102 manifest, the R104 source manifest and the pinned repository LFS object IDs. Independent Pillow and OpenCV decodes are byte-identical. These are the original dataset PNGs, not sensor-raw acquisitions, and their identity establishes neither camera calibration nor capture-session independence. Recovery uses no annotated preview, old PDF raster, image enhancement or new photograph.

The atlas contains:

- A complete index, one page for each of the 8 missed references and 28 extra outputs, and stable image/R-number/native-anchor identities.
- The original unmarked crop and an identically framed annotated crop, plus a full-image locator and original pixel bounds/display scale.
- Current reference rectangles and only known reference corners, alongside clearly distinguished saved predictions, point confidences and raw candidates that were never returned.
- A separate fixed generic-start comparison. Different learned states are a comparison, not an isolated causal intervention.
- Eight detected-partial comparison pages, selected by a fixed geometry hierarchy; methods, sources and a machine-readable coverage record.

The inventory checks all 1,353 retained outputs across both starts against the saved dense float32 arrays. The PDF does not infer hidden corners, silently replace a current label with a prediction, or recycle the withdrawn R100 interpretation of image-10 R032. R032 remains the narrow current sliver. Image-10 R034 remains unresolved, and the withdrawn R036 identifier is not reassigned.

## 2. Geometric and image properties of the eight misses

The following sizes are unchanged reference-box dimensions in original image pixels. They are projected visible extents, not physical cassette dimensions. The raw candidate score and overlap concern the highest-score saved eligible candidate selected by the earlier R105 stage audit; eligibility means reference IoU at least 0.50.

| Missed reference | Width × height, px | Known corners | Observed local setting | Eligible candidate score / IoU | Fixed-reference failure stage |
| --- | ---: | ---: | --- | ---: | --- |
| `new_000008/R001` | 217.50 × 10.00 | 1 | Top-boundary strip | 0.21627 / 0.63976 | Score below 0.25 |
| `new_000008/R007` | 80.00 × 23.00 | 1 | Top and right boundaries | 0.03744 / 0.77559 | Score below 0.25 |
| `new_000008/R033` | 50.00 × 45.56 | 1 | Right-boundary fragment | 0.13241 / 0.62486 | Score below 0.25 |
| `new_000011/R055` | 31.00 × 18.00 | 1 | Beside the left gripper jaw | 0.20495 / 0.55211 | Score below 0.25 |
| `new_000011/R060` | 26.00 × 12.00 | 0 | Visible through the gripper opening | 0.07244 / 0.53969 | Score below 0.25 |
| `new_000053/R022` | 47.00 × 10.00 | 1 | Top-boundary strip | 0.00035 / 0.69724 | Score below 0.25 |
| `new_000087/R048` | 44.33 × 21.00 | 1 | Beside the right gripper jaw | 0.23819 / 0.88487 | Score below 0.25 |
| `new_000089/R048` | 46.00 × 32.00 | 1 | Between right jaw and outer rack | 0.37715 / 0.59103 | Added suppression |

Sources: the [fixed case inventory](evidence/failure-properties-r109/cases.json.gz), [all reference descriptors](evidence/failure-properties-r109/all-reference-descriptors.json.gz) and [visual-review notes](evidence/failure-properties-r109/visual-review-notes.json). The visual settings are outcome-aware assistant observations from exact pixels, not independent human physical adjudication.

Four of eight misses touch an image boundary within one original pixel, versus 7 of 67 detected partial fronts. The four remaining misses lie near the gripper. Boundary proximity is a geometric descriptor; the visual review supplies the separate observation of truncation or overlap. The 45.56-pixel-high R033 miss and the 32-pixel-high R048 miss prevent treating every failure as a tiny horizontal strip. No physical occlusion fraction is estimated.

### The current misses are not uniformly darker

The appearance protocol was written and hashed before the new feature/outcome calculations. It reuses the R78 pixel-center rectangle rule: an integer slice edge is `ceil(floating_edge - 0.5)`, clipped to the image. It computes

\[
Y' = (2126R' + 7152G' + 722B')/10000
\]

on stored 0–255 RGB channel values, with an integer numerator. This is an encoded brightness proxy. The channels are not radiometrically linearized or calibrated. Consequently, it is not a measurement of illumination, scene luminance or material reflectance. The W3C definition of sRGB relative luminance explicitly linearizes channels before applying the familiar weights; using those weights alone does not perform that conversion. See the [methodological source review](evidence/failure-properties-r109/literature-note.md).

| Reference group | Fronts | Median width, px | Median height, px | Median encoded brightness | Median absolute five-pixel ring difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Missed partial | 8 | 46.50 | 19.50 | 173.91 | 19.73 |
| Detected partial | 67 | 75.00 | 24.00 | 170.06 | 13.44 |
| Detected complete | 583 | 93.12 | 29.00 | 179.57 | 24.15 |

The reference rectangle can include occluder or background pixels. The five-pixel surrounding ring excludes the rectangle but can contain neighbouring fronts, rack, gripper and shadows. Its median difference is not pure object/background contrast. Full min/quartile/median/max values, signed differences, pixel counts and all 658 individual rows remain available.

Five photo × known-corner blocks contain both a miss and a detected partial front. Their missed-minus-detected median encoded-brightness differences are −8.50, +11.43, +7.06, +16.29 and −13.46. Three are positive and two negative. Image 53 has no detected partial control in its photograph. These comparisons do not establish a common darkness mechanism or a causal effect of brightening.

The eight illustrative controls are chosen from detected partial references by an ordered hierarchy: same photograph/corner count/border status; same photograph/corner count; same photograph/any partial; any photograph/same corner count/border status; any detected partial. Within the first nonempty pool, Euclidean log-width/log-height distance determines the nearest control, with stable ID ties. Pixel brightness, ring contrast and confidence do not choose a control.

Seven comparisons use the same photograph. Image-53 R022 uses image-9 R012 because no same-photo detected partial exists. Image-8 R034 is reused for two misses, leaving seven unique control references. The image-8 R001 comparison is particularly coarse: 217.5 × 10 pixels versus 82 × 37. These are transparent illustrations, not randomized or causal matching.

## 3. Extra boxes are not one physical failure type

All 28 primary extras have positive area. Two meet the formal duplicate criterion, and 26 are other extras. Among those 26, nine have zero overlap with every current reference. Seventeen have positive overlap: four are geometrically associated with a zero-known reference, eleven with a one-known reference and two with a complete reference. Maximum overlap is not physical ownership or native training assignment.

The visible regions include partial fronts beside gripper jaws, small pieces in the gripper opening, hand/rack boundaries, repeated ribbed surfaces and upper-frame horizontal material. These descriptions must not all be collapsed into “background.” In particular, the upper-rack A377 and A398 outputs in image 89 have no current reference overlap, but the original pixels do not establish the material's target status. They are review questions before any hard-negative mining, not adopted label changes.

Five nominal misses have an already-returned other-extra whose greatest reference overlap is that missed reference:

| Missed reference | Returned extra | Score | Reference IoU | Relevant distinction |
| --- | ---: | ---: | ---: | --- |
| `new_000008/R001` | A14760 | 0.46880 | 0.46672 | Taller returned extent; eligible lower-score candidate also exists |
| `new_000011/R060` | A9527 | 0.50987 | 0.43955 | Returned extent exceeds the small visible reference |
| `new_000011/R055` | A16999 | 0.34155 | 0.35160 | Returned width is about 2.16 times reference width |
| `new_000087/R048` | A17006 | 0.50064 | 0.42319 | Returned width is about 1.86 times reference width |
| `new_000089/R048` | A17089 | 0.49628 | 0.41975 | Retained competitor suppresses an eligible candidate |

This is a saved-output association. It shows that a region can have a confident output while the reviewed front remains missed. It does not prove that all five outputs have the same physical owner or that one new score formula will solve them. The complete prediction-region ledger preserves underwide, overwide and vertically displaced cases; the median width ratio of all positive-overlap other extras is only about 1.03, so “all extras are too wide” would also be incorrect.

The two current duplicate pairs are near gripper-covered partial fronts in image 89. Each owner has one known corner. Their duplicate/reference IoUs are 0.510924 and 0.507476, whereas mutual prediction IoUs are only 0.412061 and 0.476309. The existing suppression rule operates on the latter relation. This explains the R108 observation without lowering a suppression threshold or inventing a one-corner merge rule from two cases.

## 4. Completed one-pixel reference-boundary experiment

The fixed protocol perturbs one reference box at a time. Each of its four edges takes an offset from `{-1, 0, +1}` original pixels, giving 81 nominal points per reference. All other reference boxes, known corners, outputs, scores, suppression outcomes and matching rules stay fixed. Coordinates are clipped to the image; duplicate resulting boxes are evaluated once with the full mapping retained. The prior near-0.50 duplicate findings were known when this retrospective diagnostic was designed.

The exact nominal replay first reproduces 650 matches, 8 misses, 2 duplicates, 26 other extras and every saved identity. All 658 references then contribute 53,298 valid grid points, represented by 52,515 unique image matching replays. There are no invalid variants. Nine tiny serialized excursions beyond image bounds are preserved in the nominal check; separately clipping their zero-offset state changes no match. The production grid and nominal pass take approximately 177.23 seconds and use zero model calls.

### Duplicate category changes do not remove extra boxes

| Reference owner | Nominal duplicate | Duplicate / other-extra settings, out of 81 | Owner's original matched output |
| --- | ---: | ---: | --- |
| `new_000089/R049` | A9861 | 51 / 30 | A9863 stays matched in all 81 |
| `new_000089/R041` | A9195 | 34 / 47 | A16998 stays matched in all 81 |

In these owner-specific scenarios, both boxes remain on screen and the number of extras stays the same. Only the duplicate subtype changes. Because no prediction moves, its overlap with another prediction also remains fixed. A reference-only category change cannot make the existing NMS act and is not a removed duplicate.

### Two misses and three detected partials have coverage sensitivity

| Reference | Accepted-reference state | Matched / missed settings, out of 81 | Fixed output involved |
| --- | --- | ---: | ---: |
| `new_000008/R001` | Missed | 18 / 63 | A14760 |
| `new_000011/R060` | Missed | 8 / 73 | A9527 |
| `new_000009/R055` | Detected | 80 / 1 | A10341 |
| `new_000009/R056` | Detected | 80 / 1 | A10156 |
| `new_000011/R057` | Detected | 75 / 6 | A9676 |

The two gained matches use outputs already returned above the score gate. The experiment does not increase a weak candidate's score or reverse the fixed-reference R105 stage explanation. Instead, it allows a different fixed box to cross the reference-overlap criterion. Clipping maps R001's eighteen matching grid points to nine distinct boxes, so even the gridpoint counts are not equal-frequency distinct geometries.

The remaining six accepted-reference misses stay missed throughout their grids. All 583 complete references stay detected by the same representative. No perturbation changes another reference's representative, and no detected-to-detected representative switch occurs. Of the original 28 extras, 24 retain their category across every evaluated one-reference change; the four exceptions are the two duplicates and the two returned boxes above.

Across separate one-reference scenarios, total matches range from 649 to 651 and misses from 7 to 9. These are not simultaneous perturbations of multiple labels. The one-pixel choice is a sensitivity scale, not measured annotator uncertainty. Frequencies are not probabilities, finite-grid extrema are not continuous bounds, and no favourable variant is adopted as an annotation.

## 5. What should be improved next

**Keep the present recognition architecture and visible-front target while narrowing the mechanism question.** Hoiem's attribute/error-conditioned analysis and TIDE's decomposition support separating failure types rather than treating a single total as a diagnosis. CrowdHuman's separate visible/full boxes illustrate why visible extent and inferred full extent are different supervision contracts. None of these sources establishes a cassette-specific gain. The [literature note](evidence/failure-properties-r109/literature-note.md) explains their limits.

The useful next diagnostic is already compatible with the [R108 design](evidence/prior-methods-r108/next-diagnostic.md): compare the current eligible candidate and returned competing extent at the same checkpoint and image state, preserve actual inference/BatchNorm behavior, and separate classifier contributions from feature changes. The R109 results refine its reporting: retain all eight misses, identify the two boundary-sensitive cases without dropping them, and distinguish score-limited geometry from suppression and reference-threshold effects. Complete controls and detected partial controls must remain in the evaluation.

The specific testable hypothesis is that some visible fragments have a well-localized eligible candidate whose score is less competitive than a different-extent candidate near the same region. The five saved pairs above support asking this question. They do not yet establish which training contribution causes it. A diagnostic should measure the score/quality gap and component-gradient direction for each declared pair, including cases that contradict the hypothesis, before choosing a trained loss intervention.

Several tempting changes lack support here. R105 already showed that removing suppression changes supplied counts from 8/2/26 to 7/95/41, and fixed linear Soft-NMS did not change the outputs. R106's cross-head score sharing produced 10/1/16 and lost eligible candidates through the top-300 selection step. R108's factor-two partial weighting changed none of twelve selected gradient-direction signs and introduced complete/background trade-offs. Earlier R53/R71/R78/R81 photometric and size probes also had adverse transfers. R109 adds no reason to repeat those broad interventions without a new mechanism.

Before hard-negative training, human review should settle whether the ambiguous upper-rack surfaces and selected gripper-opening pieces belong to the visible-front class. A zero-overlap output is an evaluation fact, not a physical label. Conversely, the boundary grid is not permission to move labels toward model boxes. Any eventual trained candidate still needs the full recognition vector: misses, total extras, duplicate subset, other extras, detected partials, and all-eligible corner outcomes, with unchanged gates and reference identity.

No new GPU notebook is required for this completed round. A further training notebook is appropriate only after the bounded mechanism diagnostic selects one objective change and a fixed paired control. The current work provides the exact case list, pixels, reviewed boundaries and comparison evidence needed to make that next experiment concrete.

## 6. Verification and thesis status

The evidence preserves the frozen appearance and sensitivity protocols, exact source hashes, all rows, independent inventory/numerical checks, PDF coverage and visual page review. The independent matcher review is budgeted inside the declared matching-call cap and records its bounded helper correction. No detector checkpoint, source image, reference label or application default changes.

The R100 Word manuscript and its validation stay bound to their original edition. This research addendum and thesis entry guides record the new completed findings; a later integrated manuscript needs a coherent reference-labelled revision and another rendered-document check. The familiar twenty photographs remain development evidence, regardless of the number of diagnostic calculations performed on them.

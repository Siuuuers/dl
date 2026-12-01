# R102 directed review of proposed reference exclusions

## Recommendation

Do not delete the proposed rows as a group. Three named top-edge fragments still have visible material and contours supporting identifiable cassette fronts. The bottom band in `new_000010/R034` is less certain and should remain an explicit adjudication hold. `new_000010/R036` is not a current reference ID. The fresh-reference `A14606` location is the same bottom-edge neighbourhood as R034, not another reference row to remove.

No confirmed non-front row or duplicate reference was established in this pass. No labels were changed by this review. The decisions and exact original-image coordinates are in [inclusion-review.json](inclusion-review.json).

## Target and review procedure

The existing target is one **identifiable visible embedding-cassette front**. Its box encloses observed front material; its available lower corners must be real contour junctions. A receding upper surface, rack, hand or gripper does not become part of the target merely because its colour resembles the cassette. Conversely, small size, clipping, missing corners and low detector confidence do not by themselves make an observed front invalid. There is no automatic minimum-size rule. See the [annotation definition](../../../annotation-definition.md).

This was a directed review of the user's selected cases, not an independently blinded human annotation study. The target definition, row coordinates, case selection and historical inclusion summary were known before inspection. Original images and unenhanced nearest-neighbour crops were inspected before opening the current R101 prediction geometry. Preliminary observations were saved in [pixel-observations-before-predictions.json](pixel-observations-before-predictions.json), after which the current predictions were opened only to resolve identifiers and location. Detailed historical ledgers were checked afterwards. Previously supplied model outcomes were also part of the surrounding project context; complete blindness is not claimed.

Original frames are 1280 × 720. The JSON ledger includes original-image SHA-256 values, crop bounds and display transforms. Enlarging with nearest-neighbour sampling makes the existing pixels easier to see; it adds no boundary information. Decimal label serialization must not be read as subpixel physical accuracy.

## Case decisions

Dimensions below describe the current R101 axis-aligned reference rectangle, not a measurement of visible material area or physical cassette size.

| Requested reference | Current box size | Observable image evidence | Recommendation |
|---|---:|---|---|
| `new_000008/R001` | 217.5 × 10.0 px | A narrow light strip at the top frame edge has its own lower contour and rounded right termination above the larger front beneath. | **Keep.** It is a clipped frontal fragment. Blur limits precise border and point placement; this pass supplies no defensible coordinate edit. |
| `new_000010/R034` | 142.2 × 8.5 px | A pale band lies below the broader R029 front. A weak transition supports a separate lower strip, but the frame edge and thumb obscure its extent and make the distinction less secure. | **Unresolved; retain the existing row pending adjudication.** Both actual lower corners remain unavailable. The raw pixels do not establish background or a duplicate strongly enough to justify deletion. |
| `new_000053/R022` | 47.0 × 10.0 px | The top-edge wedge has a slanted lower contour ending at the left upright, with a separate frontal band below it. | **Keep.** The contour supports an identifiable clipped front. The left lower turn is the only currently available corner; no replacement point is proposed. |
| `new_000055/R023` | 112.0 × 11.0 px | A pale top-edge strip has a sloping lower edge against the dark rack and a visible left termination. Its material and contour are consistent with nearby cassette fronts. | **Keep.** The right corner is unavailable because the relevant extent is clipped; do not invent it. |

These judgements concern target inclusion. They do not establish exact corner accuracy, annotation repeatability, or whether the detector has enough training examples of the same appearances. The three retained fragments are difficult observations, but difficulty is not evidence that their class labels are false.

### The requested `new_000010/R036`

There are **34 reference rows** in R101 for this image. The inspected historical snapshots also provide no R036: R37 has 34 rows, R38 has 33, and R67 has 34. Therefore R036 cannot be deleted by current reference ID.

There is a plausible identifier mix-up: **prediction P036**, anchor **10648**, exists in the main-QFL and fresh-reference outputs and is associated with **reference R032**. R032 is the small visible front in the gripper gap, currently boxed at approximately `[693, 497, 727, 533]`. Its raw pixels show an identifiable light frontal patch. Its actual lower corners remain hidden, so both point slots stay unavailable. If P036 is what the user intended, the recommendation is to keep R032 under the present target definition.

This is a candidate mapping, not permission to silently reinterpret R036. The user can resolve it by confirming “P036/R032 in the gripper gap,” or by marking the intended region. The exact prediction and reference records are preserved in the JSON ledger. Source: [R101 review input](../annotation-review-r101/review-input.json.gz).

### The region of fresh-reference `new_000010/A14606`

Anchor **14606** is final prediction **P035**, with box:

`[324.9268798828125, 720, 438.47137451171875, 720]`.

It has **zero height** at the bottom image boundary. Its horizontal span lies within the span of **R034**, whose box is approximately `[316.6, 711.5, 458.7, 720]`. The broader front immediately above is **R029**, ending at y ≈ 714. R033 is a different front in the gripper gap.

Thus A14606 points to the R034 neighbourhood; it does not identify an additional annotated row. Do not count “R034” and “the A14606 region” as two separate deletions. Since a zero-area prediction cannot establish a valid box match, its handling belongs to the prediction-validity check. Removing that invalid output, if tested, must be distinguished from adjudicating whether the visible lower band is a front. Neither its existence nor its confidence establishes the physical answer. Source: [R101 review input](../annotation-review-r101/review-input.json.gz).

## Inclusion history matters

Two requested rows are among the four partial fronts restored in R67:

| Current identity | Earlier identity | R38 event | R67 event |
|---|---|---|---|
| `new_000010/R034` | R37 `new_000010/R030` | User-directed exclusion of the lower clipped strip. The ledger did not certify it as background or a duplicate. | The exact historical row was appended after a review judged the lower strip to be a distinct clipped front. |
| `new_000053/R022` | R37 `new_000053/R001` | User-directed exclusion of the top-boundary wedge. Rectangle containment with the next row was not accepted as proof of duplicate identity. | The exact historical row was appended after a review judged its lower contour and left turn to belong to a distinct clipped front. |

The other two R67 restorations are `new_000009/R055` and `new_000009/R056`, which are not among the user's present requests. R65 discussed inherited inclusion uncertainty without turning size into an automatic exclusion rule. See [R38](../../../front-review-r38.md), [R65](../../annotation-review-r65.md), [R67](../../partial-inclusion-r67.md), and the [R67 physical review](../partial-inclusion-r67/independent-physical-review.json).

The present R034 judgement is deliberately more cautious than the earlier affirmative R67 judgement. Its separate-front interpretation remains plausible; this pass does not prove that the earlier inclusion was wrong. That difference is a useful adjudication signal. A second reviewer looking at unmarked context, or a suitable neighbouring capture that establishes ownership without guessing invisible coordinates, would provide stronger evidence than a model score. The old and current interpretations should remain in the record.

## What an experiment can establish

All four requested images are in the supplied **val/development split**, as recorded in `data/manifest.json`. Removing their evaluation rows cannot change already-trained weights. Rescoring the same predictions against fewer references can reduce the miss count simply by removing difficult targets from the denominator; it can also convert previously matched predictions into extras. Such a replay measures the effect of a reference or scope change, not improved recognition or cleaner training. The original manifest's instance counts are historical and should not replace the current versioned reference counts.

The useful immediate experiment is therefore a clearly labelled **sensitivity analysis**: preserve the physical-correction reference, compare frozen predictions under each explicitly named hypothetical exclusion, keep stable IDs, and report which references and prediction categories changed. R034 and the A14606 neighbourhood must be de-duplicated, and nonexistent R036 must remain an identifier question. Do not choose the inclusion decision by whichever alternative gives the best score.

For training, the current parser has no neutral per-instance “ignore” state. Deleting a real but uncertain target while retaining its image can make that region behave as unlabelled background. A defensible change requires first resolving the physical ownership, or specifying and validating an ignore/quarantine policy for ambiguous material. The review supplies no evidence that the retained tiny fronts are training contamination, nor that all failures are caused by insufficient data. Training-set counts by clipping, occlusion and visible-front extent would be needed to test the latter claim.

## Reusable visual evidence

The crop manifest in the JSON records five physical locations: the four named current references and the R032 candidate interpretation. Each has an unmarked native crop, an unmarked nearest-neighbour enlargement, and a reference-only locator. The A14606 neighbourhood reuses the R034 crop; it is not a sixth physical case. Scratch copies are under `analysis-r102/inclusion/`. The source image path and crop bounds make the raw views reproducible without retaining an enhanced or generated surrogate.

No model was trained, no new inference was run, and no official reference row was edited as part of this inclusion judgement.

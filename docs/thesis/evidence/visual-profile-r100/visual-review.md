# R100 case-led visual review

## Scope and evidential limits

This review inspected the original RGB crops on all 5 miss sheets, all 5 unmatched-output sheets and both selected-case sheets. Eight full original photographs were also inspected to establish scene context. The exact viewed files, their hashes, source QA manifest and selected case IDs are recorded in [visual-review-receipt.json](visual-review-receipt.json). The originals were the recovered PNGs in `analysis-r100/images`, not Git LFS pointer files.

This is a qualitative review by one AI reviewer, with result labels visible. It is neither a blinded human annotation study nor an estimate of category prevalence. The miss inventory is the union selected by the rendering workflow; the unmatched sheets show the fresh reference checkpoint. Their numerical statuses must not be silently transferred to the historical main QFL checkpoint. No model was run, no annotation was changed and no occlusion percentage was estimated during this review. Saved-coordinate corroboration below comes from [cases.json.gz](cases.json.gz).

## A large labelled rectangle need not contain much visible cassette material

The most consequential example is **`new_000010/R032`**. Its 128 × 36 pixel reference rectangle spans a broad pale gripper jaw, with the clearest exposed cassette patch near the rectangle's right edge. The full photograph confirms that the foreground structure is a hand-held gripper. The rectangle's area therefore cannot be treated as the amount of visible cassette surface. This qualification also applies to the much wider **`new_000010/R014`** rectangle across the jaws and central opening.

The fresh reference output at **`new_000010`, anchor `10648`** illustrates the converse extent error: it concentrates on the exposed right patch. Its width is about 29% of R032's reference width, and its maximum reference IoU is 0.182. Thus an unmatched output can describe a visible fragment while failing the annotated enclosing rectangle. Calling all such outputs unrelated background, or assuming every extent error is excessive width, would lose useful information.

The nearby **`new_000010/R013`** is a necessary control: it too intersects the gripper region, yet it is matched by both fresh checkpoints. **R014** is matched by the fresh reference and missed by the candidate. These contrasts motivate measuring visibility and boundary evidence; they do not establish that occlusion alone explains a miss.

## Visually supported example categories

The following are examples, not exhaustive assignments or category counts.

| Observable property | Exact examples | What the photograph supports |
|---|---|---|
| Frame truncation and thin remaining strip | `new_000008/R001`; `new_000053/R022`; `new_000055/R023` | A narrow horizontal target band meets the top image boundary. R001 is 217.5 pixels wide but only 10 pixels high; area alone conceals this thinness. |
| A substantial fragment clipped at the side | `new_000008/R033`, `R034` | The cassette front continues to the right frame boundary. These are visually different from a very small isolated patch, even though the full front is unavailable. |
| Gripper-edge fragments and a central window | `new_000011/R055`–`R060`; `new_000087/R048` | Pale jaws conceal parts of adjacent fronts. Some targets remain as edge slivers; others appear through the opening between the jaws. The occluder and target have similar pale appearance, while rims and contour changes carry the separation. |
| Hand or finger occlusion | `new_000010/R030`, `R031`; `new_000056/R015` | Full originals confirm a hand in front of these lower cassette regions. For R031, unmatched anchor `18030` extends rightward into the hand. |
| Predicted extent continuing onto the gripper | `new_000009` anchors `16999`, `17079`; `new_000089` anchors `17090`, `17170`, `17158`; `new_000090` anchors `17077`, `17157` | The red output includes an exposed front and a visibly adjacent part of a gripper jaw. The direction depends on which side of the jaw exposes the front. |
| Vertical extent or row-boundary error | `new_000008` anchor `14760`; `new_000058` anchor `17004`; `new_000087` anchor `16920` | The output extends below a top strip or shifts across the nearby row/occluder boundary. A width-only diagnosis would be incomplete. |

The fresh miss **`new_000053/R002`** is another useful counterexample: its broad front and both annotated lower corners are visible. It was detected historically but is below the operating gate in both fresh checkpoints. The visual review therefore does not support a universal claim that every miss lacks enough visible target material.

## Separate cases requiring different handling

**`new_000010`, anchor `14606`** is a clipping case, not a visibility category. Its saved box has `y1 = y2 = 720`, so its height is exactly zero after clipping. This numerical fact is stronger evidence than the thin line in the review crop. It remains an other extra under the existing evaluator; a proposed nonpositive-area filter is a separately reported post-processing probe.

**`new_000090`, anchor `18398`** lies outside the cassette rack, over a blue-lit peripheral object near the bottom-right frame corner. **`new_000054`, anchor `17074`** lies mainly below the lowest labelled front, around the rack's lower support/edge. These contexts differ from a prediction that merely overextends an occluded cassette.

**`new_000089`, anchor `14838`** covers a pale horizontal band at the top frame edge with no overlapping reference. The full photograph does not resolve, under the project's precise visible-front rule, whether this band should receive a front annotation. This is a target-definition and label-completeness review item, not an established annotation error. Similarly, the lower-edge material near **`new_000008`, anchor `14528`** warrants contextual adjudication. The published labels and counts are retained.

## A focused next review

For representative failed cases and correctly detected controls, record separate descriptors for frame truncation, occluder identity, whether exposed target material is one connected patch or separated fragments, and which boundary segments can be traced confidently. Start with R032/R013/R014 in the same photograph and the small central-window controls shown on selected-02. A visibility mask or carefully defined contour annotation would support an exposed-material measure; bounding-box area cannot substitute for one.

Keep every target in the official recognition metric. Reviewers can use an explicit uncertain category and adjudicate the few ambiguous target extents before testing a new objective or architecture. A consistent instruction for enclosing disconnected visible pieces is especially important. This pass adds scene interpretation to the coordinate analysis; it does not reintroduce the already documented R78 brightness and width findings as new discoveries, infer illumination or blur causes from pixels, or establish that more training data will or will not solve a particular case.

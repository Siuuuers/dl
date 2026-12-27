# R138: complete source review and the real-data qualification limit

27 December 2026, Asia/Hong_Kong.

## Outcome

The fixed R137 sample has now received a complete first visual review: **six original photographs and all 251 source annotation rows**. The working copies retain **247 rows**, including unresolved proposals. **126 retained rows change**, four source proposals are removed, and known corner assertions change from **437 to 432**. The [ledger](evidence/real-review-r138/review-ledger.json) preserves every source identity, exact before/after text, output-row mapping, correction and hold.

Only **`frame_0127` is a complete candidate**: 43 fronts, comprising 33 with two known lower corners and ten with one. The other five whole photographs remain held for specific visible-material questions. These are assistant-reviewed working proposals, with independent assistant spot checks; they are not a blinded human annotation study, a new TRAIN assignment, or a recognition improvement. [Summary and source bindings](evidence/real-review-r138/README.md).

The user confirms that new recordings are unavailable, measurable recognition improvement is the goal, and a separate uncertain-output interface remains undecided. Continue with existing RGB photographs and the current single accepted detection set. Neither a novel architecture nor a downstream robot action policy is required to make this next data study useful.

## 1. What the six-photo review actually yielded

| Photograph | Source rows | Working rows, including holds | Changed retained rows | Disposition |
| --- | ---: | ---: | ---: | --- |
| `frame_0005` | 42 | 42 | 5 | Held: central material, corner and bottom-slot ownership |
| `frame_0127` | 43 | 43 | 12 | Complete candidate |
| `frame_0179` | 43 | 43 | 10 | Held: possible disconnected piece through the jaw slot |
| `frame_0226` | 43 | 42 | 28 | Held: possible disconnected piece through the jaw slot |
| `frame_0263` | 38 | 35 | 31 | Held: central-gap identity and bottom-clipped rim |
| `frame_0363` | 42 | 42 | 40 | Held: narrow transition and jaw-side strip |

“Changed retained rows” includes held rows whose supported fields were corrected. It does not count removed rows. A complete label file is not proof that its photograph is complete enough for training. The five held files remain usable review working copies, with their unresolved occupied regions preserved explicitly.

R137 selected these photographs before pixel review using raw incomplete-corner counts in six filename-rank strata. Its 54 raw incomplete-corner rows were opportunities to inspect. **Only ten incomplete-corner instances lie in a newly complete photograph after this review.** That is a qualification yield, not evidence that the selector outperforms random selection, that ten examples are sufficient, or that corner availability measures occlusion percentage.

No selection identity was replaced after the review outcome. The original 320-file census, source commit, review protocol and six-image selection remain unchanged. The four previously complete unused candidates described in R137 remain separate; R138 does not silently pool them into a new training release. Prior R130/R132 holds remain intact.

## 2. Supported changes and important adjudications

### Correct displaced annotations without inventing physical history

`frame_0127` contains three distinct central fronts between the jaws. The source boxes and right points are shifted downward. A first pass held their source-to-front correspondence; the full-image revisit established that no other row represents the upper front. The working copy now declares an explicit top-to-bottom mapping:

| Immutable source row | Reviewed frontal band | Box in original pixels | Observed right lower junction |
| --- | --- | --- | --- |
| 37 | Upper | `[664, 623, 697, 646]` | `(695, 640)` |
| 40 | Middle | `[664, 639, 701, 660]` | `(698, 656)` |
| 42 | Lower | `[667, 654, 705, 675]` | `(703, 671)` |

All three left corners remain unknown. Row 42's former point on brown background is replaced by its observed junction. The before/after mapping does not claim to recover the original annotator's intent or a temporal object identity. Physical completeness could be resolved from the photograph; ambiguous historical bookkeeping alone was not a reason to hold a useful image.

Other clear amendments in this photograph move rack-side lower points onto observed turns and recover the actual right extent of row 30. Every source row remains present exactly once. No front is added or removed to accomplish the mapping.

### A box may need to span a gripper

The independent check of `frame_0179` changed its initial complete-candidate judgment. A small bright patch at approximately **x616–623, y668–677** appears through the long jaw slot, beyond row 39's main exposed strip. Its material ownership is unresolved. The main-strip correction to xmax604 is therefore provisional, not a certified complete envelope.

`frame_0226` has a related question at approximately **x618–627, y675–681** for row 38. The images do not establish that these patches are gripper material, nor that they belong to the nearby cassette. The long slot's physical construction is a useful clarification to seek. Even an open slot would not by itself identify which cassette owns its visible pixels.

The same review retains supported disconnected material elsewhere. In `frame_0226`, row 33 gains an observed right lower junction near `(684,636)` on a small piece between the jaw and divider. Row 35's existing right corner near `(686,659)` remains known. Their rectangles can contain the jaw internally because owned visible pieces lie on either side. This is why a general “remove gripper overlap” or “keep only the largest white strip” rule is unsuitable.

### Distinguish clear false positives in source labels from unresolved occupied material

In `frame_0263`, source rows **34, 36 and 37** lie on the continuous gripper jaws or their seam; no separately visible cassette front is present at those source identities. The working copy removes those three proposals. Row 34's two asserted corners disappear with that row.

Rows **31 and 32** are different: pale and gray material really is visible in the central opening, but the one-versus-two-front interpretation remains unresolved. They remain held. Row 38's six-pixel lower strip overlaps row 35's rim, and an independently bounded next front is not established. It also remains held.

In `frame_0226`, source row **43** duplicates the clipped gray wall already represented by row 41. No second frontal transition is visible in its six-pixel strip, so that duplicate is removed. Rows 39, 41 and 42 retain real visible fronts while unsupported physical-corner assertions become canonical unknowns. Removing a duplicate is distinct from deleting an uncertain occupied region and treating it as background.

`frame_0363` retains two holds: row 38's narrow next-front-versus-rim transition beside the left jaw, and row 41's thin gray strip beside the right jaw. The latter does not expose a locatable physical lower-left junction, so its point becomes `0 0 0` while its provisional target identity stays held.

### Ordinary soft boundaries are estimates

Changes include both expansions and contractions. For example, `frame_0263` row 9 visibly continues beyond its original right limit; the working box includes the tip and its right point moves to the observed junction. Rows 25 and 30 move left points off the rack. Individual boxes elsewhere lose padding on a neighbouring wall or rack while retaining the front's own gray wall and molded rim.

Nominal original-pixel coordinates usually carry roughly two pixels of reviewer uncertainty. This is not measured human repeatability or subpixel accuracy. No uniform-size completion, generic shrinking factor, or universal snapping of box bottoms to keypoint heights was applied.

## 3. What this establishes about the missed and extra detections

This pass establishes **specific defects and ambiguities in proposed future supervision**. These unused source photographs did not train the current checkpoint. Their defects therefore do not explain the current detector's seven misses or its extras.

The R137 replay remains the recognition evidence: the bare R127 comparator gives **7 misses / 19 extras**, and the optional R133 rejection helper gives **7 / 18**. All seven misses have adequate dense proposal geometry somewhere in the retained detector outputs. Lowering the fixed floor exposed five recoveries together with 82 additional extras. R134–R136 added no useful improvement over the simpler helper. [Current comparison and limitations](../thesis.md#current-conclusion-and-report-scope).

The defensible hypothesis is that **additional consistently reviewed real visible fronts can improve the learned distinction between a cassette fragment and its surrounding material**. R138 prepares a small candidate for testing that hypothesis; it does not prove a data shortage, demonstrate sufficient appearance diversity, or show that more complex architecture is necessary.

The existing thesis already has a substantial empirical progression, including useful null/adverse experiments. Its sufficiency for assessment still depends on the supervisor's rubric. The remaining important scientific limitation is independent recognition evidence: all twenty DEV photographs share the user-confirmed recording with part of TRAIN, and the same development collection has been reused. The initializer also carries development-selection exposure. A single paired training seed would not estimate seed-to-seed variability. New labels, seeds, bootstrap intervals or more postprocessing trials cannot manufacture a new recording.

## 4. The next experiment, with its actual implementation boundary

The [source feasibility record](evidence/real-review-r138/training-feasibility.json) identifies reusable initialization, native cache verification, augmentation observation and sampler machinery. It also finds a consequential incompatibility: **the R127 notebook cannot accept a new-photo treatment unchanged**. Its gates require identical 142-photo arms, identical source identities, and ordinary once-per-image exposure. Appending a photograph to its YAML would change both the data and the optimization schedule.

The smallest prospective contrast uses a shared schedule of **142 image slots per virtual pass**. Control receives the existing TRAIN image in every slot. Treatment replaces one declared slot with the complete `frame_0127` working candidate, after a separate release and native pilot. Rotate the omitted old image across the 129 nonempty TRAIN photographs and preserve all thirteen empty-image exposures. Both arms otherwise keep the same initializer, seed, architecture, loss, zero-added-rotation recipe, inference and final-checkpoint rule.

For this one-photo candidate, the arithmetic is:

| Quantity per arm | Control | Proposed treatment |
| --- | ---: | ---: |
| Image slots per virtual pass | 142 | 142 |
| Virtual passes | 200 | 200 |
| Total image presentations | 28,400 | 28,400 |
| New-photo presentations | 0 | 200 |
| Existing-photo presentations | 28,400 | 28,200 |
| Minibatches, batch size four | 7,200 | 7,200 |
| Expected native optimizer updates | 463 | 463 |

This intentionally trades a small amount of old-image exposure for one new photograph; it does not preserve both total compute and every old-image presentation. New-image dose is **1/142, about 0.70%**. Every empty image retains 200 presentations. Balanced omission gives each nonempty old image 198 or 199 presentations in treatment. These are prospective arithmetic quantities, not measured training execution.

With only one newly complete view, a full result would be a narrow data-addition experiment. Before launching a long run, decide whether to use this minimal bank or explicitly authenticate and pool earlier complete candidates. Do not silently enlarge the bank after seeing DEV outcomes. The review does not justify describing either choice as a broad occlusion curriculum.

A dedicated slot-aware runner must preserve the frozen historical R113/R127 checks and define its own new contract. Use one base 142-identity order; do not sample 143 images and truncate the result. Shared slots need equal source bytes, transformations and augmented supervision. Intentional substitution slots need their declared image/label differences plus audited stochastic decisions and RNG positions.

The first GPU notebook stage should be a **disposable full native pass per arm**, explicitly consuming every new photograph and row case, checking the native cache, transformed boxes, clipping, point visibility, target retention, finite loss/gradients and actual updates. Then restart measured arms from their common initializer. Record actual timing including validation before reporting estimated per-arm and total duration for the long run. The previous two-/four-batch prefixes do not guarantee this coverage.

This workspace lacks the native training packages, and no native image loader, detector forward or optimizer update ran here. The public runner supports fresh arms and verified completed-arm restoration; the private interrupted-continuation overlay from the R128 return is not available. Do not promise that resume capability in a new notebook. R138 supplies a review packet and source-backed design, **not a validated GPU notebook**. The existing R127 notebook should not be rerun for this changed-data study.

Use a fresh matched control for the eventual comparison. Historical 7/19 or optional-helper 7/18 outputs are context, not the causal control for a new run. Keep misses and total extras as the primary vector. Report corner coverage, complete-pair denominators, common-endpoint errors and gained/lost identities as secondary tradeoffs; exact rejection-helper coordinate preservation is not a universal veto for a newly trained model.

## 5. Literature and thesis framing

[ObjectLab, Tkachenko et al. (2023)](https://arxiv.org/abs/2309.00832) addresses overlooked, misplaced and wrongly assigned detection labels and prioritizes images for correction. It supports investigating supervision while retaining a model family. R138 uses direct original-pixel review and existing parsers; it does not implement or reproduce ObjectLab's label-quality scoring.

[Cawley and Talbot (2010)](https://www.jmlr.org/papers/v11/cawley10a.html) explain how repeated model selection can overfit an evaluation criterion. This motivates a declared next contrast and retention of every result. It does not give the reused cassette DEV collection an independent-test interpretation.

The practical contribution is therefore precise: record where source labels are wrong, where the image cannot settle ownership, what qualified material is actually obtained, and what a controlled follow-up could measure. Keep the existing architecture and runtime simple while improving the evidence and supervision. The historical R100 manuscript remains its separate source-bound edition; the current thesis guides and this addendum record the new work.

## 6. Deliverables and verification

The [evidence directory](evidence/real-review-r138/README.md) contains exact source TXT, working TXT, frozen decisions, the full ledger, counts, independent audit, input receipts and training feasibility. The standalone HTML shows unchanged original JPEGs with Source and Working overlays, complete-photo context, and every row's before/after record. The editable ZIP uses the existing cassette editor in an unassigned `review` folder.

The build checks source hashes, six-image membership, complete source-row coverage, output mappings, canonical unknown points, positive in-image boxes and known-point containment. Independent reconstruction checks the serialized edits and summaries. These checks validate the recorded files and arithmetic; they do not certify physical truth or replace human repeatability evidence. Browser rendering and native folder-permission behavior are not claimed as tested. No TRAIN/DEV file, model weight, inference default or application behavior changes.

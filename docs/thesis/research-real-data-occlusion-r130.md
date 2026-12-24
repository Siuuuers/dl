# R130: existing real data and visible-occlusion supervision

24 December 2026, Asia/Hong_Kong.

## Decision

Focus the next work on **reviewed partial-front appearances**, beginning with the small existing real-image queue. Do not broaden the algorithm search or run another unchanged training pair. R129's hard-size and lower-cutoff conclusions remain in force. Synthetic gripper occlusion remains a separate hypothesis after a plausible scene and its labels are accepted.

The user confirms that the physical cassettes always share one format and size. This closes the mixed-format question, but does not make their visible image rectangles equal: perspective, truncation and occlusion remain relevant. The user also explicitly authorizes publication of the prepared work and continued repository work without repeated publication questions. R129 is published as [draft PR208](https://github.com/Siuuuers/dl/pull/208), commit `6fc6caca856e8d17b057e100197a18f953738308`; its tree exactly matches the prepared local commit.

## 1. The original repository has no newer upload, but the current cohort is not the entire available collection

The [live upstream audit](evidence/upstream-data-r130/note.md) checked all three branches of `an94-doll/embedding_vision`. All current heads are identical to the retained 7 November intake. The baomai manifest is the same Git blob, and all 320 white-box image/label hashes match intake. The two tracked videos are explicitly synthetic recording smoke tests, not newly uploaded camera footage. This does not establish that the owner has no recordings elsewhere.

Five of the 320 white-box images already occur in current TRAIN and none has an identical image hash in DEV. The other **315** have the following documented disposition:

| Unused group | Images | What it actually means |
| --- | ---: | --- |
| Annotation-complete proposal | 1 | `frame_0001`, held out of prior training to preserve that comparison's dataset |
| Reviewed whole photographs with unresolved fields | 6 | 12 held rows / 31 held fields |
| No documented complete local review | 308 | Not a finding that the photographs are unusable |

The completed proposal contains 43 fronts, with 41 two-known and two one-known corner annotations. Its qualification is agent-assisted, not independent human adjudication or a training split assignment. Adding that photograph alone gives only two additional partial examples and no zero-known example; no recognition benefit follows from its availability.

The six held proposals contain **249 provisional fronts: 203 two-known, 36 one-known and ten zero-known**. These are not accepted TRAIN counts. Resolving identity questions may change the inventory. The previous twelve-photo review was selected through intake revisits and disagreement mining, so these counts are not a random-sample prevalence estimate.

Do not mix the basket-only data, five-keypoint front/back task, or alternate annotation directories into the two-corner task without semantic review. Basket-only annotations do not establish cassette-empty negatives. Different names, hashes and exports do not establish independent recordings. The [audit JSON](evidence/upstream-data-r130/audit.json) preserves exact upstream identities and all seven unused reviewed photographs.

## 2. A bounded real-image review is now concrete

The next queue consists of all twelve previously held identities across `frame_0038`, `frame_0074`, `frame_0128`, `frame_0225`, `frame_0280` and `frame_0301`, with the complete `frame_0001` as context. The [review packet](evidence/real-review-r130/note.md) retains stable identities, current proposal coordinates and every held question. It does not clear holds or modify source labels.

A [bounded fresh visual pass](evidence/real-review-r130/boundary-rereview.json) inspected four upper-bound holds in three original photographs after the uniform-format confirmation. All four remain held: the unresolved issue is frontal-rim versus receding-upper-surface ownership, not ordinary soft-edge tolerance. Equal dimensions do not resolve that junction. No field or complete-photo status changed.

These questions concern visible material ownership and identity: a bottom-clipped possible front, gripper-obscured top boundaries, an upper rim versus a receding plane, material between jaws, and nearly hidden fragments. Uniform physical size does not identify hidden boundaries or decide whether a visible piece belongs to the cassette.

Review complete photographs. Training only the accepted rows from an otherwise occupied held image would silently treat its unresolved visible targets as background. A still-identifiable small front must be retained. Known physical corners may be labelled only when locatable; unknown coordinates stay canonical `(0,0,0)` in source labels. One object remains one identity if its visible pieces are disconnected.

This queue is a smaller and more useful next commitment than reviewing all 308 remaining images or inventing many new synthetic treatments. If it yields too little usable variety, freeze a further source sample independently of the current DEV predictions, then review it as another explicit label release.

## 3. Completed synthetic label fixture C01

R129's three previews did not newly cover a known corner. C01 closes that specific software-example gap using photographed right-prong material from authenticated TRAIN image `new_000080`, translated by (-64,-82) pixels with a fixed opaque mask. No generated material, scaling or relighting is used.

The original and full composite, isolated donor, affected targets and unannotated enlarged crops received independent second-agent visual review. Every mask-intersected source row is accounted for:

| Source row | Reviewed fixture decision |
| --- | --- |
| 8 | Keep the box and both corners: its visible extrema and known corners remain exposed despite rectangle overlap. |
| 11 | Preserve xmin/ymin/xmax, tighten nominal ymax from 384.03 to 380.0, and mark the covered right physical corner unavailable. |
| 12 | Preserve the visible box, mark the covered left physical corner unavailable, and retain the right corner. |

All **20 fronts** remain. Known corners change **38 to 36**. Eighteen source TXT lines remain byte-for-byte unchanged; only rows 11 and 12 change. Existing unknown corners and unaffected known points remain unchanged. The 380.0 bound is a nominal pixel annotation, not a subpixel physical measurement.

The [builder](../../scripts/build_occlusion_fixture_r130.py) authenticates original image and label bytes, verifies that pixels change only inside the pasted mask, checks every collateral rectangle and known corner centre, and validates the complete fixture label file. The [evidence](evidence/occlusion-fixture-r130/README.md) preserves its protocol, hashes, identity map, complete proposed labels and independent review.

**C01 is excluded from recognition training.** The full composite has an artificial rectangular termination near y537 and appears to add a slab/prong over the original gripper. A tight target crop conceals that scene-level problem. Correct labels do not make an implausible composite an accepted training example. It remains useful as a label/coverage fixture, with no recognition claim.

This illustrates why rectangle subtraction is insufficient. If visible material is S, its old box is bbox(S), and the pasted mask is M, the target is bbox(S minus M). The old rectangle does not supply S. A mask/rectangle intersection can leave the correct box unchanged, while a newly covered physical corner must still become unavailable.

## 4. How a later controlled pair should be designed

Freeze one coherent real-image/label treatment first and keep it separate from synthetic occlusion, other label amendments, loss changes and score changes. Preserve initialization, zero-added-rotation, model/loss, inference and scoring. Holding epoch count fixed does not by itself guarantee equal optimizer updates or equal image exposure. Declare the minibatch count, actual optimizer-update count and image presentations after the qualified cohort is fixed.

For a later synthetic experiment, the smallest implementation is fixed replacement of a few existing TRAIN source image/label pairs with accepted composites, retaining the same 142 logical IDs and unchanged native transform graph. It requires no arbitrary runtime mask generator. It tests that narrow fixed-bank treatment, not all possible occlusion augmentation. A probabilistic variant policy would be a different explicitly specified treatment.

The existing R127 observer can inspect both arms at zero degrees, but its 5-to-0 rotation comparator cannot be reused unchanged. A new source-difference allowlist and per-image consumed pixel hashes are needed to check untreated images within mixed batches. Equal seeds and a whole-batch pixel hash do not establish that pairing. A small generic prefix may miss every treatment case; native checks must explicitly exercise each new label-change case and record actual treatment survival through augmentation.

Unavailable source corners must be `(0,0,0)`. Native affine/flip operations can subsequently move their unused XY while visibility remains zero. Test the actual native visibility/masking semantics rather than adding a new coordinate-zeroing operation. The historical pixel-corruption hook intentionally retained covered coordinates and is not the current visible-only treatment.

The public R127 runner supports fresh arms and verified reuse of completed arms. Missing private continuation helpers do not become an implemented resume system in this follow-up. Any later notebook needs a new namespace, immutable source/bank bindings and truthful backup behaviour.

## 5. Evidence boundary and next action

This turn completes publication, upstream/provenance checks, a concrete real-review packet and a synthetic label fixture. It does not run a detector, native training loader, loss or optimizer, and it does not amend the accepted TRAIN set or current evaluation labels. The local runtime lacks the pinned Torch/Ultralytics/Albumentations stack; array and visual checks are not reported as native execution.

No new GPU notebook is needed yet. The immediate useful work is to resolve or explicitly retain the twelve real-image holds and qualify complete photographs. Once that treatment is concrete, a native pilot and one matched comparison become useful. Avoid paying for an unchanged 200-epoch run or bundling real additions with synthesis.

Useful additional TRAIN material and an independent new-recording test remain separate needs. Current DEV recording overlap and initializer-selection exposure remain unchanged. The validated R100 manuscript is preserved as its historical edition; current research updates do not silently change its numbers or Word artifact.

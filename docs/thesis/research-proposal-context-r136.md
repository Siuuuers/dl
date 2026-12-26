# R136: adding original-image context to the proposal verifier

26 December 2026, Asia/Hong_Kong.

## 1. Executed result: fewer extras with detection and corner losses

**R136 rejection and the secondary combined policy return nine misses / seventeen total extras.** Compared with R133 rejection's seven / eighteen, the new verifier removes one additional extra but also removes two correctly detected fronts. It loses two available endpoints and one previously successful five- and ten-pixel corner pair. This is a tradeoff under the fixed acceptance rule, not a strict improvement. The candidate is not promoted.

Admission abstains and returns the original R127 baseline records: seven misses / nineteen extras. All twelve measured arms, including the earlier null and adverse candidates, remain in the [complete results](evidence/proposal-context-r136/dev/results.json).

| Output policy | Matched fronts | Misses | Duplicate extras | Other extras | Total extras | Available endpoints | Pairs within 5 px | Pairs within 10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bare R127 score > 0.25 | 659 | 7 | 1 | 18 | 19 | 1,218 | 570/583 | 581/583 |
| Lower-floor control > 0.10 | 664 | 2 | 4 | 97 | 101 | 1,220 | 570/583 | 581/583 |
| Frozen R133 admission | 659 | 7 | 1 | 18 | 19 | 1,218 | 570/583 | 581/583 |
| Frozen R133 rejection | 659 | 7 | 1 | 17 | 18 | 1,218 | 570/583 | 581/583 |
| Frozen R134 admission | 659 | 7 | 1 | 18 | 19 | 1,218 | 570/583 | 581/583 |
| Frozen R134 rejection | 659 | 7 | 1 | 17 | 18 | 1,218 | 570/583 | 581/583 |
| Frozen R135 admission | 659 | 7 | 1 | 18 | 19 | 1,218 | 570/583 | 581/583 |
| Frozen R135 rejection | 659 | 7 | 1 | 18 | 19 | 1,218 | 570/583 | 581/583 |
| Frozen R135 combined | 659 | 7 | 1 | 18 | 19 | 1,218 | 570/583 | 581/583 |
| R136 admission | 659 | 7 | 1 | 18 | 19 | 1,218 | 570/583 | 581/583 |
| R136 rejection | 657 | 9 | 1 | 16 | 17 | 1,216 | 569/583 | 580/583 |
| R136 combined, secondary | 657 | 9 | 1 | 16 | 17 | 1,216 | 569/583 | 580/583 |

The rejection/combined changes relative to R133 rejection are specific:

- `new_000088/A12384` is one additional removed extra.
- Removing `new_000010/A17161` loses reference `new_000010/R014`.
- Removing `new_000055/A14734` loses reference `new_000055/R020`, both of its available endpoints, and its successful five- and ten-pixel pair.

The original baseline's extra `new_000089/A17078` remains removed, as it was under R133/R134 rejection. All 657 retained match identities and 1,216 retained endpoint errors are unchanged. All three empty DEV photographs remain empty. No new front is recovered.

The conditional median error changes from approximately 1.67059 px to 1.66929 px because the evaluated endpoint population shrinks. **No retained coordinate becomes more accurate.** Reporting that lower median alone as improved localization would hide the loss of coverage. The unconditional pair denominator remains 583 throughout.

## 2. Question and motivation

Can actual surrounding image pixels help distinguish an adequate cassette-front proposal from an inadequate overlapping crop when the original crop alone is ambiguous?

The [R134 supervision experiment](research-proposal-adequacy-r134.md) preserved R133's seven misses / eighteen extras. The [R135 RBF experiment](research-proposal-rbf-r135.md) returned seven / nineteen. R136 therefore tests one separately fixed representation change while preserving those completed outcomes. It does not search padding, descriptors or regularization around its new DEV result.

Bell et al.'s Inside-Outside Net combines information from proposed object regions with contextual features computed through spatial recurrent networks and skip pooling across convolutional layers [1]. That work motivates testing whether surroundings can be informative. R136 uses two HOG descriptors and a separate linear verifier; it does not reproduce ION's network, losses or learned feature hierarchy. The paper does not establish that this cassette experiment will improve.

A plausible mechanism is that neighboring boundaries or scene structure distinguish a poorly placed crop from a genuine small visible front. This is a hypothesis about information available to the verifier. The experiment does not infer hidden cassette extent, invent corner coordinates, use average dimensions as labels or change the visible-front annotation target.

## 3. Fixed data and one context representation

The [sealed protocol](evidence/proposal-context-r136/protocol.json) was written before R136 feature extraction, fitting, calibration and DEV scoring. Its SHA-256 is `448daad4a1e13209f88809190736132c2ad8b3aa0e47efd9408bddb99b4f5f03`.

The learning set is the exact ordered R134 selection: 4,005 proposals from the same 112 fit photographs, comprising 3,454 positives and 551 negatives. The positives retain 2,939 two-known-corner, 406 one-known-corner and 109 zero-known-corner examples. The thirty calibration photographs are unchanged. There are no new annotations, size filters or exclusions for difficult visible fragments.

Each proposal receives 3,240 float64 features in a fixed order:

1. The first 1,620 values are the unchanged R133 HOG descriptor of the original bounding box.
2. The second 1,620 values use that same extractor on one expanded box from the same clean original RGB photograph.

For original floating-point width `w` and height `h`, horizontal padding on each side is `max(8.0, 0.25*w)` pixels and vertical padding is `max(8.0, 0.25*h)` pixels. Expansion precedes clipping and rounding. Bounds are clipped to the image, minima are floored and maxima are ceiled. The original ROI must be valid before expansion; surrounding pixels cannot make a fully outside or otherwise invalid original proposal valid.

Both crops are converted to grayscale, resized to 128 × 32 with Pillow bilinear resampling, scaled to float64 in [0, 1], and described using nine HOG orientations, 8 × 8 cells, 2 × 2-cell blocks and L2-Hys normalization. The expanded descriptor includes the inside region as well as its surroundings; it is not a ring with the center removed. There is no synthetic padding, masking, enhancement or search for a preferred context region.

Before fitting, the complete ordered matrix of inside descriptors must reproduce R134's SHA-256 `51f2375513e6e96b256f8fc971680d5a3c543a0bd714f2a7f1e27856fca4fd43`. The label-array hash and every selected image/anchor/reference identity must also match the parent. These gates protect the intended representation comparison.

A new StandardScaler is fitted only to the 4,005 fit rows and all 3,240 columns. The classifier keeps R134's L2 logistic recipe: C=1, balanced classes, `lbfgs`, `random_state=133`, a 2,000-iteration limit and one fitting thread. The first 1,620 fitted means/scales happen to equal R134 exactly, as confirmed by the audit; the new scaler additionally contains context moments.

Adding context doubles the feature and coefficient count while changing the input representation and the joint regularized fit. It does not isolate surrounding pixels from every capacity or regularization consequence. R134 is the direct inside-only linear comparator. R135 remains a previously executed classifier-family experiment, not a clean control for the effect of context alone.

## 4. Calibration and the sealed execution

The frozen detector, proposal universe, native scores, suppression, original boxes and corner records are unchanged. R136 reuses the authenticated R133 export and saved R127 DEV arrays; it requires zero detector forwards or weight updates. The ordinary baseline uses score > 0.25 and the proposal pool uses score > 0.10.

The classifier converges in 104 iterations. Native and portable logits agree exactly on all 4,005 fit rows in the recorded pre-calibration comparison. The portable JSON model is 250,302 bytes. Feature extraction, one actual classifier fit and calibration take approximately 48.36 seconds in this workspace. The separate DEV image-load/hash/crop/HOG/scoring pass totals approximately 3.22 seconds across twenty photographs. These are observed workspace timings, not production latency guarantees.

Fresh logits are calibrated on the same thirty TRAIN calibration photographs, containing 528 fronts. No numerical cutoff is inherited from another model. The original calibration baseline has six misses and twelve extras.

The 74 admission thresholds and 534 rejection thresholds are recorded. Every admission threshold recovering any calibration front introduces at least fourteen new unmatched image/anchor identities, so admission abstains. Rejection selects logit < **-11.662707102691591**, removing `new_000123/A10328`, `new_000123/A14605` and `new_000128/A307`. Calibration therefore reaches six misses / nine extras without losing a previously detected front. The better calibration removal count does not transfer into a no-loss DEV benefit.

The separately declared combined policy applies the selected rejection rule, then the selected admission rule only to weak candidates with native confidence ≤ 0.25. It cannot re-add a rejected strong proposal and does not invoke the old R133 gate. One calibration check requires no lost baseline reference and no newly unmatched image/anchor; otherwise the whole combined policy returns the original baseline. Here the check passes, but admission has no selected threshold, so the combined policy is identical to rejection. It is a secondary integration check, not an additional classifier fit or threshold grid.

The model, policies and source/input identities are sealed at **15:14:31 HKT (07:14:31 UTC)** on 26 December 2026. DEV scoring starts at **15:15:00 HKT (07:15:00 UTC)**. All nine prior R135/control arms replay exactly before the three R136 arms are evaluated. The recorded first outcome is retained, including its two additional misses.

## 5. Verification and acceptance

Strict improvement is judged against R133 rejection. It requires no previously detected front lost; misses and total extras both no worse with at least one lower; no new empty-image output; no lost endpoint availability or worsened common endpoint error; no lost five- or ten-pixel successful pair; and unchanged retained output records. R136 rejection and combined fail the detection, coverage and pair-preservation requirements. Admission has an additional extra relative to the comparator.

Six focused software tests pass. One suite execution includes one 24-row synthetic logistic fit for portability checks; this is separate from the one 4,005-row study fit. The [independent numerical audit](evidence/proposal-context-r136/independent-audit.json) passes 35 checks across all twelve arms, all 608 primary calibration trials, the combined check, all 765 DEV score joins, exact lost-reference/endpoint/pair identities and source/input bindings. An independently clipped inside crop and expanded crop for held-out `frame_0383/A8244`, followed by HOG and compensated scalar linear arithmetic, reproduce the saved logit exactly.

The audit does not refit a classifier, perform a detector forward or reconstruct every fit descriptor. Full fit-matrix hashes, the selected-order gate and the native all-fit parity remain source-bound recorded evidence. The independent feature replay covers one held-out proposal with two HOG crops.

The [standalone report receipt](evidence/proposal-context-r136/delivery.json) records six byte-exact original photographs, sixteen case cards and all semantic output/reference changes. Its five lower-floor potential-recovery cards remain explicitly distinct from actual helper recoveries, of which there are none. Coordinates and JavaScript button callbacks were checked. Native browser rendering and mobile layout were not exercised.

## 6. Interpretation and limits

This result closes the specified fixed context treatment without establishing that context is generally unhelpful. It also does not establish insufficient training data as the sole cause of misses or extras. The measured failure includes a ranking/generalization problem: a threshold preserving all calibration fronts removes two correct DEV detections. A larger local feature representation has not solved the preservation requirement.

The prospective seal prevents R136 thresholds from being chosen from R136 DEV outcomes. It does not make the repeatedly inspected collection an independent test set. All twenty DEV photographs share a known video with 106 TRAIN photographs; the supplied initializer also used DEV for model selection. The thirty verifier-calibration photographs were used to train the detector. Photograph-level separation avoids fit/calibration crops of the same photograph, but does not provide independent recordings.

The scores and their sigmoid are not established correctness probabilities. A no-loss calibration observation is not a future no-loss guarantee. A fixed selector cannot recover a front absent from its proposal pool, and unknown corners remain unknown. Corner availability is not a measured occlusion percentage.

The older retained seed-46 research result remains ten misses / fifteen extras, with 570/583 five-pixel and 583/583 ten-pixel pairs. R127/R133 trade fewer misses for more extras and two fewer ten-pixel pairs. The present result does not justify calling a R127 helper universally best. Accepted labels, detector weights, application defaults and the historical source-bound R100 manuscript are not automatically changed.

## Reference

1. Bell, S., Zitnick, C. L., Bala, K., and Girshick, R. “Inside-Outside Net: Detecting Objects in Context with Skip Pooling and Recurrent Neural Networks.” CVPR, 2016. [Author-hosted paper](https://www.cs.cornell.edu/~sbell/pdf/cvpr2016-ion-bell.pdf).

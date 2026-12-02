# R110 evidence: human-marked reference amendments

**Completed saved-output replay, with three physical-identity questions retained.** The supplied-start one-to-one detector changes from R102 **8 / 2 / 26** to R110 **6 / 2 / 19** (misses / duplicates / other extras) under six supported box corrections and five added/restored instances. The detector, predictions, thresholds and training data are unchanged. R110 contains 663 fronts, 1226 known corners and 583 complete pairs. The generic primary worsens to **18 / 0 / 30**; keep that adverse result.

Read the [research synthesis](../../research-annotation-amendments-r110.md) for the physical decisions, complete comparison and training recommendation. The parent is the R109 research commit `05832d66e177dd668b7bff5a11664bab724a39d6`, with R102 still the old-reference baseline. The source-bound R100 manuscript is retained.

## Inputs and adjudication

- [Attachment manifest](attachment-manifest.json): uploaded archive hash, original filenames, dimensions and all 16 JPEG hashes. [User marks](user-marks/) preserve the supplied bytes.
- [Frozen mark mapping](mark-mapping.json): all 16 screenshot identities, six existing-row scalar changes, five appended rows, exact image hashes, physical rationale and three unresolved questions. U01 marks neighbouring R003; U07/U08 identify one physical front.
- [Initial independent visual review](annotation-review/independent-review.md) and [structured receipt](annotation-review/independent-review.json): every marked image and corresponding original-pixel crop. Separate dated addenda in [annotation-review](annotation-review/) establish R003's full lower extent and the two restored left semantic corners, preserving the initial conservative recommendations.
- [Bounded label lineage](bounded-label-lineage.json): prior bottom-edge and rack-side labels, R26 ownership hold and R38 case-specific exclusions. Restoration is explicit; old broad supplied boxes are not silently reintroduced.
- [Actual training membership audit](training-membership-audit.json) and [audit source](review-source/audit_training_membership.py): all 20 atlas images are outside the actual 142-image R104 TRAIN split. These edits are evaluation-only.

## Frozen replay and all outcomes

- [Protocol](protocol.json) and [freeze receipt](freeze.json): prepared before revised-label scores; bind inputs, source snapshots, unchanged matching, full four-output-set cohort and bounded scalar sensitivity.
- [Runner](../../../../scripts/review_annotation_amendments_r110.py), [executed source snapshots](source/) and [original-only implementation check](replay-implementation-check.json).
- [Nominal gate](nominal-verification.json): exact reproduction of all 80 saved R102 image records, 2632 reference cases, all owners/extras and four aggregate measurements before any revised scoring.
- [Summary](summary.json): both reference versions, all four output sets, existing gains/losses, new-object outcomes, representative changes, all output category transitions and work counts.
- [Full replay details](replay-details.json.gz): both complete references, unchanged predictions and anchor IDs, image scores, every reference outcome and every extra.
- [Scalar sensitivity](sensitivity.json.gz): all 90 settings across 30 amended/new box scalars, one scalar at a time, -2/0/+2 pixels, four output sets and 360 image matches. These are diagnostic settings, not probabilities or a measured uncertainty distribution.
- [New reference](../../../../data/reviews/fronts-2026-12-02-r110/manifest.json): 20 label files, exact byte hashes, six changed existing fronts, five additions and no deletions. All pre-existing IDs and unmarked row bytes are preserved.
- [Independent replay review](independent-replay-review.md), [structured receipt](independent-replay-review.json) and [standalone verification source](review-source/verify_replay_independently.py): exactly 80 independently reconstructed R110 image scores agree on all 2652 reference cases and all output categories. All 2737 saved predictions and native anchor IDs are unchanged. The review also checks all uploaded bytes, label changes and saved sensitivity records.

| Initializer / head | R102 misses / duplicates / other | R110 misses / duplicates / other | R110 matched / reference fronts |
| --- | --- | --- | --- |
| Supplied / one-to-one | 8 / 2 / 26 | 6 / 2 / 19 | 657 / 663 |
| Supplied / one-to-many | 4 / 5 / 33 | 4 / 4 / 29 | 659 / 663 |
| Generic / one-to-one | 13 / 0 / 30 | 18 / 0 / 30 | 645 / 663 |
| Generic / one-to-many | 11 / 2 / 43 | 15 / 2 / 42 | 648 / 663 |

All 583 complete fronts remain detected, and every arm/head's 5- and 10-pixel complete-pair counts are unchanged. The generic primary still includes its two historical zero-area other extras. No output filter is silently added.

## Current residual stage diagnostic

The separate [six-reference protocol](residual-stage-protocol.json), [saved-stage result](residual-stage-review.json) and [review source](review-source/review_residual_stages.py) inspect only the current supplied-primary misses. All six have eligible dense box geometry but zero eligible proposal scores above the fixed greater-than-0.25 gate. Image 53/R022 also lacks an eligible top-300 proposal. The amended image 8/R007 is recomputed against its current left edge. No eligible native output is lost to later postclip suppression in these six cases. This uses four existing dense-array records and performs no model call or threshold sweep.

## Review, physical limits and next step

The [focused literature note](literature-note.md) explains why correcting an evaluation reference, changing TRAIN labels, using an explicit ignore region and selecting an initialization are different operations. Another 200-epoch run is not justified by evaluation-only edits. No new GPU notebook is required for the completed work.

U03/R033 upper ownership, U09/R054 continuation versus new instance, and U12's visible surfaces/object count remain open. They are not automatically treated as verified background. The unchanged two duplicate pairs and current residual misses/extras are described in the synthesis and PDF. A lower formal error count under corrected labels is not newly learned model ability.

The recorded production calculation performs 80 old-reference image scores, 80 revised scores and 360 sensitivity image scores in approximately 6.21 seconds. The independent reviewer separately computes 80 revised-reference image scores once. Neither calculation performs a model load, forward, backward, optimizer update, training-label change or prediction change.

## Visual companion and delivery

The 21-page `cassette-annotation-amendments-r110.pdf` is delivered with this research review. It contains all 16 marks, unchanged original pixels, reference and prediction overlays, all four before/after results, the three open ownership questions and complete primary residual tables. The [delivery receipt](pdf-delivery.json), [coverage record](pdf-coverage.json), [structural checks](pdf-structural-qa.json), [visual review](pdf-visual-qa.json) and [validation record](delivery-validation.json) bind the delivered PDF and reviewed sources by hash. All 21 rendered pages were inspected, and 48 lossless embedded image/crop hashes were verified. The [generator](../../../../scripts/build_annotation_amendment_pdf_r110.py) and [structural checker](review-source/check_pdf_r110.py) are included for reproduction.

## Optional CPU reproduction

Use the exact R104 return directory, the published runner and a fresh output directory/reference destination. The original published reference is never overwritten. Source image recovery for the PDF uses the [R109 image receipt](../failure-properties-r109/image-recovery.json) and [recovery script](../../../../scripts/obtain_review_images_r109.py).

```bash
python -B scripts/review_annotation_amendments_r110.py freeze \
  --return-root /path/to/r104-return/return \
  --mapping docs/thesis/evidence/annotation-amendments-r110/mark-mapping.json \
  --attachment-manifest docs/thesis/evidence/annotation-amendments-r110/attachment-manifest.json \
  --output /tmp/r110-reproduction \
  --reference-output /tmp/r110-reference
```

After inspecting that new freeze receipt, execute the same command with `execute` in place of `freeze`. The nominal gate must pass before revised outcomes are calculated. The runner pins hashes and preserves pre-existing outputs. Reproduction timings depend on the CPU environment; the prior 200-epoch training cost is unrelated to this saved-output calculation.

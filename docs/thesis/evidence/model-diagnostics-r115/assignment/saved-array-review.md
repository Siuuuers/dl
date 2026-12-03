# Independent interpretation and retained-array review of R115 assignment

**Passed.** The review verifies all artifact hashes declared in the completed result, the protocol/cohort identities and recorded execution counters. It checks all 2,664 reference/role/condition rows against retained native foreground, owner and target arrays, original decoded scores, and independently computed clipped reference IoUs. Maximum IoU arithmetic difference is 4.440892098500626e-16. It also independently reconstructs the group counts and mean targets, the thirteen changed owners per checkpoint, and final-match/background associations. No native assigner, model, gradient or new treatment is executed.

The original diagnostic records 80 native and 80 independent NumPy assignment calls, exact masks/owners/eligibility, and maximum normalized-target discrepancy of 1.7881393432617188e-7. All recorded budgets agree with the frozen protocol. The retained-array review is separate from that original execution.

## Supported findings

- All 666 references receive one positive under each condition and role. The native candidate's ten misses all have positive targets above their current scores; eight of those assigned boxes meet the evaluator's overlap requirement.
- All fifteen candidate final extras are native background with target zero in both conditions. Yet 25 of 656 correct candidate final matches and 29 of 655 correct control final matches are also native background. Native background is an assignment state, not verified physical background or a safe inference filter.
- At candidate image 8/R001, the actual native positive is 238, with score 0.168233, target 0.831095 and IoU 0.764116. Both 239 and 14759 are background. Their mixed pair qualities favor the geometrically eligible 239, so this pair does not show that the quality formula ranks the extra higher. The final predicted scores do rank it higher.
- Each checkpoint has thirteen changed one-corner positive identities under the alternative; eleven belong to currently detected references and two to missed references. All thirteen replacement boxes have higher reference IoU. Zero/two-corner identities and targets are identical in this executed comparison.
- The candidate's one-corner selected-box eligibility improves 58/60→59/60, while the number of selected boxes with already recorded scores above 0.25 decreases 52/60→41/60. Neither number is a new recognition measurement. The unchanged predictions are assigned differently; the diagnostic does not update their scores, boxes or corners.
- Image53/R022 is the sole candidate crossing of the assigned-box 0.50 criterion. Its native ineligible 245 has lower mixed quality than eligible 242, but much higher confidence, so the combined alignment favors 245. CIoU-only switches assignment to 242. This is a concrete interaction of score and geometric quality, not proof of a successful new training target.

The isolated-logit derivative asks what an independent score coordinate would do under its own fixed target. Shared classifier features, other loss terms, gradient accumulation, optimizer history, normalization and actual future outputs remain unmeasured. A favorable derivative or new assignment cannot be reported as a trained improvement.

## Reproduction

```bash
python scripts/review_saved_assignment_r115.py \
  --prepared /path/to/completed/assignment/evidence \
  --evidence /path/to/recovered/R113/archive \
  --output /path/to/review
```

[review_saved_assignment_r115.py](../../../../../scripts/review_saved_assignment_r115.py) uses standard-library code and NumPy only. [saved-array-review.json](saved-array-review.json) retains hashes, arithmetic bounds, execution counters, exact changed-reference identities and final-match counts. The checker was executed from `/tmp` with explicit paths.

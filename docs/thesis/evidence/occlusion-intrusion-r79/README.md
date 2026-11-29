# Cached cross-target intrusion diagnostic

## Completed finding

The fixed repulsion-family probe does not supply a general correction for the observed opposite-side width error. It often produces a useful four-edge projection while leaving the important horizontal edge unchanged. It also produces adverse directions for other assigned boxes. No new training run or inference change is selected from this calculation.

This result concerns the **historical PR158 reviewed-label checkpoint used in R74**. It does not reconstruct assignments for the four R76/R77 checkpoints in the later intensity experiment. The current calculation uses zero model forwards, zero model-parameter backward calls and zero optimizer updates.

## Fixed inputs and ownership

The restored R74 archive is `baomai-current-assignment-r74-results.zip`, 114172522 bytes, SHA256 `25d109b853718a17c94131d66bb0254b4d2a790e7ab483a608c43c5a58aa206a`. Its [historical package validation](../current-assignment-r74/package-validation.json) binds the four members used here. The new [input manifest](input-manifest.json) records their exact identities.

The analysis contains 37543 training foreground assignments to 3784 references and 6543 development assignments to 658 references. All have positive native target weight. The image inventory includes 137 training and 20 development photographs, including empty images. These are diagnostic anchors and references, not independent captures.

The actual cached `owner_target_id` determines the attractive target and excludes that target from the nonowner set. It is never replaced by greatest evaluation overlap. Among the 81 existing case-selector records, 63 are assigned and 18 are unassigned. Three assigned selectors have an owner different from their descriptive evaluation reference. The latter identity remains recorded separately. Development-label assignments are counterfactual fixed-input diagnostics, not evidence of historical training exposure.

## What was calculated

The [protocol](protocol.json) was written before the calculation. The [standalone implementation](../../../../scripts/analyze_occlusion_intrusion_r79.py) imports no model or project scorer.

For each foreground assignment, the analysis measures predicted area outside the owner and its intersection with the union of other annotated front rectangles. Rectangle unions avoid counting overlap twice. Remaining unannotated expansion is **not** labelled gripper, rack or background. Bounding rectangles can themselves include those pixels, so this is a geometric domain check rather than a material segmentation.

The derivative probe chooses the greatest-IoU nonowner reference using the decoded box, holds that choice fixed, and differentiates a smoothed log penalty of intersection over that reference's area. The smoothing parameter is fixed at 0.5 and the diagnostic weight is the cached native `q/normalizer`. No training coefficient is selected and the term is not added to the native objective.

This is an explicit adaptation of [Repulsion Loss, Section 4](https://arxiv.org/html/1711.07752v2). The paper selects its repulsion target from a two-stage proposal before regression. This anchor-free cache supplies decoded boxes instead. No RepBox term is tested here. The paper's RepBox concerns predictions with different designated targets and excludes same-owner pairs. Neither this adapted RepGT probe nor that RepBox definition directly tests same-owner duplicate elimination.

## Opposite-side result

An overwide box has predicted width greater than 1.5 times its actual owner's width. For one-known-corner owners, the opposite side is the horizontal box edge opposite that known corner. This convention does not claim the corner lies exactly on the box edge. A positive derivative projection means that an infinitesimal gradient-descent step would reduce that edge's error. Signs use a fixed `1e-12` numerical tolerance.

| Fixed snapshot group | Anchors | Distinct owners | Corrective opposite-side signal | Adverse signal | Zero signal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training, overwide, one known corner | 455 | 99 | 117 | 2 | 336 |
| Development, overwide, one known corner | 100 | 21 | 31 | 0 | 69 |

The median per-anchor fraction of expansion area intersecting other front rectangles is 0.205 in the training row and 0.198 in the development row. These are medians of geometric fractions, not a claim about the physical contents of the remaining area.

The complete one-known-corner population also includes boxes that are not overwide by the fixed width-ratio cutoff. In that broader population, opposite-side signal is adverse for 1047 of 4465 training assignments and 133 of 545 development assignments. This prevents promoting a general repulsion term from the favourable overwide subset alone.

## Retained extras and missed-front selectors

The fixed retained-output cases separate 14 duplicates from 36 other extras. Of the other extras, 26 have native foreground owners and ten are outside the foreground-only probe's domain. Twenty-five assigned other extras have one-known-corner owners. Only six receive a corrective opposite-side signal, while nineteen receive zero. Twenty-four of the 26 assigned other extras have a positive total four-edge corrective projection. Thus a favourable overall projection can conceal inactivity at the particular edge motivating the change.

The five geometry-miss selectors preserve their identities and roles:

| Reference selector | Native foreground owner | Repulsion-family direction at the opposite horizontal edge |
| --- | --- | --- |
| new_000009/R056 | Same reference, one known corner | Zero, selected nonowner has no overlap |
| new_000011/R055 | None | Outside treatment domain |
| new_000011/R056 | Same reference, one known corner | Zero, nonzero component acts on bottom edge |
| new_000011/R057 | Same reference, one known corner | Zero, nonzero component acts on top edge |
| new_000011/R060 | Same reference, zero known corners | Opposite-known-side convention does not apply |

These selectors came from the earlier saved candidate pool. The calculation neither changes their detection outcomes nor reassigns the later checkpoints' failures to this mechanism. All case values and the separate confidence-miss selector roles remain in [case records](case-records.json).

## Edge behaviour and validation

Continuous rectangle areas use no denominator epsilon because all reference areas are verified strictly positive. Edge-only contact has zero overlap and the declared zero-gradient convention. Equal min/max edges use a symmetric half derivative and are flagged. A strictly enclosing prediction can have maximal intersection-over-ground-truth but zero edge derivative. Fifteen training records exhibit that exact geometry. Seven additional positive-loss records have tiny weighted gradients below the sign tolerance, so exact and numerical zeros are recorded separately.

The producer [validation](validation.json) checks all 44086 owner identities and boxes exactly, all 63 assigned case joins, deterministic target selection and geometric fixtures. Analytic derivatives agree with central differences for 44066 records away from nondifferentiabilities. The maximum absolute difference is `5.53839474282114e-11`. Twenty records are excluded from that numerical derivative comparison because an edge lies within `1e-3` pixels of a geometric kink. Their analytic records remain included in the analysis.

The [independent verifier](verify-independent.py) recomputes every anchor using disjoint-cell geometry and separate scalar derivatives, checks all case selectors and target/image/group aggregates, and binds the final hashes in its [passed receipt](independent-validation.json), including exact-zero versus small-weight distinctions.

The raw anchor records, per-target summaries and per-image summaries are retained in [assigned records](assigned-records.json.gz), [target records](target-records.json.gz), [per-image records](per-image.json) and [summary](summary.json). Hashes bind the inputs, protocol, script and generated outputs. Reproduce with:

```bash
python scripts/analyze_occlusion_intrusion_r79.py --archive /absolute/path/to/baomai-current-assignment-r74-results.zip
```

This is a completed mechanism diagnostic. Its local edge derivatives do not establish network-parameter updates or trained recognition quality. The evidence narrows the next choice: the general repulsion-family component does not address enough of the specific opposite-side error to justify a new training arm now.

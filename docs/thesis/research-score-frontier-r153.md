# R153 — Aggregate cutoff feasibility and a persistent scene regression

Updated 31 December 2026, Asia/Hong_Kong.

## Conclusion

The saved orientation candidate has global scalar-cutoff states that
jointly improve the all-30 miss/extra vector against both the contemporary
93/66 control and the historical R144 79/49 aggregate. No scalar cutoff in
the verified fixed policy family can remove its regression on the other
29 photographs against the contemporary 35/64 control.

This is a completed, reference-aware feasibility diagnostic. No cutoff or
model is selected. The result does not overturn [R150/R151's fixed-0.25
comparison](research-orientation-return-r151.md), which remains 93/66 to
47/117 and fails its joint-improvement criterion. It shows why that
fixed-cutoff failure must not be generalized into an unsupported statement
that every scalar operating point is worse in aggregate.

The [complete evidence](evidence/score-frontier-r153/README.md) contains the
frozen protocol, all aggregate intervals, Pareto count sets, execution
checks and independent reconstruction. [R152](research-residual-review-r152.md)
supplies the separate original-pixel interpretation of selected residuals.

![Attained miss/extra count states for all 30 photographs and the other 29.](evidence/score-frontier-r153/score-frontier-r153.png)

The figure shows a zoom of the complete attainable states. The diamonds
are the original 0.25 controls. Shaded bounds describe the named fixed
comparison; a jointly improving state must improve at least one count.

## The exact question and denominators

The [protocol](evidence/score-frontier-r153/protocol.json) was fixed after
the R151 outputs were known and before the new cutoff outcomes. It asks
about one scalar cutoff shared by all photographs for each model, over the
effective FP32 domain from zero through one. It does not search for a
cutoff to deploy, a separate threshold for each scene, or a new geometric
postprocessor.

Every state retains all 30 photographs and 910 annotated fronts. The
predeclared dominant photograph has 60 fronts, and the other 29 have 850.
Both arms use the saved primary head, original-image coordinates, each
arm's own saved native top-300 membership, strict score admission, postclip suppression
and greedy reference ownership. Invalid mapped boxes remain extras.

| Fixed primary control at 0.25 | All 30 | Dominant photograph | Other 29 |
|---|---:|---:|---:|
| Contemporary reference: misses / extras | 93 / 66 | 58 / 2 | 35 / 64 |
| Orientation candidate: misses / extras | 47 / 117 | 3 / 4 | 44 / 113 |

The historical R144 79/49 aggregate is a separate authenticated comparator,
not a rerun or an identity-level join to the contemporary reference.

## Aggregate improvement is attainable in the saved data

| Arm | Fixed all-30 comparator | Jointly improving attained states | Effective FP32 cutoff interval |
|---|---:|---:|---|
| Contemporary reference | 93 / 66 | 0 | None |
| Contemporary reference | Historical 79 / 49 | 0 | None |
| Orientation candidate | 93 / 66 | 60 | `[0.3081683814525604, 0.36866652965545654)` |
| Orientation candidate | Historical 79 / 49 | 12 | `[0.3302449584007263, 0.3436691164970398)` |

The first candidate interval contains 67–93 misses and 33–66 extras across
all 30 photographs. At those same global cutoff states, the other 29
photographs have 61–80 misses and 32–62 extras. The historical-comparator
interval contains 74–79 all-30 misses and 43–49 extras, with 66–71 misses
and 42–47 extras on the other 29.

These ranges describe points along the frontier. Their minimum misses and
minimum extras must not be combined into an unobserved result. Exact
boundary states and all subgroup counts are in
[results.json](evidence/score-frontier-r153/results.json). The full public
frontier retains 4,435 reference states and 4,328 candidate states, including
empty-output endpoints. Counts of states are not independent observations.

Intervals use strict score admission: an output equal to the cutoff is
rejected. The lower endpoint is included and the upper endpoint excluded.
The terminal empty-output interval alone includes the domain endpoint one.
The listed feasible intervals are not that terminal interval. They refer
to the effective FP32 cutoff used in native comparison; a user
decimal first rounds to FP32. Equal scores across photographs enter or
leave together. The candidate has one retained global two-output tie.

## Why one scalar cannot fix the other 29 photographs

The obstruction was declared before inspecting the new frontier. Under
the verified fixed prefix family:

\[
t\ge0.25\quad\Longrightarrow\quad
\mathrm{FN}_{29}(t)\ge44>35,
\]

\[
t\le0.25\quad\Longrightarrow\quad
\mathrm{FP}_{29}(t)\ge113>64.
\]

Increasing the cutoff cannot restore a missed reference. Decreasing it
cannot remove an already unmatched output. These two statements cover the
whole domain, and the exhaustive enumeration independently confirms zero
candidate states satisfying both bounds.

The contemporary reference does have nine states that improve its other-29
vector to 35 misses and 56–63 extras. Each loses one dominant-photo match,
leaving 94 all-30 misses, so none improves the all-30 reference vector.
This further illustrates why aggregate and subgroup findings should be
reported together without silently changing the original criterion.

The other-29 condition is a separately described robustness diagnostic,
not a retroactive promotion gate. The dominant photograph remains in the
principal evaluation. The candidate's aggregate feasibility is a valid
measurement, and its dependence on that large tilted-scene benefit is
also a valid measurement.

## Why the score-prefix reduction is valid here

The exact Ultralytics 8.4.182 native source bytes match both recorded export
receipts. Its end-to-end branch performs strict confidence filtering,
optional class filtering and maximum-count truncation. In this execution,
class filtering is disabled and the saved pool already has at most 300
rows with `max_det=300`, so truncation cannot remove an admitted row.

The existing postclip suppression processes a fixed descending-score
order with stable ties. Later lower-score records cannot change an earlier
record's survival. The reference matcher also processes this order; later
records cannot change an earlier output's ownership. Thus a higher cutoff
selects a prefix of the lower-cutoff retained outputs with unchanged
ownership. This is a property of the audited fixed pipeline, not a claim
about arbitrary NMS, rescoring, fusion or learned selectors.

The export separates valid and invalid pool rows, so their complete
interleaving is unavailable. All 92 invalid rows are finite, clipped,
nonpositive-area boxes, independently verified to have zero IoU against
every relevant box and reference. Their position cannot alter valid
suppression or matching, and they remain counted as extras. The missing
interleaving is disclosed rather than invented. At 0.25, the complete
recorded final order is reproduced exactly.

A strictly increasing transformation of these scores, with correspondingly
mapped cutoffs, preserves this attainable family if ordering, ties after
finite-precision representation, and all other rules remain fixed. Renaming
scores as calibrated probabilities therefore cannot by itself remove the
other-29 obstruction. A different ranking or different output geometry is
a different method and is outside this result.

## Verification and reproducibility

The production calculation authenticates the original archive, all 30
consumed label files and 60 primary dense arrays. It exactly verifies
21,993 saved mapped records and all 60 fixed-0.25 full snapshots, including
reference owners, final anchor order and ordered corner errors. Its
incremental prefix counts agree with the existing direct suppression and
scorer in 17,704 boundary/adjacent-FP32 checks. Focused fixtures cover
whole-score ties, invalid boxes, exact IoU boundaries and greedy ownership.

The [independent audit](evidence/score-frontier-r153/independent-audit.md)
imports neither the production analyzer nor the project scorer. It
reconstructs all 60 zero-cutoff sequences, all 60 original full snapshots,
all 8,763 aggregate interval states, all eight feasibility comparisons and
all Pareto count sets. It removes equal-score groups in ascending order,
where the production method adds them in descending order. It also runs
720 direct photo/cutoff checks at 24 targeted global cutoff values.

An initial audit-only synthetic fixture evaluated just below IoU 0.50
because of its floating-point rectangle construction. Its source and
failure record are preserved. Replacing that fixture with exactly
representable half-area rectangles resolves the audit check; no production
protocol, data result or scientific conclusion changes.

This saved-array study uses zero detector forwards, checkpoint loads,
training updates or camera-image decodes. Native package code is inspected
as bytes, not imported. No new corner-radius curve is measured; R151's
fixed-cutoff corner comparison remains separate.

## Interpretation and a bounded next hypothesis

Official [threshold documentation][threshold] distinguishes learning scores
from choosing actions and warns about fitting and tuning roles. R153 is
an empirical decision-feasibility calculation, not probability calibration.
The feasible interval was discovered with C30 references. It has no
independent validation claim, and the same data cannot turn its selection
into an independently tested improvement. [Cawley and Talbot][selection]
explain why finite-sample model selection itself can overfit.

If further training is pursued, the smallest unresolved contrast is the
frequency of the already qualified rotated views. R150 gave its reference
3,955 zero-angle presentations, while the candidate received only 1,319;
the remaining 2,636 used the two twenty-degree views. Equal source exposure
did not preserve zero-view exposure.

One prospective hypothesis is that replacing half the nonzero views with
zero views could improve other-scene discrimination while retaining the
tilted-scene gain. A nested six-slot contrast could compare
`[-20,0,+20,-20,0,+20]` with `[-20,0,0,0,0,+20]`. For the zero-based index
in the staged sorted source order and one-based epoch, both use
`phase = (epoch - 1 + source_index % 6) % 6`. The first schedule is the
existing three-slot cycle repeated twice. Both retain the 35-pass budget
and optimization recipe. The proposed counts would be
1,318/1,319/1,318 versus 659/2,637/659 across the same 3,955 presentations.
These are prospective schedule arithmetic, not a completed experiment or
an optimal ratio selected by evidence.

Both new arms would start from the same R144 initializer, and the
three-angle recipe would become the new control. Shared-angle inputs,
source order, nuisance draws, target retention and update counts would need
actual verification. The original 0.25 recognition rule, all C30 references,
identity turnover and secondary corner tradeoffs would remain fixed. Any
new subgroup preservation criterion must be declared prospectively.

This would test a mixture dose. It would not isolate increased original
exposure from reduced interpolation, spatial-position changes or rotated
enclosure approximation. [Chen, Dobriban and Lee][augmentation] motivate
the importance of approximate transformation invariance; [Kalra et al.][rotation]
motivate rotation-induced target ambiguity. Neither source establishes
that this particular ratio improves cassette recognition.

The proposed contrast is not another background-loss coefficient, partial
reweighting scheme, helper model or threshold sweep. Those ideas have
substantial prior project evidence, including adverse trades. C30 reviewed
extras must not be imported into F113 as negatives while preserving the
same exclusion claim. Related-footage reuse and the single-seed limits
would remain explicit in any later result.

No new training protocol, executable notebook or run is created by this
recommendation. Testing it requires a new paired full-resolution GPU
experiment; the current saved arrays cannot predict its outcome. The
completed thesis findings do not depend on conducting that optional study.

[threshold]: https://scikit-learn.org/stable/modules/classification_threshold.html
[selection]: https://jmlr.org/papers/v11/cawley10a.html
[augmentation]: https://jmlr.org/papers/v21/20-163.html
[rotation]: https://arxiv.org/abs/2109.13488

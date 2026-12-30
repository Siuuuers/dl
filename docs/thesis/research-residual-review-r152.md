# R152 — What the residual outputs actually depict

Updated 31 December 2026, Asia/Hong_Kong.

## Conclusion

The fixed original-pixel review supports a real discrimination problem in
the orientation candidate. Of its 82 primary zero-overlap extras, 80 are
judged to fall on non-front material and two remain unresolved. All 39
corresponding reference-arm extras are judged non-front. All 19 reference
identities lost by the candidate have visible front support; seven retain
uncertainty about their precise visible boundaries. These are assistant
review judgments, not human-certified labels or a new annotation release.

The [aggregate evidence](evidence/residual-visual-r152/results.json),
[reproduction guide](evidence/residual-visual-r152/README.md) and
[semantic review](evidence/residual-visual-r152/semantic-review.md) preserve
the complete cohort and its limitations. The separately frozen
[R153 scalar-cutoff diagnostic](research-score-frontier-r153.md) answers a
different question: whether the saved scores admit a better error vector.
Neither study changes the R150/R151 fixed-cutoff measurements.

## Why this review was necessary

[R151](research-orientation-return-r151.md) found that primary zero-overlap
extras increased from 39 to 82, all outside the dominant photograph. Zero
overlap is a geometric statement about a named reference inventory. It
cannot distinguish a room surface, a different cassette surface, a badly
placed box near a front, or an unannotated visible front.

The target remains the [identifiable visible front](../annotation-definition.md),
including its own molded frontal rim. It is not the entire cassette
silhouette. Shaded material, tiny visible pieces and fronts with unknown
corners remain eligible when their ownership is identifiable. The rack,
gripper, hand, projecting tray and receding upper or rear surfaces do not
become front material merely because their appearance is bright or
rectangular.

An axis-aligned box around separated visible portions can legitimately
contain an occluder between them. Missing corners therefore do not invalidate
a front, and a box crossing a gripper is not automatically an annotation
mistake. These distinctions matter when interpreting the 19 lost identities.

## Fixed cohort and original-pixel evidence

The [protocol](evidence/residual-visual-r152/protocol.json) was frozen before
this new pixel inspection, after the R151 numerical outcomes were known.
It selects every record in three groups:

| Review group | Records |
|---|---:|
| Contemporary reference primary zero-overlap extras | 39 |
| Orientation candidate primary zero-overlap extras | 82 |
| Primary reference identities lost by the candidate | 19 |
| Total | 140 |

These records occur in 26 original C30 photographs. The complete images,
encoded bytes, decoded RGB hashes and source-label bytes are authenticated.
The initial rendering contains 13 complete-context sheets, 18 raw-case
sheets and 18 paired sheets. Additional detail views retain the original
crop bounds and are bound separately; they do not replace the first renders.
The [input receipt](evidence/residual-visual-r152/input-receipt.json) records
the completed preparation stage, whose historical status correctly remains
review-pending. The later results record review completion.

Case order is fixed by a salted hash of the private case key. Sheets hide
model arm, confidence, outcome label and source filename. Reviewers inspect
full source context, then the raw crop, then the overlay. This reduces some
cues but does not make the exercise blind: the aggregate outcome and
selection mechanism were known, and the overlays can anchor interpretation.

The initial workload is divided into 72 and 68 records. Ten selected cases
receive an additional assistant inspection. This is targeted checking,
not two independent human annotations of the full cohort. The final
revisit of one clipped-rim case occurred after the second reviewer received
the first reviewer's uncertainty message; that timing is disclosed.

Repeated outputs from the same photograph or from different checkpoints
are retained as separate records. The 140 records do not represent 140
independent objects, scenes or recordings. No physical owner is assumed
across model-specific prediction anchors.

## Findings

### Most selected extras depict non-front material

| Primary zero-overlap group | Judged non-front | Unresolved | Identifiable-front omission category |
|---|---:|---:|---:|
| Contemporary reference | 39 | 0 | 0 |
| Orientation candidate | 80 | 2 | 0 |
| Both groups | 119 | 2 | 0 |

The visible non-front material includes floor and room surfaces, keyboard
and monitor components, ceiling fixtures, pipe or bag regions, rack
openings, and the broad upper backing assembly. One selected region falls
on a finger. Some crops also contain a valid front elsewhere; that does
not make the selected rectangle a front detection.

The rubric separates clear non-front regions from non-front regions with a
nearby visible front. Reviewers interpreted "nearby" differently: one used
the contextual crop, while the other generally required direct adjacency.
The substantive comparison therefore combines these two categories.
Their separate counts remain descriptive reviewer-dependent records and
must not support a proximity-effect claim or an agreement statistic.

Two candidate records remain unresolved. One concerns a gray patch at the
bottom of a gripper aperture. The additional reviewer judged it
rack/background; the first review did not securely establish material
ownership. That disagreement is preserved conservatively. The other
concerns a pale rim clipped at the original image boundary; neither review
establishes ownership by a distinct unannotated front. No omission is
confirmed by these judgments, and neither region is released as a training
negative.

The counts are output records. The difference between 39 and 80 reviewed
non-front records is not a count of newly created physical background
objects. This selected error cohort also cannot estimate the prevalence of
annotation errors in all 910 references or in the whole dataset.

### The lost front identities remain visually supported

| Initial primary review category | Lost identities |
|---|---:|
| Supported identifiable visible front | 12 |
| Visible front with uncertain reference boundaries | 7 |
| Reference identity not visually supported | 0 |
| Unresolved front identity | 0 |

The visible examples include front bands beside the gripper, very small
white fragments beside a thumb, and fronts clipped at the image edge.
These findings support retaining the lost identities in the fixed
recognition accounting. They do not certify every box edge or corner.

Two additional inspections used the supported category where the initial
review used the boundary-uncertain category. Both reviewers support those
front identities; the primary boundary notes remain in the record. No
uncertain boundary is converted into an invented hidden contour or corner.

In the overlays, the accepted reference-arm output and a candidate raw
diagnostic proposal are distinct. The latter is not an accepted detection.
Its presence cannot be reported as recovery of the lost reference.

## Earlier decisions are evidence with a precise scope

The private history lookup covers all 26 contexts, with 76 hash-bound
text artifacts. It separates explicit user decisions, user-assisted
amendments and assistant inferences. In particular:

- A prior upper-backing interpretation is an assistant inference. The
  user's explicit wall identification concerns another photograph.
- Earlier gripper-aperture count uncertainty was superseded by later
  review and acceptance of specifically displayed annotations. It is not
  a current blanket hold on every aperture fragment.
- A retained lower front with an unavailable right corner was already
  resolved. That missing corner is not a reason to reopen its identity.
- The user restored one particular original box in an old-series image.
  Unchanged bytes for the rest of that file do not certify every unboxed
  region, including the newly inspected clipped rim.

This lookup prevents both repeated questions about settled cases and
overextension of an old decision to a new region. The existing labels,
corner tokens and all numerical experiment results remain unchanged.

## Implications for improvement

The review does not support dismissing the candidate's regression as a
collection of obviously invalid lost references. Nor does it support
assuming that its zero-overlap extras are predominantly omitted fronts.
Most selected extra regions depict material outside the target definition.
This gives the score-ordering and supervision question a concrete visual
basis, while leaving two local ownership questions open.

It does not follow that a stronger background loss will solve the problem.
Earlier [background-weight studies](research-r95-return-r97.md) traded
fewer extras for additional misses. A fixed image mask is also not justified
by this review: the camera and rack geometry vary, and the target can be
visible near the image boundary or gripper. None of these error-selected
regions becomes fitting data automatically. C30 remains excluded from
optimization in the R150 contract.

Northcutt, Athalye and Mueller's [test-label study][labels] motivates
checking annotations rather than treating benchmark references as
infallible. Its classification datasets and human validation do not
establish that any cassette label is wrong. Here the appropriate result is
the explicit separation of supported targets, judged non-front material
and unresolved ownership, with original references preserved.

The combined R145–R153 evidence is already sufficient for a substantial
empirical thesis narrative: a concentrated failure led to a controlled
sensitivity study, a qualified training treatment, a measured tradeoff,
and a decomposition of what remains. That is a judgment about the research
narrative, not a guarantee of the supervisor's formal assessment. Another
experiment should answer one unresolved hypothesis rather than serve as a
requirement to eliminate every residual error before writing.

## Completion and next gate

R152 is complete with two unresolved records preserved. The private review
packet presents their authenticated pixels and exact selected areas. The
user can identify a separate front, a piece of an existing front, other
material, or leave ownership unresolved. No answer automatically edits a
label; any accepted amendment needs a separately versioned reference and
replay, while the original R150/R151/R153 measurements stay frozen.

There is no new detector forward, checkpoint load, training update or GPU
notebook in this completed review. The existing accepted-output interface
and five-pixel descriptive convention remain unchanged.

[labels]: https://arxiv.org/abs/2103.14749

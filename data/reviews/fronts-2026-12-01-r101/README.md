# User-marked visible-front and corner amendments

This evaluation-only reference applies four reviewed row amendments to the frozen [R73 reference](../fronts-2026-11-29-r73/README.md). It retains all 20 development photographs and all 658 instance identities. No training data or model setting changes.

The user's orange marks identify visible material boundaries and purple marks identify physical lower corners. The [mapping record](../../../docs/thesis/evidence/annotation-review-r101/mark-mapping-proposal.md) registers the marked screenshot against its original scientific figure before transferring coordinates to the 1280 by 720 photographs. Source photographs were inspected independently of the colored strokes. Integer nominal coordinates reflect mark precision; additional normalized-label decimals support serialization rather than physical accuracy.

| Image / row | Changed field |
| --- | --- |
| `new_000010/R032` | Box left edge becomes x=693 instead of x=599. |
| `new_000010/R013` | Box top becomes y=428 and right becomes x=755; left lower corner becomes `(601,459,2)`. |
| `new_000053/R002` | Right lower corner becomes `(634,39,2)`; the box is unchanged. |
| `new_000008/R034` | Box top becomes y=453 and bottom becomes y=487. |

The [manifest](manifest.json) records exact old/new coordinates, changed fields, label hashes and original image hashes. All 654 unmarked rows retain their bytes; unmarked fields in the four edited rows retain their parsed values. Image10/R014 and image8/R033, shown in the same sheet without new marks, are unchanged. Unavailable corners remain exactly `0 0 0`.

There are **17 fronts with no known corner, 58 with one and 583 with two**, giving **1224 known corners** and **583 complete pairs**. The extra known point does not create a complete pair.

The [independent audit](../../../docs/thesis/evidence/annotation-review-r101/annotation-validation.md), [saved-output replay](../../../docs/thesis/evidence/annotation-review-r101/README.md) and [research note](../../../docs/thesis/research-annotation-targets-r101.md) distinguish reference effects from model improvements. The two-pixel coordinate envelope is a deterministic sensitivity choice, not a confidence interval or a measured annotator error distribution.

R73 remains a valid historical evaluation reference. Use the name **R101** explicitly when reporting these amended-reference results; do not silently replace old scores or combine different versions' numerators and denominators.

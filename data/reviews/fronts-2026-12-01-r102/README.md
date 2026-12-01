# Visible-front development reference R102

This separately versioned reference applies three user-marked horizontal-boundary corrections to R101 on 1 December 2026. It preserves all **658 fronts on 20 development photographs, 1224 known corners and 583 complete-corner fronts**. No requested exclusion is adopted. The training labels and frozen R101/R73 references remain unchanged.

| Stable identity | Changed field, original pixels |
| --- | --- |
| `new_000010/R030` | Right edge 511 to 493 |
| `new_000011/R059` | Left edge 778 to 786 |
| `new_000056/R015` | Right edge 480 to 473 |

All other coordinates and visibility flags are retained. Only the normalized x-centre and width tokens change in those three rows. The remaining 655 rows are byte-identical to R101. The [manifest](manifest.json) records exact old/new coordinates, attachment hashes and every label/image hash. The two-pixel transfer envelope is a sensitivity choice, not measured annotator uncertainty.

The [inclusion review](../../../docs/thesis/evidence/annotation-inclusion-r102/inclusion-review.md) supports retaining the clipped fronts `new_000008/R001`, `new_000053/R022` and `new_000055/R023`. `new_000010/R034` remains unresolved in the present visual review, with its existing row retained pending adjudication. `new_000010/R036` is not a current reference identity. Fresh-reference A14606/P035 is a zero-height prediction near R034, not another reference row.

The [completed research note](../../../docs/thesis/research-inclusion-r102.md) separates the boundary-only rescore from all 16 diagnostic exclusion subsets and a positive-area output probe. These counterfactuals do not supply alternative default labels or training benefits. Always name the reference and output set when reporting results.

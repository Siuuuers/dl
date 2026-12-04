# R119 retained-array diagnostics

**Decision: reject the frozen local support gate on this development cohort.** It recovered no baseline-missed fronts and added eight final outputs, all extras under the unchanged R116 evaluator. This diagnostic package does not tune or rerun the method.

| Saved condition | Missed fronts | Duplicate extras | Other extras | Final outputs |
|---|---:|---:|---:|---:|
| baseline_025 | 10 | 0 | 15 | 671 |
| positive_area_010 | 4 | 7 | 125 | 794 |
| local_gate | 10 | 2 | 21 | 679 |

46 weak proposals passed the owner gate; unchanged NMS suppressed 38 (35 by native-high proposals and 3 by other weak proposals). Eight survived. Baseline high outputs, matched anchors, and existing extra categories remain unchanged.

## Eight added final weak outputs

Counts in the point column are current features / zero-pass / affine-pass / ambiguous / selected. A point accepted by both hypotheses can occur in both pass counts; selected counts exclude ambiguity. The previous owner is a saved baseline final prediction, without recursive history.

| Current output | Saved R116 category | Score | Points | Qualifying previous owner | Previous owner's baseline evaluation | Figure |
|---|---|---:|---|---|---|---|
| 88/A9208 | duplicate extra | 0.142690 | 33/5/3/0/7 | 87/A17005 | other unmatched extra | [pixels](figures/extra-88-A9208.png) |
| 89/A9194 | other extra | 0.139235 | 8/1/3/1/2 | 88/A16838 | new_000088/R041 | [pixels](figures/extra-89-A9194.png) |
| 89/A9528 | other extra | 0.133739 | 40/1/4/0/5 | 88/A17003 | new_000088/R047 | [pixels](figures/extra-89-A9528.png) |
| 89/A9542 | duplicate extra | 0.242755 | 27/1/8/0/9 | 88/A16849 | new_000088/R049 | [pixels](figures/extra-89-A9542.png) |
| 89/A9848 | other extra | 0.177595 | 27/1/6/0/7 | 88/A17003 | new_000088/R047 | [pixels](figures/extra-89-A9848.png) |
| 90/A9688 | other extra | 0.126607 | 17/7/1/0/8 | 89/A10007 | new_000089/R055 | [pixels](figures/extra-90-A9688.png) |
| 90/A10168 | other extra | 0.145053 | 12/10/0/0/10 | 89/A10007 | new_000089/R055 | [pixels](figures/extra-90-A10168.png) |
| 90/A17237 | other extra | 0.104653 | 31/1/3/0/4 | 89/A16998 | new_000089/R041 | [pixels](figures/extra-90-A17237.png) |

Two pairs of added outputs share a previous owner: 89/A9528 and 89/A9848 both use 88/A17003; 90/A9688 and 90/A10168 both use 89/A10007. The unique-owner rule applies separately to each current proposal and does not impose exclusivity across proposals. This is descriptive evidence, not an invitation to tune an additional gate on these outcomes.

88/A9208 is a new duplicate whose qualifying owner, 87/A17005, was itself an 'other' unmatched extra under baseline evaluation. The other five distinct previous owners are baseline matches. A matched previous box also does not certify a correct current box or a physical identity.

## All ten baseline misses

The useful proposal is the already saved R118 `best_eligible_anchor`, so this report does not choose a new proposal after seeing R119 support. The report retains the reference, exact score, geometry, feature status, both hypothesis arrays, owner details, and all three saved condition decisions. A below-cutoff proposal was not assessed by the support experiment.

| Missed reference | Useful anchor | Score | Current feature status / count | Zero / affine / ambiguous / selected | Local-gate barrier |
|---|---|---:|---|---|---|
| new_000008/R001 | A239 | 0.355513 | selected / 33 | 2/0/0/2 | High native candidate is preserved before NMS; a higher score suppresses it |
| new_000008/R007 | A14877 | 0.160821 | selected / 40 | 0/0/0/0 | No individually accepted unambiguous point; no qualifying previous owner |
| new_000008/R033 | A16959 | 0.130620 | selected / 40 | 0/0/0/0 | No individually accepted unambiguous point; no qualifying previous owner |
| new_000011/R055 | A9038 | 0.228198 | selected / 6 | 0/0/0/0 | No individually accepted unambiguous point; no qualifying previous owner |
| new_000053/R022 | A242 | 0.001968 | not assessed | — | Useful candidate is below the fixed >0.10 input cutoff; support was not assessed |
| new_000058/R019 | A9207 | 0.102059 | selected / 15 | 4/3/0/4 | Some points accepted, but no previous owner passes the two-point separation rule |
| new_000058/R020 | A9687 | 0.168612 | selected / 8 | 0/0/0/0 | No individually accepted unambiguous point; no qualifying previous owner |
| new_000086/R057 | A12383 | 0.232288 | guarded_interior_empty / 0 | 0/0/0/0 | Previous numeric frame unavailable; retain the separate feature-status constraint |
| new_000087/R048 | A9209 | 0.214088 | selected / 11 | 0/2/0/2 | Some points accepted, but no previous owner passes the two-point separation rule |
| new_000088/R057 | none eligible | — | not assessed | — | No eligible useful current candidate in the audited dense outputs |

For 86/R057, both constraints remain visible: the previous numeric frame is unavailable and the current guarded interior contains no admissible feature center. Neither is proof of physical absence.

## Named current-frame competitors

### new_000008/R001

[Competition overview](figures/competition-8-R001.png)

| Anchor | Current score | Target IoU | Features / selected | Local gate | Broad >0.10 | Support detail |
|---|---:|---:|---|---|---|---|
| A14759 | 0.413813 | 0.468026 | 40 / 2 | retained | retained | [pixels](figures/competitor-8-R001-A14759.png) |
| A239 | 0.355513 | 0.545346 | 33 / 2 | suppressed by A14759 | suppressed by A14759 | [pixels](figures/competitor-8-R001-A239.png) |
| A238 | 0.168233 | 0.764116 | 16 / 1 | not admitted | suppressed by A14759 | [pixels](figures/competitor-8-R001-A238.png) |

### new_000058/R020

[Competition overview](figures/competition-58-R020.png)

| Anchor | Current score | Target IoU | Features / selected | Local gate | Broad >0.10 | Support detail |
|---|---:|---:|---|---|---|---|
| A9527 | 0.238139 | 0.455617 | 11 / 0 | not admitted | retained | [pixels](figures/competitor-58-R020-A9527.png) |
| A9687 | 0.168612 | 0.512783 | 8 / 0 | not admitted | suppressed by A9527 | [pixels](figures/competitor-58-R020-A9687.png) |

Image 8's A14759 and A239 retain exactly the same two accepted zero-initialization correspondences. A238 retains one of them. None has a qualifying previous owner. These shared texture correspondences do not distinguish the geometrically useful current box from the higher-score competitor. A239 is already above 0.25 and survives admission by design, then is suppressed by A14759. Lowering the cutoff also admits A238, which the same competitor suppresses.

For Image 58/R020, neither A9687 nor A9527 has any accepted point. The local gate admits neither. The broader >0.10 replay admits both, and A9527 suppresses the useful A9687. It would be incorrect to attribute A9687's R119 local-gate rejection to NMS: it never reaches that NMS input.

## Reading the figures

Each support panel has current and previous annotated crops plus identical clean original-pixel crops. All image display uses an explicit 2× nearest-neighbor scale; no interpolation, denoising, synthesis, or photometric change is applied. Red outlines mark current proposals, yellow outlines qualifying previous prediction owners, blue outlines intersecting R116 references, and magenta outlines a named reference in the competitor cases. Teal/orange points use zero/affine initialization. Magenta crosses are ambiguous source points, small gray marks are rejected source points, and yellow point rings identify accepted correspondences contained in the qualifying previous owner. Numbers are candidate-local texture-point indices, not pose corners. Crop bounds and any omitted point indices are retained in the figure manifest.

Saved 'duplicate' and 'other' categories come from the unchanged evaluator. 'Other' does not by itself establish that the original pixels contain no physical cassette. Boxes and point correspondences do not independently verify physical identity, a rigid motion regime, or a common surface.

## Reproducibility

`case-report.json` contains all named candidate records, all their retained point arrays including failed hypotheses, prior-owner details, saved suppression records, post-hoc target overlaps, and saved evaluator categories. JSON uses null for nonfinite array values; the original NPZ retains the original NaNs. `review.html` is a self-contained local index of the PNG files. `receipt.json` binds this script, consumed files, image/label hashes, rendering dependencies, and new output hashes. The original R119 receipt and every file it covers are verified unchanged before and after drawing. No features, optical flow, models, evaluations, or policy conditions are executed here.

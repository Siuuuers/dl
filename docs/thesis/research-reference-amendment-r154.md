# R154 — A confirmed omitted front and a versioned replay

Updated 31 December 2026, Asia/Hong_Kong.

## Conclusion

The user resolves both material-ownership questions left by [R152](research-residual-review-r152.md). The gripper-aperture patch is non-front material. The rim clipped by the original image's top edge belongs to a separate visible cassette front, and its box must span the longer visible rim. A new reference edition adds that front while preserving every original row.

The unchanged R150 outputs do not match the added front under the existing scoring rule. On the new **911-front** reference, primary misses / total extras are **94 / 66** for the zero-view reference arm and **48 / 117** for the rotation candidate. Each arm has one additional miss; matches, extras and all original corner records remain unchanged. The candidate still fails the joint-improvement criterion. This is a reference correction, not a new learning result.

The [complete results](evidence/reference-amendment-r154/results.json), [independent audit](evidence/reference-amendment-r154/independent-audit.md) and [reproduction guide](evidence/reference-amendment-r154/README.md) retain both reference versions. No model, cutoff, training membership or application output group changes.

## 1. What the user resolved

The original R152 evidence remains a dated record: its candidate group contained 80 judged non-front outputs and two unresolved regions. The new adjudication resolves those two regions as one non-front region and one omitted visible front.

| Selected primary zero-overlap review group | Non-front records after adjudication | Visible-front omission records | Unresolved records |
|---|---:|---:|---:|
| Contemporary reference arm | 39 | 0 | 0 |
| Rotation candidate | 81 | 1 | 0 |
| Both groups | 120 | 1 | 0 |

These are classifications of the same 121 selected output records. They are not counts of independent physical objects or estimates of annotation-error prevalence across the dataset. The 19 lost reference identities remain visually supported, with their earlier precise-boundary qualifications retained. No whole-dataset recertification follows from two targeted decisions.

The user's material decision is separate from nominal coordinate placement. Two additional assistant inspections and a root inspection used the authenticated original pixels to place the wider visible box. The earlier crop had omitted much of the rim's leftward extent. Neighboring cassette and rack geometry helps identify that extent; it does not supply hidden material or an inferred full physical size.

Both lower-corner slots remain `0 0 0`. The image-left bend coincides with a dark pocket and rack upright; a continuous physical side/lower-contour junction is not established. On the right, the rim intersects the image boundary without revealing the actual corner. This decision follows the [annotation definition](../annotation-definition.md), which keeps identifiable partial fronts even when neither corner can be located. It is not a blanket rule that top clipping makes lower corners unavailable.

The existing first green reference box is unchanged. All eight original rows in the affected photograph are byte-identical in the amended file; one row is appended. The other 29 reference files are unchanged. The original F113 source capsule and fitting membership also remain unchanged.

## 2. Two reference editions, the same predictions

| Reference edition | Photographs | Fronts | Known endpoints | Complete corner pairs |
|---|---:|---:|---:|---:|
| Frozen R144-C30-910 | 30 | 910 | 1,659 | 772 |
| Separate R154-C30-911 | 30 | 911 | 1,659 | 772 |

The numerical [protocol](evidence/reference-amendment-r154/protocol.json) and private annotation delta were sealed before amended scoring. The original R150 archive and all consumed labels are authenticated. All 120 historical photo/arm/head snapshots, including exact ownership and ordered endpoint errors, must reproduce before the new reference is scored.

The same accepted outputs, confidence cutoff, prediction order, matching IoU and point-confidence rule are then reused. No output is forced to match because a reviewer confirmed an object. A prediction can depict part of a real front and still be an unmatched output under the named geometric reference.

| Head | Arm | Frozen 910-front misses / extras | Amended 911-front misses / extras | Correct matches on both editions |
|---|---|---:|---:|---:|
| Primary one-to-one | Zero-view reference | 93 / 66 | **94 / 66** | 817 |
| Primary one-to-one | Rotation candidate | 47 / 117 | **48 / 117** | 863 |
| Alternate one-to-many | Zero-view reference | 67 / 104 | **68 / 104** | 843 |
| Alternate one-to-many | Rotation candidate | 44 / 195 | **45 / 195** | 866 |

The newly added front is missed in all four arm/head combinations. Existing owners do not move, no existing matched reference is lost or gained, and total extras remain identical. Thus the confirmed omission does not account for the candidate's 51 additional primary extras relative to its paired control.

### The concentration result remains

| Primary evaluation subset | Fronts in R154 | Zero-view reference: misses / extras | Rotation candidate: misses / extras |
|---|---:|---:|---:|
| Predeclared dominant photograph | 60 | 58 / 2 | 3 / 4 |
| Other 29 photographs | 851 | 36 / 64 | 45 / 113 |
| All 30 photographs | 911 | 94 / 66 | 48 / 117 |

The net match change is still 46, containing 65 gains and 19 losses. The dominant photograph supplies 55 recoveries; the other 29 have nine more misses. Correcting the additional reference preserves this measured tradeoff.

## 3. Boundary sensitivity and corners

The frozen sensitivity checks all 27 Cartesian combinations of minus two, zero and plus two pixels on the added box's three nonclipped bounds. Its top remains at the image boundary, and both unknown point slots stay fixed. A separate nominal box from the other assistant inspection is the 28th case. Every case is reported; none is selected using its outcome.

All 28 cases produce the same four TP/FN/FP vectors, existing owners, endpoint records and pair records. The added front remains unmatched throughout. This checks a finite set of placements, including the observed reviewer difference. It does not measure annotator precision, assign probabilities to coordinates, or prove invariance over every possible continuous boundary.

Every original endpoint record and complete-pair record is unchanged in each arm/head. Primary endpoint availability remains 1,524 versus 1,616, complete-pair availability 718 versus 762, five-pixel pairs 646 versus 635, and ten-pixel pairs 708 versus 736. The new front adds no known endpoint. R151's same-endpoint error comparison therefore remains unchanged as well: 611 errors improve and 890 worsen among 1,501 common available endpoints. Five pixels remains descriptive, without an application tolerance.

## 4. What this adds to the thesis

This case distinguishes three questions that a single extra count cannot answer:

1. Does the selected region contain material belonging to a real visible front?
2. Is that front represented in the named reference inventory?
3. Does an accepted prediction adequately match that front under the unchanged scorer?

The user settles the first question; the versioned append repairs the second; the saved-output replay shows that the third still fails for the new target. An unmatched output is not automatically physical background, and a corrected label does not automatically improve the measured detector.

This is useful evidence without claiming that every error is caused by labels or insufficient data. The earlier rotation result, supported lost identities and predominantly non-front selected outputs remain substantive findings. The existing empirical investigation is sufficient to write a coherent thesis account. Additional training should answer a specific unresolved hypothesis, rather than be required to remove every residual error before writing.

A prospective follow-up can compare the existing nonzero-view frequency with a schedule that replaces half those rotations by zero views. Such a comparison changes the training distribution while retaining a single detector and the existing inference interface. It requires its own frozen protocol, fresh paired training and explicit subgroup outcomes; R154 itself runs no new notebook or detector.

## 5. Verification and limits

The production replay authenticates 120 dense arrays and 26,164 mapped records, reproduces 120 historical snapshots, and scores 120 amended snapshots. The 116 snapshots outside the affected photograph are identical. It reuses nominal snapshots for sensitivity and executes 108 additional affected snapshots.

The separate numerical implementation reconstructs matching, tie handling, label parsing, endpoint errors and aggregate pooling without importing production scoring helpers. Its first numerical attempt passes all 67,520 checks, including all 120 historical and 120 amended snapshots and all 112 affected sensitivity snapshots, with a freshly recomputed nominal case. Nine production fixtures and thirteen independent boundary fixtures pass. These are software and arithmetic checks, not additional independent photographs or human certification.

The visual stage restores and authenticates two original photographs. The numerical replay performs zero image decodes, model loads, detector forwards, training updates or threshold searches. It does not rerun GPU training or inspect full optimization tensors. The source footage remains related and reused for development.

R153's exact cutoff intervals remain attached to the frozen 910-front reference. R154 does not recompute that frontier, infer amended intervals, or compare against an unreplayed R144 79/49 vector under the new reference. The source-bound R100 rendered manuscript remains its historical edition. Public Git contains aggregate evidence and code; images, private identities, exact coordinates and the new reference capsule remain private.

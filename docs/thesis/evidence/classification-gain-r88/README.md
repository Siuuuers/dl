# Seed-46 classification-strength result audit

The returned experiment compares native classification gain 0.5 with 1.0. On the current 658-front reference, the stronger gain recovers one additional front and has two fewer extra outputs. It retains the same thirteen duplicate outputs by count, distributed over exactly the same eleven reference owners with unchanged multiplicities. Complete-pair accuracy within 5 px falls from 572 to 570 of 583 after the existing two-view averaging. All 583 complete pairs remain within 10 px. This is a measured trade-off in one paired seed, not an overall improvement or an automatic model selection.

The user reports seed 47 is still running. No seed-47 result is included here.

## Reproducible source

- [Returned PR163](https://github.com/Siuuuers/dl/pull/163), immutable head `3a9114dd389d4296109beb7fe3c95af3f4db8b60`.
- [Original evidence ZIP](https://github.com/Siuuuers/dl/blob/3a9114dd389d4296109beb7fe3c95af3f4db8b60/results/l4/baomai-classification-gain-r85-seed46-l4-001/baomai-classification-gain-r85-seed46-results.zip), 3,805,529 bytes, SHA-256 `d0562da2c2b55135db5a21e72a44749d3b418f02c901ec08e5eab011325ba151`.
- Executed source `efc690a470b234c0e6acffaa2c7f986b53408dcb`.
- [Audit script](../../../../scripts/analyze_classification_gain_r88.py) and [verification receipt](verification.json).

The audit verifies all 140 inventory members, all 120 archived source members against the immutable Git tree, including 98 Python files, and the 157 training and validation label records in the nested input return. It replays all sixteen metric rows, covering four reference versions, two arms and two output views. All six complete evidence groups also match exactly: native predictions, final predictions, suppression decisions, reflection associations, per-image scores and reference cases.

Both training arms contain 137 training photographs and 3,784 fronts, including thirteen empty photographs. They use the same initial parameter-state hash, all thirty sample-order hashes and all thirty consumed augmented-input hashes. Each completes thirty epochs, 1,050 batches, 4,110 image presentations and 78 optimizer steps. All 1,050 consumed loss configurations per arm match the declared native branch schedule and classification gain. The numerical training-setting difference is `cls:0.5` versus `cls:1.0`. Dataset and output paths differ by arm as intended.

The archived CPU guard confirms the fixed-input classification loss and logit gradients were doubled, with assignments and non-classification terms unchanged. This audit verifies that record and its source binding. It does not rerun the guard or establish the subsequent training gradients. Model hashes agree between receipts and summary, but checkpoint wrappers and complete model bytes are not unwrapped or loaded here. The replay performs zero model forwards and zero optimizer updates.

## Fixed-setting results

| Reference | Gain | Misses | Extras | Duplicate subset | Original pair ≤5 px | Two-view pair ≤5 px | Two-view pair ≤10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current 658 | 0.5 | 18 | 50 | 13 | 570/583 | 572/583 | 583/583 |
| Current 658 | 1.0 | 17 | 48 | 13 | 569/583 | 570/583 | 583/583 |
| Earlier reviewed 654 | 0.5 | 15 | 51 | 13 | 570/583 | 572/583 | 583/583 |
| Earlier reviewed 654 | 1.0 | 14 | 49 | 13 | 569/583 | 570/583 | 583/583 |
| Earlier fixed 666 | 0.5 | 38 | 62 | 14 | 517/584 | 523/584 | 575/584 |
| Earlier fixed 666 | 1.0 | 35 | 58 | 14 | 515/584 | 523/584 | 577/584 |
| Supplied 664 | 0.5 | 50 | 76 | 12 | 506/584 | 513/584 | 566/584 |
| Supplied 664 | 1.0 | 47 | 72 | 12 | 504/584 | 513/584 | 568/584 |

The original and two-view outputs retain the same boxes, detection scores and front matches. Two-view processing changes eligible corner coordinates. The [all-reference replay](all-reference-replay.json) contains the complete metrics and paired changes. The [CSV](metrics.csv) includes both original and two-view rows without rounding.

The primary current reference contains 583 fronts with two known corners, 57 with one and eighteen with none. All 583 complete fronts are detected in both arms. The zero-known group has thirteen matches in each arm. The one-known group improves from 44 to 45 matches. Both arms have zero invalid outputs and zero outputs in the three empty development photographs.

## The single recovered front

The candidate recovers `new_000008/R007`, a one-known-corner front at the top-right image boundary. It loses no previously matched current-reference front. The retained candidate output has confidence 0.2544724345 and box IoU 0.6417537877. Its known left corner has error 8.013377 px in both original and two-view outputs. Thus it contributes a detection and a known-corner success within 10 px, but no known-corner success within 5 px. The unknown right reference corner is not scored.

This recovered output is only slightly above the fixed 0.25 cutoff. Its score is not evidence of robust separation. The control's original saved cache contains no eligible box for this reference. An inverse-reflected box is available in both arms, but the existing output recipe does not insert reflected-only detections. These facts do not reveal the control's original score below 0.25 or any removed raw proposal.

All eighteen control misses and all seventeen candidate misses lack an eligible box in their saved original caches. Therefore these records cannot split the remaining misses into low-score, native-NMS suppression and absent-proposal causes. Unlike the earlier QFL return, this return has no 0.001 low-floor cache. No AP estimate or lower-threshold search is inferred from the truncated outputs.

The [complete miss ledger](misses-and-recoveries.json) records each target, known-corner count, above-cutoff original support, inverse-reflected support and retained output. Miss support in the reflected image is a separate view observation, not a verified temporal observation or a selected remedy.

## Corner changes that totals conceal

| Current-reference front | Two-view maximum error, gain 0.5 | Two-view maximum error, gain 1.0 | Change at 5 px |
| --- | ---: | ---: | --- |
| `new_000008/R004` | 5.282398 | 4.871346 | Gained |
| `new_000008/R032` | 4.958907 | 5.049323 | Lost |
| `new_000059/R002` | 4.619061 | 5.085853 | Lost |
| `new_000059/R006` | 4.709089 | 5.324795 | Lost |

The last front also loses original-view success within 5 px, with maximum error increasing from 4.875512 to 5.619829 px. The other complete-pair crossings occur after two-view processing. The narrow 5 px threshold crossing for `R032` should be described through its actual errors, rather than presented as a large geometric failure.

Across all 1,223 known individual reference corners, two-view success within 5 px changes from 1,196 to 1,194 and success within 10 px from 1,209 to 1,210. The newly detected partial front explains the additional 10 px success. There are no other partial-front threshold crossings between arms. `new_000008/R001` remains detected with its single known corner unavailable under the prediction validity rule in both arms and both views. It remains a corner failure rather than being omitted.

The complete-pair mean maximum error changes from 2.121276 to 2.129934 px in two-view outputs. The maximum decreases from 8.882880 to 7.866535 px. These summaries describe different aspects of the same distribution. Neither turns the gain change into a uniform corner improvement. See the [corner change ledger](corner-changes.json), [all complete-front errors](complete-corner-errors.csv) and [all one-known-front errors](partial-corner-errors.csv).

## Duplicates and other extras

The thirteen duplicates have one eligible matched owner each. Their owners and multiplicities are identical across arms. Ten duplicate outputs belong to one-known-corner fronts, two to zero-known-corner fronts and one to a complete front. Two owners have two duplicates each. Stable reference-owner identities are meaningful here, but prediction indices are not tracked between separately trained models.

The duplicate-to-retained-output IoUs range from 0.474625 to 0.699690 in the control and 0.468832 to 0.700000, still below 0.7 in unrounded form, in the candidate. A duplicate can meet the reference-matching rule while overlapping its owner's retained prediction less strongly. These geometry relationships explain why the fixed 0.7 suppression threshold can leave duplicate outputs, without establishing that a stronger suppression threshold would preserve nearby real fronts. The [duplicate ledger](duplicates.json) includes exact overlaps, both output records and corresponding-corner distances.

Other extras decrease from 37 to 35. Both arms retain three outputs with no positive reference overlap. The remaining counts, 34 and 32, have positive overlap below the 0.5 matching threshold. Descriptive greatest-overlap association places thirty control extras and 27 candidate extras near one-known-corner references. Their median width ratios to those references are 1.976 and 2.012. All thirty and all 27 have a larger horizontal error on the side opposite the known corner. Twenty-eight and 26 respectively nevertheless place that known corner within 5 px. This combination motivates investigation of visible-front extent and assignment, but the overlap association alone does not prove these outputs depict the same physical cassette.

The two-extra net improvement comes from one fewer extra on `new_000009`, two fewer on `new_000011` and one more on `new_000089`. This is a difference between separately trained output sets, not a claim that two particular predictions were removed. Detection recovery occurs on `new_000008`. The complete-pair net loss occurs on `new_000059`, while the gain and loss on `new_000008` cancel in that photograph's pair count. See [other extras](other-extras.json) and [per-photo measurements](per-photo.csv).

## Interpretation and next use

Changing the global native classification coefficient has not reduced duplicate counts in seed 46. It modestly changes front recall and non-duplicate extras while slightly reducing the number of accurate complete pairs at the tighter 5 px criterion. The predeclared seed-47 pair is needed to determine whether that direction repeats. Its results must be compared within its own matched pair before a combined interpretation.

The earlier QFL experiment used a different 142-photograph training cohort, so QFL and this gain candidate cannot be ranked as a controlled loss comparison. The existing corner-qualified output rule can be replayed separately without retraining, retaining every changed output identity and known-corner effect. A prospective loss experiment should first measure scores, actual assignment targets and visible-front extent for specific error cases. This return alone does not identify the training mechanism of the remaining misses and extras.

## Reproduce

Extract the exact evidence ZIP to a separate directory and use a repository with the pinned source Git object available. Run:

```bash
python scripts/analyze_classification_gain_r88.py \
  --repo /absolute/path/to/dl \
  --archive /absolute/path/to/baomai-classification-gain-r85-seed46-results.zip \
  --pack /absolute/path/to/extracted-evidence \
  --output /absolute/path/to/replay-output
```

The script uses standard-library code and the hash-verified archived scoring implementation. It imports definitions of training functions but never calls them. It produces deterministic JSON and LF-delimited CSV outputs with source and artifact hashes in `verification.json`.

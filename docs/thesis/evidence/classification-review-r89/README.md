# Seed-47 independent review and fixed output-rule transfer

Updated 30 November 2026, Asia/Hong_Kong.

**The unchanged corner-agreement rule reduces extras in both seed-47 arms and preserves every matched prediction and measured known corner under all four references. Increasing classification gain still offers no consistent joint improvement across the two returned pairs.** The gain comparison reverses its detection and five-pixel complete-pair directions between returns. Seed and GPU change together between those returns, so this is replication across two seed/runtime pairs rather than an isolated measurement of seed variation.

The new evidence comes from [PR164](https://github.com/Siuuuers/dl/pull/164), commit `873d454dc64fbfbf39119628ffe4cc453c9b27dc`. Its 3,811,065-byte ZIP has SHA-256 `c8ec3304a941269bd9503ea35e98d08647b0e592d4c06bc495c38e1905b58cd8`. This independent review verifies all 140 inventoried members against both their hashes and the ZIP bytes. The [main audit](../classification-gain-r89/) reconstructs the complete original evaluation, while this review applies one already specified output rule with its existing box-only control.

## Paired controls and comparison scope

Both seed-47 arms use the same 137 training photographs, 3,784 fronts, initial model state, sample order, consumed augmented inputs and Tesla T4 runtime. Each completes thirty epochs, 1,050 batches, 4,110 image presentations and 78 optimizer updates. All thirty order hashes and thirty augmented-input hashes agree within the pair. The recorded settings differ only in classification gain and three arm-specific paths. Every one of the 1,050 consumed loss configurations per arm retains the native branch-weight schedule.

The archived CPU guard checks the intended fixed-input classification-loss and logit-gradient doubling, with unchanged assignments and nonclassification terms. It records one model forward, six fixed-output criterion backward calls and no full-network backward calls or optimizer updates. This review checks that receipt and its source and plan bindings. It does not rerun the guard or claim that a trained network's total gradient doubles.

The seed-46 return used NVIDIA L4. The source files, cohort, evaluation reference objects, budget, initializer hash and reported software runtime are the same between returns. The GPU field differs. This makes each within-return gain comparison interpretable, but changes between seed 46 and seed 47 cannot be attributed to seed alone. The twenty evaluation photographs are reused in both returns. They do not become forty independent photographs.

Checkpoint hashes are checked against the retained receipts. Wrapped model files are not unwrapped or loaded. The new review performs no model forwards, optimizer updates or threshold search.

## Frozen selection rules

The [protocol](protocol.json) was recorded before the first seed-47 rule evaluation. It transfers the same [earlier selection implementation](../../../../scripts/analyze_corner_suppression_r69.py) already used in the [seed-46 review](../classification-review-r88/README.md).

Both rules process the established two-view outputs by decreasing object confidence, using the lower original record index to break ties. A kept output can suppress a lower-priority output of the same class when predicted-box IoU is strictly greater than 0.60. The corner-qualified rule additionally requires all four predicted corner points to pass the established finite-coordinate, image-boundary and 0.50-confidence checks, with both corresponding corner distances at most five pixels. The box-only control omits those corner requirements. Neither rule consults reference labels while selecting predictions.

The independently implemented selection loop agrees with the original rule on all 120 arm/image/variant selections, including every suppressor identity. After selection, the evaluator performs fresh matching. It records lost and rematched targets, including individual known corners on partial fronts.

## Primary 658-front reference

The reference contains 583 complete two-corner fronts, 57 one-known-corner fronts and eighteen zero-known-corner fronts. Duplicates are included in the extra-output count.

| Gain | Rule | Misses | Extras | Duplicate subset | Other extras | Complete pairs within 5 px | Within 10 px |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | Unchanged | 15 | 54 | 14 | 40 | 571/583 | 583/583 |
| 1.0 | Unchanged | 16 | 54 | 14 | 40 | 574/583 | 583/583 |
| 0.5 | Box-only IoU > 0.60 | 16 | 32 | 3 | 29 | 571/583 | 583/583 |
| 1.0 | Box-only IoU > 0.60 | 16 | 33 | 2 | 31 | 574/583 | 583/583 |
| 0.5 | Corner agreement | 15 | 47 | 12 | 35 | 571/583 | 583/583 |
| 1.0 | Corner agreement | 16 | 47 | 11 | 36 | 574/583 | 583/583 |

Corner agreement removes seven extras from each arm. For gain 0.5 these are two duplicates and five other extras. For gain 1.0 they are three duplicates and four other extras. Every matched prediction retains its original record identity and every measured known-corner error remains exactly unchanged. These are within-checkpoint comparisons before and after filtering, not claims that predictions retain identities across separately trained models.

The stronger classification arm has three more complete-pair successes at five pixels, but its known partial-corner results worsen. Before and after corner-qualified filtering, the gain-0.5 and gain-1.0 arms have respectively 44 and 42 of the 57 partial known corners within five pixels, and 47 and 45 within ten pixels. Across all 1,223 known individual corners, the five-pixel totals are 1,198 and 1,199, while the ten-pixel totals are 1,213 and 1,211. A complete-pair-only comparison would hide the partial-front trade-off.

### Loss under the box-only control

For gain 0.5, ordinary box-only suppression loses `new_000090/R039` under r73 and r50. Its previously measured known left corner was only 0.798142 pixels from the reference. The gain-1.0 model already misses that r73 target before this additional filter, so it cannot incur a second loss on it. That lack of an additional candidate loss does not establish that the box-only rule solved the problem.

Under supplied664 and frozen666, the box-only rule loses `new_000090/R040` in both arms, with previous known-corner errors of 2.912545 and 2.936168 pixels. Complete-pair scores are unchanged because these targets have one known corner. All six reference/arm losses are retained in [target-changes.json](target-changes.json). No target is newly matched or rematched in this seed-47 rule comparison.

## Reference sensitivity of corner agreement

| Reference | Gain | Misses before and after | Extras before → after | Duplicates before → after | Matched identity or known-corner change |
| --- | --- | ---: | ---: | ---: | --- |
| r73 | 0.5 | 15 | 54 → 47 | 14 → 12 | None |
| r73 | 1.0 | 16 | 54 → 47 | 14 → 11 | None |
| r50 | 0.5 | 12 | 55 → 48 | 14 → 12 | None |
| r50 | 1.0 | 12 | 54 → 47 | 14 → 11 | None |
| supplied664 | 0.5 | 44 | 77 → 70 | 10 → 9 | None |
| supplied664 | 1.0 | 46 | 78 → 71 | 10 → 8 | None |
| frozen666 | 0.5 | 36 | 67 → 60 | 12 → 11 | None |
| frozen666 | 1.0 | 38 | 68 → 61 | 13 → 11 | None |

Selection is independent of the evaluation reference, so each arm loses the same seven output records under every reference. Their evaluation categories can differ when reference boxes or inclusions change. Agreement between two predictions does not prove physical identity, true corner coordinates or the location of an unavailable annotation point.

## What repeats across the two returned pairs

The prior evidence ZIP is verified against its fixed SHA-256, all 140 inventoried members are checked, and its eight original two-view metric groups are reproduced. The prior 24-row rule matrix is read from the exact published review summary with SHA-256 `c2811a47b2ea5d3791c0c33bb7e9182f54651db82d806b7543dd9b8679f5c273`. The comparison asserts that all four reference object collections are identical between returns.

| Seed and runtime | Gain | Corner-rule extras before → after | Duplicates before → after | Lost or rematched targets, all four references |
| --- | ---: | ---: | ---: | --- |
| 46, L4 | 0.5 | 50 → 44 | 13 → 11 | None |
| 46, L4 | 1.0 | 48 → 45 | 13 → 11 | None |
| 47, T4 | 0.5 | 54 → 47 | 14 → 12 | None |
| 47, T4 | 1.0 | 54 → 47 | 14 → 11 | None |

The r73 gain-1.0-minus-gain-0.5 change in misses is −1 for seed 46 and +1 for seed 47. The change in complete five-pixel pair successes is −2 and +3. Those directions reverse. The unfiltered duplicate change is zero in both returns. After the identical corner rule, extras change by +1 and 0 between the two gains. There is no repeated joint advantage for the stronger gain.

The repeated corner-rule reduction is a useful development result across four checkpoints. It supports retaining this simple candidate for the complete inference recipe. It does not establish universal safety or independent-capture performance. Earlier checkpoints had adverse outcomes under older references, which remain part of the evidence. No model or rule is promoted automatically from these reused photographs.

## Files and reproduction

- [Summary, paired controls and complete rule matrix](summary.json)
- [24-row seed-47 rule matrix](matrix.csv)
- [Both returned matrices and gain/filter deltas](two-return-comparison.json)
- [Every target loss or rematch](target-changes.json)
- [Removed outputs, suppressors and original scoring status](removed-outputs.json)
- [Output hashes](inventory.json)
- [Independent review script](../../../../scripts/review_classification_gain_r89.py)

```bash
python scripts/review_classification_gain_r89.py \
  --raw /absolute/path/to/extracted/seed47/evidence \
  --archive /absolute/path/to/baomai-classification-gain-r85-seed47-results.zip \
  --previous-raw /absolute/path/to/extracted/seed46/evidence \
  --previous-archive /absolute/path/to/baomai-classification-gain-r85-seed46-results.zip \
  --previous-review docs/thesis/evidence/classification-review-r88/summary.json \
  --output docs/thesis/evidence/classification-review-r89
```

The raw directories contain `summary.json`, `source/` and compressed prediction records. These caches start after native suppression and object-confidence filtering above 0.25. They cannot show lower-score proposals, raw assignment targets or which earlier stage caused a final miss.

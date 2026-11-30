# Independent review of classification gain and fixed suppression

The seed-46 return in [PR163](https://github.com/Siuuuers/dl/pull/163) supports a valid paired comparison of native classification gain 0.5 and 1.0. Its modest detection change does not reduce the duplicate count. A separate cached application of the previously fixed two-corner suppression rule removes some extras from both arms without changing any matched output identity under any of the four scoring references. The ordinary box-only version loses a useful partial front.

This review uses the exact 3,805,529-byte evidence archive at commit `3a9114dd389d4296109beb7fe3c95af3f4db8b60`, SHA-256 `d0562da2c2b55135db5a21e72a44749d3b418f02c901ec08e5eab011325ba151`. The training source is `efc690a470b234c0e6acffaa2c7f986b53408dcb`. The separate [main audit](../classification-gain-r88/) verifies the archive and reconstructs the complete original evaluation.

## Paired controls

The receipts agree on the initial model-state hash, all 30 epoch sample-order hashes, all 30 consumed augmented-tensor hashes, optimizer-step indices and runtime. Both arms contain 137 training photographs, 3,784 fronts and 13 empty training photographs. Each completed 30 epochs, 1,050 batches, 4,110 image presentations and 78 optimizer updates. Their complete setting inventories differ only in `cls` and the three role-specific data/output paths. All 1,050 consumed configurations per arm retain the same native branch-weight schedule. The only numerical treatment is classification gain 0.5 versus 1.0.

The CPU guard is bound to the same source and plan. It records exact doubling of classification loss and logit gradients at fixed predictions, with unchanged assignments and other criterion terms. It performed six fixed-output criterion backward calls and zero full-network backward calls. This check establishes the intended local treatment. It does not claim that trained network gradients or final scores must double.

Both arms ran on NVIDIA L4 with the same retained runtime. Changing from a previously intended A100 to L4 is not an arm-to-arm confound here. Equal seeds do not make earlier checkpoints trained on different platforms or data a substitute for this paired control. This review checks the retained receipt hashes, not newly reconstructed initialization or augmentation tensors. It does not unwrap or load model files.

## One existing rule, unchanged thresholds

The rule originates in [the earlier suppression implementation](../../../../scripts/analyze_corner_suppression_r69.py). It processes outputs by decreasing confidence. An output may be suppressed by an already kept output only when both have the same class, their predicted-box IoU exceeds 0.60, all four predicted corner points pass the established validity and 0.5 confidence checks, and both corresponding corner distances are at most 5 px. It uses predictions alone. The existing box-only rule at the same IoU is retained as a control.

The [protocol](protocol.json) was written before this archive's first rule evaluation. No threshold search or new fitting was performed. Both rules use the established two-view outputs. An independently written selection loop agrees with the previous implementation in all 120 arm/image/variant selections, including every suppressor identity.

### Primary 658-front reference

| Classification gain | Output rule | Misses | Extras | Duplicate subset | Other extras | Complete pairs within 5 px | Within 10 px |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | Unchanged | 18 | 50 | 13 | 37 | 572/583 | 583/583 |
| 1.0 | Unchanged | 17 | 48 | 13 | 35 | 570/583 | 583/583 |
| 0.5 | Box-only IoU > 0.60 | 19 | 31 | 2 | 29 | 572/583 | 583/583 |
| 1.0 | Box-only IoU > 0.60 | 18 | 31 | 2 | 29 | 570/583 | 583/583 |
| 0.5 | Corner-qualified IoU > 0.60 | 18 | 44 | 11 | 33 | 572/583 | 583/583 |
| 1.0 | Corner-qualified IoU > 0.60 | 17 | 45 | 11 | 34 | 570/583 | 583/583 |

The corner-qualified rule removes two duplicates and four other extras from gain 0.5. It removes two duplicates and one other extra from gain 1.0. No reference front is gained, lost or rematched under any of the four references. Every previously measured known corner retains exactly the same predicted output and coordinate error. The gain-1.0 recovery `new_000008/R007` remains detected.

The known-corner totals reveal information that the complete-pair measure cannot show. With unchanged outputs, gain 0.5 returns 1,209 of 1,223 known corners and places 1,196 within 5 px. Gain 1.0 returns 1,210, with 1,194 within 5 px. Both arms put every returned known corner within 10 px. Among the 57 one-known-corner fronts, the within-5 totals are 41 and 41, while the within-10 totals are 43 and 44. The corner-qualified rule preserves these counts and their contributing identities.

The box-only rule removes `new_000056/R014` from both arms under r73 and r50. Its known left-corner errors were 2.599 px and 2.108 px, respectively. The complete-pair totals remain unchanged because this target has only one known corner. Under the older supplied664 and frozen666 references, box-only suppression instead loses the one-known-corner target `new_000090/R040`, whose errors were 2.845 px and 2.929 px. These are reference-specific loss identities, not a newly introduced target definition.

### Reference sensitivity of corner-qualified suppression

| Reference | Gain | Misses, before and after | Extras before → after | Duplicates before → after | Matched identity or known-corner change |
| --- | --- | ---: | ---: | ---: | --- |
| r73 | 0.5 | 18 | 50 → 44 | 13 → 11 | None |
| r73 | 1.0 | 17 | 48 → 45 | 13 → 11 | None |
| r50 | 0.5 | 15 | 51 → 45 | 13 → 11 | None |
| r50 | 1.0 | 14 | 49 → 46 | 13 → 11 | None |
| supplied664 | 0.5 | 50 | 76 → 70 | 12 → 10 | None |
| supplied664 | 1.0 | 47 | 72 → 69 | 12 → 11 | None |
| frozen666 | 0.5 | 38 | 62 → 56 | 14 → 12 | None |
| frozen666 | 1.0 | 35 | 58 → 55 | 14 → 13 | None |

This preservation is a result for these two checkpoints. Earlier checkpoints showed a loss under older references, so it does not establish universal safety of the rule. Prediction agreement can also reflect shared error.

## Decision and next measurement

The output rule is a separate intervention from classification gain. Its paired comparison is informative: after the same corner-qualified rule, gain 0.5 has 44 extras and gain 1.0 has 45. The unfiltered comparison had 50 and 48. A component's ordering can depend on the complete inference recipe, so combining the candidate gain with the rule cannot be presented as an isolated gain improvement.

Seed 47 is still running according to the user's report. Its paired results should first be compared under the unchanged inference protocol. Reapplying this already fixed rule to both seed-47 arms is a small, direct next cached check. Preserve every detection, duplicate-owner and known-corner transition. Keep the thresholds unchanged and report the rule as a separate comparison. Neither this one-seed result nor a second seed on these reused photographs establishes performance on new captures. No promotion is automatic.

## Evidence and reproduction

- [Summary and paired-control checks](summary.json)
- [Complete 24-row rule matrix](matrix.csv)
- [Every target loss or rematch](target-changes.json)
- [Removed outputs, suppressors and baseline scoring status](removed-outputs.json)
- [Output hashes](inventory.json)
- [Independent review script](../../../../scripts/review_classification_gain_r88.py)

```bash
python scripts/review_classification_gain_r88.py \
  --raw /absolute/path/to/extracted/seed46/evidence \
  --archive /absolute/path/to/baomai-classification-gain-r85-seed46-results.zip \
  --output docs/thesis/evidence/classification-review-r88
```

The raw directory is the root containing `summary.json`, `source/` and the compressed prediction records. Eight archived two-view metric groups are reproduced exactly before additional selection. The saved cache contains only outputs above the original 0.25 confidence threshold, so this review cannot reconstruct lower-score proposals or their training assignments. It performs zero model forwards and zero optimizer updates.

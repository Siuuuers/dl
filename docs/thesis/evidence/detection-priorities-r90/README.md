# Detection priorities and fixed-recipe replay

30 November 2026, Asia/Hong_Kong.

The user's clarified primary outcomes are missed fronts, duplicate extras and
other extras. Five-pixel reference-relative corner error is secondary. Duplicates
remain a subset of total extras, so the primary vector is `(misses, duplicates,
other_extras)`. A recipe dominates another only if none of these three counts
increases and at least one decreases. No numerical miss-versus-extra cost or
automatic model promotion is introduced.

## Completed scope

The [script](../../../../scripts/analyze_detection_priorities_r90.py) exactly
replays the 44 historical QFL/native rows, applies those same six fixed output
recipes to both archived models under the accepted corrected r73 reference,
and retains the 48 classification-strength rows from the two later returns.
All **104 rows** are in [matrix.csv](matrix.csv). The thirteen experiment and
reference groups stay separate. There are **zero model forwards, zero optimizer
updates, no new threshold and no annotation change**.

[summary.json](summary.json) binds source and input hashes, count conservation,
all dominance witnesses, identical-rule training contrasts and complete-recipe
comparisons. [corrected-reference-case-changes.json](corrected-reference-case-changes.json)
records ten within-model rule comparisons and six QFL recipes against unchanged
native output, with detection and known-corner changes.

## The useful corrected-reference recipe

The following rows use the same 658 fronts on twenty development photographs.

| Model and existing output rule | Misses | Extras | Duplicates | Other extras |
| --- | ---: | ---: | ---: | ---: |
| Native unchanged | 21 | 48 | 4 | 44 |
| Native additional suppression above IoU 0.50 | 26 | 25 | 0 | 25 |
| Native corner-qualified suppression | 21 | 44 | 4 | 40 |
| QFL unchanged | 15 | 82 | 17 | 65 |
| QFL additional suppression above IoU 0.50 | 19 | 41 | 0 | 41 |

The last row improves all three primary counts over **unchanged native output**.
The same difference, two fewer misses, four fewer duplicates and three fewer
other extras, also holds under the original r50 reference. This is a complete
recipe comparison, because both the trained model and output handling change.
Under the identical additional-suppression rule, QFL has seven fewer misses and
sixteen more other extras than native. Against the corner-filtered native recipe,
QFL has fewer misses and duplicates but one more other extra.

Four current-reference fronts are gained by filtered QFL relative to unchanged
native: `new_000008/R001`, `new_000010/R014`, `new_000010/R032` and
`new_000011/R059`. Two are lost: `new_000010/R031` and `new_000089/R042`.
Consequently, a net improvement is not preservation of every earlier detection.

The partial-front corner on `new_000056/R014` changes from 2.75 pixels in unchanged
native output to 15.26 pixels in filtered QFL output. Within QFL, the filtering
change is 2.43 to 15.26 pixels. A separate 18.10-pixel QFL complete-pair error is
already present before this filter. These secondary outcomes are retained.

## Interpretation

- The same recipes fare differently under supplied and earlier fixed references.
  All rows remain visible instead of choosing the best scoring reference.
- Additional suppression is applied after the original pipeline. It is not a
  rerun of native NMS at a different threshold, whose greedy cascade can differ.
- The existing five-pixel prediction-to-prediction agreement parameter is a
  filter setting. It is distinct from the now-secondary five-pixel accuracy
  measurement against reference corners.
- A global strictly increasing score remapping preserves ranking. For fixed boxes
  and ranking-based hard suppression, varying its cutoff reproduces an existing
  score cutoff rather than improving the possible detection-count frontier.
- These are repeated development measurements, with matched controls within
  each experiment. The classification-strength seed/runtime pairs and earlier
  QFL training cohort are not pooled into one causal comparison.

The [research note](../../research-detection-priorities-r90.md) and the
[notebook guide](../../experiments.md) use these priorities for the next native
assignment and score-target measurement.

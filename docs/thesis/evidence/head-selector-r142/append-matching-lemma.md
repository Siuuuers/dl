# A scoped lemma for protected append-only detection matching

Post-outcome mathematical analysis for R142, 30 December 2026, Asia/Hong_Kong. This analysis does not alter the sealed experiment, its threshold or its measurements.

## Assumptions

Consider the exact evaluation rule used by `pose_scoring.score_image`:

- Predictions are processed in a fixed order: descending detector confidence, then prediction index.
- Each prediction has a fixed list of eligible references, ordered by descending box IoU and then reference index. Eligibility uses the fixed class and IoU requirements.
- A prediction takes its most preferred currently unmatched reference, or remains unmatched if none is eligible.
- A new prediction is inserted without changing any existing prediction record, any reference, or the relative processing order of existing predictions. There is no subsequent suppression, output truncation, score replacement or box merging.

The R142 protected-primary policy satisfies these assumptions. Its appended records retain their detector confidences; the scorer may place them earlier in confidence order, but the original predictions retain their relative order.

## Claim for one addition

Let \(T\) and \(T'\) be the sets of references matched before and after adding one prediction. Then

\[
T\subseteq T',\qquad \Delta\mathrm{TP}\in\{0,1\}.
\]

The matched prediction representing a reference may change. The claim concerns matched reference identities, not prediction ownership.

## Proof

Before the inserted prediction is processed, both executions have the same set of unmatched references. If the new prediction matches nothing, the executions remain identical. Otherwise, it consumes one reference \(x\). Write the old unmatched set as \(U\); the augmented execution now has \(U\setminus\{x\}\).

Process the next existing prediction. Its reference preferences are fixed.

1. If the old execution chooses a reference other than \(x\), the augmented execution makes the same choice. Removing the same reference preserves the one-reference difference.
2. If the old execution chooses \(x\), the augmented execution either chooses another eligible reference \(y\), transferring the one-reference difference from \(x\) to \(y\), or chooses nothing, making the two unmatched sets equal.
3. If the old execution has no eligible reference, the augmented execution, whose available set is a subset, also has none.

Thus, after every existing prediction, the augmented unmatched set is either equal to the old set or is missing exactly one additional reference. The same relation holds at the end. Taking complements gives \(T\subseteq T'\), with either zero or one additional true positive.

## Consequence for extras

Exactly one prediction was added, and \(\mathrm{FP}=\#\mathrm{predictions}-\mathrm{TP}\). Therefore

\[
\Delta\mathrm{FP}=1-\Delta\mathrm{TP}\in\{0,1\}.
\]

Repeated additions under the same assumptions preserve the old matched-reference set and cannot reduce the total number of extras. For \(k\) added records,

\[
\Delta\mathrm{FP}=k-\Delta\mathrm{TP}\geq0.
\]

Consequently, R142's calibration requirement of no increase in extras means equality with the primary extra count. It cannot produce an extra reduction through pure addition. This does not make the requirement a future-frame guarantee: a calibrated selector can admit non-useful additions on development or later recordings.

## What the lemma does not preserve

Matching ownership can change, so a previously matched primary prediction can become a duplicate. In the measured R142 output, the new alternate prediction for `new_000089/R055` takes the reference match from the preserved primary prediction. The reference remains detected while the extra count rises by one.

Corner availability and errors are also not protected by this lemma. When a different prediction represents a reference, its keypoints may differ. R142 therefore still audits matching owners, available endpoints and complete-corner measurements.

The claim does not apply automatically to fusion, suppression, truncation, changed old confidence scores, altered references, changed eligibility or changed preference rules. The existing gain/loss checks remain useful implementation guards. The post-outcome TRAIN census retains those checks and the exact count identity rather than assuming that future code preserves the conditions.

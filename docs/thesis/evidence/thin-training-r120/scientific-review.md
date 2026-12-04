# Scientific and recovery review

4 December 2026, Asia/Hong_Kong. This review interprets the retained R120 execution and completes its interrupted documentation. It does not report a fresh detector run.

## Verified result

The [producer summary](summary.json), [independently reconstructed groups](review/independent-summary.json) and [complete target ledger](review/independent-targets.json) agree on the following counts.

| Quantity | Candidate checkpoint | Reference checkpoint |
| --- | ---: | ---: |
| Retained targets | 907 | 907 |
| Prescribed retained thin targets | 8 | 8 |
| Thin targets with assigned box IoU at least 0.50, native and alternative | 8 / 8 | 8 / 8 |
| Changed thin assignments | 1 | 0 |
| Changed assignments across all targets | 10 | 7 |
| Targets gaining or losing qualifying assigned geometry | 0 / 0 | 0 / 0 |
| Zero-known and two-known targets with unchanged owners and q | 795 | 795 |

All 907 targets per role have a qualifying assigned box under both conditions. The candidate's only thin switch raises ordinary IoU from 0.736571 to 0.789746 and selects an existing score of 0.166252 instead of 0.302792. No score is updated through learning. Across the eight thin targets, mean q decreases from 0.881157 to 0.788619 for the candidate and from 0.882468 to 0.783639 for the reference.

The [normalization supplement](review/normalization-supplement.json) shows why unchanged ownership does not mean unchanged loss contribution. All fourteen one2one batch denominators decrease. Unchanged zero-known and two-known foreground contributions increase by 0.3644% to 2.4250% through the common scale. This is post-outcome saved-array accounting, not an additional training treatment. The one2many arrays and losses remain exactly equal between conditions.

## What was independently reconstructed

The retained [saved-array review](review/saved-array-review.json) passes across 2,968 condition-array references and 918 distinct tensor identities. It checks 1,814 role-target records and 3,628 role-condition target records, including target packing, center eligibility, pair geometry, ranking cutoffs, conflict resolution, final masks, owners, q and loss arithmetic. Final discrete assignments agree exactly. The largest recorded q discrepancy is 2.38 × 10⁻⁷ and the largest first-five-loss discrepancy is 2.36 × 10⁻⁶, within the original combined absolute and relative bounds.

Native top-k identities are retained only after checking their values, uniqueness, ordering and cutoff. No positive boundary tie is observed. The reviewer checks scalar RLE arithmetic using retained learned-flow outputs rather than rerunning the flow. State-restoration conclusions use the frozen source assertions, recorded before/after hashes and receipt consistency rather than a new model load.

The original reviewer failed because it compared a raw scalar NPZ shape `[]` with the producer's contiguous-array descriptor shape `[1]`. The [documented parser amendment](review-parser-amendment.json) changes that descriptor comparison and records its post-outcome timing. Numerical and rank tolerances remain unchanged. The [original failure](initial-review-failure.log), original source and plan are preserved. The frozen schema is not retrospectively rewritten. See the [review instructions](review/README.md) for the current scalar convention and exact command arguments.

## Recovery checks before publication

The resumed publication review checked byte counts and SHA-256 identities for all 63 files listed in the original [producer receipt](receipt.json). It also checked the seven portable batch archives against [input materialization](input/materialization.json). The recorded candidate/reference population counts, qualifying-assignment counts and primary assignment changes above were checked against the saved independent summaries. These checks authenticate recovered evidence. They do not replace the original execution with a fresh experiment or add model, native assignment, gradient or optimizer calls.

The [storage verification](storage-verification.json) additionally reconstructs all fourteen large native NPZ archives from twenty-eight binary parts into a fresh temporary directory. Reconstructed sizes and SHA-256 hashes agree exactly with the original archives, and the [storage map](archive-storage.json) agrees with their immutable producer-receipt entries. This is a verified byte-preserving publication format, not new array generation. The seven batch archives and small delta archives are stored directly.

The original execution counters are 2 model loads, 14 completed TRAIN forwards, 28 native E2E calls and 56 pose-branch and assignment calls, with zero optimizer updates and recognition evaluations. The result timer is 98.93 seconds before final artifact-hash completion. The receipt records 99.34 seconds through that completion. These intervals should not be conflated.

## Scientific decision and limits

The sampled thin fronts do not lack qualifying native positive assignments at these checkpoint states. The tested change therefore supplies no missing assignment to recover. Its better box preference in one thin case accompanies lower selected existing confidence and changed target strength and normalization. This does not justify CIoU-only training, a larger model or a new inference rule.

The observations are conditional on the selected TRAIN examples, the frozen augmentation, final EMA checkpoints and TRAIN BatchNorm. Two checkpoint roles applied to the same rows are paired observations, not independent replications. They do not establish that data diversity is sufficient or that assignment, features, normalization or optimizer history uniquely causes the development failures. Shared recording provenance and repeated development use remain separate limitations. The [next-decision note](next-diagnostic.md) closes this specific escalation while preserving those open questions.

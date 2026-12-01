# R100: what the completed optimizer-observer return establishes

Updated 1 December 2026, Asia/Hong_Kong.

## Decision

Retain the existing historical QFL one-to-one candidate. The fresh exponent-one background treatment in [PR #175](https://github.com/Siuuuers/dl/pull/175) again reduces unwanted outputs at the cost of missed fronts. Its raw optimizer captures support examining actual parameter updates, but do not identify a new loss change that should be adopted. The return is a fresh instrumented comparison, not a continuation or reconstruction of the earlier R95 trajectory.

The [audit evidence](evidence/optimizer-return-r100/README.md) binds this interpretation to result commit `7cff91176c761a871b3221ce5bd8f9057505a14a` and executable source `c8046572228878e283380a2a0467898769ea1cf9`.

## What completed, and what was checked

Both fresh arms completed 30 epochs, 4,260 image presentations, 1,080 batches and 80 native optimizer updates on the same Tesla T4 runtime. They share the initial parameter/buffer state, presentation order and all 1,080 consumed augmented-batch hashes. Reference QFL uses exponent 2 throughout. The candidate changes only actual one-to-one background assignments to exponent 1; its assigned foreground and one-to-many classification remain exponent 2.

The CPU observer-off/on guard passed exact state/loss checks, and the separate full-resolution resource trial completed. Those disposable checks are not recognition measurements. Each full arm captured the prescribed updates 5, 40 and 80, ending at global batches 5, 430 and 1070. The native 9-batch accumulation tail was retained without an extra update.

The archive/model wrapper and member hashes were verified before reconstruction. All 562 inventoried archive files passed their hashes. The 118 source files also match the immutable executable commit's Git blob IDs. The pinned independent NumPy verifier passed all 6 full-run raw captures. Saved output filtering and matching reproduced every recorded measurement, case and protection outcome exactly. Raw one-to-one top300 membership, score filtering and coordinate mapping were also reconstructed. Original native one-to-many NMS was not re-executed; its cached selected rows and all subsequent stages were checked. No checkpoint was deserialized and this audit ran zero model forwards, backward calls or training updates.

## Recognition result

Counts below use the corrected R73 reference, containing 658 fronts on the same 20 development photographs. Other extras exclude duplicates.

| Output | Arm | Misses | Duplicates | Other extras |
| --- | --- | ---: | ---: | ---: |
| One-to-one | Reference | 24 | 1 | 27 |
| One-to-one | Exponent-one candidate | 29 | 0 | 23 |
| One-to-many | Reference | 20 | 0 | 42 |
| One-to-many | Exponent-one candidate | 21 | 0 | 42 |

The one-to-one candidate loses 5 fronts and gains none. Misses increase by 20.8% (24 to 29), while other extras decrease by 14.8% (27 to 23). One-to-many loses `new_000056/R014` with no gain. The earlier R50 reference yields the same gained/lost identities; it is another annotation of the same photographs, not independent replication.

Both one-to-one arms detect 582/583 fronts with two known corners. Their sole complete-front miss is the same target, `new_000053/R002`. Their complete-pair outcomes are also identical: 567/583 within 5 pixels and 581/583 within 10 pixels. However, detection among the 75 fronts with fewer than two annotated corners falls from **52/75 (69.3%) to 47/75 (62.7%)**. This is another example where unchanged complete-pair results conceal partial-front losses. The annotation category does not directly measure physical occlusion severity.

These fresh controls must remain distinct from the historical main candidate's 21/1/27 result and the R95 control's 21/1/28 result. They are different trained checkpoints and recorded runs.

## What caused the five additional misses at inference?

All 5 lost fronts retain geometrically eligible boxes among the candidate's top300 outputs, but their highest compatible scores are below 0.25:

| Lost front | Known corners | Highest compatible score | Its reference IoU |
| --- | ---: | ---: | ---: |
| `new_000008/R007` | 1 | 0.18939 | 0.62821 |
| `new_000010/R014` | 0 | 0.22487 | 0.75501 |
| `new_000010/R033` | 0 | 0.17515 | 0.75838 |
| `new_000011/R058` | 0 | 0.23064 | 0.60848 |
| `new_000087/R048` | 1 | 0.22175 | 0.87864 |

The candidate's zero-duplicate count also needs identity-level interpretation. The reference's sole duplicate belongs to `new_000010/R033`: anchor 11129 supplies its match and anchor 10969 supplies the duplicate. The candidate loses that entire front. The lower duplicate count therefore does not mean it retained exactly one correct detection of that cassette.

The shared complete-front miss `new_000053/R002` also has good box geometry. The reference's highest compatible score is 0.19963 at IoU 0.91242; the candidate's is 0.08587 at IoU 0.93573. Its two known corners and eligible box make it a useful counterexample to the blanket explanation that all misses lack corner evidence. They do not by themselves measure contrast, blur or the uniqueness of its visible appearance.

For the reference's 24 misses, 19 have eligible top300 boxes below the score gate, 2 have eligible raw boxes outside top300, 2 have no raw box reaching IoU 0.50, and 1 loses a useful box through suppression. The candidate changes only the first count to 24, for 29 total misses.

The two outside-top300 cases are `new_000009/R055` and `new_000053/R022` in both arms. Their best compatible raw scores are approximately 0.00023 and 0.0000041 in the reference, and 0.00013 and 0.0000031 in the candidate. They would still fail the operating cutoff if the cap were removed. Thus 21 reference and 26 candidate misses are score-related when these doubly rejected cases are included; increasing the cap alone is not a supported recovery.

## What did the actual update observations reveal?

The annotation-only selection produced 9 training targets at the 3 capture boundaries, examined in both arms for 18 observations. All have a native one-to-one owner. These are augmented training-batch targets; their row indices must not be treated as original-photo reference identities or linked directly to the five development losses.

Of 18 observations, 16 have a foreground QFL derivative requesting an increase in their classifier score. In **9 of those 16**, the recorded actual optimizer update nevertheless decreases the classifier logit when its input features are held fixed. The existing pointwise foreground objective therefore does not guarantee a favourable combined parameter update for each selected target.

The distinction between the current accumulated gradient and the actual AdamW step remains material. Six observations have a downward ordinary accumulated-gradient direction but an upward actual fixed-feature change. None of these selected full-run captures shows the reverse, upward-gradient/downward-actual pattern found in the earlier reduced-resolution CPU prefix. The full-run result should replace any suggestion that the CPU pattern necessarily persists through training.

The actual-parameter first-order projections and recorded finite fixed-feature probes agree in sign in all 18 observations. Their magnitudes need not coincide. At update 40, the candidate observation for `new_000044`, augmented local target 1, has a linear projection of -0.109908 and a recorded finite logit change of -0.119380. Its reference counterpart has a finite change of +0.019142. Both pointwise foreground terms request increases.

Across the 9 paired selections, the candidate's finite change is lower than the reference's in 5 and higher in 4. Their features, parameters, assignments and optimizer histories have evolved separately. These comparisons describe their respective observed trajectories; they do not isolate a same-state causal effect of switching the exponent at a particular step. The diagnostic is classifier-only at fixed features and does not measure the complete network's next-forward logit change.

## Implication for the next investigation

The returned evidence supports studying score reliability and visible-front extent with per-front controls. It does not justify dropping all small or incompletely annotated fronts as unrecoverable, increasing the output cap, or introducing another global background penalty merely because extras remain.

A useful follow-up should compare missed fronts with detected fronts of similar size and position, retain the physical image evidence, and distinguish score rejection, bad geometry, suppression and matching competition. Any proposed intervention should be judged by recovered/lost front identities together with all three primary error counts. The present result remains development evidence on the same 20 photographs, with no physical positioning or robot-control claim.

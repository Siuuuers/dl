# Classification strength across two paired returns

Updated 30 November 2026, Asia/Hong_Kong.

**Seed 47 is verified, and a larger classification gain is not a consistent improvement.** The first pair recovered one additional front but lost two five-pixel complete-pair successes. The second pair loses one front but gains three five-pixel complete-pair successes after averaging. Neither unfiltered pair reduces duplicate count. The next useful experiment should explain specific score, visible-extent and endpoint-acceptance failures before another global training adjustment is selected.

The [PR164 seed-47 return](https://github.com/Siuuuers/dl/pull/164) has been independently reconstructed from saved predictions. The [full audit](evidence/classification-gain-r89/README.md) preserves every missed, duplicate, other-extra and changed-corner case. The [separate output-rule review](evidence/classification-review-r89/README.md) repeats the already specified suppression rules on both arms. [Seed 46](classification-gain-results-r88.md) remains intact as the earlier result. [The research update](research-next-methods-r89.md) develops the next focused diagnostic from these findings.

## What repeats, and what reverses

The primary reviewed reference contains 658 fronts on twenty reused development photographs. There are 583 complete pairs, 57 one-known-corner fronts and eighteen zero-known-corner fronts. Object confidence remains greater than 0.25, matching IoU at least 0.50 and accepted endpoint confidence at least 0.50. Duplicates are a subset of extras. Two-view processing changes eligible corner coordinates while preserving original-view boxes and detection matches.

| Pair and gain | Misses | Extras | Duplicates | Other extras | Two-view pair ≤5 px | Two-view pair ≤10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 46, gain 0.5 | 18 | 50 | 13 | 37 | 572/583 | 583/583 |
| Seed 46, gain 1.0 | 17 | 48 | 13 | 35 | 570/583 | 583/583 |
| Seed 47, gain 0.5 | 15 | 54 | 14 | 40 | 571/583 | 583/583 |
| Seed 47, gain 1.0 | 16 | 54 | 14 | 40 | 574/583 | 583/583 |

| Candidate-minus-control effect | Seed 46 | Seed 47 |
| --- | ---: | ---: |
| Misses | −1 | +1 |
| Extras | −2 | 0 |
| Duplicates | 0 | 0 |
| Complete pairs within 5 px, two-view | −2 | +3 |
| Known individual corners within 5 px, two-view | −2 | +1 |
| Known individual corners within 10 px, two-view | +1 | −2 |

Both arms within each pair have the same initializer, sample order and consumed augmented-input hashes. Each uses 137 training photographs, 3,784 fronts, thirty epochs, 1,050 batches, 4,110 image presentations and 78 optimizer updates. All consumed loss configurations match the declared recipe. Apart from arm-specific paths, classification gain is the only resolved training-setting difference. Training and evaluation source files, dataset roles, counts, budget and inference protocol agree across returns.

Seed 46 ran on an NVIDIA L4 and seed 47 on a Tesla T4. The recorded software and native-source hashes agree, but seed and GPU model vary together across pairs. These are two matched treatment/control pairs, not an experiment separating the effects of random seed from hardware. They also use the same twenty development photographs. No result is pooled as forty independent photographs, and neither checkpoint is automatically promoted.

## Seed 47 exposes two distinct partial-front failures

### A higher-scoring box can miss the visible target

The candidate loses `new_000090/R039`, a front with one known left corner, and gains no other current-reference detection. The control has an accepted box at score 0.2624049783 and reference IoU 0.6134970286. Its known-corner error is 0.268799 pixels in the original view and 0.798142 pixels after averaging.

The candidate's best-overlap saved original output has score 0.7406091690, but IoU only 0.4528648623. Its horizontal extent is approximately 568.08–645.64 pixels, against a reference extent of 569–615 pixels. It therefore fails the fixed 0.50 matching requirement despite its higher confidence. This observation supports checking how score targets and predicted extent interact. It does not reveal every unsaved proposal or prove a particular training cause.

The same target is present in the earlier r50 reference with the same known corner, but its right box edge is 620 rather than 615 pixels. Against that five-pixel-wider box, the candidate IoU is 0.5020893039 and the output remains matched. Thus seed 47 has unchanged misses under r50, 12 versus 12, while r73 has 15 versus 16. This sensitivity concerns the annotated boundary, not whether the front was included. Both results remain visible.

An eligible inverse-reflected candidate exists at score 0.7835729718 and IoU 0.5725700663. The established averaging recipe retains original detections and does not insert reflected-only boxes. Earlier union and suppression findings remain relevant when considering changes to that rule. This case alone does not select a union method.

### A nearby coordinate can become an unaccepted endpoint

`new_000089/R049` remains box-matched, but its known right-corner confidence crosses from 0.5027856827 to 0.4980193377. The fixed acceptance threshold is 0.50. The control's accepted error is 1.475970 pixels. The candidate coordinate is 1.580228 pixels from the known point when confidence is ignored, but it is unaccepted and is not counted as a returned corner or a success. Two-view averaging does not change it because the required original predicted pair is unavailable.

Together, these cases reduce returned known corners from 1,213 to 1,211 of 1,223. Two-view ten-pixel successes fall by the same two, even though the complete-pair ten-pixel count stays 583/583. Restricting the headline to complete pairs would hide the partial-front regressions.

All fifteen control misses and sixteen candidate misses lack an eligible box in the saved original pool. The return begins after native suppression and confidence filtering above 0.25. It cannot separate raw geometry failures, low scores and native-suppression losses. This cache cannot support low-floor AP or tracing proposals below 0.25. No confidence-threshold search is performed.

## Corner gains are real but conditional on the output recipe

| Complete front | Control two-view maximum error, px | Candidate, px | Five-pixel outcome |
| --- | ---: | ---: | --- |
| `new_000008/R006` | 5.293752 | 4.913307 | Gain |
| `new_000008/R028` | 5.008756 | 4.751261 | Gain |
| `new_000058/R001` | 5.467212 | 4.921779 | Gain |
| `new_000087/R054` | 5.166701 | 4.495470 | Gain |
| `new_000059/R001` | 4.981561 | 5.101392 | Loss |

The four gains and one loss produce the net three-pair increase. Mean maximum error falls from 2.155257 to 2.133194 pixels after averaging. The original view improves its five-pixel count from 570 to 571, while losing ten-pixel success on `new_000008/R010`, from 9.973389 to 10.355823 pixels. Its candidate averaged error is 8.363223 pixels. Both the original and averaged outcomes remain in the evidence.

All 583 complete fronts are detected by both models. One-known-corner matches fall from 47 to 46 of 57, and zero-known-corner matches remain thirteen of eighteen. The three empty development photographs still have no outputs, and both models retain zero invalid outputs.

## Duplicates persist, although their owners change

The fourteen seed-47 duplicates occupy twelve reference owners in each arm. Ten owners are common. Control-only owners are `new_000010/R024` and `new_000011/R058`. Candidate-only owners are `new_000010/R029` and `new_000090/R050`. Twelve duplicate outputs concern one-known-corner owners and two concern zero-known-corner owners. Equal totals do not mean identical failure cases.

Other extras remain forty. The control has 38 positively overlapping but sub-threshold outputs and two with no positive reference overlap. The candidate has 37 and three. Most overlap one-known-corner references, with median predicted-to-reference width ratios about 1.95 in both arms. Such greatest-overlap associations describe geometry and do not establish physical cassette identity.

Across all four models, thirteen reference fronts remain missed, including nine with one known corner and four with none. Eight reference owners retain duplicates in all four models, accounting for ten duplicate outputs in each model. The [cross-seed ledger](evidence/classification-gain-r89/cross-seed-comparison.json) freezes those identities for further diagnosis without selecting only newly favorable cases.

## The existing corner-agreement filter repeats its limited benefit

The unchanged rule removes a lower-scoring output only when box IoU is greater than 0.60, both outputs have two accepted predicted corners, and both corresponding corner distances are at most five pixels. It uses no reference coordinate at runtime. Its box-only control removes the corner requirements.

| Seed-47 gain | Output rule | Misses | Extras | Duplicates | Pair ≤5 px | Pair ≤10 px |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.5 | Unchanged | 15 | 54 | 14 | 571/583 | 583/583 |
| 1.0 | Unchanged | 16 | 54 | 14 | 574/583 | 583/583 |
| 0.5 | Box-only IoU >0.60 | 16 | 32 | 3 | 571/583 | 583/583 |
| 1.0 | Box-only IoU >0.60 | 16 | 33 | 2 | 574/583 | 583/583 |
| 0.5 | Corner agreement | 15 | 47 | 12 | 571/583 | 583/583 |
| 1.0 | Corner agreement | 16 | 47 | 11 | 574/583 | 583/583 |

Corner agreement removes seven extras from each arm. In the control these comprise two duplicates and five other extras. In the candidate they comprise three duplicates and four other extras. Every matched prediction identity and known-corner measurement remains unchanged within each arm under all four reference versions. This extends the earlier observed preservation across both returned pairs. It does not establish reliability on independent images or physical identity from prediction agreement.

Box-only filtering loses the control's `new_000090/R039`, whose known averaged corner was within one pixel. The candidate already missed that front, so its lack of an additional current-reference loss does not establish better preservation. Under supplied664 and frozen666, both arms lose `new_000090/R040`, with known-corner errors of approximately 2.913 and 2.936 pixels before removal. Complete-pair counts do not expose these losses.

The training comparison must also use equal postprocessing. After corner agreement, seed 46 has 44 versus 45 extras and eleven duplicates in both arms. Seed 47 has 47 extras in both arms and twelve versus eleven duplicates. The aggregate behavior still does not support a common gain winner across all outcomes.

## What this changes in the research decision

The repeated observation is that a global classification multiplier leaves the unfiltered duplicate count unchanged. Detection and precise-corner directions vary between the two pairs. This weakens the case for selecting a larger multiplier or attributing the first pair's trade-off to a persistent classification-versus-corner gradient conflict.

The next focused investigation should measure actual score probability, native assignment target and owner for the specific low-score misses, high-score wrong extents and persistent duplicate owners. The known-corner acceptance case adds a separate requirement to retain endpoint confidence and coordinate error independently. The previous QFL diagnostic remains useful because it can distinguish a weak negative correction from a positive target that still rewards an unwanted output. A different loss shape cannot be assumed to repair the latter.

The earlier QFL pair trained on 142 photographs, while the present pairs use 137. Their raw counts are not a matched causal comparison between losses. The [research note](research-next-methods-r89.md) retains the normalized BCE/QFL mixture as a conditional hypothesis and distinguishes what can be concluded from fixed predictions from what still requires paired training.

## Evidence and report integration

The seed-47 archive is 3,811,065 bytes with SHA-256 `c8ec3304a941269bd9503ea35e98d08647b0e592d4c06bc495c38e1905b58cd8`, at return commit `873d454dc64fbfbf39119628ffe4cc453c9b27dc`. The executable source pin is unchanged. All sixteen reference/arm/view rows and all six detailed evidence groups replay exactly. The separate reviewer checks the fixed-rule selections against the original implementation and preserves the complete per-rule outcomes.

The report update retains both original pair results, partial-front losses, reference sensitivity, the equal-rule comparison and the paired GPU distinction. The hypothesis remains explicitly separate from completed experiments. No new model forward, optimizer update, training run or inference threshold is introduced by this cached audit.

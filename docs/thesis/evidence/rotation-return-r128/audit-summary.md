# Independent audit of the R127 rotation return (PR206)

The complete saved-output replay reproduces every aggregate measurement, per-image association, suppression result, paired object transition, and common-endpoint record exactly. No model was loaded, no model inference was performed, and no training was run during this audit.

## What was compared

Both arms use seed 47, the supplied epoch-173 initializer, the historical R113 training-label revision, 142 TRAIN images and 3,998 annotated fronts. Each arm completed the recorded 200-epoch recipe: 7,200 batches, 28,400 image presentations and 463 optimizer-update indices. The reference uses added rotation ±5°; the candidate uses 0°. The fixed final native EMA checkpoints were evaluated on 20 familiar DEV images against R116, with R111 retained as the historical reference. Both references produce identical measurements.

The latest screenshot clarification was not a newly exported label revision in this experiment.

## Results and tradeoffs

| Head | Added rotation | Misses / 666 fronts | Duplicate extras | Other extras | Total extras | Complete pairs ≤5 px / 583 | ≤10 px / 583 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary one-to-one | ±5° | 9 | 1 | 25 | 26 | 570 | 582 |
| Primary one-to-one | 0° | 7 | 1 | 18 | 19 | 570 | 581 |
| Diagnostic one-to-many | ±5° | 8 | 2 | 36 | 38 | 571 | 581 |
| Diagnostic one-to-many | 0° | 8 | 3 | 39 | 42 | 569 | 582 |

The primary head gains four reference objects and loses two. All four gains have one known reference endpoint; one loss has one known endpoint and the other has none. Both heads detect all 583 fronts with two known corners in both arms. Every missed object is among the other 83 fronts. This describes error concentration, not physical cause.

Primary-head extras decrease by 11 across seven images and increase by four across three images, for seven fewer extras overall. Image90 changes from five extras to one. Images88 and89 each change from three to four and together contain 8/19 remaining extras. The seven remaining misses occur in five images, including two each in images8 and58.

The common-endpoint comparison retains 1,211 primary-head endpoints usable in both arms. Their mean error improves from 1.8522 to 1.8190 px, while their median changes from 1.6595 to 1.6690 px. Known-endpoint availability improves from 1,214 to 1,218 out of 1,226. The complete-pair five-pixel total ties; the ten-pixel total loses one. Corner evidence is mixed.

The older accepted seed46 result was **10 misses / 0 duplicate extras / 15 other extras**. The new matched comparison is **9/1/25 → 7/1/18 at seed47**. Comparing 7/1/18 with the old 10/0/15 is descriptive and trades fewer misses for more extras; it is not the controlled rotation contrast.

## Failure-stage checks

For each of the seven remaining primary-head misses, all 19,320 saved decoded candidates were mapped with the authenticated public geometry mapper. Each reference has IoU-eligible dense candidates, but none scores strictly above 0.25. No eligible native or final prediction remains. The retained diagnostic proposals and stage classifications agree exactly with the case report.

This identifies the score stage as the first limiting stage under the fixed rules. It does not show why scores are low or establish that changing the cutoff improves both misses and extras. Case C01 (`new_000008/R003`) remains box-detected but has candidate corner confidences 0.388327 and 0.464060, so both endpoints are unavailable under the 0.50 rule.

## What was independently checked

The public diagnostic archive contains exactly ten JSON files. All declared bytes and hashes match. Comparison with the recovered original receipts confirms that the six public receipts change only four runtime-path fields; the other three payloads are byte-identical.

The reconstructed complete evidence archive has 529 members: an inventory plus 528 authenticated payloads. All 113 archived Python source files match their declared hashes and the immutable base source. The actual staged label census and all 20 original DEV image hashes also match. Saved prediction replay reproduces the entire measurement and detailed result objects, including both references and heads.

All six consumed-input traces authenticate. The full pair contains each of the 142 TRAIN image identities exactly once per epoch for 200 epochs. Every one of the 7,200 batch-wise source-order and realized non-rotation-control comparisons passes. The intentionally different rotation produces different augmented pixels in 7,200 batches and different transformed supervision in 7,198 batches. These differences are allowed by this rotation protocol.

## Continuation evidence and its limits

The returned execution used a continuation overlay, so the base protocol's fresh-only setting must not be presented as proof of the actual lifecycle.

A separately recovered short GPU test records restores after epochs 1 and 3 on the reference arm. The baseline covers epochs 1–4. Independently comparing the retained records finds all **62 state-component digests equal**: four boundary comparisons with 15 fields each, plus two gradient comparisons before the first resumed forwards at global batches 36 and108. The recorded 216 training batches are consistent with 144 baseline batches plus 36 after each restore. The runtime matches the finished pair. This audit compared retained digests; it did not reexecute the GPU test or load and rehash its tensors.

Both roles' epoch-199 ready records bind the same overlay hashes, source, staging, runtime and recipe as the finished run. The candidate record additionally binds the verified control trace. The large epoch-checkpoint archives were not downloaded. A retained checkpoint directory does not establish that a restore occurred.

The public `resume_augmentation_seed_r124.py` helper is available and its bytes match the recorded hash. The exact bytes of `r127_checkpoints.py`, `r127_resume_runner.py`, and `r127_state.py`, and the final restore event chronology, were not recovered. These are the remaining provenance limits. The full paired input evidence and exact saved-output replay remain independently checkable despite that source gap.

## Evidence scope

This is one paired seed on repeatedly reused DEV images, not independent unseen-recording validation. The public diagnostic summary alone lacks prediction geometry and raw input traces. The complete return supplies those artifacts; together with the authenticated original images, it supports the new visual failure report without inference. This public audit copy contains derived results and verification facts, not private raw proof records, host paths, or Drive identifiers.

Full hashes, per-image counts, identity transitions, endpoint statistics and stage checks are in `results.json`. Verification scopes and source limits are in `verification.json`. The diagnostic-path scan is in `public-sanitization-scan.json`.

Pinned PR206 head: `0bed5248d587ef966288649c1f6b62a6bd02b5c0`. Base source: `9f5b535444fd304b5c6b356abf3edd4c76848e0f`. Public ZIP SHA256: `7483662c8dcc9d83435d092e538fe9b79e2104fbc424017584908cff670acc41`. Complete-return SHA256: `c9b7a02b42a562cd2e5df04519498deaae038944a665669c28e116a93a84ee56`.

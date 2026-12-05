# R124 evidence: recovery report and seed-marker integration

5 December 2026, Asia/Hong_Kong.

**A focused repair is implemented as a public adapter and passes the source-guard regression. The actual cassette continuation test remains to be run in the environment holding the recovered helper.** No new detection result or historical paired-run certification is claimed.

## Evidence and its scope

- [Public recovery review](public-recovery-review.json): the exact new PR202 note and its attributed private-audit findings. The raw helper, receipts, traces and simulator are not present here.
- [Reported reset intervals](reset-intervals.csv): arithmetic joining the note's reset boundaries with the unchanged public per-epoch CSV. Ages agree during epoch 1 and 111–160; this is not RNG-state or original-pixel replay.
- [Guard-aware regression](seed-marker-probe/README.md): exact extracted native seed guard, authenticated Albumentations methods and synthetic process-seed reader. Missing marker and wrong restore order fail; marker-first restoration preserves the tested streams and aliases.
- [Repair adapter](../../../../scripts/resume_augmentation_seed_r124.py): check the captured process seed, initialize the Compose marker, invoke the existing complete private-RNG restorer, and verify marker/process identity again. Integration into the private driver is pending.
- [Actual-model handoff](next-run.md): one shared epoch-1 checkpoint, unchanged labels and 200-epoch configuration, then uninterrupted/repaired continuation through epoch 2. Record input and numerical training-state outcomes separately.
- [Research and sources](../../research-training-recovery-r124.md).

The source-guard fixture uses a disclosed `torch.initial_seed()` replacement returning 47. It executes no complete native wrapper, image transform, private serializer or model. Its positive controls cover repeated calls and shared-generator relationships; the adapter also rejects seed identity changes. The caller must separately verify full RNG contents and all live training state.

The report's exact 463-index agreement excludes the counter-reset scenario in its recorded ledger. Its 7200/7200 binary-flag simulation agreement is attributed to the private audit and not independently reproduced here. The reported manifest-size repair changes a size predicate; the original traceback remains unavailable. The old public ZIP and R123 generated evidence remain unchanged.

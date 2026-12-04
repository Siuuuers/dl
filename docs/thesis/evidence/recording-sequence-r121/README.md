# R121 confirmed source-video membership and coverage

Completed 4 December 2026, Asia/Hong_Kong. This package joins direct user provenance to verified existing images, labels and outcomes. It does not execute a new detector, train a model or change the split.

## Retained evidence

- [user-confirmation.json](user-confirmation.json): exact relevant clarification, interpretation, operating preference and unresolved provenance.
- [recording-membership.json](recording-membership.json): all 162 original identities and hashes; 126 confirmed members of one video and 36 with unknown recording identity. Original frame indices, timestamps, capture sessions and uninterrupted-segment identities remain unknown.
- [coverage-audit.json](coverage-audit.json): pinned metadata hashes, independently parsed label counts, hypothetical exclusion census and complete saved per-image detection counts.
- [audit script](../../../../scripts/audit_recording_membership_r121.py): deterministic standard-library implementation.
- [research interpretation](../../research-recording-seed-r121.md): implications for the next paired seed and evaluation scope.

All **20 development photographs and 106 TRAIN photographs share the same source video**. Exported order is preserved, with unknown time jumps. The remaining 31 `old_*` and five `frame_*` TRAIN images have unresolved recording origins. The bookkeeping recording ID is not a recovered original filename. Export sequence numbers are not original video frame numbers or timestamps.

The corrected TRAIN census is 142 images and 3998 fronts, including 136 zero-known, 465 one-known and 3397 two-known fronts. Of the 601 incomplete-corner fronts, 593 belong to the confirmed video. Removing it hypothetically leaves 36 images, 484 fronts, eight one-known fronts and no zero-known fronts. All 13 empty TRAIN images also belong to the confirmed video. This hypothetical remainder is neither an executed split nor a verified independent source group.

## Verification

The implementation checks six source metadata hashes, 162 image hashes and 162 label hashes. It recomputes all counts from source label rows, preserves original split roles, and checks saved per-image errors against the current candidate **10 misses / 0 duplicate extras / 15 other extras** and control **11/3/18**.

An independent read-only reviewer executed `build()` against the actual source assets and reproduced every JSON structure and serialized byte in all three artifacts. The reviewer separately checked null timing/segment metadata, confirmed and unknown memberships, the hypothetical census, the unchanged R117 parent artifact and the distinction between source-video membership and temporal continuity. No issue was found.

Reproduction requires the actual corrected TRAIN images/labels and original development images:

```bash
python scripts/audit_recording_membership_r121.py \
  --train-root /path/to/corrected-training-dataset \
  --original-root /path/to/original-dl \
  --output /path/to/fresh-recording-audit
```

The TRAIN root contains `images/train` and `labels/train`; the original root contains `data/images/val`. The output directory must be fresh. Reproduction checks the image/label bytes rather than trusting historical absolute source paths. The R117 inventory and all historical model results remain unchanged.

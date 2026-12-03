# Recording lineage audit — 3 December 2026

The inspected metadata does not provide an exact image-to-recording or capture-session mapping for the current 142 TRAIN and 20 development photographs. The user's new confirmation establishes that **some recordings occur in both splits**. It does not establish which photographs share a recording, how many recordings are shared, the temporal gaps, or the magnitude of any effect on measured performance.

This is a bounded audit of the current inventories, relevant historical provenance and all 162 local original image headers. It is not a complete search of every upstream historical commit, acquisition log or original video.

## Evidence inspected

All repository references below were read from commit `8c7f90e01bdc7ee757dc56f3a316b4e113f1ebda`.

| Source | What it establishes | What it does not provide |
| --- | --- | --- |
| `data/manifest.json` | 157 original images: 106 `new` TRAIN, 31 `old` TRAIN and 20 `new` development; exact image hashes and split membership | A verified recording ID, capture-session ID, frame index or extraction log |
| R113 returned `staging.json`, candidate/reference inventories | The actual 142 TRAIN plus 20 development image identities; both arms have identical image membership/hashes | Recording membership; `source_kind` is `original` or `r47_extra`, not a recording ID |
| R116 `input-validation.json` | All 142 consumed source TRAIN image and label identities match the current R113 candidate inventory | Per-image recording or session identity |
| `data/reviews/fronts-2026-12-03-r116/manifest.json` | The same 20 development image identities under the current annotation reference | A recording-disjoint evaluation split |
| `docs/thesis/evidence/report-r99/split-audit.json` | Prior audit found no common image ID, encoded-file hash or decoded-RGB hash across the split | Near-duplicate or capture-session independence; initializer-history audit was explicitly outside that audit |
| `data/reviews/additional-fronts-2026-11-26-r43/provenance.json` and R44 counterpart | The five supplementary `frame_*` JPEGs originate in the existing 320-image upstream package; no `new_`/`old_` rename mapping or source-session grouping was established | A source video identity; the package creation time is not capture time |
| `data/candidates/video-continuity-proposal-2026-11-14/README.md` | Earlier user statement that `new_` images came from video, plus a warning about temporal dependence | Timestamp proof from nearby filename numbers |

All 162 encoded original files were freshly hashed here (141,797,205 bytes), and all match their recorded source SHA-256. The template has 162 unique image IDs and 162 unique encoded hashes. Its membership and encoded hashes exactly match the prior R99 audit. No new decoded-RGB duplicate calculation was needed; the older decoded-image finding is identified as that prior finding.

All 162 Pillow-exposed image headers were inspected. The 126 `new_` PNGs expose no metadata; the 31 `old_` PNGs expose only `(1,1)` aspect ratio; the five supplementary JPEGs expose JFIF fields and the same generic `Lavc63.1.100` encoder comment. No EXIF data or recording identifiers were found. Filesystem times were not used as capture-time evidence.

## Initializer history matters for a future group split

`metadata/training_config.json` documents the original initializer as official COCO YOLO26s-Pose, followed by fresh cassette training on 137 TRAIN images. It explicitly says this was not initialized from the older cassette epoch127 model. `metadata/model_card.json` records the 20 development images and selection of epoch173 by the minimum summed validation loss across epochs1–300.

Both R113 arms start from that same cassette epoch173 checkpoint, SHA-256 `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e`. This history remains present even if a later fine-tuning run excludes some current TRAIN images. A genuinely recording-disjoint trained evaluation must exclude its held-out recording groups throughout cassette-specific fitting and selection, including the initializer stage. Restarting from the documented pre-cassette initializer is a prospective option after its availability and source history are checked. This audit did not download or newly audit the official initializer's training corpus.

The current paired results remain reproducible, descriptive development comparisons. Their counts and observed paired changes do not disappear. They do not establish performance on a new recording, and same-recording dependence should not be treated as an independently sampled set of scenes. No individual recording pair, group count, overlap fraction, exact duplication or bias magnitude has been inferred.

## Prepared membership template

`recording-membership-template-r117.json` contains every current image once, with the exact current split, encoded hash and source locator. All `recording_id`, `capture_session_id`, `frame_index` and `identity_evidence` fields are `null`; these mean unknown and must not be transformed into 162 separate groups.

Original PNG source paths are relative to the pinned working repository. Supplementary JPEG paths are members of `history/pr131-r43.zip`, nested inside the pinned `results/review/front-mining-r44/review.zip`. The outer and nested archive hashes are recorded, and all five indicated image members were independently read and verified. This nested-source detail prevents presenting an incorrect direct archive path.

The template pins the current R113 TRAIN amendment release, full R113 return inventory and R116 development-reference manifest. It does not move any image, change a label, retrain a model or propose an arbitrary split. A user-supplied original recording filename or stable recording ID for each filename/range is sufficient to begin completing it, as long as ranges are explicitly confirmed rather than inferred from numbering. Separate clips from one acquisition session should also be linked when that relationship is known.

## Files and checksums

- `recording-membership-template-r117.json`: SHA-256 `4395093a897614e3112b4deb3277d07270a3e7b291797c4f3bc4f8ad252fe2db`.
- `recording-lineage-audit-r117.json`: SHA-256 `1c238f1372a7b85b15c138af9deadd7d57ea07c72c11d6354830f9c676eba1e7`.
- `build_recording_membership_template.py`: read-only builder with `--root`, `--repo`, `--output` and `--original-repo` arguments. Its source commit is fixed. It requires the already-restored R113 return and R116 preparation evidence under `--root`, plus the original157 PNGs under `--original-repo/data/images`. This execution wrote only the two outputs in this scratch directory. No repository edits or model calls.

The machine-readable audit contains the exact source hashes, schema fields, header observations and initializer statements. Its reported repository-mutation and model-forward counts are zero.

# R128: PR206 return audit and complete case review

9 December 2026, Asia/Hong_Kong.

The matched R127 rotation pair improves primary one-to-one misses/total extras from **9/26 to 7/19** when added rotation changes from ±5° to 0°. Corners and the diagnostic head have explicit tradeoffs. All seven remaining primary misses have IoU-eligible dense proposals but none clears score > 0.25. The full saved-output replay reproduces the returned measurements and case details exactly.

See the [research interpretation and next hypotheses](../../research-rotation-return-r128.md). No model inference or training was performed for this review, and no inference setting or deployed model was changed.

## Retained public evidence

| File | Purpose |
| --- | --- |
| [audit-summary.md](audit-summary.md) | Independent result, training-input and continuation-evidence review, with limits |
| [results.json](results.json) | Exact aggregate/per-image results, transitions, corner statistics and seven miss-stage checks |
| [verification.json](verification.json) | Verification scope and unrecovered continuation source/chronology |
| [manifest.json](manifest.json) | Byte counts and SHA-256 of the four public audit payloads |
| [public-sanitization-scan.json](public-sanitization-scan.json) | Check of the allow-listed public audit copy |
| [case-index.json](case-index.json) | All 31 visual case identities, page numbers, crop coordinates, image/label hashes, selected anchors and metrics |
| [pdf-review.json](pdf-review.json) | Final PDF hash, size, 37-page inventory and all-page visual-review record |

The PDF, **r127-missed-extras-review.pdf**, is supplied as a separate downloadable deliverable. It is not embedded as a large binary in this documentation branch. Its exact identity is recorded in `pdf-review.json`; the public case index and audit remain readable here.

## PDF contents

- Pages 1–4: paired results, all-image accounting, gains/losses and corner tradeoffs, reading guide.
- Pages 5–11: all seven current missed references.
- Pages 12–30: all nineteen extras, including the one duplicate.
- Pages 31–34: all four recovered references.
- Page 35: the complete-pair corner-availability loss, separate from box detection.
- Pages 36–37: next-method recommendations, sources and audit limitations.

Each case uses the same crop and display scale for original pixels, all intersecting R116 references, control final predictions and candidate final predictions. Original PNGs are hash-verified and placed without enhancement beneath vector overlays. Reference boxes remain visible even when their centers are outside the crop. Filled prediction circles meet the endpoint-availability rule; hollow circles are below the endpoint confidence cutoff. Cyan dashed proposals are raw diagnostics, not final detections. A greatest-overlap reference is a geometric comparison, not a declaration of cassette ownership.

There are 26 current detection errors and five explanatory transition/corner pages. The 26 errors do not imply 26 independent physical events: a single region may contribute both a miss and an extra. All twenty DEV images remain in the accounting, including the three reference-empty images.

## Source identities and scope

PR206 head: `0bed5248d587ef966288649c1f6b62a6bd02b5c0`.

Archived base execution source: `9f5b535444fd304b5c6b356abf3edd4c76848e0f`.

The public R127 diagnostics ZIP has SHA-256 `7483662c8dcc9d83435d092e538fe9b79e2104fbc424017584908cff670acc41`. Its manifest binds the recovered complete return, SHA-256 `c9b7a02b42a562cd2e5df04519498deaae038944a665669c28e116a93a84ee56`. The reconstructed evidence archive has SHA-256 `dca8d134d12203947f101a0f6abcc17ef1958975537f8fb93b2b95c46fc35a69`.

This public derivative contains no private raw receipts, proof records, storage identifiers or signed download links. Exact output replay and source-order/non-rotation controls were independently checked using the recovered complete return. Full source reproduction remains limited by three missing continuation-overlay files and the unavailable final restore event chronology. Comparing 62 retained short-test state digests is not a new GPU execution or a rehash of checkpoint tensors.

The frozen TRAIN labels are historical R113. Latest screenshot corrections are not silently applied to either training arm or to these measurements. The same video supplies all twenty DEV images and 106 TRAIN images; the remaining 36 TRAIN origins are unresolved. This is a controlled development comparison, not unseen-recording validation.

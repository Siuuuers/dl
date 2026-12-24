# R130 upstream data and unused-photo audit

**Checked 24 December 2026 (Asia/Hong_Kong). No newer upstream upload or independently identified new recording was found on the repository's three current branches. However, 315 already known cassette photographs remain outside the current training/development cohort. They were not collectively rejected as unusable.**

The [machine-readable audit](audit.json) records the live branch identities, complete tree counts, source hashes, cohort comparison, all seven reviewed unused photographs, and the limitations. This pass reads upstream metadata and prior original-pixel reviews. It does not add labels, change splits, download a model/video, perform a new raster review, or run inference/training.

## Exact upstream state

| Branch | Current commit | Compared with 7 November intake |
| --- | --- | --- |
| [baomai](https://github.com/an94-doll/embedding_vision/tree/351eb3cf960ccc34829e2bc72e1fa4645acc6295) | `351eb3cf960ccc34829e2bc72e1fa4645acc6295` | Identical |
| [grasp-vision](https://github.com/an94-doll/embedding_vision/tree/9a6bf2432582af517d789c94eab2ac27e03a304b) | `9a6bf2432582af517d789c94eab2ac27e03a304b` | Identical |
| [yolo-pose](https://github.com/an94-doll/embedding_vision/tree/72a99dafa1b14bfabd101e639b9ddb5f5aa38d52) | `72a99dafa1b14bfabd101e639b9ddb5f5aa38d52` | Identical |

The live branch list contains exactly these three branches; all recursive trees were complete. The comparison is against [the retained intake JSON](../../../additional-frame-intake-2026-11-07.json), not a date inferred from a filename.

- **Baomai:** the same 157 originals, comprising 137 original TRAIN and 20 DEV images. Its manifest is the exact Git blob used locally, `1ab54e16206e51ef57950dd0559d0b9dae8112d8`. Its additional 157 annotated previews are not additional captures.
- **White-box pool:** the same 320 JPEGs under `box_in_basket/white_box_pose/images/`. All 320 image/label SHA-256 pairs equal the retained intake. Five image hashes already occur in current TRAIN; none occurs in current DEV. The other 315 are unused by the current cohort. The [manifest](https://github.com/an94-doll/embedding_vision/blob/9a6bf2432582af517d789c94eab2ac27e03a304b/box_in_basket/white_box_pose/manifest.json) has no capture/session identifiers or capture times.
- **Copies and annotation formats:** `data_origin/images/` contains the original 157 plus these 320. All 477 image pointer blobs in `data_with_basket/images/` are copies of that pool; all 320 white-box image pointer blobs also occur there. Split directories, re-encoded JPEGs, and combined basket annotations do not demonstrate new captures.
- **Other older images:** `basket_pose/images/` has 125 image files with basket-only labels, and the old `yolo-pose/images/` has 450 numbered-group images plus one test example with a different front/back and five-keypoint contract. These are existing content, with no established independent recording provenance. Basket-only annotations must not be interpreted as an absence of cassettes.
- **Tracked videos:** the only two paths are raw/annotated recording smoke tests sharing one pointer blob. Their [metadata](https://github.com/an94-doll/embedding_vision/blob/9a6bf2432582af517d789c94eab2ac27e03a304b/reports/recording_smoke/raw/recording_20261102_171530_920414/metadata.json) explicitly records synthetic input: five 320-by-180 frames and a 4,236-byte video. They are not new camera footage.

These checks establish no new content on the checked branch heads relative to intake. They do not establish that the owner has no other recordings outside this repository.

## Why the 315 remain outside

The latest supplementary annotation manifest, [R52](../../../../data/reviews/additional-fronts-2026-11-27-r52/manifest.json), gives the following exact accounting:

| Current disposition outside the cohort | Photographs | Explanation |
| --- | ---: | --- |
| Annotation-complete, not trained | 1 | `frame_0001`; its final hold was resolved in R48. |
| Reviewed but held as whole photographs | 6 | Twelve rows still have 31 unresolved fields. |
| No documented complete local review | 308 | The review covered twelve of the 320; five of those twelve entered TRAIN. |
| **Total unused** | **315** | **1 + 6 + 308** |

The original intake required semantic qualification even though the upstream eleven-token, two-keypoint format is compatible. The local target is the visible frontal surface; rack, gripper, neighboring surfaces, and broad receding upper planes must not define its extrema. The initial three-image pilot retained unsupported boundaries as holds. Later R41–R52 reviews expanded to twelve complete photographs and retained exact source identities. This is a label-readiness and experiment-scope history, not evidence that the entire pool is duplicate, unsuitable, or scientifically prohibited.

[The R48 release](../../../front-review-r48.md) qualified `frame_0001`. [R51](../../../partial-classification-r51.md) then explicitly kept the previous 142-photo inventory, excluding that new photograph so its loss intervention would not be confounded by different data. Current source-image hashes still match those 142 TRAIN plus 20 DEV files. R52 qualification means an assistant-reviewed complete proposal; it is not independent human sign-off or an automatic split assignment.

## Real gripper and partial-front material already documented

This table includes **all seven locally reviewed photographs outside the current cohort**, rather than choosing examples according to the latest DEV outcomes. The historical twelve-photo review itself was selected: three intake revisits and nine disagreement-mined cases. It is not a random sample or a prevalence estimate.

All paths are under the fixed grasp-vision commit above, with prefix `box_in_basket/white_box_pose/images/`. Full image SHA-256, image pointer Git-blob SHA, source-label SHA-256 and source-label Git-blob SHA are recorded for every row in [audit.json](audit.json).

| Original filename | Two / one / zero known corners | Readiness and recorded physical question |
| --- | ---: | --- |
| `frame_0001.jpg` | 41 / 2 / 0 | Complete proposal. Two real gripper-adjacent partial fronts; hidden corners remain unavailable. |
| `frame_0038.jpg` | 30 / 4 / 1 | Held: bottom-clipped row035 could be another front or an underside/rack continuation. |
| `frame_0074.jpg` | 36 / 7 / 0 | Held: rows033/036 have top boundaries obscured by the gripper. |
| `frame_0128.jpg` | 32 / 11 / 0 | Held: row035's obscured upper-left region leaves rim/upper-plane ownership uncertain. |
| `frame_0225.jpg` | 30 / 6 / 6 | Held: gripper-blended and nearly hidden/bottom-clipped fragments have identity and extent questions. |
| `frame_0280.jpg` | 40 / 3 / 0 | Held: row001's raised upper material has uncertain frontal ownership. |
| `frame_0301.jpg` | 35 / 5 / 3 | Held: material between gripper jaws and a bottom strip have ownership/identity questions. |

The six held proposals contain **249 provisional fronts: 203 with two known corners, 36 with one and 10 with zero**. Those are not accepted TRAIN counts: resolving the identity holds could change the inventory. Their remaining questions are described in [R47](../../../front-review-r47.md) and preserved in [R52](../../../front-review-r52.md). Training only accepted rows from an otherwise occupied held photograph would silently turn its unresolved visible targets into background, so the existing whole-photo gate remains appropriate.

The already complete `frame_0001` label has SHA-256 `5de1cbd956d99c4d27baacb0020e24a38c5857caf77393b72a8c73bed7f6a529`, containing 43 fronts. Adding it alone supplies only two partial fronts and no zero-corner fronts. Its availability is useful; it is not evidence that another one-photo run would solve the remaining errors.

## Minimal next decision and remaining provenance

Reviewing these existing real examples is justified before expanding the synthetic-occlusion design. Start with the already complete unused photograph and the twelve recorded held identities, then define a fixed, current-DEV-independent sample from the 308 unreviewed images if more variety is needed. Freeze any newly qualified **whole-photo** treatment before training and keep it separate from unrelated label amendments, thresholds, and synthesis changes.

[The previous R47 expansion](../../../additional-front-pilot-r47-results.md) added 164 two-corner fronts, eight one-corner fronts and no zero-corner fronts. Its R38 development comparison changed misses/extras from 13/90 to 15/84. That mixed result limits enthusiasm for simply adding mostly complete fronts; it does not test a well-qualified set of new real severe-occlusion cases.

The key missing information is recording lineage: which video/session each source belongs to, acquisition times, relationships to current TRAIN/DEV and any crops or re-encodings, and prior model-development exposure. The older exact-byte/decoded-RGB non-overlap audit does not answer those questions. The upstream random-frame test is not an independent fallback: it includes original baomai images already used locally, and its own report warns about adjacent-frame leakage. The five separately excluded final-test and nineteen gap identities also remain unrecovered.

Useful new TRAIN examples and an independent new-session test set are separate needs. The first can be investigated now using these real unused photographs. The second cannot be inferred from file names, branch names, export timestamps, or different hashes.

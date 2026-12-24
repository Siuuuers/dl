# R131: fixed six-photograph source sample

24 December 2026, Asia/Hong_Kong.

This preparation turns the remaining source pool into a concrete, small review task. It selects six complete photographs before reading their pixels or source TXT contents. It does not add them to TRAIN or establish that their annotations satisfy the current visible-front target.

## Selection and provenance

The [protocol](protocol.json) authenticates the November intake, R52 reviewed-image inventory, R130 source audit, current 142-image TRAIN inventory and original DEV image manifest. The upstream source is `an94-doll/embedding_vision` at `9a6bf2432582af517d789c94eab2ac27e03a304b`.

Exclude all twelve R52-reviewed photographs, including the five already in TRAIN. Sort the remaining 308 IDs by integer filename suffix. For six sample positions, use zero-based rank `floor((2*j+1)*308/12)` for `j=0,...,5`. The resulting [selection](selection.json), including all 308 ordered IDs, is sealed before any selected payload read:

`82ff050b06a87056afaba9681555d094c04eb37253fb424b0e2f2923c23812dd`

Intake object counts were visible during metadata inspection but are not an input to the selection rule. The rule does not use current DEV predictions, missed identities, source corner counts or selected pixels. It is a deterministic review sample, not a statistical random sample. The exclusions include older disagreement-mined cases, so the remaining pool is not claimed to be unconditioned.

| Photograph | Zero-based eligible rank | Original source rows | Source two-known | Source one-known | Source zero-known |
| --- | ---: | ---: | ---: | ---: | ---: |
| frame_0035 | 25 | 43 | 41 | 2 | 0 |
| frame_0107 | 77 | 43 | 43 | 0 | 0 |
| frame_0166 | 128 | 32 | 31 | 0 | 1 |
| frame_0223 | 179 | 37 | 31 | 3 | 3 |
| frame_0287 | 231 | 40 | 35 | 1 | 4 |
| frame_0356 | 282 | 30 | 24 | 6 | 0 |
| **Total** | | **225** | **205** | **12** | **8** |

These are **unreviewed upstream label counts**, not accepted front or occlusion counts. Known-corner availability is not a measured occlusion percentage. Whole-photo review may change identity, geometry, visibility and row counts.

All six image hashes are distinct from the current 142 TRAIN and 20 DEV image hashes. This checks exact source bytes only. Filename spread does not establish elapsed time, separate scenes or separate recordings. Shared sessions, transformed copies and previous upstream model exposure remain unresolved; the upstream random split is not adopted.

## Authenticated inputs and completed checks

The [builder](../../../../scripts/prepare_real_sample_r131.py) downloads only the six pinned JPEG/TXT pairs when explicitly requested. It verifies each source SHA256 before saving, keeps the originals outside the repository, and preserves every source-label byte. All six JPEGs decode as 1280-by-720 originals. The twelve files total **861,124 bytes**. The [materialization receipt](materialization.json) records individual byte sizes, source hashes, the exact builder hash and structural source-label counts.

An offline rerun with the same authenticated local files reproduces both the selection and materialization receipts byte-for-byte. The source parser finds eleven finite values per row, class zero, positive normalized box dimensions and visibility codes zero/two. Every source unknown corner in this sample is canonical `(0,0,0)`. These checks establish format and provenance, not semantic correctness.

```bash
python scripts/prepare_real_sample_r131.py
python scripts/prepare_real_sample_r131.py --inputs /path/outside/repository/real_sample_r131 --download
python scripts/prepare_real_sample_r131.py --inputs /path/outside/repository/real_sample_r131
```

The first command freezes or verifies selection using metadata only. The second authenticates missing source files; the third verifies existing files without downloading. Existing different evidence or payload bytes cause a stop.

## Review and training boundary

Inspect full original photographs and retain source row identities during review. The target remains the currently identifiable visible cassette front with actual lower-corner slots. Uniform physical size does not authorize completing hidden geometry. Do not omit unresolved visible objects and train the remainder of an occupied image as background.

This preparation accepts **zero TRAIN rows**, assigns no split, edits no source annotation, and performs no detector load, forward or optimizer update. It does not clear the inherited R130 holds. Coarse visual triage and any later complete annotation release must be recorded separately. A later training comparison still needs its qualified whole-photo set and declared exposure/update budget.

## Completed visual screen

Root inspected every original photograph; a second agent independently inspected each three-photo subset. [visual-screen.json](visual-screen.json) retains all six observations and approximate review regions, which are not annotation boxes. Two images (`0035`, `0107`) mainly provide exposed-front/viewpoint context; four (`0166`, `0223`, `0287`, `0356`) contain useful clipping or gripper-overlap review opportunities. This is coarse screening, not a complete annotation review, independent-recording evidence or accepted TRAIN admission. All six remain unqualified and every inherited R130 hold remains unchanged.

## Visual review delivery

The saved `cassette_front_coverage_r131.html` contains all six authenticated original JPEGs plus the unchanged user shape illustration, coarse review questions and the next-experiment rationale. The images are embedded verbatim, with no generated pixels, external image request or JavaScript. [render.json](render.json) binds the HTML bytes to the source selection, visual screen and renderer. [validation.json](validation.json) distinguishes original-pixel inspection and structural checks from the unavailable local browser layout preview.

```bash
python scripts/render_front_coverage_r131.py --images /path/to/real-sample-r131 \
  --output /path/to/cassette_front_coverage_r131.html
```

# R130: bounded real-data review packet

All **12 current held identities / 31 unresolved fields across six unused real photographs** are preserved. `frame_0001` supplies annotation-complete, untrained context (43 fronts). The six held photographs contain 249 provisional fronts. No label, corner, hold, split or model is changed.

The source is the pinned `grasp-vision` commit `9a6bf2432582af517d789c94eab2ac27e03a304b`. The seven JPEG SHA-256 identities come from [the upstream audit](../upstream-data-r130/audit.json). [queue.json](queue.json) preserves exact R52 source/output row mappings, current TXT lines, all unresolved fields, full inherited R52 ledger records and the exact historical competing interpretations from R47.

| Stable identity | Source / output row | Unresolved fields |
| --- | --- | --- |
| `frame_0038:source:035` | 35 / 35 | front_surface_identity |
| `frame_0074:source:033` | 33 / 33 | bbox.ymin |
| `frame_0074:source:036` | 36 / 36 | bbox.ymin |
| `frame_0128:source:035` | 35 / 35 | bbox.ymin |
| `frame_0225:source:031` | 31 / 31 | xmax, ymin |
| `frame_0225:source:036` | 36 / 36 | instance_identity, xmax, xmin, ymax, ymin |
| `frame_0225:source:039` | 39 / 39 | instance_identity, xmax, xmin, ymax, ymin |
| `frame_0225:source:041` | 41 / 41 | instance_identity, xmax, xmin, ymax, ymin |
| `frame_0225:source:042` | 42 / 42 | instance_identity, xmax, xmin, ymax, ymin |
| `frame_0280:source:001` | 1 / 1 | ymin |
| `frame_0301:source:036` | 36 / 36 | xmax, ymin |
| `frame_0301:source:043` | 43 / 43 | instance_identity, ymin |

The self-contained `cassette_real_review_r130.html` contains full-frame current proposals, expandable unannotated original JPEGs, and every held raw/overlay crop. PNG cards and a hash-bound rendering manifest accompany it. Known left/right corners are cyan/magenta; unknown `(0,0,0)` slots have no plotted location. Crops only use nearest-neighbor enlargement; visible pixel information is not enhanced or completed.

The historical review was agent-assisted without independent human adjudication. Annotation-complete status for `frame_0001` is not a training split assignment. All six held photographs retain their whole-photo hold; omitting unresolved occupied rows would not make the remainder qualified training data. This queue is a census of the existing holds, not a random sample or evidence of independent capture sessions.

## Reproduce

```bash
python scripts/build_real_review_r130.py --images /path/to/upstream-r130 \
  --output /path/to/real-review-r130 --download
```

`--download` retrieves only the seven named JPEGs from the immutable upstream commit and verifies their audited SHA-256 hashes. Omit it when verified images already exist. The builder verifies the pinned R52 manifest/ledger, every proposal TXT and row mapping, all 12 holds/31 fields, unknown-corner encoding and the complete context label. In a sparse checkout, missing tracked text inputs are read with `git show`; no checkout pattern or historical label is changed. The repository receives only this note and the compact queue, while rendered artifacts go to the specified output directory.

No detector, optimizer, synthetic occlusion, annotation editor or automatic hold resolution is part of this packet.

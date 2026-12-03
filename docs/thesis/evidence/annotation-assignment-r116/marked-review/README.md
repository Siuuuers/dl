# R116 marked-front amendment review

Two pages, one per marked photograph. Original source screenshots, unchanged native pixels, all intersecting R111/R116 references and unchanged saved candidate one-to-one predictions are shown. Existing R022 and R051 are explicitly included. Three existing boxes change; no row or corner is added or deleted.

Run the generator with `--images PATH_TO_ORIGINAL_VAL_PNGS --details PATH_TO_RETURNED_evaluation/details.json.gz`. Pinned hashes, crop coordinates, full reference/prediction records, unclipped label placements and image RGB hashes are recorded in `case-manifest.json` and embedded in the PDF as `inputs-and-cases.json`.

The review does not infer hidden corners, run a model or demonstrate a training gain. The R115 five-page PDF is preserved. The R116 crop is wider than the source screenshot crop to expose neighboring boxes.

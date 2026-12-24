# R132 real-front review evidence

This directory retains the concrete review of the six photographs selected in [R131](../real-sample-r131/README.md). It does not modify the current TRAIN or DEV datasets.

- [review-ledger.json](review-ledger.json): every one of the 225 immutable source rows, exact before/after text, source/output row mapping, decisions and holds.
- [summary.json](summary.json): 224 working rows, 169 amended retained rows, one duplicate removal and 422→419 known corners.
- `source-labels/`: six exact upstream TXT files, preserved as unreviewed source proposals.
- `candidate-labels/`: six review working files, including provisional fields in held photographs. These files are not a training release.
- [context-check.json](context-check.json): two authenticated context-only originals; the `0356` ownership hold remains, with no coordinate transfer.
- [validation.json](validation.json): independent source/operation replay and checks using the existing pose parser/geometry validator.

Three photographs are complete candidates: `frame_0035`, `frame_0107` and `frame_0166`, containing 118 fronts (115 two-known, two one-known and one zero-known). `frame_0223`, `frame_0287` and `frame_0356` remain whole-photo holds for the specific ownership questions in the ledger. A held row is not certified background and must not be dropped to admit the rest of its photograph.

The [R132 thesis note](../../research-reviewed-fronts-r132.md) explains physical decisions, the cyan-source correction, actual coverage, software changes and limits. The exact original JPEGs remain bound to upstream commit `9a6bf2432582af517d789c94eab2ac27e03a304b`; the deliverable ZIP includes those bytes. Candidate geometry derives from original pixels, not generated detail, uniform-size completion or current detector predictions.

To rebuild the separate review deliverables from the downloaded originals:

```sh
python scripts/render_real_review_r132.py --images /path/to/originals --output /path/out/cassette-real-review-r132.html
python tools/cassette_labeler/pack_review_r132.py --source-dir /path/to/originals --report /path/out/cassette-real-review-r132.html --output /path/out/cassette-review-r132.zip
```

The report is read-only. Extract the ZIP and open its editor in a supported desktop browser to correct `labels/review/` working files. Source images and source TXT remain unchanged. Save operations do not update the frozen manifest or declare training admission.

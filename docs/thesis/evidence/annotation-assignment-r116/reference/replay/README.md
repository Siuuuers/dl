# R116 independent saved-output replay

The four accepted box-edge amendments leave every detection, representative anchor, duplicate/other-extra category, corner-availability outcome and corner-error result unchanged across the four fixed R113 output sets. The eight preregistered one-edge ±1 native-pixel variants also leave these outcomes unchanged. These are reference and numerical-robustness results; no detector was trained or improved by this replay.

## Frozen reference and comparison

The new reference manifest SHA256 is `db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d`. Its external freeze receipt SHA256 is `2c1f9327ceb73cc04f75309b388faf86602300a9547e9dd38be844e0a92c16cd`.

Three existing rows change: image 53/R001 right edge to 752 px; image 88/R050 bottom edge to 455.5 px; image 88/R051 left and top edges to 808 and 455.5 px. Image 53/R022 remains unchanged because its blurred boundary is unresolved. No row is added, removed or renumbered, and every corner token is preserved. There are still 20 development images, 666 fronts, 1,226 known corners and 583 complete pairs; the zero/one/two-known counts are 23/60/583.

The two roles are the fresh R113 paired training runs: `reference` uses the actual R104 TRAIN labels; `candidate` uses the two-file R113 TRAIN correction. These role names do not denote the old generic-versus-cassette initialization experiment.

| Fixed output set | Misses | Duplicate extras | Other extras | Complete pairs within 5 px | Within 10 px |
|---|---:|---:|---:|---:|---:|
| Candidate one2one | 10 | 0 | 15 | 570/583 | 583/583 |
| Fresh control one2one | 11 | 3 | 18 | 567/583 | 582/583 |
| Candidate one2many | 7 | 1 | 24 | 571/583 | 583/583 |
| Fresh control one2many | 8 | 3 | 28 | 570/583 | 582/583 |

Each value is identical under R111, nominal R116 and all eight fixed sensitivity variants. This statement covers the full detailed matching and endpoint transitions, not just the aggregate totals. Nominal amended boxes do change numerical IoUs for the affected matched references; they do not cross a decision boundary.

## The two marked extras

The visible regions already have reference identities. An extra prediction can overlap a real cassette without matching a particular instance sufficiently under the fixed IoU ≥ 0.5 rule.

| Candidate extra | Reference | R111 IoU | R116 IoU | Existing R116 detection |
|---|---|---:|---:|---|
| Image 53/A246 | R001, large front | 0.385416 | 0.375824 | A14842 |
| Image 53/A246 | R022, narrow upper fragment | 0.251831 | 0.251831 | Missed |
| Image 88/A17089 | R050, upper front | 0.303131 | 0.170808 | A17009 |
| Image 88/A17089 | R051, lower-right front | 0.268608 | 0.179711 | A9541 |

A246 and A17089 remain other extras. The image 88 correction tightens two existing front references; it does not establish a previously unlabeled additional cassette. The geometry table is retained in `marked-extra-comparisons.json` and follows directly from the fixed predicted boxes and frozen reference coordinates.

## Fixed boundary sensitivity

The externally frozen plan contains exactly four adopted edges, each perturbed separately by −1 and +1 native pixel. It executes eight variants, both complete affected-image reference sets, both roles and both heads: 64 fresh image scores. Every variant reuses the other 18 images' unchanged score records and reports full-20-image totals. There is no grid over edge combinations and no label selection by a better metric.

Each variant changes four matched IoU values, confirming that the perturbation was applied. All reference IDs, selected anchors, detection states, extra-category/owner states, complete-pair outcomes and endpoint outcomes remain unchanged.

The image 88/R050 bottom-edge −1 variant has ymax 454.5 px while the fixed known right corner has y 455.1999984 px. The 0.70 px exclusion is recorded explicitly. This variant remains a numerical box-only stress test; it is not adopted as an annotation. No corner is moved or masked to make the perturbation appear admissible. These bounds describe a local sensitivity check, not a statistical confidence interval or physical subpixel accuracy.

Full signed results, including the caveat, are in `sensitivity-details.json.gz`; the compact comparison and metric ranges are in `sensitivity-summary.json`.

## Current missed-reference stages

No new dense stage audit was needed. The carry-forward checker verifies that all missed reference IDs and complete row bytes are identical to R111, that prediction coordinates/scores and native/final anchor IDs are exact, and that suppression decisions are unchanged. It checks the dense-array hash and the independently reviewed R114 stage-ledger hash before reusing only the unchanged missed rows. The independent IoU audit differs from the original scalar expression by at most floating roundoff; comparison uses the existing 1e−12 absolute/relative tolerance.

| Candidate reference | Earliest failing stage |
|---|---|
| Image 8/R001 | Postclip suppression |
| Image 8/R007 | Score gate |
| Image 8/R033 | Score gate |
| Image 11/R055 | Score gate |
| Image 53/R022 | Score gate |
| Image 58/R019 | Score gate |
| Image 58/R020 | Score gate |
| Image 86/R057 | Score gate |
| Image 87/R048 | Score gate |
| Image 88/R057 | No eligible geometry |

Candidate decomposition remains eight score-gated, one suppressed and one without IoU-eligible dense geometry; fresh control remains nine/one/one. There are no top300 failures. `unchanged-missed-stages.json` contains the full 21 unchanged missed rows, row hashes and verification receipt. The changed detected-reference rows are not presented as freshly recomputed dense-stage evidence.

## Verification and scope

Before amended scoring, all 111 frozen R113 source files and the 20 R111 label files were hash-verified. The original frozen scorer reproduced all saved measurement and detail records exactly. Separate standard-library scalar code then reconstructed all 80 image/output sets and 2,664 reference cases. It checked 115,332 numeric values and 31,352 nonnumeric values; the maximum absolute numeric difference was 4.44e−16, in an IoU value. Numeric tolerances are 1e−12; identities, categories and integer counts agree exactly.

The nominal R116 pass scores all 80 image/output sets. The sensitivity pass freshly scores 64 sets and reuses the unaffected image records. Every saved prediction, confidence, native/final anchor ID and suppression decision remains fixed. Model imports, model calls, native assigner calls, backward calls and optimizer updates are all zero. Review artifacts are bound to the frozen reference and source hashes.

The main portable executable is `scripts/review_reference_replay_r116.py`. It requires explicit paths, the frozen manifest hash and the frozen reference/sensitivity receipt hash. Run without Python optimization (`-O` is rejected) and choose a fresh output directory. Example arguments:

```bash
python scripts/review_reference_replay_r116.py replay \
  --repo /path/to/dl \
  --return-dir /path/to/extracted-r113-return \
  --output /path/to/new-r116-replay \
  --amended-manifest /path/to/dl/data/reviews/fronts-2026-12-03-r116/manifest.json \
  --amended-manifest-sha256 db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d \
  --reference-freeze /path/to/dl/docs/thesis/evidence/annotation-assignment-r116/reference/reference-freeze.json \
  --reference-freeze-sha256 2c1f9327ceb73cc04f75309b388faf86602300a9547e9dd38be844e0a92c16cd
```

The carry-forward verifier is retained under `source/verify_missed_stage_carryforward_r116.py`. Its arguments are `--repo`, `--return-dir`, `--replay`, `--manifest`, `--manifest-sha256` and a fresh `--output` JSON path. It verifies identities and hashes; it does not execute dense stage scoring.

`amended-details.json.gz` stores the independent detailed results under `references.r116`. Its prediction/anchor/suppression structures otherwise match the R114 helper contract. A reference-key adapter to `r111` would suffice for that historical helper, but no such recomputation was needed here.

These same development photographs have repeatedly guided amendments and experiments. Preserved results establish arithmetic and local reference robustness; they do not establish capture-session independence, generalization, or a successful architecture/loss intervention.

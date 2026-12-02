# R111 evidence: clarified boxes and current classifier failures

3 December 2026, Asia/Hong_Kong. **Completed.** Seven existing boxes are corrected and three fronts appended from eight blue/green screenshots. The new evaluation reference contains 666 fronts. The unchanged supplied primary gives **11 misses / 1 duplicate / 22 other extras**. A separate fixed-state classifier study completes nine CPU graphs with zero optimizer updates. No trained method, model or inference default is promoted.

Read the [research synthesis](../../research-annotation-clarifications-r111.md) first. The standalone 13-page PDF is identified by [pdf-delivery.json](pdf-delivery.json); its generator and all source bindings are retained here rather than duplicating the document in Git.

## Annotation and replay record

| Evidence | Purpose |
| --- | --- |
| [Upload manifest](attachment-manifest.json) and [eight original marks](user-marks/) | Exact ZIP identity, chronological screenshot IDs and extracted-image hashes |
| [Original-image receipt](image-recovery.json) | All 20 encoded PNG and decoded RGB identities, matched to the preceding R109 receipt |
| [Accepted mapping](mark-mapping.json) | Seven box amendments, three appended fronts, no deletions and no invented corners |
| [Independent native review](annotation-review/independent-review.md) and [root receipt](annotation-review/root-review.json) | All eight mark/native panels reviewed before revised outcome scoring |
| [Screenshot line centres](annotation-review/screenshot-line-centres.json) | Coordinate transfer measurements and provenance, not physical subpixel certainty |
| [Protocol](protocol.json) and [freeze](freeze.json) | Reference and scientific replay frozen before new scoring |
| [Nominal verification](nominal-verification.json) | Exact reproduction of all 80 R110 image scores and 2652 reference cases |
| [Summary](summary.json) and [all cases](replay-details.json.gz) | All four R104 output sets, old/new assignments, adverse effects and corners |
| [Current primary and transitions](current-primary-and-changes.json) | Stable current miss/duplicate identities and changed output categories |
| [Independent replay check](independent-replay-review.md) | Separate label-token, geometry, owner, aggregate and transition reconciliation |
| [Versioned reference](../../../../data/reviews/fronts-2026-12-03-r111/manifest.json) | Exact exported label bytes and stable existing identities and appended targets |

The replay performs 80 old-reference image scores and 80 new-reference scores, with no sensitivity sweep or model call. Its independent assignment check covers all 160 executions. A separate reviewer checks 656 unedited rows byte-for-byte and all 663 existing corner-token sequences. All 2737 saved prediction/anchor records remain unchanged. The primary's total extras rise from 21 to 23; the lower duplicate count includes a duplicate-to-other reclassification, not output removal.

## Current-case mechanism record

| Evidence | Purpose |
| --- | --- |
| [Mechanism findings](mechanism/mechanism-findings.md) | Complete interpretation, case table, component trade-offs and limitations |
| [Cohort](mechanism/mechanism-cohort.json) | All 11 current misses, duplicate pair, two suppressors and fixed controls; 32 rows, 31 measured anchors |
| [Protocol](mechanism/mechanism-protocol.json) and [freeze](mechanism/mechanism-freeze.json) | Fixed inputs, native source, objective, gates, budget and restoration contract |
| [Preparation history](mechanism/preparation-history/) | Initial metadata/restoration refinement and the later prospective two-suppressor addition, all before model execution |
| [Static scientific review](mechanism/static-scientific-review.md) | Independent pre-execution comparison with pinned native classification sources |
| [Saved suppression ledger audit](mechanism/saved-suppression-competitors.json) | Both actual surviving suppressors and all three eligible removed native outputs; no new NMS application |
| [Assignment correspondence](mechanism/assignment-correspondence.json) | Native-owned anchors versus selected recognition candidates and classifier levels |
| [Execution](mechanism/mechanism-execution.json), [runtime](mechanism/mechanism-runtime.json), [all results](mechanism/mechanism-results.json) | Exactly nine forwards, 140 component gradients, nine native gradients, nine direct-logit gradients and 31 Jacobians |
| [Independent arithmetic](mechanism/independent-arithmetic-review.md) and [full review values](mechanism/independent-arithmetic-review.json) | 173880 scalar derivatives, 28 groups, 31 Jacobians, per-level support and both margins |
| [Recovery receipt](mechanism/asset-recovery.json) and [optional reproduction](mechanism/reproduce.md) | Exact R104 return/checkpoint assets and pinned CPU runtime |

Each original-image record `new_000XXX-mechanism.json` has its paired raw array in [mechanism/](mechanism/). Eight NPZ files are stored directly. The 13,707,195-byte `new_000008-mechanism.npz` is stored as two numbered binary parts because its base64 upload exceeds the connector's 16 MiB request limit. The [part manifest](mechanism/array-parts.json) binds the original size, SHA-256, Git blob identity and both part hashes. Follow the [reconstruction command](mechanism/reproduce.md#restore-the-packaged-array) before a saved-array review. Concatenation restores the exact original NPZ bytes and changes no scientific content.

The nine reconstructed compressed arrays total **78,568,225 bytes**. They retain all native targets, masks, classifier gradients and selected Jacobians, including adverse cases. No raw derivative is dropped for a favorable summary. The corresponding `new_000XXX-parity.json` files preserve the pre-derivative inference gates. The executed runner's source hash is fixed in the final freeze. This transport-only packaging follows the fully reviewed local preparation `0af4ce5b097091ebefe99c0e17ec8909f4dd50e0`. Its scientific protocols, recorded hashes and completed results remain unchanged.

Eight of ten eligible missed candidates have upward combined classifier directions; two point downward. Both eligible-minus-suppressor logit margins improve locally. Both surviving duplicate outputs rise, with the extra rising more. A native-background alternative is not a claim that its annotated cassette is physically false. All complete controls are on classifier level 1, so their aggregate contrast with mostly level-0 missed probes cannot isolate visibility. None of these derivatives is a finite update, historical AdamW replay or recognition gain.

## PDF and thesis support

- [PDF coverage](pdf-coverage.json), [structural QA](pdf-structural-qa.json), [visual QA](pdf-visual-qa.json) and [delivery identity](pdf-delivery.json) bind all 13 rendered and inspected pages, including 24 lossless embedded-pixel checks.
- [Focused literature](literature-note.md) connects ObjectLab, YOLOv10, GFL and versioned BatchNorm documentation to specific methodological distinctions.
- [Next diagnostic](next-diagnostic.md) is a prospective normalization-statistics design. It was not executed in this study.
- The preceding [actual TRAIN-membership audit](../annotation-amendments-r110/training-membership-audit.json) establishes that these photographs are validation-only in R104. They do not themselves create a new TRAIN-label treatment.

The R100 Word manuscript and its rendered validation remain intact. Current research and requirements are updated in companion records and entry guides. These repeatedly inspected photographs remain development evidence.

## Optional saved-output reproduction

From a full checkout, use fresh output paths so the published evidence is preserved. This part needs Python and the pinned source snapshots already in the repository; it does not load Torch or a model.

```bash
python scripts/review_annotation_clarifications_r111.py freeze \
  --mapping docs/thesis/evidence/annotation-clarifications-r111/mark-mapping.json \
  --attachment-manifest docs/thesis/evidence/annotation-clarifications-r111/attachment-manifest.json \
  --output /tmp/r111-replay-reproduction

python scripts/review_annotation_clarifications_r111.py execute \
  --mapping docs/thesis/evidence/annotation-clarifications-r111/mark-mapping.json \
  --attachment-manifest docs/thesis/evidence/annotation-clarifications-r111/attachment-manifest.json \
  --output /tmp/r111-replay-reproduction \
  --reference-output /tmp/r111-reference-reproduction
```

The mechanism reproduction is optional and already completed here. Its asset recovery and environment costs are separate from the approximately 17.731 seconds of measured image computation. No new GPU notebook is required to use these results. Re-running a sealed experiment should use a fresh directory and a new execution record, rather than overwrite the published one.

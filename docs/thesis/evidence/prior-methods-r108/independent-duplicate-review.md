# Independent review of R108 duplicate-pair geometry

The independent verifier reads the returned predictions, saved matching, R102 labels and earlier extra ledger directly. It imports no production runner, performs no model or derivative operation, and retains existing matching rather than rerunning recognition. All 24 bound input identities, the production protocol/runner identities and both output hashes agree.

The verifier checks all **30,785** retained same-class prediction pairs using independent scalar geometry and exact rational comparisons on the saved binary64 coordinates. Every pair has IoU at most 0.50. The nominal scalar and exact-rational pair IoUs have maximum difference zero. All **2,466** extra/reference overlaps and duplicate-owner sets reproduce; maximum overlap discrepancy is `5.88418203051333e-15`, below the existing `1e-12` threshold. Reference centers and extents are scaled separately in this verifier, accounting for harmless nominal rounding differences.

| Reference owner | Duplicate / matched anchor | Duplicate/reference IoU | Matched/reference IoU | Prediction-pair IoU | Left / right point distances |
| --- | --- | ---: | ---: | ---: | ---: |
| new_000089/R049 | 9861 / 9863 | 0.510924 | 0.739895 | 0.412061 | 26.043 / 1.562 px |
| new_000089/R041 | 9195 / 16998 | 0.507476 | 0.691462 | 0.476309 | 2.333 / 31.807 px |

The two formal duplicate/reference predicates hold, while both prediction pairs fall below the current suppression threshold. Each reference has one unknown corner. The close corresponding corner passes the existing confidence/coordinate rule for both predictions; the opposite corners fail its confidence threshold and disagree. Neither pair satisfies the historical requirement for two accepted corners. Both reference owners remain detected in the generic arm, which has no formal duplicates. These are reference-relative findings, not proof of physical ownership from original pixels.

| Primary arm | Retained outputs | Same-class pairs | Matches / misses | Duplicates | Other extras | Other-extra overlap bins: zero, (0,.10), [.10,.25), [.25,.50) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Supplied | 678 | 15,531 | 650 / 8 | 2 | 26 | 9, 3, 2, 12 |
| Generic | 675 | 15,254 | 645 / 13 | 0 | 30 | 7, 6, 6, 11 |

All 1,353 retained detection confidences are finite and strictly greater than 0.25. All box coordinates are finite and within the image bounds. All 2,706 predicted corner coordinates and confidences are finite and within their allowed ranges. The only nonpositive-area boxes are two generic other extras: `new_000008/A136` and `new_000056/A58`, both with zero height at the top edge. Their four predicted corner confidences all exceed 0.50; passing a corner-confidence threshold does not establish a valid positive-area box. They remain included in the 30 generic other extras and its zero-overlap bin; no validity filter is silently applied.

The audit therefore supports the note's explanation of why the historical filter cannot act after current suppression. It does not test a replacement filter, lower threshold or one-corner rule. Other-extra overlap bins do not certify background or resolve missing annotations. No original pixels were available for a physical ownership judgment.

The revised main synthesis, edge note and next-diagnostic design were also reviewed for material overclaim. Their distinction between derivative attribution, source provenance, recognition outcomes and design-only follow-up is appropriate. No material wording correction is required.

See the [complete independent result](independent-duplicate-review.json) and [standalone verifier](../../../../scripts/verify_duplicate_pairs_r108.py) for the reproducible checks and verifier hash. The verifier was copied byte-for-byte from the separate review workspace; only this note's links were adapted to their repository locations.

Optional reproduction, writing a new result:

```bash
python3 -B scripts/verify_duplicate_pairs_r108.py \
  --repo . --return-root /path/to/verified-pr181-return \
  --output /path/to/new-independent-duplicate-review.json
```

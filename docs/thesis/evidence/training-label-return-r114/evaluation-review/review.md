# Independent R114 evaluation review

**Result: passed.** The returned measurements and complete detail records reproduce exactly from the frozen source. A separately implemented scalar review also reproduces all discrete suppression, matching, duplicate-owner, endpoint, complete-pair, aggregate and paired-change results for all 80 image/output sets. The largest numerical difference is 4.44e-16, caused by an equivalent direct-area IoU calculation. The review imported no Torch, torchvision or Ultralytics and made no model calls.

The verified returned commit is `b8afadf45667d936866471ad812a8bdc502f7b69`; the frozen execution source is `c9390e0f4f03ec1fce69006091f5bdade5ac085f`. All 111 source files and all 20 R111 reference label files match their recorded hashes.

## Observed development results

The fixed cohort contains 666 fronts, 1226 known endpoint slots and 583 completely annotated fronts on 20 photographs.

| Head and arm | Misses | Formal duplicate extras | Other extras | Complete pairs within 5 px | Complete pairs within 10 px | Available known endpoints |
|---|---:|---:|---:|---:|---:|---:|
| one2one reference | 11 | 3 | 18 | 567/583 | 582/583 | 1212/1226 |
| one2one candidate | 10 | 0 | 15 | 570/583 | 583/583 | 1213/1226 |
| one2many reference | 8 | 3 | 28 | 570/583 | 582/583 | 1216/1226 |
| one2many candidate | 7 | 1 | 24 | 571/583 | 583/583 | 1217/1226 |

The primary head gains `new_000008/R036` and `new_000010/R034`, both with zero known corners, and loses `new_000008/R033`, which has one known corner. Every completely annotated front is detected in both arms. Thus the net detection gain concerns partial fronts; the complete-pair threshold gain is a separate outcome on already detected fronts. The primary 5 px complete-pair change comprises eight gains and five losses.

## Common-available endpoint tradeoff

An endpoint is common-available when the same R111 image/front/semantic slot is known and has a matched, finite, in-frame prediction with endpoint confidence at least 0.5 in both arms. This compares reference identities; the neural anchor need not be identical.

| Quantity | one2one | one2many |
|---|---:|---:|
| Common endpoints | 1211 | 1213 |
| Reference-only available | 1 | 3 |
| Candidate-only available | 2 | 4 |
| Unavailable in both | 12 | 6 |
| Median error, reference → candidate | 1.596637 → 1.805324 px | 1.563804 → 1.635229 px |
| 95th percentile error, reference → candidate | 3.756217 → 3.855283 px | 3.636163 → 3.768153 px |
| Mean paired change, candidate − reference | +0.145227 px | +0.070978 px |
| Lower / higher individual error | 503 / 708 | 558 / 655 |
| Photographs with lower / higher mean error | 3 / 14 | 6 / 11 |

All 17 nonempty development photographs contribute common endpoints. Endpoints on the same photograph are correlated; these counts are descriptive and are not independent statistical replicates. Common-available endpoints are a conditioned set, so availability and all-known threshold outcomes are retained alongside this comparison in `common-endpoint-analysis.json` and the compressed delivery `endpoint-pairs.json.gz`.

## Review of the root diagnostic

The reviewed frozen protocol hash is `57024f898a46ddc8bbe98996771f0087904fb1e622fcb0ceae235ab5d5e14073`. The reviewed analysis-script hash is `047c552ca402001defaaaa62ff9ba1f4251bb6b4f1cebe6e618d730900cda94a`.

Independent checks verified all 80 decoded-array hashes, all 40 primary native-stage and inverse-letterbox mapping diagonals, all 1332 per-front stage records, and all 1547 native records in the two already-executed hybrids. Both donor pools are proper, monotonically ordered top-300 sets; no adjacent pool scores are tied. The minimum dense score distance from 0.25 is 0.000200406, and the minimum dense box-IoU distance from 0.5 is 0.000002646. None of the recorded decisions depends on numerical equality at those cutoffs.

| Existing condition | Misses | Duplicate extras | Other extras | Complete pairs within 5 px |
|---|---:|---:|---:|---:|
| Candidate geometry, reference scores and pool | 11 | 0 | 17 | 566/583 |
| Reference geometry, candidate scores and pool | 10 | 4 | 17 | 564/583 |

Both hybrids reproduce the entire detected-reference set of their score donor. This is a result of these two saved-output interventions. It does not establish a general causal decomposition of label training. The score donor changes the score vector, strict-gate selection, top-300 pool and downstream order jointly. The geometry donor includes box coordinates, keypoint coordinates and keypoint confidence channels. Shared anchor indices align spatial outputs, not physical object identities.

The actual primary earliest-failure counts are reference: nine score-gated, one suppressed, one lacking any box with IoU at least 0.5; candidate: eight score-gated, one suppressed, one lacking eligible geometry. These are conditional descriptions of current predictions. No above-threshold eligible box is lost to top-300 in either actual arm, so increasing that limit has no observed recall benefit here.

All three original formal duplicate anchors remain above score 0.25 in the candidate and are removed by the fixed postclip suppression. For two of them, candidate geometry at that same anchor also falls below IoU 0.5 with the former reference owner. Consequently, zero formal duplicates must not be interpreted as proof that every physically redundant prediction was removed.

## Receipts and scope

- `receipt.json`: exact frozen replay, independent full scalar arithmetic review, input/source hashes and artifact hashes.
- `root-diagnostics-review.json`: independent review of dense stages, existing hybrids, common endpoints and same-anchor duplicate fates.
- `measurements.json`, `changed-fronts.json`: independently reconstructed measurements and detection changes.
- `common-endpoint-analysis.json`, `endpoint-pairs.json.gz`: both heads, all known slots, paired changes and per-image descriptive error summaries.
- `verify_saved_evaluation.py`, `review_root_diagnostics.py`: portable independent review programs.

The review makes no recommendation to promote a checkpoint. The reused development cohort, one training seed and bundled two-file label intervention leave generalization, repeatability and correction-specific effects unresolved. No additional hybrid conditions, model loads, forwards, optimizer updates, repository edits or publication actions were performed for this review.

## Reproduction

Use the reviewed repository checkout and the recovered R113 evidence root, whose direct children include `staging.json`, `source/`, `references/` and `evaluation/`. Set all paths explicitly. The first program uses the Python standard library; the second also requires NumPy. Both prohibit importing Torch, torchvision or Ultralytics.

`R114_ANALYSIS_OUTPUT` points to the directory containing the five existing R114 diagnostic files: `summary.json`, `actual-extras.json`, `all-reference-stages.json.gz`, `common-endpoint-errors.json.gz` and `counterfactual-details.json.gz`. It can point to the published evidence directory or a separately reproduced analysis-output directory. The review verifies those files; it does not introduce further hybrid conditions.

```bash
export R114_REPO=/absolute/path/to/dl
export R114_EVIDENCE=/absolute/path/to/recovered-r113-evidence
export R114_REVIEW_OUTPUT=/absolute/path/to/fresh-review-output
export R114_ANALYSIS_OUTPUT="$R114_REPO/docs/thesis/evidence/training-label-return-r114"
python "$R114_REPO/docs/thesis/evidence/training-label-return-r114/evaluation-review/verify_saved_evaluation.py"
python "$R114_REPO/docs/thesis/evidence/training-label-return-r114/evaluation-review/review_root_diagnostics.py"
```

The first program regenerates all review data and `receipt.json`. The second reads the first program's common-endpoint output and writes `root-diagnostics-review.json`. Output paths are independent of program paths, and receipts hash the actual executing program files. The portability revision leaves all five previously produced measurement/data artifacts byte-identical. No frozen scoring or diagnostic protocol was changed.

### Compressed endpoint-pair delivery

The published `endpoint-pairs.json.gz` contains the complete 2452 known endpoint-slot records across both heads. Its gzip payload is 78,602 bytes, SHA-256 `d53b6371990907e016daa46c167d9a2021e342292af415451ed29787f5e73c63`. Decompressing it yields exactly 1,293,612 bytes of `endpoint-pairs.json`, SHA-256 `e5917b3db5841dc194da28a291c2ce380cf0f52a9dc12b32e8ecceabbd07e6a8`. Both identities are recorded in `receipt.json`; the uncompressed source does not need to be duplicated in the repository.

For a delivered file in the current directory, verify the compressed hash and then hash the exact decompressed bytes without JSON reserialization:

```bash
sha256sum endpoint-pairs.json.gz
gzip -dc endpoint-pairs.json.gz | sha256sum
```

Reproduction writes both forms to the requested review-output directory. The uncompressed-byte hash remains the content identity if another Python/zlib version produces a different valid gzip encoding.

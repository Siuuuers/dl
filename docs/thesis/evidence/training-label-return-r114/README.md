# Verified training-label return and output-stage investigation

3 December 2026, Asia/Hong_Kong.

The completed R113 pair returned in [PR191](https://github.com/Siuuuers/dl/pull/191) gives primary misses/duplicate extras/other extras of **11/3/18 for the fresh control and 10/0/15 for the corrected-label candidate**. All packaging, training-contract and numerical reviews pass. Complete-pair success improves at 5 and 10 pixels, while common-endpoint distance worsens. See the [research synthesis](../../research-training-label-return-r114.md) for the interpretation and every adverse transition.

## Immutable inputs

| Binding | Identity |
| --- | --- |
| Returned public commit | `b8afadf45667d936866471ad812a8bdc502f7b69` |
| Return directory | [results/l4/baomai-training-labels-r113-l4-001](https://github.com/Siuuuers/dl/tree/b8afadf45667d936866471ad812a8bdc502f7b69/results/l4/baomai-training-labels-r113-l4-001) |
| Executed training source | `c9390e0f4f03ec1fce69006091f5bdade5ac085f` |
| Published preparation checkout | `a15ddaf8b2f40b4d98cd358b0d15520f96d80a68` |
| Inner evidence archive SHA-256 | `4058794c17ac7fc75cdc23bf2b5d3051fb0c9fa849c22de8da896de21d2c14d1` |
| Control model SHA-256 | `43bbe3e276a91aa55e0ad7ceb88b268df324fa05971e605006b3519c5a77d8ff` |
| Candidate model SHA-256 | `8f80e4ed6746f1dd2e7d23b524954f04c548c98cd8a999e6015861ab3b23222f` |
| R114 analysis protocol SHA-256 | `57024f898a46ddc8bbe98996771f0087904fb1e622fcb0ceae235ab5d5e14073` |

The source return already stores all wrapped evidence/model parts. This review does not duplicate the large archive or models. The [recovery summary](recovery-summary.json), [archive verification](evidence-recovery.json) and [model verification](model-recovery.json) retain the 12 Git blob identities, 10 wrapper/member checks and 506 inventoried archive-member checks. Recover the public parts into a separate analysis directory, use manifest order, verify every wrapper and member before concatenating, then verify the complete archive/model hashes above.

## Training integrity

The [independent training review](training/README.md) and [audit receipt](training/training-audit.json) inspect both complete consumed-batch traces, labels, initialization inventories, source snapshots, gate receipts and 200-epoch CSVs. All 142 images appear 200 times in each arm. Paired image tensors and order agree, as do all 28000 untreated-image supervision records. Both runs contain 463 optimizer updates. The two corrected label files are the only intended data differences.

The [image114 trace decomposition](training/image114-treatment.json) retains all 200 presentations: 122 with one fewer candidate row, 67 equal-row-count box differences and 11 identical transformed supervision descriptions. These are distinct from image exposure. The exact native transformation that removed a particular annotation difference is not reconstructed from hashes.

The [audit program](training/audit_training_r114.py) and [inert checkpoint reader](training/inspect_checkpoint_r114.py) preserve the checks. The [reference](training/checkpoint-reference.json) and [candidate](training/checkpoint-candidate.json) storage audits reconstruct all 879 final state tensors and match evaluation state hashes without importing Torch or executing a model. The two initial audit-schema corrections are retained in [the first audit log](training/audit-first.txt) and [the checkpoint-schema log](training/audit-checkpoint-schema.txt), followed by [the passing audit log](training/audit.txt). They changed the new reviewer's schema assumptions, not the frozen experiment contract.

## Returned scores and independent arithmetic

- [Summary and complete paired changes](summary.json), including all four actual output sets and both synthetic conditions.
- [Independent evaluation review](evaluation-review/review.md) and [receipt](evaluation-review/receipt.json).
- [Independent scalar reviewer](evaluation-review/verify_saved_evaluation.py).
- [Independent dense-stage/hybrid reviewer](evaluation-review/review_root_diagnostics.py) and [its receipt](evaluation-review/root-diagnostics-review.json).
- [Both-head common-endpoint analysis](evaluation-review/common-endpoint-analysis.json), [all endpoint rows](evaluation-review/endpoint-pairs.json.gz), [detection transitions](evaluation-review/changed-fronts.json) and [reconstructed measurements](evaluation-review/measurements.json).

The frozen scorer reproduces the full returned measurement and details objects exactly. Separate scalar suppression/matching arithmetic verifies all 80 image/output sets and 115332 numeric values, with maximum discrepancy 4.44e-16 from an equivalent IoU formula and identical discrete outcomes. All 111 runtime sources and 20 reference label files match. The review imports no Torch, torchvision or Ultralytics.

On the 1211 primary endpoint slots available in both arms, 503 errors decrease and 708 increase. Median error rises from 1.596637 to 1.805324 pixels, and mean paired error increases by 0.145227 pixels. Availability gains/losses and the all-known denominator remain separately available. Compressed endpoint rows preserve the original JSON bytes after decompression.

## Bounded saved-output experiment

The [protocol](protocol.json) was frozen before computing either score/geometry swap. The [analysis script](../../../../scripts/analyze_training_label_return_r114.py) verifies all five input hashes, all 80 decoded-array hashes, all 40 primary native-stage reconstructions and exact baseline scoring first. It preserves the score donor's native top300 pool/order, the geometry donor's boxes and all keypoint channels, and the existing output rules.

| Geometry/keypoints | Scores/native pool | Misses | Duplicates | Other extras | Pairs within 5 px |
| --- | --- | ---: | ---: | ---: | ---: |
| Control | Control | 11 | 3 | 18 | 567 |
| Candidate | Control | 11 | 0 | 17 | 566 |
| Control | Candidate | 10 | 4 | 17 | 564 |
| Candidate | Candidate | 10 | 0 | 15 | 570 |

The [full hybrid records](counterfactual-details.json.gz) retain predictions, anchors, suppression, assignments, endpoints and per-reference changes. Independent donor reconstruction verifies all 1547 hybrid native records. All detection identities follow their score donor in these two conditions. Effects may interact. These synthetic combinations are not trained models or a causal decomposition of the training treatment.

The root analysis was replayed once after adding the already declared duplicate-fate fields and representing zero-overlap reference identities as null. This repeated the same two frozen conditions and the same 40 image/condition combinations. There were 80 root hybrid image scores across the two invocations, plus separate independent verification, with no additional hypothesis, threshold or model computation. [Execution history](execution-history.json) distinguishes unique conditions from repeated deterministic arithmetic. The per-invocation `work` counters in `summary.json` describe the final analysis pass.

## Complete residual evidence

- [All 1332 reference/arm stage records](all-reference-stages.json.gz), including no-geometry cases.
- [Every actual unmatched primary output](actual-extras.json), including its numeric reference overlap without inferred physical ownership.
- [All 1211 common primary endpoint pairs](common-endpoint-errors.json.gz).
- [Original pixels for both gains and the new loss](visual/detection-transitions-original-pixels.png).
- [One eligible proposal suppressed by a higher-scored extra](visual/suppression-linked-miss-extra-original-pixels.png).
- [All ten remaining candidate misses](visual/candidate-ten-misses-original-pixels.png).
- [All fifteen candidate other extras](visual/candidate-fifteen-extras-original-pixels.png).
- [Panel notes](visual/review-notes.md), [pixel/crop provenance](visual/panel-provenance.json), [portable renderer](visual/build_review_panels.py) and [portable reproduction check](visual/portable-renderer-check.json).

All four final panels were visually inspected. They retain exact original pixels, source coordinates and explicit unknown-corner semantics. Twelve source photographs are used and hash-verified for the selected panels. Final-output overlays are distinguished from dense proposals. No label changes are derived from these model outputs.

## Reproduction

Recover the evidence archive into an absolute directory, keeping its original `evaluation`, `source`, `references`, `reference`, `candidate`, `datasets` and other members. Use the reviewed source checkout and NumPy. The main analysis needs no model binary, GPU or deep-learning import:

```bash
python scripts/analyze_training_label_return_r114.py \
  --repo /absolute/path/to/dl \
  --evidence /absolute/path/to/recovered/evidence \
  --output /absolute/path/to/r114-analysis
```

The independent evaluation programs accept explicit task-specific environment paths, documented in their [review](evaluation-review/review.md). Their calculations cover the same returned conditions and do not generate new treatments. The training review additionally reads both recovered model binaries and the exact native source bytes without executing either model.

Render the panels using the original hash-matched development PNGs:

```bash
python docs/thesis/evidence/training-label-return-r114/visual/build_review_panels.py \
  --evidence /absolute/path/to/recovered/evidence \
  --images /absolute/path/to/original/val \
  --analysis /absolute/path/to/r114-analysis \
  --output /absolute/path/to/r114-figures
```

The portable rendering rerun preserves all four PNG hashes. The R114 analysis and review add zero model loads, forwards or optimizer updates. They change no application default, training label, architecture or loss. The raw return separately records the completed training and 40 final offline image forwards. A second paired seed remains a proposed confirmation, with no new notebook or experiment claimed here.

The [document and artifact validation](document-validation.json) records syntax, JSON, source/receipt hash agreement, all four image checks, relative repository links and whitespace review. Independent training and numerical reviewers also checked the research chapter's claims and interpretation.

## Research sources

[Primary-source links and roles](sources.json) support the research companion's use of TIDE, Generalized Focal Loss and benchmark-variance research. The [independent augmentation trace note](augmentation-trace-note.json) supports the 122/67/11 distinction. Paper motivation, measured output behavior and untested training mechanisms remain separate claims.

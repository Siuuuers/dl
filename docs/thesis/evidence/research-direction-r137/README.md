# R137 evidence: research direction and next review queue

26 December 2026, Asia/Hong_Kong.

This package contains two executed source-bound operations and a research decision. Neither operation trains or evaluates a newly changed recognition policy.

## Executed operations

1. [Failure-cohort synthesis](failure-cohort.json): authenticates the R116 manifest and all 20 labels, exactly replays R133 image matching and endpoint statistics, joins seven current miss records, and recomputes all eighteen extra/reference overlap relations. It reproduces 659 detections, seven misses and eighteen extras. Dense maxima and counts remain joined R128 evidence, not freshly recomputed dense arrays.
2. [Review selection](review-queue.json): authenticates all 320 original source TXT files and reproduces 12,987 source rows, including 549 one-known and 238 zero-known-corner rows. Excludes the 18 previously reviewed photographs and selects six of the remaining 302 according to the [frozen protocol](review-protocol.json). The six have 251 raw rows and 54 with fewer than two known corners. No image pixels are read and no label is adopted.

The selected identities are `frame_0005`, `frame_0127`, `frame_0179`, `frame_0226`, `frame_0263` and `frame_0363`. Every selected source image hash is inherited from the authenticated intake as metadata. R137 authenticates actual TXT bytes, not newly downloaded image bytes.

The source-only rule is informed by earlier development findings. It has six filename-rank strata and a maximum-incomplete-count priority within each. It does not implement a paper's active-learning algorithm, verify visual diversity, or establish better review yield than uniform selection. The earlier complete-candidate bank has five reviewed incomplete-corner fronts across four photographs and 161 fronts. Comparing that reviewed count with 54 unreviewed source rows would be invalid.

The [live upstream branch check](upstream-heads.json) records all three GitHub branch heads observed on 26 December. They equal the R130/November intake heads. No new upstream branch-head content was identified.

## Reproduction

From a checkout containing the referenced R127–R133 evidence and the authenticated R127 return's `references/r116` directory:

```bash
python scripts/audit_failure_cohort_r137.py \
  --repo-root . \
  --reference-root /path/to/r127-return/evidence/references/r116 \
  --output /path/to/failure-cohort.json
```

The script uses Python's standard library and the existing label parser/scorer. It loads no detector. Its source hashes and inputs are retained in the output. It refuses to replace a differing existing output.

For the queue, obtain the original `box_in_basket/white_box_pose/labels` files from `an94-doll/embedding_vision` at commit `9a6bf2432582af517d789c94eab2ac27e03a304b`. The 320 TXT hashes are checked against the existing intake. Image bytes and the source ZIP are not needed for this selection.

```bash
python scripts/prepare_review_priority_r137.py \
  --repo-root . \
  --source-root /path/to/upstream-checkout \
  --output /path/to/review-queue.json
```

The selector reads its frozen protocol, authenticates three pinned source JSONs, and falls back to their pinned Git objects in a sparse checkout. No threshold, model score, DEV identity or pixel feature is a selection input. The output includes all source counts and excluded identities, all rank intervals, ties and chosen identities. Its ordering and bytes are deterministic for these inputs.

## Validation and limits

[Independent audit](independent-audit.json) records a separate direct parse and recomputation of the source-label census, eligibility, six selections, protocol/source identities and result consistency. The failure-cohort output also matches the independent execution byte for byte. No new detector, native loader, classifier, optimizer or browser execution is claimed.

The new [research note](../../research-direction-r137.md) connects these observations to seven verified primary sources, a two-arm fixed-budget data design, conditional synthesis and the remaining architectural questions. Qualification of the six whole photographs and native transformed-target checks precede a long training run. There is no new GPU notebook to execute for the completed R137 operations.

The same-video development overlap, initializer selection exposure, ambiguous physical ownership, unknown corner semantics and historical manuscript boundaries remain in force. Corner metrics are secondary tradeoffs for a newly trained model. Exact unchanged-coordinate preservation belongs to the rejection-helper experiments, not every future treatment.

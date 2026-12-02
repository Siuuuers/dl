# R106 fixed score-only probe: reject the tested rule

The same-anchor score average reduced some extra detections but increased misses in both initializers. It therefore fails the fixed joint-improvement requirement and is **not adopted**. Its useful result is an observed failure mechanism: raising many dense scores can push an otherwise adequate prediction outside the unchanged top-300 pool, even when that prediction's own score increases.

This is one retrospective operational diagnostic on saved R104 outputs, defined after inspecting the baseline and the [full-cohort geometry audit](geometry-note.md). It is not an independent validation result or a new training run. Both initializers use the same 658 R102 references and the same 583 complete corner pairs throughout. The source arrays, references and inherited scoring code are pinned in [score-protocol.json](score-protocol.json).

## Fixed rule and comparison

For dense anchor index *a*, decode the one-to-one and one-to-many boxes using their respective conventions and map/clip both to original-image pixels. If their box IoU is at least 0.50, replace the one-to-one score with the equal arithmetic mean of the two float32 scores. Otherwise retain the original one-to-one score. Each anchor keeps its original one-to-one box, class and keypoints. Recompute the top 300, retain scores strictly greater than 0.25, and apply the existing added hard suppression at IoU strictly greater than 0.50.

No reference box, corner, visibility count or identity enters that rule. There is no nearest-box association, maximum-score variant, weight search, cutoff sweep or pool-cap change. The overlap gate indicates agreement between two predictions from the same model; it does not establish correct visible extent or independent corroboration.

The earlier [R93 paired-box experiment](../../training-batch-and-fusion-results-r93.md) and [R94 corner-corroborated experiment](../../research-next-hypotheses-r94.md) associated already selected rows, averaged their box coordinates and retained one-to-one scores. Here the question is whether changing **dense scores** helps while preserving geometry at each anchor. This can change selection and suppression order, so the final selected geometry need not stay the same.

The protocol was written and hashed in a separate write-only step before candidate execution. Its SHA-256 remained `c8f1549d90120634f23cc471526a6fdaa215d4a78d0d838072cfdac2ef7bb10f`. Exact baseline replay was required before constructing the candidate: all 40 one-to-one image/initializer top-300 orders, selected identities, preclip records, mapped records, suppression results and complete scoring details agreed. All 80 decoded-array hashes were verified. No unresolved top-300 or boundary ties occurred in the baseline or candidate. See [score-validation.json](score-validation.json).

## Paired recognition outcomes

Each cell gives baseline → score-average candidate. Misses and extras are counts over the fixed 658-reference evaluation. Each corner-success count has the unchanged denominator of **583 complete pairs**.

| Initializer | Misses | Duplicate extras | Other extras | Both corners within 5 px | Both corners within 10 px |
|---|---:|---:|---:|---:|---:|
| Supplied | 8 → **10** | 2 → 1 | 26 → 16 | 573 → 573 | 582 → 582 |
| Generic | 13 → **19** | 0 → **2** | 30 → 23 | 560 → **552** | 583 → **577** |

Empty-image outputs remain 0 in both initializers. Invalid outputs remain 0 for supplied and 2 for generic. These outcomes were retained in the scoring rather than silently discarded. [score-summary.json](score-summary.json) contains the complete paired identities and subgroup outcomes.

The supplied initializer gains `new_000008/R033` and `new_000089/R048`, but loses `new_000009/R049`, `new_000009/R055`, `new_000011/R058` and `new_000088/R043`. The generic initializer gains no references and loses the six references listed below. All these detection gains and losses concern partial references; all 583 complete references remain detected in both candidate arms.

Among references detected in both conditions, the matched anchor changes for **13 supplied** and **184 generic** references. This matters even though coordinates at each anchor were preserved. For supplied, the five- and ten-pixel success identity sets are unchanged. For generic, five-pixel successes gain one identity and lose nine; ten-pixel successes lose six with no gains. The final selected representatives therefore explain how score-only processing can damage corner accuracy without averaging or editing any coordinate.

## Newly introduced pool crowding

Each initializer has 386,400 dense anchors: 19,320 anchors per view across **20 evaluation views**. The following totals aggregate those views; they are not counts for one image or final detection counts.

| Initializer | Same-anchor box support, IoU ≥ 0.50 | Dense scores > 0.25, baseline → candidate | Upward / downward cutoff crossings |
|---|---:|---:|---:|
| Supplied | 361,096 / 386,400 | **787 → 5,947** | 5,168 / 8 |
| Generic | 236,551 / 386,400 | **857 → 6,109** | 5,299 / 47 |

The operational rule promotes many predictions before the unchanged top-300 restriction. The post hoc reference-conditioned audit then asks where each gained or lost reference has eligible geometry, using the unchanged evaluation IoU threshold of 0.50. All four new supplied misses have eligible boxes above the score cutoff, but none enters the top 300. Their highest eligible modified score and rank are:

| Lost supplied reference | Highest eligible score | Rank within its image |
|---|---:|---:|
| `new_000009/R049` | 0.409721 | 363 |
| `new_000009/R055` | 0.402981 | 372 |
| `new_000011/R058` | 0.399716 | 417 |
| `new_000088/R043` | 0.434835 | 311 |

For the first three, the original matched anchor's score rises: 0.352361 → 0.409721, 0.371913 → 0.402981 and 0.394753 → 0.399716. Its rank nevertheless becomes insufficient. The fourth score falls from 0.466177 to 0.434835 but remains above the cutoff. These are failures at the pool restriction before suppression can operate on the eligible boxes.

The generic losses separate as follows:

| Lost generic reference | Highest eligible score | Rank within its image | Observed sufficient bottleneck |
|---|---:|---:|---|
| `new_000008/R007` | 0.202428 | 307 | No eligible score above 0.25; best also outside top 300 |
| `new_000008/R035` | 0.236428 | 290 | No eligible score above 0.25 |
| `new_000009/R050` | 0.351810 | 455 | Eligible above-cutoff boxes outside top 300 |
| `new_000011/R056` | 0.424999 | 329 | Eligible above-cutoff boxes outside top 300 |
| `new_000011/R059` | 0.381276 | 445 | Eligible above-cutoff boxes outside top 300 |
| `new_000088/R043` | 0.423816 | 361 | Eligible above-cutoff boxes outside top 300 |

The diagnostic gives score insufficiency priority when no eligible box exceeds the cutoff; this is a sufficient bottleneck classification, not a claim that thresholding precedes top-300 selection. In particular, `new_000008/R007` fails both conditions. The rule and pool cap were not altered after these results.

## Interpretation and reproduction

The head-score observation motivated this specific test, but higher partial-reference scores alone did not predict a useful combined detector. The larger dense-score population changes competition for a finite pool and changes representatives at suppression/matching. The tested rule is rejected; these outputs do not establish that every possible cross-head score method would fail. No further candidate, pool-cap sweep, training run, model forward or annotation edit was performed for this probe.

From the repository root, with the verified R104 return extracted at `RETURN_ROOT`, write a new audit directory so the committed evidence remains intact:

```bash
python3 -B scripts/probe_head_scores_r106.py --return-root RETURN_ROOT --output /path/to/new-score-audit --write-protocol-only
python3 -B scripts/probe_head_scores_r106.py --return-root RETURN_ROOT --output /path/to/new-score-audit
```

The final script SHA-256 is `344f30395047a873b2c7b5fd83f97af5c2ab8ebd2a9606656ec2a9fb57fcc0e5`. [score-support.json](score-support.json) records per-image counts and pool changes. Deterministic [score-details.json.gz](score-details.json.gz) preserves candidate scoring, prediction identities, complete top-300 orders and exact old/new scores for the union of baseline and candidate pools. The summary's `changed_case_stage_audit` supplies the later reference-conditioned explanation; it is not an input to the operational transformation.

# Independent audit of the PR165 frozen-assignment return

This audit recomputes saved-output evaluation and case-level scalar mechanisms from the returned raw cache. It makes zero new model forwards and makes no recognition-improvement claim. The machine-readable record is [`audit.json`](audit.json).

## What was independently checked

- Exact recorded membership: 40 distinct checkpoint/image calls, 80 branch-images, and 160 assignments, each with 19,320 anchors (3,091,200 assignment entries).
- All 1,410 archived operating outputs map uniquely and without collisions inside the fixed 0.01 pixel / 1e-5 probability bounds. Maximum observed coordinate difference is 0.000244140625 px and probability difference 3.1590461731e-06. Only 7 records are bitwise equal; bounded correspondence must not be described as bitwise equivalence.
- Native foreground/owner constraints, all raw array dimensions, q ranges, and normalized native q were independently checked. NumPy q reconstruction maximum absolute error: 0.
- All 2,820 case rows reproduce their four scalar losses and direct logit derivatives; maximum numerical difference 8.67361737988e-19. Every original-category case-group count and scalar sum reproduces.
- All eight reference/checkpoint/output-rule evaluations were rerun. Maximum-cardinality matching agrees with official matching in every image, with zero multiply eligible outputs at reference IoU >= 0.50.
- Frozen parameter/buffer hash receipts, support-case statuses, and the 80 producer replay rows are internally consistent. This does not amount to observing or repeating the past model execution.

**Numerical scope:** Torch is absent locally. Exact native Torch FP32 sigmoid/BCE/NMS replay was not rerun here. Independent NumPy/float64 scalar calculations and NumPy normalized-target calculations were tolerance checked; package and raw-byte integrity are handled by the companion package audit.

## Fresh detection counts

| Reference | Checkpoint | Output rule | Missed | All extras | Duplicate extras | Other extras |
|---|---|---|---:|---:|---:|---:|
| r50 | native | unchanged | 18 | 49 | 4 | 45 |
| r50 | native | additional_nms_050 | 23 | 26 | 0 | 26 |
| r50 | qfl | unchanged | 12 | 83 | 17 | 66 |
| r50 | qfl | additional_nms_050 | 16 | 42 | 0 | 42 |
| r73 | native | unchanged | 21 | 48 | 4 | 44 |
| r73 | native | additional_nms_050 | 26 | 25 | 0 | 25 |
| r73 | qfl | unchanged | 15 | 82 | 17 | 65 |
| r73 | qfl | additional_nms_050 | 19 | 41 | 0 | 41 |

Duplicates are a subset of all extras. These are reference-conditioned box-counting results on the same 20 development photographs.

## Two original duplicates become necessary matches

The retained original-category QFL subgroup contains two rows called `duplicate`, but fresh additional0.50 matching gives **zero final duplicates**. Both rows replace an original matched output that additional suppression removed:

| Image / reference | Suppressed original index | Suppressor index | Pair IoU | Replacement original index |
|---|---:|---:|---:|---:|
| r73/new_000056/R014 | 20 | 19 | 0.658448 | 23 |
| r73/new_000087/R048 | 56 | 55 | 0.674652 | 59 |

Prediction indices here are zero based and match the raw case IDs. Removing these two retained identities because of their **old category** would remove useful final matches.

## Four suppression losses deserve local competition analysis

Relative to QFL unchanged, additional0.50 loses these four fronts under both references. They are not a greedy-evaluator artifact: maximum-cardinality matching cannot recover them from the remaining boxes.

| r73 reference | Removed original index | Suppressor original index | Prediction-pair IoU |
|---|---:|---:|---:|
| r73/new_000010/R031 | 30 | 29 | 0.613752 |
| r73/new_000010/R030 | 38 | 32 | 0.509567 |
| r73/new_000089/R042 | 53 | 51 | 0.629239 |
| r73/new_000089/R043 | 63 | 55 | 0.599125 |

The full QFL0.50 recipe nevertheless gains four fronts and loses two relative to unchanged native. The two additional losses above (new_000010/R030 and new_000089/R043) are original QFL recoveries that the additional filter removes. All six original recoveries remain explicit protection cases in the JSON.

## Fresh remaining extras and useful-output protections

The r73 QFL0.50 final pool contains 41 other extras: 22 native foreground assignments and 19 native background assignments. Eleven of the 22 foreground extras have q > 0.25. These labels describe frozen native supervision, not verified physical identity. A background-only loss change cannot directly change the fixed positive target of those eleven cases.

Four final matched outputs are native background assignments. They must be retained as explicit risk/protection cases when studying a background BCE/QFL mixture:

| Case ID | Matched r73 reference | Score | q |
|---|---|---:|---:|
| qfl/new_000008/P025 | r73/new_000008/R003 | 0.792726 | 0.000000 |
| qfl/new_000010/P019 | r73/new_000010/R023 | 0.863248 | 0.000000 |
| qfl/new_000010/P028 | r73/new_000010/R034 | 0.726139 | 0.000000 |
| qfl/new_000055/P024 | r73/new_000055/R020 | 0.762422 | 0.000000 |

All eleven above-cutoff-target extras have exactly one known corner; their native owners match their greatest-overlap references. Their known-only OKS lies between 0.9758 and 0.9989 while clamped CIoU lies between 0.2078 and 0.4610. This is a concrete box/pose target mismatch in frozen supervision, with no owner-association confusion in this subgroup. Neither native ownership nor evaluator association establishes physical cassette identity.

## Fixed-owner box-quality target calculation

This limited calculation preserves the current native foreground set, owners and eligible pair membership. It replaces mixed CIoU/OKS quality with cached clamped CIoU, recomputes alignment `p^alpha * CIoU^beta`, and recomputes each owner's normalized q. It does **not** rerun native top-k selection or conflict resolution, is not native box-only assignment, and changes no predictions. It also does not apply a changed training target-sum denominator.

| r73 retained other-extra case | Score p | Native q | Fixed-owner box-quality q | Box CIoU | Known-only OKS |
|---|---:|---:|---:|---:|---:|
| qfl/new_000008/P029 | 0.740271 | 0.531909 | 0.026017 | 0.292291 | 0.995684 |
| qfl/new_000009/P050 | 0.770048 | 0.722160 | 0.417009 | 0.446147 | 0.991168 |
| qfl/new_000009/P056 | 0.551597 | 0.429020 | 0.047725 | 0.267434 | 0.975841 |
| qfl/new_000011/P054 | 0.742487 | 0.451839 | 0.036278 | 0.221874 | 0.998766 |
| qfl/new_000011/P055 | 0.714485 | 0.628212 | 0.234874 | 0.378635 | 0.993820 |
| qfl/new_000011/P059 | 0.516023 | 0.635562 | 0.275695 | 0.275696 | 0.995428 |
| qfl/new_000088/P055 | 0.666479 | 0.314886 | 0.001825 | 0.207776 | 0.996700 |
| qfl/new_000089/P047 | 0.784840 | 0.749540 | 0.116081 | 0.461041 | 0.995023 |
| qfl/new_000089/P051 | 0.654785 | 0.314285 | 0.020027 | 0.305339 | 0.998893 |
| qfl/new_000089/P055 | 0.558663 | 0.534891 | 0.091576 | 0.415510 | 0.993404 |
| qfl/new_000090/P046 | 0.718022 | 0.388308 | 0.024857 | 0.410767 | 0.995863 |

In this fixed-owner calculation, 2 of the eleven extra targets remain above 0.25 (native: eleven). Their mean q changes from 0.518237 to 0.117451. Among 41 current final matched one-corner foreground outputs, the count above 0.25 changes from 41 to 38, and mean q from 0.793030 to 0.590068. This is a target response, not a predicted detection change.

| Currently matched one-corner protection | Score p | Native q | Fixed-owner box-quality q |
|---|---:|---:|---:|
| r73/new_000009/R012 | 0.702536 | 0.449505 | 0.109332 |
| r73/new_000010/R024 | 0.820090 | 0.521851 | 0.184578 |
| r73/new_000090/R042 | 0.730112 | 0.313286 | 0.060948 |

| Original r50 recovery | Matched QFL score | Native q | Fixed-owner box-quality q | Survives additional0.50 |
|---|---:|---:|---:|---|
| r50/new_000008/R001 | 0.488101 | 0.762681 | 0.364334 | True |
| r50/new_000010/R014 | 0.266977 | 0.756982 | 0.756982 | True |
| r50/new_000010/R030 | 0.263814 | 0.803580 | 0.344642 | False |
| r50/new_000010/R032 | 0.276723 | 0.826301 | 0.826301 | True |
| r50/new_000011/R059 | 0.262949 | 0.866421 | 0.738878 | True |
| r50/new_000089/R043 | 0.270595 | 0.806887 | 0.605066 | False |

All six original recovery matches retain fixed-owner box-quality q > 0.25. However, new_000008/R001 changes from native q > p to box-quality q < p, reversing the direct score derivative from increasing to decreasing its score. A threshold-only target count would miss this risk. Neither this reversal nor the three matched targets below 0.25 proves a future missed detection; they are prospective protection cases.

## Mechanism and causal boundaries

For q = 0, the QFL/BCE direct logit-gradient ratio is `p² - 2p(1-p) ln(1-p)`. It crosses one at p approximately 0.702363445. A 50:50 background mixture strengthens moderate-score downward pressure but weakens it for higher scores where QFL already has the larger derivative. It does not strengthen every background example.

In the current r73 QFL0.50 pool, this mixture increases downward direct-logit pressure for 17 of the 19 background extras and decreases it for two. All four matched/background cases lie above the crossover and receive weaker downward pressure. This separation supports a prospective ablation, but frozen scalar derivatives do not establish its eventual recognition effect.

For fixed soft target q, BCE and beta2 QFL have the same derivative sign, determined by p-q. Mixing them changes magnitude, not the current target or the one-to-many assignment rule. Aggregate direct derivatives cannot predict shared-parameter cancellation or an optimizer update.

Recommended next analysis is the small, explicit set of competition neighborhoods, the eleven above-cutoff-target other extras, the four matched/background cases, and the six recovered fronts. Candidate training or suppression changes can be tested in a prospective paired experiment using the existing data. Results remain development evidence; an independent capture set would be needed to support broader generalization claims, not to authorize these experiments. Five-pixel corner accuracy remains a secondary description, not an additional selection veto.

## Reproduction

From the repository root, after reconstructing and checking the returned archive with the companion package verifier:

```bash
python scripts/audit_qfl_return_r91.py --return-dir /path/to/extracted --output /path/to/audit-output
```

The script requires NumPy and the existing repository evaluation helpers, uses no Torch/model weights, and records its own SHA256 and numerical runtime in the JSON. It verifies raw NPZ and reference-label hashes and binds every imported repository helper to the frozen source hash map before analysis.

# R94 bounded follow-up evidence

This directory supports [the two-hypothesis research note](../../research-next-hypotheses-r94.md). It does not change the prepared two-arm training experiment or the inference default.

## Findings

- The corner-corroborated mean produces **22 misses / 1 duplicate / 28 other unmatched outputs** on r73, compared with **21 / 1 / 27** for one-to-one and **23 / 1 / 29** for the historical mean. It gains no new front and still loses `new_000009/R051`. The frozen stopping rule rejects it.
- Of 660 overlapping cross-head edges, 640 are selected, 18 fail corner agreement, and two have no jointly confident corner. The summary also separates partial-front support and protects the original recovery identities and useful native-background matches.
- The background exponent-one calculation is a conditional training hypothesis, not a trained model. The maximum scalar finite-difference error across 28 checks is **2.3051 × 10⁻¹¹**. Sixteen foreground fixtures remain unchanged, including four assigned-foreground/zero-quality cases.
- R93's saved gradient-budget aggregates are recomputed, not remeasured. Scores below 0.1 supply **49.50% / 71.34%** of the half-mixture background downward derivative sum on the two late graphs; the empty image supplies only **1.68%** on the mixed graph.

## Reproduce

From the repository root, with the existing NumPy dependency available:

```bash
python docs/thesis/evidence/next-hypotheses-r94/audit.py
```

The frozen protocol SHA-256 is:

```text
1432e8b5af2f58ca30a8dc3957073f3987da267aadff015307f6db1ec3739ca7
```

The protocol was written before the new candidate was scored. R93 failures were already known, so this is a bounded development diagnostic, not a held-out test. The driver verifies all 51 declared input hashes and exactly reproduces the historical associations, mean boxes, and all 80 control image/reference evaluations before reporting the candidate. Both references are scored afresh through the existing scorer. The original return archive is not required and was not independently revalidated by this run.

## Files

| File | Purpose |
|---|---|
| `preregistration.json` | Fixed pairing, scalar checks, stopping rule, input hashes, and scope |
| `audit.py` | Deterministic cached calculation and scalar finite differences |
| `summary.json` | Counts, identity changes, support strata, protected fronts, and verification receipts |
| `cases.json.gz` | Pair decisions and fresh per-image evaluations for both controls and the candidate |
| `scalar-background.json` | Exact scalar values, finite-difference errors, foreground fixtures, and saved-budget recomputation |

All detection thresholds and outputs remain unchanged except for the explicitly evaluated mean box coordinates. The 5 px value constrains fusion pairing only; it does not remove detections or define the primary objective. No new model forward, parameter backward call, optimizer update, threshold search, or deployment occurs.

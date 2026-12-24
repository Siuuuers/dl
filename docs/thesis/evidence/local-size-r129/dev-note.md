# R129: weak proposals and local predicted size

24 December 2026, Asia/Hong_Kong. Exploratory saved-output diagnostic on the existing development photographs.

## Decision

Keep the current score policy. A fixed change from score strictly above 0.25 to strictly above 0.10 recovers five visible fronts but adds 82 extras, including outputs on two reference-empty images. The recovered fragments are often farther from nearby model-predicted dimensions than the extra outputs are. This does not support treating closeness to a typical cassette box size as sufficient evidence for admitting weak proposals.

No size gate, box correction, score rescaling or learned classifier was applied. These are descriptive features, not an evaluated geometry-based detector. Local appearance/geometry context remains a separate possible hypothesis, but a visible fragment must not be required to resemble a complete front's dimensions.

## Frozen comparison and exact replay

The [protocol](dev-protocol.json) was written before any new low-floor output or feature computation. It fixes the R127 zero-added-rotation candidate, one-to-one head, unchanged native top-300 pool, original float32 inverse-letterbox mapping, clipping and postclip suppression. It compares exactly two score floors, 0.25 and 0.10, without a sweep. Finite zero-area outputs remain in the original scorer and count as extras.

All four retained evaluation payloads match the hashes in R128. All twenty candidate decoded-array hashes match their original traces. The reconstructed baseline matches the saved primary R116 summary, every per-image/case/extra record, final predictions, retained anchor identities and suppression records exactly. High-score outputs remain an identical prefix after low-score admission.

| Fixed condition | Misses | Duplicate extras | Other extras | Total extras | Outputs on empty images | Invalid outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Score >0.25 | 7 | 1 | 18 | 19 | 0 | 0 |
| Score >0.10 | 2 | 4 | 97 | 101 | 2 | 1 |

There are 87 newly surviving weak outputs: five recoveries, three duplicate extras and 79 other extras. Every previously detected reference remains detected. Image 146 gains one output and image 147 gains one output; image 148 remains empty. The single zero-area output is included in the 97 other extras, not silently removed.

Recovered R116 identities are `new_000008/R033`, `new_000008/R036`, `new_000010/R034`, `new_000058/R020` and `new_000088/R057`. The remaining misses, `new_000053/R022` and `new_000058/R019`, have maximum eligible dense scores of 0.00398846 and 0.09405824 respectively. Neither clears the fixed 0.10 floor. No lower floor was tried.

All 583 complete-corner fronts remain detected. Complete-pair availability stays at 582/583, success within five pixels stays at 570/583 and success within ten pixels stays at 581/583. Two newly recovered known endpoints increase returned known endpoints from 1,218 to 1,220 of 1,226. No existing complete-pair success is gained or lost. Original predictions and coordinates are unchanged.

## Label-free size features

Before reading R116 labels or retained reference-scoring details, the script writes and hashes [all weak feature records](dev-features.json). Donors come only from unchanged final baseline predictions in the same image, with object score at least 0.75, both predicted endpoint scores at least 0.50 and positive finite box dimensions. The query and every positively intersecting donor box are excluded. The five nearest eligible box centers are used, with anchor identity breaking distance ties. At least three donors are required.

Each available row retains donor identities, median width/height, raw normalized median absolute deviation, query-to-median dimension ratios and their absolute natural logarithms. There is no dispersion threshold and no geometry acceptance rule. Two confident endpoint predictions do not certify complete physical visibility, and nearby image centers do not certify equal depth, format or ownership.

Features are available for 84 of 87 weak survivors. Two rows abstain for insufficient donors and one for zero area. All five recovered fronts have available features. The three abstentions are other extras. Evaluation categories are joined only after sealing the features.

| Outcome among new weak survivors | Rows | Available size features | Median width ratio | Median height ratio | Median absolute log width ratio | Median absolute log height ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovered front | 5 | 5 | 0.2655 | 0.4681 | 1.3261 | 0.7591 |
| Duplicate extra | 3 | 3 | 0.5994 | 0.7124 | 0.5119 | 0.3390 |
| Other extra | 79 | 76 | 0.7014 | 0.7008 | 0.3771 | 0.3965 |

Here a ratio of one means the query dimension equals the donor median, while an absolute log ratio of zero means exact equality. The five recovered widths span 0.1180–0.7283 of their donor medians. The 76 other extras with features span 0.0955–1.8478, overlapping that range and including near-unit ratios. Their height-ratio ranges also overlap: recoveries 0.1987–1.2647 and other extras 0.0027–1.8821.

These small, dependent groups do not establish an optimal classifier, universal ordering or significance. The concrete warning is that genuine visible fragments can be substantially smaller than reliable neighbouring fronts, while unwanted proposals can have more typical dimensions. Stable donor dimensions alone do not validate the query.

## Scope and retained evidence

The work uses zero model loads, zero model forwards, zero training updates and forty image scores across two fixed conditions. An arithmetic fixture checks median/MAD/ratio calculations, overlap and endpoint donor exclusion, sparse-donor abstention and zero-area abstention. Exact baseline replay supplies the measurement parity check.

The photographs are reused DEV data with shared source-video and initializer-selection exposure. This is neither an independent test nor a training-data sufficiency experiment. No threshold, donor criterion, neighbourhood size or grouping was adjusted after the outcome. The original seven misses and all adverse outputs remain in the evidence.

- [Results, parity and source bindings](dev-results.json)
- [Label-free feature seal](dev-features.json)
- [Features with later evaluation outcomes](dev-feature-outcomes.json)
- [Complete two-condition predictions, suppression, matches and corner outcomes](dev-details.json.gz)
- [Reproduction script](../../../../scripts/analyze_weak_size_r129.py)

Reproduce with the authenticated full R127 return as `--evidence`. The script requires the frozen protocol and source reference, and refuses to overwrite a differing existing result.

```bash
python scripts/analyze_weak_size_r129.py --evidence /path/to/r127-return
```

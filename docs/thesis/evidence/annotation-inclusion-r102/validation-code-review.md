# R102 independent code and evidence review

## Result

**Pass.** The audited script preserves the frozen R101 reference, exports only the three marked horizontal-boundary corrections, keeps stable reference and prediction identities, and attributes exclusion effects to the changed scored population. The positive-area probe preserves the identities and outcomes of all retained matches. Two minor provenance/guard issues found in the first version were corrected and the artifacts regenerated. No blocking issue remains in the reviewed version.

Final audited `scripts/review_inclusion_r102.py` SHA-256:

`3f3e5eb9a040ceb1a62e23236dfc4859590e9acd658b95bd0826e4962dcb5617`

This hash agrees with the generated summary. [validation-code-review.json](validation-code-review.json) preserves machine-readable checks and the initial findings.

## Scope and method

The review checked consequential risks in the actual data: frozen-label integrity, unchanged annotation tokens, stable IDs after exclusions, complete-image rematching, match/extra attribution, invalid-box filtering, and the limits of the resulting claims. It did not modify the root-owned script, reference labels or research narrative.

A separate scalar-IoU and confidence-ordered matcher reproduced the eight-model baseline and all **128 subset/model cases** (16 subsets × 8 models). That check reused only the existing prediction loader and label parser; it did not call the new script's `evaluate`, `report`, `compare` or `exclusions` functions. It separately computed matches, duplicates, other extras and complete-pair outcomes, then compared the saved transition ledgers and stable IDs. This is computational verification, not an independent human annotation study.

## Reference preservation

All **20 R101 label files** and their manifest remain byte-identical to pinned commit `f6662dab095d05a85e5d73772444358d587edd97`. The reproduced R101 measurements and every per-image score record also agree exactly with the pinned historical artifacts.

R102 retains **658 fronts**, **1,224 known corners** and **583 complete pairs**. Exactly 655 rows remain byte-identical. Only these three rows change:

| Reference | Changed serialized fields |
|---|---|
| `new_000010/R030` | Normalized horizontal centre and width |
| `new_000011/R059` | Normalized horizontal centre and width |
| `new_000056/R015` | Normalized horizontal centre and width |

All class, vertical box, keypoint and visibility tokens are unchanged. The largest floating-point difference on an unmarked reconstructed boundary is approximately `5.68e-14` pixels, arising from numeric reconstruction; no physically meaningful unmarked coordinate change occurs. No exclusion variant is exported as labels. The script's writes target the R102 development reference and its evidence directory, not training labels.

## All exclusion subsets

Each subset preserves the original reference ID alongside its filtered array position. Full images are rematched; the script does not infer the new outcome merely by subtracting removed rows. The independent replay confirmed the counts and prediction-category transitions in every subset/model case.

The same **654 reference identities** remain outside the four questioned rows in every scenario. Their detection state, assigned original prediction ID and five/ten-pixel outcomes remain unchanged across all 16 subsets in every model. The final script additionally hashes exact per-front states, including measured corner error, and reports aggregate count equality separately. These digests were recomputed from the saved R102 per-front cases and agree with all scenarios.

The stable-ID ledger distinguishes removal of an existing miss from loss of a previously scored match. This matters particularly for R034: removing an already matched target can create an extra output without changing any prediction. R036 is excluded from the subset sweep because it has no current reference identity. A14606 is not treated as a second reference deletion beside R034.

The exported reference does not delete any of the four rows. All subset outcomes remain explicitly counterfactual.

## Positive-area probe

The probe filters only finite boxes with nonpositive width or height and retains an original-index map. The independent replay confirms that all retained references keep the same matched prediction IDs and corner outcomes. In particular, after fresh-reference `new_000010/P035` (A14606) is filtered, the match for `new_000010/R032` remains **P036**, even though its temporary array position shifts.

The removed identities are:

| Model | Removed original prediction | Anchor |
|---|---|---:|
| Fresh reference, one-to-one | `new_000010/P035` | 14606 |
| Fresh reference, one-to-many | `new_000057/P022` | 105 |
| Fresh candidate, one-to-many | `new_000057/P022` | 105 |

No prediction is removed in the other five model arms. The probe is recorded separately and is not applied to default measurements. It changes output validity handling, not annotations or trained weights.

## Boundary and dense-stage evidence

The three boundary corrections are also replayed at nominal −2, nominal and nominal +2 pixels: nine image/reference positions and **72 image/model replays**. The generated sensitivity evidence reports unchanged match identities and count vectors over that declared envelope. This envelope is not an annotation confidence interval or a measured human repeatability estimate.

The added dense-stage diagnostic contains **32 queries**: eight selected references × two returned fresh models × two reference versions. All raw-eligible counts, maximum dense IoUs, maximum raw-eligible scores and counts above the score threshold were reproduced from the saved arrays. No model forward pass is used. The model scope is explicitly limited to the two returned fresh one-to-one arrays; the historical main-QFL dense stages are not claimed to have been reconstructed.

The raw-score addition is useful: a `top300` label describes the earliest failed gate in the diagnostic ordering, while a candidate can also be below the operating score cutoff. The new fields expose that combination. They do not prove that relaxing one gate would recover a final detection. For matched fronts, the displayed diagnostic candidate can differ from the assigned final prediction; the file records that limitation.

## Attribution and resolved findings

The changes are correctly described as reference-conditioned measurements and fixed-prediction diagnostics. The supplied model's R015 match in `new_000056` changes to an extra when the corrected boundary brings its IoU below the matching gate. This is an adverse reference effect on unchanged predictions, and the record preserves it. The script makes no training, new inference, causal improvement, independent-capture accuracy or training-contamination claim.

The first review identified two minor issues, both resolved:

1. The replay count originally labelled 144 as reference/scenario dataset replays. The final summary reports **136** such calls, with **8 positive-area dataset replays** separately identified. This correctly avoids counting the reused mask-zero baseline twice.
2. The first common-outcomes flag compared aggregate counts. The final code compares exact per-front state digests and retains a separate aggregate-count flag. The independent per-ID check confirms the stronger claim on the actual data.

No broader testing was added after these substantive gates and the added dense-array fields were verified.

## Final reproducibility update

After the full review, a small input-path update made `--feedback-root` default to the committed evidence directory. The loader first tries the original upload basename, then its archived `user-marked-image-RID.jpg` name. It still verifies the expected content SHA-256 before copying and skips copying when the source and destination resolve to the same file. This avoids depending on the temporary upload directory or raising a same-file copy error.

Only this delta was inspected after the main audit; the analysis logic is unchanged. The full driver was rerun through the default archived-images route, its regenerated summary records the final script hash above, and all three archived marked images match their expected hashes. The validation JSON now records the final summary, manifest and generated-evidence hashes. The earlier substantive verification remains applicable; no broader retesting was added.

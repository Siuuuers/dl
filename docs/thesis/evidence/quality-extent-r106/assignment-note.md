# R106 — native assignment and visible-front extent

## Question and scope

Do the returned detectors currently lack a positive assignment for missed fronts, and does mixing corner agreement into quality change which box is selected? This diagnostic applies the pinned native assigner to all 658 unchanged R102 references and both returned R104 one-to-one prediction caches. The supplied initializer is `reference`; the generic pose initializer is `candidate`. It performs no model inference, gradient calculation, training update, threshold search, annotation edit, or prediction correction. These are current reference-conditioned targets on unaugmented development views, not recovered targets from the historical training batches.

## Fidelity and input contract

Hash-verified native classes/functions from Ultralytics `ee00414e1d86e111ab17fe2aa12a29452eb4b55d` were executed on CPU Torch 2.14.1+cpu. All 80 comparisons have exactly equal foreground masks and foreground owners. The maximum NumPy/native q difference is 1.78813934e-07; the declared bounds were atol 2e-06, rtol 2e-05. No bound was changed after comparison. The float32 label/letterbox/preprocess roundtrip agrees exactly with 24 saved native R96 target boxes. R96 dense predictions themselves were not used for assignment validation because their boxes and corners had already been clipped.

This generation made 80 native assignment calls. Earlier supplied validation receipts record 80 calls, giving 160 calls across this generation and those receipts. This generation made 0 model forwards, 0 model deserializations, and 0 optimizer updates. Both the native pose and fixed box-only calculations use the unchanged un-clipped 19320-anchor one-to-one outputs from each arm/image. The one-to-many head is outside this assignment diagnostic.

The returned dataset configurations specify two corners and omit `kpt_oks_sigmas`. R104 constructs a fresh model and transfers state tensors; the pinned PoseTrainer sets the sigma attribute from the dataset configuration, and the pinned pose loss falls back to ones(2)/2. Thus the executed sigma values are [0.5, 0.5]. See the pinned [trainer](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/models/yolo/pose/train.py), [loss](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/loss.py), and [assignment source](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/tal.py).

Nominal evaluation overlap uses the existing R102 parser and evaluator, independently of the native float32 reference roundtrip. Across 2632 assigned boxes, the maximum overlap difference is 3.71948392e-06, with 0 disagreements at IoU 0.50. The tables below use nominal evaluator IoU.

## Three fixed calculations

1. **Native pose assignment:** eligible anchor centers lie strictly inside the reference search box. Only for the center search, sides below 16 px are expanded about their center; the box target itself remains unchanged. For each eligible pair, native box quality is nonnegative CIoU. With any known corner, quality is the mean of CIoU and visibility-masked OKS; with no known corner it is CIoU. OKS uses reference box area times 0.53 and sigma 0.5 for each of the two corners. The alignment metric is p^0.5 times quality^6; native selection takes top 7, resolves cross-reference anchor conflicts using quality, then keeps top 1 per reference and normalizes the selected quality.
2. **Box-only quality, native mask frozen:** replace mixed quality by the same nonnegative CIoU, while preserving the native final owners/positive mask and the native normalization equation. This isolates target-value changes at the existing selected anchors.
3. **Box-only quality, full reassignment:** replace mixed quality by CIoU and run the otherwise unchanged native assignment again. This changes both selected anchors and their quality targets. It is a diagnostic counterfactual; no counterfactual model was trained.

## Cohort result

| Initializer | Group | References | Native assigned | Box-only assigned | Assignment changed | p below native q | Mean native q | Mean box-only q, frozen mask |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| reference | all | 658 | 658 | 658 | 19 | 282 | 0.9023 | 0.8127 |
| reference | partial | 75 | 75 | 75 | 12 | 72 | 0.8527 | 0.7662 |
| reference | complete | 583 | 583 | 583 | 7 | 210 | 0.9086 | 0.8187 |
| reference | missed | 8 | 8 | 8 | 1 | 8 | 0.8020 | 0.6924 |
| candidate | all | 658 | 658 | 658 | 40 | 491 | 0.9111 | 0.8296 |
| candidate | partial | 75 | 75 | 75 | 11 | 71 | 0.8609 | 0.7746 |
| candidate | complete | 583 | 583 | 583 | 29 | 420 | 0.9176 | 0.8367 |
| candidate | missed | 13 | 13 | 13 | 3 | 13 | 0.8020 | 0.7031 |

All 8 supplied-initializer misses and all 13 generic-initializer misses have a current native positive whose p is below q. Every one also has p below its box-only frozen-mask q. Consequently, absent current positive assignment does not explain these misses. This does not establish what assignment occurred during training, nor why the optimizer did not produce a larger final score.

## Every missed reference

`A` is the fixed dense-anchor index. The frozen-mask column changes q at the native anchor. The last three columns describe the anchor selected by full box-only reassignment; a different ID is an assignment change. Neither table changes the observed recognition outputs.

### Supplied initializer

| Reference | Native A | p | Native q | Nominal IoU | Frozen-mask box q | Box-only A | Box-only q | Box-only IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| new_000008/R001 | 238 | 0.168551 | 0.833481 | 0.902602 | 0.752184 | 238 | 0.752184 | 0.902602 |
| new_000008/R007 | 474 | 0.020686 | 0.904366 | 0.887892 | 0.843207 | 474 | 0.843207 | 0.887892 |
| new_000008/R033 | 9117 | 0.095882 | 0.865533 | 0.826878 | 0.769319 | 9117 | 0.769319 | 0.826878 |
| new_000011/R055 | 9037 | 0.068147 | 0.866018 | 0.743381 | 0.738481 | 9037 | 0.738481 | 0.743381 |
| new_000011/R060 | 9526 | 0.161418 | 0.481892 | 0.483198 | 0.481892 | 9526 | 0.481892 | 0.483198 |
| new_000053/R022 | 245 | 0.185080 | 0.638378 | 0.397901 | 0.288520 | 241 | 0.638882 | 0.759695 |
| new_000087/R048 | 9209 | 0.238186 | 0.941818 | 0.884868 | 0.884306 | 9209 | 0.884306 | 0.884868 |
| new_000089/R048 | 9542 | 0.189765 | 0.884382 | 0.783982 | 0.781117 | 9542 | 0.781117 | 0.783982 |

### Generic initializer

| Reference | Native A | p | Native q | Nominal IoU | Frozen-mask box q | Box-only A | Box-only q | Box-only IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| new_000008/R001 | 240 | 0.311498 | 0.745762 | 0.657521 | 0.582809 | 239 | 0.767802 | 0.822027 |
| new_000008/R033 | 8958 | 0.097378 | 0.874374 | 0.829640 | 0.754391 | 8958 | 0.754391 | 0.829640 |
| new_000008/R034 | 9757 | 0.080248 | 0.830918 | 0.740638 | 0.675038 | 9755 | 0.773199 | 0.820989 |
| new_000009/R049 | 9196 | 0.077738 | 0.836659 | 0.680617 | 0.673948 | 9196 | 0.673948 | 0.680617 |
| new_000009/R055 | 10342 | 0.160801 | 0.770466 | 0.560448 | 0.552312 | 10342 | 0.552312 | 0.560448 |
| new_000010/R032 | 10647 | 0.010443 | 0.928942 | 0.929461 | 0.928942 | 10647 | 0.928942 | 0.929461 |
| new_000010/R033 | 11129 | 0.096719 | 0.828671 | 0.828912 | 0.828671 | 11129 | 0.828671 | 0.828912 |
| new_000010/R034 | 14446 | 0.157930 | 0.537690 | 0.625592 | 0.537690 | 14446 | 0.537690 | 0.625592 |
| new_000011/R055 | 9037 | 0.107009 | 0.852305 | 0.729257 | 0.726520 | 9037 | 0.726520 | 0.729257 |
| new_000011/R058 | 9208 | 0.248920 | 0.934377 | 0.934518 | 0.934377 | 9208 | 0.934377 | 0.934518 |
| new_000011/R060 | 9527 | 0.212202 | 0.648224 | 0.648786 | 0.648224 | 9527 | 0.648224 | 0.648786 |
| new_000053/R022 | 241 | 0.010612 | 0.778211 | 0.597299 | 0.575898 | 241 | 0.575898 | 0.597299 |
| new_000089/R042 | 9514 | 0.163171 | 0.859338 | 0.725805 | 0.721286 | 9354 | 0.912172 | 0.912424 |

## What this narrows down

For supplied new_000053/R022, the native positive A245 has p 0.185080, nominal IoU 0.397901, CIoU 0.288521, OKS 0.988234, and normalized q 0.638378. Frozen-mask box-only q is 0.288520. Full box-only reassignment selects A241 with nominal IoU 0.759695, but its current p is only 0.000139. The counterfactual demonstrates a selection/extent effect and simultaneously shows why better selected geometry alone is not an observed detection gain.

For supplied new_000089/R048, the useful suppressed A9381 and higher-scoring suppressor A17089 are both native background. The actual native positive is a different, tighter box A9542 (nominal IoU 0.783982; p 0.189765; q 0.884382), and box-only reassignment keeps it. The current assignment therefore already distinguishes the good foreground box from the bad suppressor, while their scores do not realize that distinction. This snapshot cannot attribute the mismatch to a particular historical optimizer step, loss term, or image property.

CIoU in input coordinates and ordinary clipped-box evaluation IoU are different quantities. A high OKS term may raise quality when box extent is weak, but removing it also reduces targets on many valid positives and changes selection for correctly detected references. The cohort and fixed-mask controls are retained so the two motivating cases cannot be mistaken for proof of a generally better objective.

The next useful trained test would require a preregistered fixed budget and an unchanged evaluation cohort. This analysis motivates inspecting assignment/extent alignment and real optimizer updates; it does not by itself justify adopting box-only quality or running another 200 epochs.

Machine-readable evidence: `assignment-targets.json.gz` contains all 1316 reference/arm records; `assignment-cases.json` adds the preselected R105 candidates and suppressors; `assignment-validation.json` preserves the gate, this generation's call count, and the identities and call counts of any supplied earlier validation receipts.

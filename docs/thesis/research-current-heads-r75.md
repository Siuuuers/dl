# R75: replicate the trained-head comparison on the current checkpoint

## Question and historical context

The current PR158 checkpoint already contains trained one-to-many and one-to-one pose heads. R74 establishes assignment availability for both heads in its frozen snapshot; that is not an inference accuracy result. This bounded comparison asks whether selecting the existing one-to-one branch improves the joint detection and corner result under the corrected R73 reference. It requires no training, new architecture, crop, label amendment or score threshold search.

This is a replication of an earlier question. The [PR121 head probe](../front-review-r37.md) reduced extras from 94 to 67 but increased misses from 15 to 16 and duplicates from 31 to 37. Five-pixel pair successes changed from 570 to 572, while ten-pixel successes fell from 582 to 581 out of 583. One clipped zero-area output was counted as an invalid extra. Those results used confidence 0.13, another checkpoint and an older reference. They justify retaining the established path until the current checkpoint is measured; they do not determine the outcome of this comparison.

## Literature and native implementation

[YOLOv10, Section 3.1](https://arxiv.org/html/2405.14458v2) combines one-to-many supervision with a one-to-one inference head using consistent matching metrics. This discourages redundant predictions through training. It does not guarantee that every trained model emits exactly one box per physical object. Its COCO results do not establish cassette accuracy.

The [official Ultralytics guide](https://docs.ultralytics.com/guides/end2end-detection) describes `nms=False` as selecting the one-to-one native path and warns that fusion removes an unused head. The pinned Ultralytics 8.4.182 source, whose hashes are frozen in the [protocol](evidence/current-heads-r75/protocol.json), is authoritative for this experiment. Before fusion, one model forward returns both raw branch dictionaries. The one-to-many native decode produces xywh candidates and ordinary NMS. The one-to-one native decode produces xyxy candidates, selects at most 300 scored rows and filters by confidence without ordinary IoU suppression. Both include two three-value corner records.

The driver loads the original unfused checkpoint once and obtains both raw heads from each shared forward. It selects the native decoder mode separately, checks the default decoded output against the shared one-to-many decode, and uses the native one-to-one top-k method. No fused branch is toggled or reconstructed. Native E2ELoss used top-k 10 for the one-to-many branch and top-k 7 followed by a final top-one selection for the other branch. Those training rules remain unchanged.

## Fixed comparison

The same 20 photographs supply their original and horizontally reflected views: 40 full-model forwards, no warmup image forwards, no optimizer updates. Both paths use CPU FP32, native 1280 inference preprocessing, detection confidence strictly above 0.25, corner confidence at least 0.50 and the existing 300-output cap. Labels are used only for evaluation. The corrected reference contains 658 fronts, including 583 with two known corners and three empty photographs.

The common downstream pipeline retains postclip suppression at IoU strictly above 0.70, the existing predicted-box association and equal corner averaging. Thus the candidate is called the **native one-to-one path**; the complete pipeline still includes the common postclip pass. Both original-only and corner-averaged outputs are scored. There is no cross-head ensemble or threshold sweep.

Finite nonpositive clipped boxes remain invalid other extras and cannot match a reference. The result preserves native records, anchor identities, invalid and cap counts, all matched/missed reference identities, all extra/duplicate identities, available-corner errors, complete-pair results, and empty-image outputs. The two heads share input tensors and model weights, so this comparison does not require claiming exact equality between the new unfused control and older fused arrays.

## Verification and decision

Source and protocol are fixed before inference. Input tensor hashes must agree with the existing R69 full-image geometry. Cached above-cutoff one-to-many candidates reproduce its native NMS rows and selected anchor indices. Cached one-to-one top-k rows reproduce its confidence-filtered rows. Independent inverse-letterbox arithmetic reconstructs every native output. The complete downstream scoring, suppression and association are replayed from those records without another image forward.

No automatic model promotion occurs. Fewer extras alone is insufficient if partial-front recall, known corners, complete-pair accuracy or empty-image behavior worsens. A failed fixed-cutoff comparison leaves the established inference path selected. These repeatedly inspected photographs remain development evidence, and the comparison makes no new-session reliability or latency claim.

The [four-cell notebook builder](../../scripts/build_current_heads_r75_notebook.py) packages the [driver](../../scripts/run_current_heads_r75.py) at an immutable source commit. Actual results will be recorded separately after execution.

# Crops triggered by competing detections

## Finding and decision

Targeted cropping is feasible, but the completed comparison does not justify an additional default inference stage. For the reviewed-label checkpoint, six local views confirm one duplicate removal. The existing corner-agreement rule removes six unmatched outputs without those views. Crop confirmation protects a useful partial front in the second checkpoint, but makes no removals there.

The [four-cell notebook](../../notebooks/baomai_targeted_crop_r72.ipynb) has completed locally on CPU. The [evidence guide](evidence/targeted-crop-r72/README.md) links the frozen protocol, full predictions, decision records, execution receipt and standalone independent verification. No new photographs, training or annotation changes were needed.

| Model and output rule, r67 reference | Misses | Extras | Duplicate subset | Both corners within 5 px | Both within 10 px |
|---|---:|---:|---:|---:|---:|
| Reviewed-label full-image control | 18 | 50 | 14 | 572/583 | 583/583 |
| Reviewed-label corner rule | 18 | 44 | 12 | 572/583 | 583/583 |
| Reviewed-label crop confirmation | 18 | 49 | 13 | 572/583 | 583/583 |
| Supplied-label full-image control | 50 | 84 | 6 | 542/583 | 566/583 |
| Supplied-label corner rule | 51 | 81 | 6 | 542/583 | 566/583 |
| Supplied-label crop confirmation | 50 | 84 | 6 | 542/583 | 566/583 |

Both checkpoints come from the controlled PR158 training-label comparison. The supplied-label arm is distinct from the untouched original supplied benchmark. All treatment comparisons use fresh controls in the same CPU runtime. The reference contains 658 fronts, including 583 complete corner pairs. Duplicates are included in extras. All three empty photographs remain empty.

## What a duplicate trigger can actually observe

At inference, the system can identify competing predictions. It cannot know from overlap alone whether they describe one physical front or two adjacent fronts. The trigger therefore uses predictions only, with annotation-based coverage measured afterward.

The broad rule connects same-class final outputs whose box intersection over union is strictly above 0.60. Each connected group receives a context window. A narrower diagnostic also requires two accepted corners per output, with each corresponding corner pair at most five pixels apart.

| Prediction-only coverage rule | Groups | Photographs | Current missed fronts fully inside a window |
|---|---:|---:|---:|
| Box overlap | 16 | 10 | 9/18 |
| Box overlap and corner agreement | 6 | 5 | 8/18 |

These are geometric coverage counts. They do not count recovered detections or guarantee usable crop interiors. The broad windows include 13 of the 14 formal duplicates, while 12 duplicates themselves participate in a triggering group. Their union covers 6.24% of the combined photograph area. This area fraction is not a runtime estimate.

The executed experiment requests only broad-group windows containing a removal proposed by the existing corner rule. That produces six crop calls on five photographs for the reviewed-label checkpoint, and three calls on one photograph for the supplied-label checkpoint. Those requests are a subset of the broad audit. Their windows need not equal the narrower diagnostic windows.

The three restored focus misses illustrate the coverage limit. `new_000009/R056` lies inside both diagnostic window sets. `new_000009/R055` and `new_000053/R022` lie outside both. A trigger based on competing outputs cannot systematically visit a region where the model returns no competing outputs.

## The fixed local confirmation rule

The [protocol](evidence/targeted-crop-r72/protocol.json) and implementation were published at `1d159b65728bf28d2eb1a86f6da5cb63e014d603` before crop inference. A subsequent runtime-guard correction produced source pin `4727cc4da8b131bcb9277ca1fa334c395b4a4c4b`, preserving the prediction and evaluation rules.

Each window is centred on its group's enclosing box. Its requested square side is the ceiling of the larger of 256 pixels and three times the group's larger dimension. Width and height are capped by the photograph, and the window is translated inside the image while retaining that size. The frozen detector processes each crop once at input size 768.

The existing corner rule proposes deleting the lower-scoring whole record only when box overlap exceeds 0.60 and both corresponding accepted corners agree within five pixels. The crop confirms that proposed deletion only when exactly one retained same-class local output overlaps either original record by IoU at least 0.50. That one output must overlap both records by that amount and agree with both of their corner pairs within five pixels.

Boxes touching any artificial crop edge within one pixel are rejected. Real photograph edges are exempt. Before native clipping, nonfinite corner coordinates or coordinates outside the half-open crop bounds become unavailable. Valid coordinates are mapped back to the original photograph.

The procedure can delete only an output already selected for removal by the corner rule. It adds no detections and retains every surviving full-image record and its coordinates. This tests duplicate confirmation. It is not a missed-front recovery arm. Fresh evaluation checks whether a deletion changes a reference match or corner outcome.

## Two cases explain the trade-off

For the reviewed-label model, crop `[618, 0, 927, 309]` confirms removal of `new_000009/P055` in favour of `P053`. Its sole eligible local record overlaps both outputs by approximately 0.8504 and 0.6123 and satisfies both corner agreements. This removes one duplicate. The other five proposed removals receive no confirmation.

For the supplied-label model, the simpler rule removes `new_000009/P056`, losing the partial reference front `R012`. Its baseline known-corner error is 1.6227 pixels. Crop `[608, 0, 938, 330]` produces one overlapping local record, but one corresponding corner differs from the proposed survivor by 8.878 pixels. The crop therefore vetoes the removal and preserves the front. This shows a useful disagreement check. It does not establish that the crop counted the physical instances correctly.

The [independent verification](evidence/targeted-crop-r72/independent-verification.json) reconstructs every treatment decision and all four reference versions. Reviewed-model matching and known-corner outcomes remain unchanged in both deletion arms. The supplied-label corner rule loses one known-corner target under r50 and r67, while crop confirmation preserves all outputs.

## What the literature contributes

### Context and crop boundaries

Najibi, Singh and Davis's [AutoFocus](https://openaccess.thecvf.com/content_ICCV_2019/papers/Najibi_AutoFocus_Efficient_Multi-Scale_Inference_ICCV_2019_paper.pdf) constructs chips around dilated regions and uses a minimum chip size to retain context. Section 4.3 addresses false detections caused by objects cut at artificial chip boundaries, with an exception for genuine image edges. Its separate coverage analysis also motivates checking what a trigger visits. The cassette experiment borrows these constraints and uses a fixed overlap trigger.

### Preserve useful global estimates when combining local views

Chen et al.'s [MRU-YOLO](https://www.mdpi.com/2072-4292/18/16/2680) combines a global pass with selected local views. Its joint fusion treatment includes size gating, score calibration and protection of selected global detections. With crops held fixed, the fusion treatment improves box AP50–95 by 1.78 and 0.33 percentage points on two UAV datasets. A learned selector gains only 0.035 points over predicted-density selection on each dataset. These comparisons favour examining fusion before adding a learned selector. They do not isolate global protection alone or measure cassette corners.

### A separate search signal would be needed for isolated misses

Lu, Javidi and Lazebnik's [AZ-Net](https://openaccess.thecvf.com/content_cvpr_2016/papers/Lu_Adaptive_Object_Detection_CVPR_2016_paper.pdf) learns a zoom indicator and recursively searches promising regions. It illustrates how a region can merit inspection without an existing confident detection. That is a different trained proposal system. The present coverage result gives no reason to add that architecture merely to recover the remaining development cases.

## Current recognition priorities

The separate case PDF shows the current reviewed-label control. Its [machine-readable manifest](evidence/targeted-crop-r72/current-cases.json.gz) contains all 18 misses and 50 unmatched outputs, including 14 duplicates. The miss stages are 12 confidence failures, five box-geometry failures and one native-suppression loss. The PDF includes original pixels beside overlays, a full miss index and a score-ranked index of every unmatched output.

The closest geometry case, `new_000011/R055`, reaches decoded box IoU 0.499352 against the 0.50 matching threshold. A retained nearby output has score 0.794375 but IoU 0.487830. The failure records insufficient box overlap, rather than absence of a network response. At `new_000090/R039`, a candidate with known-corner error 0.4934 pixels and reference IoU 0.5375 is suppressed by a higher-scoring candidate whose reference IoU is 0.4897. These cases make box extent and score ordering concrete priorities.

For the available collection, retain full-image inference and treat the cheaper corner rule as a checkpoint-specific cleanup candidate. Further work should start from the illustrated partial-front box boundaries and retained candidate ordering. A new threshold sweep, another selector network or a general enlarged-crop pass is a lower priority. The existing collection remains useful for controlled development comparisons, with the same reference, paired gains and losses, and all returned-corner outcomes reported together. New capture groups can support independent evaluation when they become available.

## Runtime record

The first execution stopped before crop inference because a thread-count guard expected two intra-op threads. Native Ultralytics CPU setup resets that setting to eight. The correction records effective settings after setup and inference, both eight intra-op and one inter-op thread for each model. The failed attempt and source change are retained in the evidence. Earlier static thread fields describe requested settings.

The fresh supplied-label CPU control has 542 rather than 541 five-pixel pair successes in its archived L4 output. Under r67, both controls have 50 misses, 84 extras and six duplicates. At `new_000008/R026`, maximum corner error changes from 5.007742 to 4.998507 pixels, crossing the threshold. This difference precedes the crop treatment. It demonstrates why hardware and runtime settings belong in a concise reproducibility record even when speed is not the research objective.

## References

1. M. Najibi, B. Singh and L. S. Davis, “AutoFocus: Efficient multi-scale inference,” ICCV, 2019, pp. 9745–9755 in the CVF open-access proceedings.
2. J. Chen, J. He, Y. Wang, P. Lu and H. Li, “MRU-YOLO: Marginal-Utility-Guided Selective Local Re-Observation for Small-Object Detection in UAV Imagery,” *Remote Sensing*, vol. 18, no. 16, art. 2680, 2026, doi: 10.3390/rs18162680.
3. Y. Lu, T. Javidi and S. Lazebnik, “Adaptive object detection using adjacency and zoom prediction,” CVPR, 2016, pp. 2351–2359.

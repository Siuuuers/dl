# R109: physical interpretation, error diagnosis and prior methods

Primary sources checked on 2 December 2026. The sources guide the questions and the limits of inference; they do not establish a cassette-specific imaging cause or an improved detector.

## 1. What this round adds

The current supplied-start model's eight missed references and all 28 unmatched outputs are now connected to exact original development photographs, accepted R102 annotations, saved prediction identities and detailed visual panels. The complete appearance record includes all 658 references and 678 retained predictions. The 75 partial references are retained as eight misses and 67 detected comparisons; all 583 complete references remain included. Partial means fewer than two known lower corners, not a measured fraction of hidden surface. The [appearance protocol](appearance-protocol.json), [summary](appearance-summary.json), [controls](matched-controls.json) and [visual notes](visual-review-notes.json) preserve these distinctions.

This extends earlier work rather than discovering physical inspection for the first time. [R78](../../size-brightness-r78.md) measured size and encoded brightness, and [R100](../../research-failure-properties-r100.md) reviewed thin fragments, occlusion and output extent under earlier references and models. Current case identities and control comparisons are the new evidence. Reusing these photographs does not create an independent test set.

## 2. Attribute review must preserve different error mechanisms

Hoiem, Chodpathumwan and Dai [1] analyse detector errors by attributes including size, aspect ratio, occlusion and visible parts. Their useful contribution here is a systematic audit with comparison examples, rather than an explanation inferred from a few striking failures. Their benchmark findings do not identify the cause of these cassette misses.

TIDE [2] separates classification, localization, duplicate, background and missed-object errors, including combined classification/localization errors. It also shows why different corrections should be assessed separately. R109 follows that diagnostic principle but does **not** perform a TIDE average-precision decomposition. Its unchanged fixed-reference stage evidence remains seven score-limited misses and one suppression-limited miss. A nearby high-score box can have the wrong visible extent while a better-localized candidate has a lower score. These are different quantities to investigate.

The visual ledger also keeps zero reference overlap distinct from verified physical background. A rectangle over rack, hand, gripper and pale material can remain uncertain in ownership even when its geometric overlap with the reference set is zero.

## 3. Visible extent and hidden extent are different targets

CrowdHuman's official annotation format [3] explicitly distinguishes visible boxes from full boxes. That separation is useful for an occluded object: detecting an identifiable visible front does not authorize reconstructing its hidden boundary or inventing a lower corner. Here the target remains the supported visible cassette-front extent, including material owned by that front and excluding neighbouring fronts, rack and gripper. Unknown points remain unavailable.

The [R101 correction](../../research-annotation-targets-r101.md) is essential context. It withdrew R100's interpretation of `new_000010/R032` as disconnected pieces of one front spanning the old wide rectangle. The user's narrower visible sliver defines the later reference. Old width and neighbour calculations remain reproducible for the old label but cannot establish that abandoned physical interpretation. R109 uses current R102 geometry and does not revive it.

[R79](../../research-thin-occluded-r79.md) already distinguished visible/full boxes and examined when repulsion losses fit the actual errors. Its cached cross-target intrusion diagnostic did not justify general repulsion training. Same-owner duplicates are also different from the different-owner interactions considered by RepBox. A new amodal branch, segmentation target or general repulsion loss is not selected by the present photographs.

## 4. Appearance descriptors cannot identify the optical cause

The current encoded-brightness median is approximately 173.91 for missed partial references versus 170.06 for detected partials. Within the five photograph × known-corner blocks containing both outcomes, missed-minus-detected brightness differences have mixed signs: approximately −8.50, +11.43, +7.06, +16.29 and −13.46. These blocks cover seven misses; the remaining miss has no detected partial control in its own photograph. The illustrative matched-control selection therefore has one comparison from another photograph and one reused control. These are descriptive comparisons, not independent or causal estimates. See the [complete appearance summary](appearance-summary.json).

W3C's sRGB definition [5] linearizes channel values before applying relative-luminance coefficients. The project's historical weighted sum of stored 0–255 RGB values does not perform that conversion and is labelled an **encoded brightness** descriptor. It is not a measurement of scene illumination, reflectance, exposure or sensor response. A five-pixel ring is also not necessarily clean background: it may contain neighbouring fronts, gripper, rack and shadows. A rectangle is not a material mask.

Chen and Loew [4] study the influence of texture on conventional blur measures using controlled synthetic and texture-image experiments. Their transferable warning is that a blur statistic can respond to texture. Their medical-imaging effect sizes are not imported into this project. Low edge energy, low contrast or a smooth pale patch therefore cannot alone establish defocus or motion blur. Camera motion, physical depth, glare, exposure and saturation require additional evidence beyond these descriptors.

The current mixed appearance directions do not support a universal darkness explanation. Earlier [R78 gain tests](../../intensity-probe-r78.md), [R81 tone/enhancement tests](../../research-local-enhancement-r81.md), and the prior [crop/context comparison](../../research-crop-context-r71.md) already preserve unfavorable trade-offs. Blanket brightening, CLAHE or larger crops should not be proposed as untried remedies.

## 5. The new geometry experiment separates counts from physical improvement

The [discrete sensitivity experiment](sensitivity-note.md) applies the same fixed 81-point, one-pixel, four-boundary grid to every current reference separately. Unlike R101's sensitivity check on amended fields, it covers all 658 references under the current supplied model. Predictions and actual accepted labels remain unchanged. The near-threshold duplicate values were known before the protocol was frozen, so the retrospective motivation is explicit.

The two duplicates become other-extras on 30/81 and 47/81 grid points, respectively, while each owner's matched anchor remains unchanged throughout. Their total unmatched-output contribution remains two. Two nominal misses can instead match already retained other-extras on some grid points; three detected partial controls can lose their match. All 583 complete references stay detected with unchanged representatives. No change transfers a representative from one reference to another.

The implication is specific: duplicate subtype counts can be fragile even when the continued presence of extra outputs is stable. Total extras must still be interpreted alongside coverage, because a changed matching predicate can reclassify one existing extra and one miss together. No output was removed or improved. The grid is not a continuous bound, a probability distribution or measured annotator uncertainty. It supplies a reason to inspect accepted visible boundaries carefully, never to choose boundaries that favour a prediction.

## 6. Smallest useful next priority

Keep three questions separate: **which stage loses the candidate, whether its extent matches the visible front, and whether score ordering favours the useful candidate**. Use current missed identities, detected partial controls and the unaltered output policy. Preserve corner outcomes, total extras and changed identities alongside duplicate counts.

The [R108 record](../../research-prior-methods-r108.md) already shows why one matching corner is insufficient to merge neighbouring partial fronts. Its two duplicate pairs have mutual box IoU below the current suppression threshold, and neither has two mutually confident corresponding corners. R109's category sensitivity supplies no justification for a new one-corner NMS rule or a more aggressive cutoff. The fixed Soft-NMS and score-sharing trials already have recorded limitations; changing thresholds can trade misses for extras without correcting extent.

For training, the next bounded diagnostic should bridge the existing classification/assignment evidence to the actual score-limited cases, with complete and detected-partial comparisons and the actual inference preprocessing recorded. R108's selected training probes do not establish the cause of these development misses. Only a measured mechanism should choose a new training arm. The present atlas and geometry calculation require no GPU notebook and demonstrate no trained improvement.

## Primary sources

1. D. Hoiem, Y. Chodpathumwan and Q. Dai, “Diagnosing Error in Object Detectors,” ECCV, 2012. [Author-hosted primary paper](https://dhoiem.web.engr.illinois.edu/publications/eccv2012_detanalysis_derek.pdf). Attribute-conditioned diagnostic method; cassette effects are measured separately.
2. D. Bolya, S. Foley, J. Hays and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” ECCV, 2020. [Primary paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf). Error decomposition rationale; R109 does not claim its AP analysis.
3. CrowdHuman, [official annotation format](https://www.crowdhuman.org/download.html). `vbox`, `fbox` and `hbox` denote visible, full and head boxes. Used only for the target distinction.
4. A. W. Chen and M. H. Loew, “Is it blur or is it texture? An analysis of computational blur and texture measures commonly used in medical image analysis,” *Journal of Medical Imaging*, 10(Suppl. 1), S11920, 2023, doi: 10.1117/1.JMI.10.S1.S11920. [Primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10207694/). Supports caution about texture-confounded blur descriptors.
5. W3C, [relative-luminance definition and sRGB channel conversion](https://www.w3.org/WAI/WCAG21/Understanding/relative-luminance.html). Used to distinguish encoded brightness from linearized relative luminance; no camera calibration is inferred.

# R133: an executed appearance verifier for frozen cassette proposals

26 December 2026, Asia/Hong_Kong.

## 1. Result and decision

**A small inference helper removed one development extra without losing a detected front or changing any available corner. It did not recover a miss.** The fixed rejection policy changes the R127 zero-added-rotation candidate from **7 misses / 19 total extras to 7 / 18** on the unchanged twenty R116 development photographs. All 659 matched reference/anchor identities, 1,218 available endpoint errors and 570/583 five-pixel pair successes remain unchanged. The admission policy selected an explicit abstention using TRAIN calibration and therefore preserves the baseline outputs.

This is a completed experiment, including actual frozen-detector execution on TRAIN and fitting of the separate verifier. It is not another unexecuted method proposal. Keep the helper as an optional research candidate. A single removed output on repeatedly used, recording-overlapping development images does not establish a dependable live-system benefit. No application default or main research checkpoint is automatically replaced.

The complete [protocol](evidence/proposal-verifier-r133/protocol.json), [fit summary](evidence/proposal-verifier-r133/fit/fit-summary.json), [development results](evidence/proposal-verifier-r133/dev/results.json) and [independent audit](evidence/proposal-verifier-r133/independent-audit.json) retain the successful and unsuccessful branches together.

| Fixed R127 output policy | Matched fronts | Misses | Duplicate extras | Other extras | Total extras |
|---|---:|---:|---:|---:|---:|
| Existing score > 0.25 | 659/666 | 7 | 1 | 18 | 19 |
| Unverified score > 0.10 control | 664/666 | 2 | 4 | 97 | 101 |
| Appearance admission, TRAIN-calibrated abstention | 659/666 | 7 | 1 | 18 | 19 |
| Appearance rejection, TRAIN-calibrated cutoff | 659/666 | 7 | 1 | 17 | **18** |

The lower-floor control is reproduced exactly from R129. Its five recoveries and eighty-two additional extras remain a threshold tradeoff, not an adopted policy. The new comparison is the learned appearance signal and its independently held-out-from-verifier calibration, not a new global detector threshold search.

## 2. Why this hypothesis was distinct

[R129](research-size-occlusion-r129.md) showed that typical cassette dimensions were a poor discriminator of the weak candidates: real visible fragments could be less typical-sized than extras. [R119](research-local-support-r119.md) used optical flow and normalized cross-correlation for temporal support; it did not learn an appearance classifier. The previous learned crop models [refined corners](local-refinement-results.md) while leaving detection admission fixed. Their outcomes do not answer whether an independently learned visual representation can reject an incorrect accepted box.

The new helper examines pixels within an existing proposal. It leaves the detector's full-image forward, box coordinates, endpoint coordinates, native scores and suppression rule intact. A compact histogram of oriented gradients (HOG) records local edge directions. A regularized linear classifier learns from adequate front proposals and annotation-empty confusers. Its margin is a ranking signal, not an established probability that a physical cassette exists.

The mechanism is inspired by Cheng et al.'s **Decoupled Classification Refinement (DCR)**, which separates proposal classification from the detector and learns from difficult false positives [1]. R133 does not reproduce their ResNet classifier, benchmarks, training procedure or reported gains. Dalal and Triggs provide the primary basis for locally normalized gradient descriptors and linear classification [2]; their pedestrian findings do not prove usefulness for cassette fronts. OHEM motivates attention to difficult examples and correlated proposals [3], but this experiment implements one fixed offline selection, not online hard-example mining.

## 3. Inputs and actual execution

The complete R127 return was recovered from the authorized backup and matched its previously published 176,138,044-byte archive digest. Its reconstructed evidence archive, all 528 payloads, the exact candidate checkpoint and all 162 original photographs and labels were verified. The [input manifest](evidence/proposal-verifier-r133/input-manifest.json) binds each original and each label. Current TRAIN contains 142 photographs and 3,998 fronts. DEV remains the R116 666-front reference; the older 664-front training-monitor reference was not substituted.

The runtime uses CPU Torch 2.14.1, TorchVision 0.29.1, Ultralytics 8.4.182, NumPy 2.4.6 and the sole headless OpenCV 5.0.0.93 provider. All twelve relevant native inference source hashes match. The recovered Pose26 network stays unfused, in FP32 evaluation mode, with gradients disabled. The original 1280-by-720 image becomes the existing 1-by-3-by-736-by-1280 tensor through the unchanged letterbox and RGB/255 path. One-to-one decoding retains the native top 300 anchor identities and the existing strict post-clipping IoU > 0.50 suppression.

One fixed numerical check on `new_000007` precedes TRAIN export. It uses no labels and does not choose verifier settings. The original input tensor hash, both score-admission masks, top-300 order and final anchor orders match the saved GPU result. Maximum coordinate difference is 0.0001831 pixels and maximum probability difference is 0.000006885, within the earlier fixed 0.05-pixel and 0.0001 bounds. These arrays are numerically close, not bit-identical, and a one-image check does not prove universal CPU/GPU equivalence. See the [parity receipt](evidence/proposal-verifier-r133/parity/parity.json).

The separate [TRAIN export](evidence/proposal-verifier-r133/export/receipt.json) then performs exactly 142 full-image forwards, no warmups, no backward passes and no optimizer updates. It finishes in about 149 seconds in this workspace. Before/after model tensor-state hashes are identical. DEV detector outputs are replayed from the authenticated saved arrays, so DEV scoring adds no detector forward. Total new detector work is therefore **143 image forwards: one numerical check plus 142 TRAIN images**.

## 4. Fixed verifier and supervision

The [protocol](evidence/proposal-verifier-r133/protocol.json) was written before actual feature extraction, fitting, calibration and DEV verifier scoring. The R127/R129 error history was already known; this is a prospectively fixed continuation within a reused development project, not a claim of blinded independent validation. The [implementation binding](evidence/proposal-verifier-r133/implementation.json) records exact numerical details and the pre-fit software checks.

Every crop from a photograph belongs to the same verifier partition. Within each existing `new`, `old` and `frame` filename prefix, image IDs are sorted; the first floor(0.8n) photographs are used for fitting and the remainder for calibration. This gives 112 fit photographs and 30 calibration photographs. `new` uses a contiguous export-order split rather than random scattering of adjacent files. Prefixes are not authenticated independent recordings, and the frozen detector has already trained on all 142 photographs. Calibration is held out from the **verifier**, not from the complete detector pipeline.

The fit universe is the frozen detector's post-suppression survivors at score > 0.10 on the 112 fit photographs. A positive must qualify against exactly one annotated front at IoU >= 0.50. For repeated eligible proposals, retain that front's highest-IoU representative, breaking ties by native anchor. A negative must have zero rectangle intersection with every annotated front. Partial-overlap boxes, duplicates, multiple-owner cases and invalid boxes are ignored rather than declared physical background.

| Fit selection | Count |
|---|---:|
| Adequate positive proposals | 3,454 |
| Annotation-empty background proposals | 148 |
| Ignored partial overlap | 403 |
| Ignored repeated positive proposal | 61 |
| Ignored invalid geometry | 52 |
| Ignored multiple eligible references | 7 |

The positives include 2,939 two-known-corner, 406 one-known-corner and 109 zero-known-corner fronts. No minimum visible area, typical-size rule or two-corner requirement excludes thin fronts. The full [selection ledger](evidence/proposal-verifier-r133/fit/fit-examples.json.gz) preserves every decision. An annotation-empty box is not an independent physical certification that the scene contains no cassette material.

For each valid proposal, clip its bounds to the original image, floor the upper-left corner and ceil the lower-right corner. Use only those original RGB pixels, with no context padding. Convert to Pillow grayscale, resize to 128 by 32 with bilinear interpolation, convert to float64 divided by 255, and extract 1,620 HOG values: nine unsigned orientation bins, 8-by-8 cells, 2-by-2-cell blocks and L2-Hys normalization. There is no appearance augmentation or detector rerun on the crop.

Fit StandardScaler on the fit partition only, then one L2 logistic classifier with C=1, `lbfgs`, balanced class weights, maximum 2,000 iterations and fixed random state 133. It converges after 47 iterations. No feature-family or regularization search occurs. The portable [JSON model](evidence/proposal-verifier-r133/fit/model.json) stores the scaler and coefficients in 126,806 bytes; the JSON scoring path exactly reproduces the fitted model's recorded logits. No pickle is required for this helper.

The fitted margin is

\[
z=\mathbf{w}^{\mathsf T}\frac{\mathbf{h}-\boldsymbol\mu}{\boldsymbol\sigma}+b,
\]

where h is the fixed HOG descriptor. Thresholds use z directly to avoid sigmoid saturation. The sigmoid is not interpreted as calibrated correctness confidence. The classifier learns adequate-front appearance versus annotation-empty confusers; because overlapping inadequate boxes are excluded, it is not explicitly trained to solve every localization error or duplicate.

## 5. Calibration and the unsuccessful recovery branch

The thirty verifier-calibration photographs contain 528 fronts. At the existing operating point the detector has six misses and twelve extras. The lower floor gives two misses and eighty-three extras: four recoveries accompanied by seventy-one additional extras.

The primary admission policy preserves all baseline records. On the reused DEV collection, its fixed score > 0.10 candidate universe cannot reach the remaining below-floor proposals for `new_000053/R022` and `new_000058/R019`, whose maximum eligible detector scores are approximately 0.00399 and 0.09406 in R129. It can only add valid-ROI lower-floor survivors using the original scores, existing suppression and baseline priority. On calibration, each of the 74 unique weak-proposal margins defines one operating threshold. A threshold must lose no previously detected front and add no new unmatched image/anchor identity. Among eligible thresholds it maximizes recovered misses, with the higher threshold breaking ties.

**No nontrivial threshold satisfies the recovery condition.** Every calibration threshold that recovers at least one front adds at least eight extras. The selected admission policy therefore admits none. This is not caused by absence of recoverable calibration misses: four are available at the lower floor. It is a measured failure to find the required useful ordering with this fixed descriptor, classifier, fit data and decision rule.

The separate rejection policy acts only on existing baseline outputs; it does not revive suppressed proposals or add weak ones. Among 534 baseline-margin breakpoints, select the threshold that removes the most extras without losing a baseline-detected reference; use the lower threshold to break ties. The chosen strict rejection cutoff is **z < -7.3502650135572845**. It removes `new_000123/A14605` and `new_000133/A5986`, changing calibration from six misses/twelve extras to six/ten. Invalid ROIs remain unchanged; an actual nonfinite descriptor or broken feature contract stops execution.

The [calibration record](evidence/proposal-verifier-r133/fit/calibration.json.gz) retains every tried threshold and its complete-pipeline outcomes. Threshold selection here is a declared TRAIN-calibration operation. It is not a DEV sweep or a guarantee of zero errors on future photographs. The model, split, source files and selected thresholds were [sealed](evidence/proposal-verifier-r133/fit/sealed-fit.json) before the [DEV scoring start](evidence/proposal-verifier-r133/dev/evaluation-start.json), following the separation between classifier learning and decision-threshold choice described in official scikit-learn guidance [4,5]. The classifier was not refitted on calibration afterward.

## 6. The sole changed development output

The fixed rejection policy removes only **`new_000089/A17078`**. Its original detector score is 0.405979, so this is an already accepted output. Its verifier margin is -8.45598, below the threshold chosen on TRAIN calibration. The box's greatest R116 overlap is only 0.304198 with `new_000089/R042`, below the unchanged IoU >= 0.50 matching criterion.

The proposal spans approximately x=578.78–658.95, y=450.31–475.42. The greatest-overlap visible-front reference spans x=579.98–614.00, y=456.00–474.00. The proposal is substantially wider than that exposed reference beside the gripper. This is an incorrect output under the visible-front target and fixed evaluator, not proof that the crop contains no cassette pixels. R042 remains correctly detected by its unchanged **A9514** output, including its available left corner. Removing the poorly matched extra preserves that front and does not infer its hidden right corner. Its IoU is below 0.50, so the fixed evaluator categorizes it as an other extra rather than a duplicate extra.

The final gate preserves all 583 two-known-corner detections, 57/60 one-known-corner detections and 19/23 zero-known-corner detections. All 1,218 available endpoint identities and errors are identical. Five-pixel pairs remain 570/583, ten-pixel pairs 581/583, and the three empty DEV images still return no outputs. The sole duplicate remains. No detections, coordinates, native scores or unknown-corner conventions are changed among retained records.

The standalone HTML report shows the actual removed output and all five lower-floor recovery opportunities in separate sections. Those five opportunities are not mislabeled as successful verifier recoveries. Original image bytes are embedded once per photograph; overlays are drawn from saved coordinates. A display-only correction excludes shifts in local list indices from semantic reference changes.

The measured complete DEV descriptor pass scores 764 valid proposals and abstains on one invalid ROI. It takes 1.30 seconds over twenty images, a median of about 66 milliseconds per image, including source-file reading/hash verification, cropping, HOG and scoring. This is a CPU research-workspace measurement on the larger lower-floor candidate set, not a production latency guarantee or a matched baseline speed benchmark.

The separate [optional inference adapter](../../scripts/apply_proposal_verifier_r133.py) is also executed on all twenty baseline output sets. It retains exactly 677 of 678 original records, removes only A17078, and reproduces the measured rejection output order and geometry. Its median crop/HOG/scoring time is about 35 milliseconds per image, excluding original-file loading and the detector, with three empty scenes included. The [integration receipt](evidence/proposal-verifier-r133/adapter-integration.json) distinguishes this smaller baseline-only pass from the larger diagnostic pass above. No live application wiring was changed.

## 7. Validation, thesis value and next boundary

Six numerical/selection tests and four synthetic full-policy tests passed. They cover tiny visible crops, exclusion of outside-ROI pixels, partial-overlap/duplicate supervision, portable JSON scoring, failure paths, admission abstention, strict rejection and image-qualified anchor identities. A separate [27-check audit](evidence/proposal-verifier-r133/independent-audit.json) verifies source and input identities, reconstructs all four DEV output sets, independently recomputes matching, checks every score/outcome join and replays one held-out crop. These checks support the software and reported measurement; they do not create new test recordings.

The thesis can now distinguish three results: the existing detector score admits many confusers when lowered; typical physical size does not resolve visibility; and a separately learned appearance signal yields a **limited precision benefit** but no supported missed-front recovery in this pilot. The result does not prove data insufficiency to be the sole cause, nor does it show that more verifier capacity would solve the misses.

For minimalism, retain the optional gate and its exact fitted artifact, but do not add a menu of enhancement, size, temporal and threshold rules. A separately declared next hypothesis could supervise **proposal adequacy** on the overlapping poorly localized TRAIN outputs that this pilot ignores. That must distinguish localization failure from physical background and retain all true fragments. It would be a new experiment with fixed TRAIN-only choices, not an adjustment around the removed DEV case. The existing qualified real-data treatment remains another distinct training question; neither is automatically combined with this helper.

All twenty DEV photographs and 106 TRAIN photographs share a user-confirmed source video, and the supplied initializer used these DEV images for model selection. The thirty verifier-calibration photographs were already used to train the detector. The observed one-extra improvement is therefore development evidence. It does not establish unseen-recording performance, statistical superiority from 666 independent samples, a calibrated probability, or a production promotion. The historical seed-46 research baseline and source-bound R100 manuscript remain separate and unchanged.

## 8. Using the optional program

Use the recorded inference dependencies in [requirements-r133-helper.txt](../../requirements-r133-helper.txt). Add the repository's `scripts` directory to the Python import path. Load the fixed artifacts once, then call the adapter after the existing baseline postprocessing:

```python
from apply_proposal_verifier_r133 import load_fixed_verifier, reject_frame

model, policy = load_fixed_verifier()
kept_predictions, audit = reject_frame(original_rgb_image, predictions, model, policy)
```

`original_rgb_image` is a Pillow RGB image of the clean original frame. Predictions use the existing `bbox_xyxy`, `confidence`, `class_id` and `keypoints` fields in that same original pixel coordinate system. Do not pass letterboxed coordinates, BGR pixels or an annotated screenshot. The return preserves original record objects and order, and explicitly reports removed indices and margins. The helper admits no new boxes and contains no runtime threshold search.

The CLI writes a separate candidate file and refuses to overwrite an existing output:

```bash
python scripts/apply_proposal_verifier_r133.py \
  --image original.png --predictions baseline.json --output candidate.json
```

There is no new GPU notebook for the completed experiment: the actual detector export, verifier fitting, calibration, DEV replay and adapter integration have already run on CPU. Reproduction commands and file roles are recorded in the [evidence README](evidence/proposal-verifier-r133/README.md).

## References

1. Cheng, B., Wei, Y., Shi, H., Feris, R., Xiong, J., and Huang, T. “Revisiting RCNN: On Awakening the Classification Power of Faster RCNN.” ECCV, 2018. [Primary paper](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Bowen_Cheng_Revisiting_RCNN_On_ECCV_2018_paper.pdf).
2. Dalal, N., and Triggs, B. “Histograms of Oriented Gradients for Human Detection.” CVPR, 2005. [Primary paper](https://people.eecs.berkeley.edu/~efros/courses/AP06/Papers/dalal-cvpr-05.pdf).
3. Shrivastava, A., Gupta, A., and Girshick, R. “Training Region-Based Object Detectors With Online Hard Example Mining.” CVPR, 2016. [Primary paper](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.pdf).
4. scikit-learn. “Tuning the decision threshold for class prediction.” [Official documentation](https://scikit-learn.org/stable/modules/classification_threshold.html), accessed 26 December 2026. The experiment uses installed scikit-learn 1.8.0; current documentation is conceptual guidance, not a substitute for that recorded implementation.
5. scikit-learn. “Common pitfalls and recommended practices.” [Official documentation](https://scikit-learn.org/stable/common_pitfalls.html), accessed 26 December 2026.

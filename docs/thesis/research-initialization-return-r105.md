# R105: initialization return, training cost and remaining failures

Completed 2 December 2026, Asia/Hong_Kong. [PR181](https://github.com/Siuuuers/dl/pull/181) returns the R104 experiment. The analysis below uses immutable result commit `e6a08a907bf674f25ede7ee793621e5311230297` and executable source `007cecb6e3918b1a1299c31a647648915aa2f0e0`. The [evidence index](evidence/initialization-return-r105/README.md) links the reassembly, independent scoring, training audit, complete case ledgers and reproduction commands.

## Decision supported by this return

Under the shared 200-epoch recipe, the supplied cassette starting point produces **8 misses, 2 duplicates and 26 other extras**, versus **13, 0 and 30** from the generic pose starting point. Both are fresh optimization runs from pretrained weights. This experiment does not include random initialization.

The supplied start is the stronger continuation for the current emphasis on finding visible fronts while controlling extras. It also preserves more complete pairs within 5 pixels. The generic start removes the two duplicate outputs while retaining both of their owners, so that benefit is real in this comparison. Neither initializer improves every primary error count over the other. One seed on familiar development photographs does not establish a general superiority of an initialization strategy.

The subsequent saved-output experiments support keeping the existing additional hard suppression: removing it recovers a front but creates many duplicates, and a fixed linear Soft-NMS substitution returns exactly the original output records. A separate positive-area check removes two invalid generic-model outputs without affecting recognition. These findings are recorded as development evidence; they do not silently replace the application's checkpoint or output policy.

## What was verified

Both complete model files and the evidence archive pass their published size and SHA-256 checks. The audit verifies 111 returned Python source files against the executable commit, the fixed R102 manifest and labels, model identities, full training receipts and input traces. The original scorer reproduces the complete returned measurements and per-image details exactly. An independent matcher reproduces match identities, duplicates and complete-pair counts.

Independent NumPy reconstruction of all 80 saved arm/head/image stages reproduces above-cutoff selected-anchor order and pre-clipping output rows, including the one-to-many suppression path. The hash-verified NPZ contains 400 arrays; all 80 individually recorded decoded-array hashes agree. One-to-one reconstruction validates and uses the saved top-300 pool rather than rerunning Torch top-k tie behavior. This is arithmetic replay of saved arrays, not execution of the original Torchvision operator or a fresh GPU inference. The producer records 40 image forwards with unchanged model states; this audit performs **0 model loads, 0 model forwards and 0 optimizer updates**. The paired consumed-tensor hashes are recorded evidence; historical augmented tensor bytes were not retained for fresh reconstruction.

## The controlled comparison

Both arms use the same reviewed 142 training photographs, 3999 fronts and 7259 known corners, including 13 empty photographs. They share the final two-corner architecture, QFL policy, seed 46, 1280-pixel full-image setting, batch 4 and initial learning rate 0.001. Each completes 200 epochs, 7200 batches, 28400 image presentations and 463 optimizer updates. Every epoch contains all 142 training identities exactly once. The full consumed-image and augmented-tensor traces agree between arms.

The final native EMA checkpoint is the declared endpoint. Recognition uses the unchanged R102 reference: **658 fronts, 1224 known corners and 583 complete pairs on 20 development photographs**. A partial front here means a reference with fewer than 2 known corners; this is not a measurement of its physical occluded fraction. The native training validation monitor instead uses supplied664 labels and is kept separate.

**Table R105.1. Final recognition under the fixed reference and output rules.**

| Starting weights | Output head | Misses | Duplicate extras | Other extras | Detected / 658 | Partial detected / 75 | Complete pairs within 5 / 10 px, of 583 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Supplied cassette | One-to-one, primary | 8 | 2 | 26 | 650 | 67 | 573 / 582 |
| Generic pose | One-to-one, primary | 13 | 0 | 30 | 645 | 62 | 560 / 583 |
| Supplied cassette | One-to-many | 4 | 5 | 33 | 654 | 71 | 569 / 582 |
| Generic pose | One-to-many | 11 | 2 | 43 | 647 | 64 | 569 / 582 |

Duplicates and other extras are disjoint here; total extras are their sum. An unmatched extra is not automatically a background mistake. All 583 complete-corner fronts are detected with usable corners in all four outputs, although their coordinate errors differ. Both primary outputs produce zero detections in the three empty development photographs; generic one-to-many produces three.

Supplied-start primary detection is **650/658 = 98.78%**, including **67/75 = 89.33%** of partial fronts. Generic-start primary detection is **645/658 = 98.02%**, including **62/75 = 82.67%** of partial fronts. The generic model gains 3 reference identities and loses 8 relative to the supplied model. Its 0-duplicate result preserves the two former owners, `new_000089/R041` and `R049`. The [complete case record](evidence/initialization-return-r105/cases-summary.json) preserves these exchanges rather than explaining the net count alone.

Switching the supplied model to one-to-many gains exactly 4 fronts and loses none, at the cost of 3 more duplicates, 7 more other extras and 4 fewer complete pairs within 5 pixels. Each head has its own decoded predictions and native output path; this is not a suppression-only comparison.

## Why the 200-epoch run took longer

**Table R105.2. Recorded completed-arm training time.**

| Arm | Seconds | Minutes |
| --- | ---: | ---: |
| Supplied cassette start | 6342.703 | 105.71 |
| Generic pose start | 6813.401 | 113.56 |
| Sum of both completed arms | 13156.104 | 219.27 |

The sum is approximately **3 hours 39 minutes**, excluding setup, downloads, mounting and prior failed attempts. The reference arm was restored and reused in the final return session; the sum is not a claim that both arms trained continuously in that session. Both full receipts record the same software versions and T4 GPU class, which does not prove one physical GPU or VM.

Relative to the recent 30-epoch R95/R98 recipe, R104 also changes the initial learning rate from **0.0001 to 0.001** and the initial bias warmup rate by the same factor. The linear learning-rate and native loss-head weighting schedules span the declared epoch count. Therefore, an older-versus-newer endpoint comparison does **not isolate training duration**. The R104 pair still isolates its two declared initialization policies under a common new recipe.

The [training audit](evidence/initialization-return-r105/training-audit.md) preserves native validation snapshots at epochs 30, 50, 100, 150 and 200, along with fixed ten-epoch windows. At epoch 30, supplied-start native box AP50 is 91.608%, versus 91.775% at epoch 200; its stricter AP50–95 changes from 43.823% to 46.256%. Generic AP50 changes from 90.940% to 90.805%, while AP50–95 changes from 42.161% to 45.509%. The curves fluctuate and are not evidence that 200 epochs is optimal or necessary.

![Native validation curves with individual epochs and trailing ten-epoch averages](evidence/initialization-return-r105/training-curves.png)

**Figure R105.1.** The returned supplied664 monitor. These values do not reconstruct intermediate R102 recognition. Live QFL training and EMA/native validation have different objective paths, so their classification-loss magnitudes must not be compared directly to diagnose overfitting.

Only final model checkpoints were returned. Epoch 30 within a 200-epoch decay schedule is also different from the endpoint of a separately decayed 30-epoch schedule. We cannot infer that stopping at 30, 50 or 100 would preserve 8 misses. Future training instructions should put epochs, expected per-arm time and estimated total time before the run cell. A budget comparison would need declared schedules and retained intermediate recognition outputs, not an unqualified early-stop recommendation from these curves.

## What remains missed, and why

Every remaining miss in all four outputs has an eligible dense box at reference IoU at least 0.50. No above-cutoff miss is attributed to top-300 truncation or final matching competition. The supplied primary output has **7 score-limited cases and 1 case removed by additional post-clipping suppression**. Generic primary has 11 score-limited cases and 2 additional-suppression cases. See the [stage ledger](evidence/initialization-return-r105/cases-stage-ledger.json).

**Table R105.3. The supplied primary model's eight missed fronts.** Dimensions describe the current reference box in original-image pixels; scores are maxima over eligible dense boxes, before later selection.

| Reference identity | Width × height, px | Known corners | Highest eligible score | Immediate output bottleneck |
| --- | ---: | ---: | ---: | --- |
| `new_000008/R001` | 217.50 × 10.00 | 1 | 0.216269 | Score below 0.25 |
| `new_000008/R007` | 80.00 × 23.00 | 1 | 0.037443 | Score below 0.25 |
| `new_000008/R033` | 50.00 × 45.56 | 1 | 0.132410 | Score below 0.25 |
| `new_000011/R055` | 31.00 × 18.00 | 1 | 0.204949 | Score below 0.25 |
| `new_000011/R060` | 26.00 × 12.00 | 0 | 0.072441 | Score below 0.25 |
| `new_000053/R022` | 47.00 × 10.00 | 1 | 0.000354 | Score below 0.25 |
| `new_000087/R048` | 44.33 × 21.00 | 1 | 0.238186 | Score below 0.25 |
| `new_000089/R048` | 46.00 × 32.00 | 1 | 0.377154 | Additional hard NMS |

Three have a shorter side of 10–12 pixels; five are larger. All have fewer than two known corners. These are descriptive properties, not a causal test of size, occlusion or data sufficiency. A geometrically eligible dense box may occur without a reliable recognition score. Its existence does not justify globally raising scores or deleting difficult labels.

The supplied primary model's 26 other extras contain no invalid boxes and all occur on nonempty images. Twelve have maximum reference IoU between 0.25 and 0.50. Five missed references are the closest-overlap reference of an extra in that range: image 8 R001, image 11 R055 and R060, image 87 R048 and image 89 R048. The [extra ledger](evidence/initialization-return-r105/cases-extra-ledger.json) preserves the boxes. This is geometric association, not established physical ownership. It shows why improving scores alone is an incomplete proposal: adequate low-score geometry can coexist with a retained box whose extent or position fails the required overlap.

The most informative suppression example is `new_000089/R048`. Eligible A9381 has score **0.377154** and reference IoU **0.591031**. Broader A17089 scores **0.496279** but has reference IoU **0.419749**. Their mutual IoU is **0.664439**, so hard NMS removes the eligible box and retains the broader unmatched extra. The [original-pixel figure and exact values](evidence/initialization-return-r105/cases-note.md#one-genuine-suppression-failure) show that the broad prediction extends across the gripper. This supports investigating score ordering relative to visible-front extent; it does not show that the training targets requested that ordering or identify a historical causal update.

## Completed experiments using the saved outputs

Three separate interventions were fixed after inspection of the baseline stages and before their replay, using the same reference, score cutoff, matching and corner rules. This is retrospective development diagnosis, not independent preregistration. There was no threshold grid, reference-informed output selection or new inference.

**Table R105.4. Fixed-output diagnostics: misses / duplicates / other extras.**

| Procedure applied to primary output | Supplied start | Generic start |
| --- | ---: | ---: |
| Original additional hard NMS | 8 / 2 / 26 | 13 / 0 / 30 |
| Omit additional NMS | 7 / 95 / 41 | 11 / 171 / 39 |
| Replace it with linear Soft-NMS | 8 / 2 / 26 | 13 / 0 / 30 |
| Separately remove nonpositive-area outputs | 8 / 2 / 26 | 13 / 0 / 28 |

Removing additional NMS recovers supplied `new_000089/R048`, with no lost front, but adds 93 duplicates and 15 other extras. Generic output recovers two fronts and adds 171 duplicates and nine other extras. The cost rejects omission as a useful replacement under the present priorities.

Linear Soft-NMS uses the existing IoU trigger 0.50, multiplies each affected remaining score by `1 - IoU`, reorders, and keeps the strict 0.25 score cutoff. Both arms return exactly their baseline output records. In the illustrated case, A9381 falls to **0.126558249** after decay and still fails the cutoff. This particular substitution supplies no benefit; other settings were not searched.

The positive-area rule removes generic A136 in image 8 and A58 in image 56, both zero-height boxes at the top image boundary. It changes other extras from 30 to 28 and preserves all matched identities, matched anchors and corner results. It is a small output-validity cleanup, not recovery of missed cassettes. The supplied primary output contains no such invalid box. The [full diagnostic results](evidence/initialization-return-r105/cases-diagnostics.json) retain corner results and every gain/loss.

## How the literature informs the next decision

The literature supplies methods and limitations; the returned cassette evidence supplies the result.

- **Initialization:** He, Girshick and Dollár's [Rethinking ImageNet Pre-Training, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.pdf) shows that pretraining can accelerate optimization and that some random-start detectors can catch up given sufficient data and training. R104 instead compares two pretrained policies. The paper does not establish a necessary duration for this small cassette cohort.
- **Failure analysis:** Bolya et al.'s [TIDE, ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf) separates detection error mechanisms using saved predictions. Our stage audit follows that diagnostic principle. Its fixed-threshold counts are not standard TIDE delta-AP results, and its other extras are not all certified background errors.
- **Suppression:** Bodla et al.'s [Soft-NMS, ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.html) motivates replacing removal with overlap-based score decay without retraining. The unchanged cassette result is useful adverse evidence and should stay in the research record.
- **Score meaning:** Li et al.'s [Generalized Focal Loss, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf) motivates jointly learning classification and localization quality. A QFL score should not be described as a calibrated probability that a cassette exists. The repository's native pose quality and assignment construction must be described from its own implementation, rather than assumed identical to the paper's box-IoU target.
- **Development reuse:** Cawley and Talbot's [JMLR 2010 model-selection study](https://www.jmlr.org/papers/v11/cawley10a.html) explains how repeated selection on a finite evaluation sample can bias its apparent performance. This supports preserving the familiar-development-image limitation. It does not prove that this observed improvement is spurious.

## Next research direction and annotation status

The next useful question is whether eligible partial-front boxes receive scores and ordering consistent with the required visible material. Score-limited cases and the demonstrated suppression case should be considered separately. Before another loss or architecture change, use matched partial fronts as controls and inspect training assignment and box-versus-corner quality for corresponding training examples. An investigation at the returned checkpoints would measure their current objectives; it would not reconstruct training history.

Do not schedule a further long initialization pair merely to repeat this result. If optimization budget itself becomes the question, isolate that factor and retain declared checkpoint evaluations. Do not select an epoch by repeatedly inspecting these same 20 photographs and then present them as an untouched test.

No annotation is edited or deleted in R105. The physical target remains the visible embedding-cassette front; including rack or gripper material would change the target definition. The focused R104 training review still has unresolved ownership at `new_000041/R009` and `new_000114/R007`. The earlier development question at `new_000010/R034` also remains as documented. Prediction disagreement and confidence alone do not resolve any of these.

This note and the thesis working guides carry the new evidence. The source-bound R100 Word manuscript, its R73 tables and its page-validation record remain a dated edition. A future manuscript update must replace the reference and method comparisons coherently and be rendered again; these R102 results are not retroactively attributed to its existing tables.

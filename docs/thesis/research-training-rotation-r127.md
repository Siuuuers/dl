# R127: executable preparation for the fixed rotation comparison

6 December 2026, Asia/Hong_Kong.

**Completion update, 9 December 2026:** [R128](research-rotation-return-r128.md) audits the PR206 return: primary one-to-one 9/1/25 → 7/1/18, with corner and diagnostic-head tradeoffs. Saved predictions and recorded non-rotation controls replay exactly. The actual return binds continuation helpers beyond this prepared fresh-only path; its checked witness digests and remaining source/chronology gaps are explicit in R128. The preparation below remains historical.

## Decision and question

Prepare one controlled comparison of added training rotation: degrees 5 versus degrees 0. Both arms use the accepted corrected TRAIN labels, the same supplied epoch-173 initializer and seed 47. This implements the [R125 design](evidence/training-recovery-return-r125/rotation-ablation-design.json), rather than selecting a new treatment from the R126 angle census.

No recognition improvement is claimed. The accepted seed-46 10 misses / 0 duplicate extras / 15 other extras remains the working research baseline. The original seed-47 label pair remains unpaired; its completed descriptive evaluation is not repeated. The two optional saved-array case explanations remain unavailable in the public PRs as of this preparation.

The treatment changes additional image rotation during training. It does not estimate an orientation for incoming photographs, straighten camera views or remove naturally slanted examples. Both final models retain the same original-view inference and output rules.

## Fixed comparison

| Item | Control (`reference`) | Candidate (`candidate`) |
| --- | --- | --- |
| Added training rotation | degrees 5: sampled between minus and plus five degrees | degrees 0: no added rotation |
| Source labels | Corrected R113 overlay, 3998 TRAIN fronts | Identical corrected labels |
| Source images | Same 142 TRAIN photographs | Same 142 TRAIN photographs |
| Initializer | Supplied epoch-173 weights, fixed SHA-256 | Identical initializer |
| Seed | 47 | 47 |
| Schedule | 200 epochs, 7200 batches, 28400 image presentations, 463 optimizer updates | Same schedule and update indices |
| Architecture and loss | Existing scale-s Pose26 and beta-two QFL adaptation | Same architecture and loss |
| Other settings | Existing batch 4, FP32, workers 0, optimizer, scaling, translation, HSV and flip settings | Same settings |
| Selection | Fixed final native EMA checkpoint | Fixed final native EMA checkpoint |

The [executable protocol](evidence/training-rotation-r127/protocol.json) binds the original design, full optimizer-update index list, corrected labels, both development references and the execution policy. The old label-treatment protocol and its equal-pixel gate remain unchanged.

## Why the new comparison needs a different augmentation check

In a label-only comparison, image pixels should match. Here, a successful rotation treatment intentionally changes pixels, transformed boxes and keypoints. It can also change clipping, corner visibility and the retained target count. Requiring identical outputs from augmentation would reject the treatment itself.

The correct control is equal source identity, source labels and realized non-rotation choices. An equal seed alone does not demonstrate this. The observer therefore records the relevant native Python/NumPy draws and the installed nonspatial Albumentations pipeline's private-generator identities and actual parameters. Only the validated added-rotation draw may differ. RNG evidence uses digests and generator-sharing relationships; it is not a resumable training-state checkpoint.

The observer must not create extra random draws or reseed each image. The native first-call seed behavior remains intact, and the private-generator observation occurs after that guard. Candidate traces are compared against the corresponding reference records during execution. Missing evidence, mismatched source order or an unexpected non-rotation choice stops the comparison instead of relabeling it as paired.

The new runner uses a private binding of explicitly selected frozen implementation functions. Its globals contain the R127 staging, recipes and checks. It does not modify the imported historical module's globals or replace the existing R113/R121 verifier. The complete source closure is recorded with the execution.

## Execution and recovery policy

The notebook has four code cells: fixed-source setup, dependency/data preparation and two reduced-size CPU prefixes, two full-resolution GPU prefixes followed by the complete pair, and final evaluation/packaging. Each CPU prefix consumes two minibatches; each GPU prefix consumes four. Prefix models are discarded before the measured arms start from the shared initializer.

This is a fresh-arm execution path. Completed arms may be restored as authenticated artifacts when their source, data, recipe and runtime agree. An incomplete arm is preserved and rejected; the notebook does not resume its optimizer or augmentation streams. The user can explicitly relocate the interrupted arm and restart that arm from the supplied initializer while retaining a compatible completed control.

This choice avoids assuming that the privately repaired continuation helper is part of this new public runner. The earlier CPU restoration pass does not certify GPU continuation. If partial-arm restoration is added later, it requires its own implementation and short same-label comparison on the actual GPU runtime before long training.

Review found a completed-arm retry problem before publication: child verification output could be appended to already packaged run logs. The R127 runner now verifies completed arms without opening or changing those logs. New-arm output is still retained. An isolated fake-child orchestration fixture confirms byte-identical retained files and synthetic package output on a complete retry; it does not stand in for actual runtime or model validation.

## Prospective runtime and source pins

Use the pinned Ultralytics 8.4.182 source, Albumentations 2.0.8 and albucore 0.0.24. These are explicit prospective R127 environment choices. They do not reconstruct unknown historical augmentation versions from the interrupted R121 run. Keep the installed compatible Torch/Torchvision pair during setup and record the actual runtime for both arms.

The notebook selects one final OpenCV provider, opencv-python-headless 5.0.0.93, after dependency installation. The standard Ultralytics distribution remains installed so its existing version/source checks remain unchanged. Ultralytics's package metadata names opencv-python, so the headless substitute does not formally satisfy that distribution-name requirement; no clean pip-check result is claimed. The runtime records and checks the actual provider and imported binary. Both arms must use that same recorded runtime.

This is an environment decision, not a new image-processing treatment. The existing native source hashes, model construction, label loading and full-resolution prefixes remain the checks on the actual execution. Newer documentation describes APIs absent from the pinned Albumentations version; those APIs must not be imported into this experiment by assumption.

## Outputs and interpretation

Final evaluation uses the same twenty images per arm and forty original-view forwards in total, with both native heads decoded from each forward. R116 is primary, and R111 is the fixed sensitivity reference on the same predictions. Keep confidence strictly above 0.25, the existing post-clipping suppression and IoU matching rules, and endpoint confidence at least 0.50.

Report misses and total extras together. Total extras include both duplicates and other unmatched predictions. Preserve all gained/lost reference identities, empty-image outputs, invalid outputs and corner results. All 583 complete reference pairs remain opportunities, including misses and unavailable pairs.

The new evaluation also reports each model's error on identical available reference/endpoint identities, along with availability gains and losses. This prevents a smaller conditional median over a changed returned set from being mistaken for better accuracy on the same corners. Common-endpoint errors remain conditional and must be read with the fixed-denominator coverage metrics.

The candidate dominates the primary development vector only when neither misses nor total extras increases and at least one decreases. Mixed outcomes remain explicit tradeoffs, with no invented exchange rate. Corner outcomes remain visible secondary results. No model promotion, further angle sweep, threshold search or new seed follows automatically.

## Returning the result

After package verification, the notebook saves the full return bundle to the Drive backup's `final-return` folder and downloads a smaller diagnostics ZIP by default. The smaller ZIP contains the evaluation summary, staging metadata, paired-training summary and six CPU-prefix/GPU-prefix/full-training receipts. Its manifest hashes every member and binds the separate complete bundle by size and SHA-256. This supports an initial result review without uploading weights or raw arrays from a phone; independent array or model replay still needs the complete bundle.

Delivery is byte preserving. Existing identical files are reused without rewriting them, and conflicting files are preserved and rejected. The retained delivery fixture uses synthetic content and verifies membership, hashes, reuse and conflict handling. It does not claim a measured size for the eventual real result or repeat the runner's model/evaluation verification.

## Limits and current execution status

The source and notebook are prepared for execution; no R127 GPU prefix, complete training pair or new recognition measurement has run in this workspace. Local checks concern source behavior, protocol/staging identities and software fixtures. A fixture of exact native methods does not replace the actual image pipeline or a GPU training check. Detailed validation is retained in the evidence directory.

The [release record](evidence/training-rotation-r127/release.json) binds the notebook to published source commit `9f5b535444fd304b5c6b356abf3edd4c76848e0f`. The source check passed on that clean published checkout. The notebook installs and uses this fixed version even when the surrounding PR later changes.

All twenty development photographs and 106 TRAIN photographs are from one user-confirmed video with trimmed intervals and unknown-duration gaps. The remaining 36 TRAIN origins are unresolved, and the initializer was selected using development material. This experiment can test a controlled setting on reused development data; it cannot establish unseen-recording performance or future camera-roll tolerance. No new photographs are required for this bounded comparison.

The R100 Word manuscript remains its separately source-bound edition. The current Markdown thesis and entry guides record this executable preparation without rewriting historical results.

## Primary sources

- [Frozen R125 rotation design](evidence/training-recovery-return-r125/rotation-ablation-design.json) and [R126 interpretation](research-descriptive-seed47-rotation-r126.md).
- [Project-pinned Ultralytics augmentation source](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/data/augment.py). The exact source bytes govern this experiment.
- [Albumentations reproducibility guide](https://albumentations.ai/docs/4-advanced-guides/reproducibility/), accessed 6 December 2026. It explains why seeds, pipeline structure, sample order and worker configuration are distinct controls. Its current APIs are not assumed to exist in version 2.0.8.
- [Ultralytics installation guide](https://docs.ultralytics.com/quickstart/), accessed 6 December 2026. It documents headless OpenCV as an execution option; R127 retains the standard pinned Ultralytics distribution and discloses its specific distribution-name substitution above.

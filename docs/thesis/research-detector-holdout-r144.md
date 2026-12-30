# R144: proposals from photographs excluded from detector training

**Completed return, 30 December 2026:** [R145](research-holdout-return-r145.md) authenticates the completed PR223 L4 run, fixed 200-pass trajectory and thirty-photo heldout census. Primary is 79 misses / 49 extras on 910 fronts; 46 of 52 unambiguous useful residuals come from one photograph. No helper is adopted. The preparation and pending-run language below records the state before this return and is historical.

30 December 2026, Asia/Hong_Kong.

## Decision and scope

R144 prepares one bounded experiment: initialize the existing two-corner cassette model from the authenticated generic source, train it on 113 photographs, and inspect its fixed native proposals on thirty photographs excluded from that training. The question is whether those proposals contain enough unambiguous recovery examples to justify a later study of supervision from predictions on excluded photographs. A proposal census is not a learned recognition improvement.

The [protocol](evidence/detector-holdout-r144/protocol.json) fixes the source-only split, generic initializer, 200-pass recipe, final checkpoint, native output rules and census before any new heldout predictions. The protocol plans one measured detector fit, no helper fit, no threshold search and no evaluation of the familiar twenty DEV photographs in this phase. The accepted global labels and application settings remain unchanged. The historical R100 manuscript remains its separately validated edition.

The source audit, actual CPU full-pass/save gate, original-image smoke export and independent-process CPU continuation proof have completed. The latter matches new image/label tensors and all fourteen recorded FP32 state components at boundaries 1→2 and 3→4, including pending gradients. The evidence retains the earlier failed-save attempt caused by missing Polars and the corrected fresh run separately. The [evidence index](evidence/detector-holdout-r144/README.md) and [validation summary](evidence/detector-holdout-r144/validation.json) record these software checks and their limits; the full GPU study and heldout census remain unexecuted.

## Why this question follows R142 and R143

[R142](research-head-selector-r142.md) and [R143](research-residual-selector-r143.md) established a precise limitation: only fourteen useful positive fitting proposals occurred in ten photographs after primary-conflict filtering. The detector had already trained on those photographs. A selector trained on that residual population may receive examples unlike the detector's mistakes on photographs excluded from its training. This is a plausible supervision limitation, not a demonstrated cause of the adverse development results.

Stacking uses cross-validated base-model predictions to train a later estimator. The scikit-learn documentation explicitly distinguishes this from fitting a later estimator on a base model's predictions for the same data that trained that model [1]. This motivates checking the provenance of the proposal examples before adding another classifier or feature family. R144 does not implement `StackingClassifier`, an ensemble, or a complete cross-fitting comparison.

The existing cassette-trained initializers cannot create a clean project training exclusion merely by omitting photographs during the next fine-tuning run. Their inherited weights have already seen project data. R144 therefore uses the exact original generic asset, reconstructed into the established one-class, two-keypoint architecture through `initialization_r104.build_initialized_model(role="candidate", seed=47)`.

The generic file is 24,151,790 bytes with SHA256 `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646`. The native compatible-tensor loader transfers 795 state tensors and initializes 84 fresh tensors. This is not backbone-only transfer: shape-compatible classifier tensors also transfer despite the source person class and target cassette class having different meanings. The original pretraining corpus has not been independently reconstructed. The narrow claim is avoidance of the known project-domain training chain, not proof that every possible external exposure is absent.

The older R105 generic-initialization comparison did not outperform its paired supplied-model initializer. Under that study's older 658-front reference and seed 46, its primary result was 13 misses / 30 extras versus 8 / 28. That historical result establishes neither the current experiment's outcome nor a convergence guarantee. R144 uses generic initialization to make photograph exclusion meaningful, not because generic initialization is already known to improve this task.

## A split problem found before training

The earlier helper split put **all thirteen empty TRAIN photographs into helper calibration**. Its 113-photo helper-fitting group contained no empty photographs. This does not mean the earlier detector trained without empty images: it had used the full detector-training collection. It does mean that directly reusing the helper-fitting group as a new detector-training set would remove every empty example.

R144 defines new experimental roles inside the same 143-photo TRAIN union. Within each source/emptiness stratum, it sorts the SHA256 of UTF-8 `r144-detector-holdout-v1`, a literal NUL separator, and the image ID. It selects the fixed heldout quota from the beginning of each sorted list. No prediction, score, current failure identity or DEV result is used to select membership. The rule is fixed after the source/annotation census; no search over split seeds follows.

| Stratum | Source union | Detector fit F | Heldout C |
| --- | ---: | ---: | ---: |
| Empty `new_*` | 13 | 10 | 3 |
| Occupied `new_*` | 93 | 73 | 20 |
| `old_*` | 31 | 25 | 6 |
| `frame_*` | 6 | 5 | 1 |
| **Photographs** | **143** | **113** | **30** |

| Source annotation category | Detector fit F | Heldout C | Combined |
| --- | ---: | ---: | ---: |
| Fronts | 3,131 | 910 | 4,041 |
| Two known corners | 2,658 | 772 | 3,430 |
| One known corner | 360 | 115 | 475 |
| Zero known corners | 113 | 23 | 136 |
| Known corner points | 5,676 | 1,659 | 7,335 |

The heldout empty images are `new_000135`, `new_000139` and `new_000142`. `frame_0146` is held out; the reviewed `frame_0127` remains in F. Five C photographs overlap the old helper-calibration group; 25 came from the old helper-fitting group. These are new experimental roles, not retroactive changes to any earlier study.

The audit authenticates every image and label, checks the original 1280-by-720 dimensions, validates finite pose rows and canonical unknown corners, and finds no duplicate image IDs, encoded images or decoded RGB images. Existing decimal rounding is checked with an explicit normalized tolerance; coordinates are not clipped or rewritten.

This is a photograph exclusion within the available source collection. All `new_*` photographs share one source video, and filename suffixes are not verified timestamps. Different images can remain highly related. Group and temporal dependence require appropriate evaluation splits [2]; this hash rule does not manufacture an independent recording. The accepted 20-image DEV set remains reused development evidence.

## Training and checkpoint contract

The train loader, augmentation source pool and structural native validation loader contain only F. The structural validation loader exists because the pinned native trainer expects that object, but actual validation and final best-checkpoint evaluation are explicitly suppressed. `val=False` alone is insufficient: the native trainer still requests final validation. Runtime forward accounting must confirm zero EMA validation forwards.

The recipe retains seed 47, beta-two QFL, zero added rotation, batch four, nominal accumulation batch 64, FP32, AdamW, initial learning rate 0.001 and the predetermined 200-pass horizon. One pass presents each of the 113 photographs exactly once, including ten empty photographs and the final single-image batch.

| Quantity | One pass | Full measured run |
| --- | ---: | ---: |
| Image presentations | 113 | 22,600 |
| Batches | 29 | 5,800 |
| Optimizer updates | 10 in the first pass | 373 |
| Empty-image presentations | 10 | 2,000 |

Native warmup and gradient accumulation determine the update sequence. These counts intentionally differ from R139's 142-slot / 463-update experiment. There is no equal-budget accuracy comparison between R144 and R139. Initialization, membership and budget differ, so a later difference cannot be attributed solely to detector exposure.

The output is the fixed pass-200 native EMA checkpoint. Native exports store the EMA in half precision and the fixed inference adapter reloads it in FP32, as explicitly recorded. Optimization continuation uses a separate full-precision state, never the native half-precision optimizer export.

The reduced-resolution CPU pass and full-resolution GPU pass are disposable software gates under the same configured 200-pass horizon. They do not seed the measured training run. Exact continuation additionally requires independent-process comparisons across boundaries 1→2 and 3→4 on the same software and device runtime. The saved state includes model and EMA tensors, pending gradients, optimizer, scheduler, scaler, criterion counters, sampler positions, and global/private augmentation randomness. Pending gradients matter because a pass can finish between optimizer updates. All failed and partial attempts remain distinct evidence.

## What the heldout census will measure

After completed training and checkpoint authentication, thirty original-image forwards export both native heads. The primary one-to-one head and alternate one-to-many head retain the established strict confidence cutoff above 0.25, native stages and post-clipping suppression. A single predetermined F photograph is used for the disposable software export check; no C image is used for that check.

For each C image, let \(P\) be the fixed primary output and \(a\) an eligible alternate. Eligibility requires valid original-image box geometry and no primary overlap strictly above IoU 0.50. Using the unchanged reference matcher, define

\[
\Delta TP(a)=TP(P\cup\{a\})-TP(P),\qquad
\Delta FP(a)=FP(P\cup\{a\})-FP(P).
\]

A uniquely owned positive example must recover at least one reference, lose no previously detected reference identity, and satisfy \(\Delta FP(a)\leq0\). Reference ownership here means exactly one reference box meets the fixed IoU-at-least-0.50 rule. Multiple-owner cases remain explicit ambiguity. A non-useful proposal is not automatically a photograph of physical background: it may contain cassette material, be inadequately bounded, or duplicate an already detected front.

Each addition is replayed separately. The census preserves any matching-ownership changes and any lost reference, without assuming that adding a record makes greedy matching monotone. It also retains corner availability and error changes as secondary observations. A union of individually useful proposals is not evaluated as a deployable oracle policy.

The report distinguishes proposal rows, distinct recovered reference identities and distinct photographs. Several proposals for one front must not be mistaken for several training examples of independent appearances.

| Observed census support | Predeclared interpretation |
| --- | --- |
| No unambiguous useful proposals | Close this fixed checkpoint/pool supervision family |
| Useful proposals occur in one photograph only | Retain a sparse diagnostic; do not automatically launch cross-fitting |
| At least two positive-bearing and two negative-bearing photographs | Minimal support for considering photograph-separated supervision |
| Multiple positive photographs but insufficient negative photographs | Record the missing class support |

Two photographs per class is an engineering screen, not a statistical adequacy claim. More recovery opportunities could simply accompany a weaker detector. Neither larger support nor a passed screen establishes improved recognition. Every outcome ends this phase with a census, without fitting a helper or querying DEV.

## A possible subsequent experiment, conditional on this census

A later two-fold study would require two fold detectors plus a final detector trained on all F. The later helper's training example for photograph \(i\) would use a prediction from a detector whose fold training excluded \(i\):

\[
z_i=D_{-k(i)}(x_i),\qquad x_i\notin\mathcal D_{-k(i)}.
\]

An in-sample helper and an out-of-fold helper should then be compared using the **same** final detector for calibration and development. Attaching them to different test detectors would mix a helper change with a detector change. Fold detectors train on fewer unique photographs; even a careful study evaluates a practical procedure, not memorization in isolation.

C remains excluded from detector fitting, but once its census informs research choices it is not untouched confirmation for those choices. A later helper can use a declared calibration set, while maintaining the distinction between calibration and independent testing. The documentation advises separating classifier training from decision-threshold selection [3]. Repeated optimization of finite validation criteria can itself overfit model selection [4]. These sources motivate restraint; they do not prove that the existing helper failed for one particular reason.

Strictly increasing score recalibration alone is not another recognition hypothesis worth running here. For an invertible increasing function \(f\),

\[
f(s)\ge t\quad\Longleftrightarrow\quad s\ge f^{-1}(t).
\]

When this transformation changes only the helper ranking margin while prediction scores, matcher ordering and conflict rules stay fixed, the available thresholded output sets are unchanged. Such a transformation can serve score interpretation, but cannot by itself create a new attainable miss/extra tradeoff point. This statement does not cover class-dependent or feature-dependent reranking, or changes to candidate generation.

## Alternative data direction and remaining limits

Four previously complete but unused assistant-reviewed photographs remain a separate candidate bank: `frame_0001`, `frame_0035`, `frame_0107` and `frame_0166`. Their 161 fronts contain 156 two-known, four one-known and one zero-known instance. They could test additional real scene contexts; they do not supply broad verified coverage of the hardest partial appearances. They are not pooled into R144.

Fourteen other reviewed photographs remain held across R130, R132 and R138 because 27 occupied source rows and one possible omitted-front region have unresolved ownership or extent. Omitting those difficult rows would create unsupported background supervision. The synthetic C01 composite remains training-excluded for its documented whole-scene defect. No new data-admission, segmentation, depth, size-completion or uncertain-output interface follows from this study.

The thesis can already present the measured improvements and adverse follow-ups coherently. R144 addresses one remaining methodological question. It is not a condition that must be satisfied before writing the thesis, nor a promise that more experimentation will eliminate every remaining error.

## References

[1] scikit-learn developers, “StackingClassifier,” scikit-learn 1.8.0 documentation, online. https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.StackingClassifier.html. Accessed 30 December 2026.

[2] scikit-learn developers, “Cross-validation: evaluating estimator performance,” scikit-learn 1.8.0 documentation, online. https://scikit-learn.org/1.8/modules/cross_validation.html. Accessed 30 December 2026.

[3] scikit-learn developers, “Tuning the decision threshold for class prediction,” scikit-learn 1.8.0 documentation, online. https://scikit-learn.org/1.8/modules/classification_threshold.html. Accessed 30 December 2026.

[4] G. C. Cawley and N. L. C. Talbot, “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,” *Journal of Machine Learning Research*, vol. 11, no. 70, pp. 2079–2107, 2010. https://jmlr.org/papers/v11/cawley10a.html.

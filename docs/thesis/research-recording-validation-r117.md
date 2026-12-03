# Recording overlap, validation scope and the next thin-front study

3 December 2026, Asia/Hong_Kong. Provenance clarification and prospective protocol. No new detector forward, native assignment, training update or recognition measurement.

## 1. What the new information establishes

Asked whether the 142 TRAIN photographs and 20 development photographs include frames from the same video recordings, the user answered: **“Yes, some recordings are shared”**. The [confirmation record](evidence/recording-validation-r117/user-confirmation.json) preserves the question and answer.

This establishes that the existing split is **not recording-disjoint**. It supersedes the earlier uncertainty about whether recordings cross the split. It does not identify individual recording memberships, the number of recordings, temporal separation, near-duplicate frames or the fraction of development images affected. Those quantities remain unknown. It also does not prove a particular amount of optimistic bias in the measured results.

The earlier image-identity findings remain compatible with this clarification. Different encoded images, different decoded pixels and different filenames can still originate from one recording. The R99 audit recorded no exact image-ID, encoded-file or decoded-RGB overlap. The present inventory verifies that the 162 image identities and encoded hashes still match that audited collection, without repeating the historical decoded-RGB computation. The R116 receipt and earlier measurements remain frozen.

The [lineage audit](evidence/recording-validation-r117/recording-lineage-audit-r117.json) checks the original manifest, both actual R113 return inventories, the R116 TRAIN inputs, current development-reference membership, relevant source metadata and all 162 local image headers. None of these inspected sources provides an exact photograph-to-recording map. The original manifest's `new` and `old` values are source buckets, not verified recording IDs. The five additional JPEGs come from the archived review corpus, with their exact nested archive locations retained in the [membership template](evidence/recording-validation-r117/recording-membership-template-r117.json). Export timestamps and an encoder comment do not establish capture times.

This is a bounded audit of the available inventories and provenance. It does not prove that acquisition logs, the original video filenames or other external records cannot supply the missing mapping.

## 2. Which conclusions remain supported

The fixed predictions and reference still give the following development results. No rescoring is needed merely to record a new fact about their origin.

| Primary output | Misses | Duplicate extras | Other extras | Complete pairs within 5 pixels |
| --- | ---: | ---: | ---: | ---: |
| Fresh original-label control | 11 | 3 | 18 | 567/583 |
| Corrected-label candidate | 10 | 0 | 15 | 570/583 |

The [completed reference replay](evidence/annotation-assignment-r116/reference/replay/README.md) remains the source of these values. The [paired training-return analysis](research-training-label-return-r114.md) retains two gained fronts, one lost front and adverse endpoint-error changes. Shared recording origin does not alter those identities or the arithmetic. The result remains an observed paired difference for these photographs and this reference under the recorded training design.

Its scope is now explicit: **development performance with confirmed source-recording overlap**. It does not estimate the expected gain on an unseen recording. The 666 fronts, 583 complete pairs, individual endpoints and 20 photographs cannot be treated as independent recording-level replicates. A second seed on the same split would address another source of variation, but would not remove the recording overlap or turn the cohort into an independent test.

Grouped-validation guidance requires evaluation groups to be absent from the corresponding training fold when the intended claim concerns unseen groups [1]. Götz-Hahn and colleagues document same-video frame splitting and earlier feature-learning exposure as distinct evaluation problems [2]. These sources support the design distinction. Their numerical performance changes are not estimates of bias in this cassette detector.

## 3. The starting checkpoint also matters

The repository's [model card](../../metadata/model_card.json) documents selection of the supplied epoch-173 checkpoint by the minimum summed validation loss over epochs 1–300. Its [training configuration](../../metadata/training_config.json) records the original 137 TRAIN photographs and 20 development photographs. Both arms of the recent labels-only pair start from that same cassette checkpoint. Thus the initializer's selection exposure to these development photographs is already known, independently of the unresolved recording map.

Moving some of these photographs into a new directory does not remove their earlier use for fitting, checkpoint selection or research decisions. Likewise, excluding a recording only from a later fine-tuning stage does not remove its possible exposure during earlier cassette training. The complete initialization chain must be considered [2]. Repeated choices made using the same finite development cohort also constrain subsequent performance claims [3].

A future comparison intended to assess withheld recordings should start before any cassette fitting or selection involving those groups. A verified generic initializer is a practical option to investigate, using identical starting weights in both arms. The source metadata document a COCO pose initializer, but this audit does not newly inspect that pretraining corpus. Do not use a new initialization policy in only one arm and interpret the resulting difference as the effect of the proposed assignment treatment.

Even with fresh training and recording separation, this already inspected collection remains development material. A group split can improve separation in the next validation design without erasing the research team's prior use of these photographs. A truly untouched final evaluation requires its own defensible provenance and selection history. No new photography is required to continue the present mechanism work.

## 4. The smallest useful validation repair

First recover photograph membership in the original recordings. The [162-row template](evidence/recording-validation-r117/recording-membership-template-r117.json) already contains the exact current split, source location and encoded hash for every image. Its recording, capture-session, frame-index and identity-evidence fields remain null. Partial verified groups are useful, but unresolved entries must not be assigned independent IDs automatically.

Once membership is available, choose the grouping unit to match the claim. Holding out whole original recordings answers a recording-level question. If several video files are segments of one capture session, or share an unchanged cassette arrangement, a broader session or scene claim needs those relationships recorded too. The existence of separate video filenames alone does not prove independent scenes. A temporal gap within one recording addresses a narrower within-recording question and cannot be presented as evidence from an unseen recording.

Choose a fixed grouped holdout or grouped cross-validation only after inspecting the number and sizes of verified groups. Do not prescribe five folds or a particular percentage before knowing whether the collection supports them. Group sizes can be unequal. Keep every frame from a chosen group on one side of a given split [1].

For any new paired training comparison, freeze the eligible groups, annotation release, initialization, training budget, final-checkpoint rule and output thresholds. Both arms use the same eligible training photographs and paired augmentation inputs. Report misses, duplicate extras and other extras together, followed by corner availability and error. Include per-recording outcomes alongside pooled counts. With few groups, report their limited coverage rather than manufacture precision from many correlated objects.

If recording membership cannot be recovered, preserve the existing split for explicitly scoped development work. Do not invent a clean grouped benchmark from filename order or image similarity. The missing mapping is a constraint on the generalization claim, not a reason to discard verified annotations or stop mechanism analysis.

## 5. What the thin-front preparation adds now

The separate [prospective protocol](evidence/recording-validation-r117/thin-protocol/protocol.json) targets the coverage gap found after R116. The source rule is exactly one known corner and an original-image shorter box side of at most 12 pixels. It selects ten actual TRAIN fronts across nine photographs. This follow-up was motivated by an observed earlier coverage gap, and is not retrospectively described as an untouched validation experiment.

An independent NumPy reconstruction uses the saved affine matrices and source labels. It agrees with all logged retention flags and corner-visibility values for 363 source rows across the nine photographs, of which 359 survive the affine retention stage. The [augmentation audit](evidence/recording-validation-r117/thin-protocol/augmentation-audit.json) distinguishes directly logged flags from reconstructed coordinate extents. No image interpolation, color augmentation, detector or native assigner is replayed.

Both thin-cohort drops have a concrete geometric explanation:

| Source TRAIN row | Reconstructed vertical extent before clipping | Result in the saved pass |
| --- | --- | --- |
| `new_000024`, line 1 | Approximately −43.71 to −27.27 pixels | Entire box above the image, zero clipped height |
| `new_000066`, line 19 | Approximately −25.96 to −6.51 pixels | Entire box above the image, zero clipped height |

Their known corners also move outside the image. These observations do not justify relaxing the native retention filter or forcing the invisible targets back into that augmented view. They are one saved realization, not an estimate of drop frequency over training.

The eight surviving thin targets occupy seven full native batches from the already recorded seed-46 pass. Preserve those batches rather than assembling thin-target-only inputs. This fixes 28 photographs, including two empty photographs, and 907 retained targets per checkpoint: 26 zero-known, 112 one-known and 769 two-known. The eight thin targets are the primary cohort. The other 104 one-known targets and the zero- and two-known groups supply collateral-effect checks within the same batch context.

The two conditions remain native pose assignment and CIoU-only pair quality for exactly-one-known targets in the one2one branch. All competing references remain present and full native selection, conflict resolution and normalization are recomputed. The one2many branch remains native. Unchanged formulas for zero- and two-known targets do not guarantee unchanged ownership because competing assignments can move. Shared normalization can also change their scaled loss contributions.

The planned budget is two checkpoint loads, fourteen detector forwards, twenty-eight native E2ELoss calls and fifty-six native pose-branch/assignment calls, with no backward, optimizer update or recognition evaluation. These are **prospective counts**. Execution has not occurred. Before execution, a reviewed runner must regenerate the native augmentation inputs, match the recorded hashes, save the selected tensors and freeze its source and input hashes. Failure of that parity gate stops the experiment rather than triggering another seed or a replacement cohort.

The primary outputs will show each surviving thin target's selected anchor, ordinary box IoU, existing score, assignment quality and normalized target, plus gains and losses across IoU 0.50. Raw-box geometry and native eligibility must be distinguished. Selecting an already existing better box does not train its score or recover a final detection. Any useful assignment change would motivate a separate check of target scale and actual learning, followed by a controlled training experiment. It does not automatically promote the proposed rule.

## 6. Decision and manuscript wording

Keep the existing architecture, QFL and inference settings while completing the focused TRAIN mechanism study. Resolve recording membership before claiming that any trained change generalizes to recordings absent from fitting. The two questions can progress separately, with their evidence scopes visible.

Suggested wording for a future coherent manuscript revision:

> The training and development photographs have distinct image identities, but some originate from the same video recordings. The reported comparisons therefore describe development performance under recording overlap and do not establish generalization to unseen recordings. The supplied initialization checkpoint was also selected using these development photographs. Exact recording membership and temporal separation remain unresolved. A future grouped comparison requires explicit source-recording identifiers and exclusion of the withheld groups from the relevant fitting and model-selection stages.

This companion updates the active thesis guides and requirements. It does not silently revise the separately validated, source-bound R100 Word manuscript. The completed R116 reference, predictions, capsule and receipts remain unchanged.

## Primary references

1. scikit-learn developers, “Cross-validation: evaluating estimator performance,” §3.1.2.4, “Cross-validation iterators for grouped data,” official documentation, accessed 3 December 2026. [Source](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).
2. F. Götz-Hahn, V. Hosu and D. Saupe, “Critical analysis on the reproducibility of visual quality assessment using deep features,” *PLOS ONE*, vol. 17, no. 8, e0269715, 2022, doi: 10.1371/journal.pone.0269715. [Publisher](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0269715). The accessible full text used here is the authors' [1 March 2021 preprint, version 3](https://arxiv.org/html/2009.05369v3), especially Cases I–III. Its application to this detector is a methodological inference.
3. G. C. Cawley and N. L. C. Talbot, “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,” *Journal of Machine Learning Research*, vol. 11, no. 70, pp. 2079–2107, 2010. [Primary paper](https://jmlr.org/papers/v11/cawley10a.html).

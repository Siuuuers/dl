# R121: one source video, coverage, and a second paired training seed

4 December 2026, Asia/Hong_Kong.

**Decision:** retain the current operating setting and prepare one additional original-versus-corrected TRAIN-label pair with seed 47. The recording-membership and label-coverage audit is complete. Full seed-47 GPU training and its recognition results are not yet available. This is a repeatability experiment for an existing treatment, with no new inference component.

## 1. What the user clarified

The user prefers reducing both misses and total extras, while retaining tradeoffs for inspection. No numerical exchange rate between the two is specified. The current diagnostic baseline remains **10 misses / 0 duplicate extras / 15 other extras**, or **15 total extras**. The operating thresholds remain fixed during the next training comparison.

All `new_*` photographs come from **one source video**. Exported order is preserved, but removed fragments create unknown-duration jumps. The new [membership inventory](evidence/recording-sequence-r121/recording-membership.json) records this direct confirmation for 126 photographs: 106 TRAIN and all 20 development photographs. It preserves unknown original frame indices, timestamps, capture-session IDs and contiguous-segment IDs. A numeric filename suffix is an export-order index only.

The 31 `old_*` and five supplementary `frame_*` TRAIN photographs have unresolved recording origins. They are not assigned artificial independent recording IDs. Their origin is the remaining useful provenance question; it does not block the fixed-split repeatability comparison.

The scope is therefore precise: current measurements describe development performance on a video represented in training. They do not estimate performance on an unseen recording. The supplied epoch-173 initializer also used these development photographs for model selection. Neither a new folder assignment nor chronological blocking erases that earlier exposure. Official grouped-validation guidance and the video-quality leakage study support checking the complete fitting and selection chain [S2, S3].

## 2. Completed CPU census and the cost of a naive video holdout

The [audit script](../../scripts/audit_recording_membership_r121.py) verifies six frozen metadata sources, all 162 image hashes and all 162 label hashes. It independently parses the two-corner rows and joins the saved per-image outcomes. There are no detector calls, optimizer updates or split changes. A separate reviewer reproduced all three output JSON files byte for byte from the actual inputs. See the [evidence index](evidence/recording-sequence-r121/README.md).

| Current membership | Images | Fronts | Zero known corners | One known corner | Two known corners | Empty images |
|---|---:|---:|---:|---:|---:|---:|
| TRAIN `new_*` | 106 | 3514 | 136 | 457 | 2921 | 13 |
| TRAIN `old_*` | 31 | 269 | 0 | 0 | 269 | 0 |
| TRAIN `frame_*` | 5 | 215 | 0 | 8 | 207 | 0 |
| TRAIN total | 142 | 3998 | 136 | 465 | 3397 | 13 |
| Development `new_*` | 20 | 666 | 23 | 60 | 583 | 3 |

The 601 TRAIN fronts with fewer than two known corners include **593 in the confirmed video** and eight in `frame_*`. Every zero-known TRAIN front and all 13 empty TRAIN images are in that video. These are annotation-availability counts; they are not measurements of physical occlusion or unique physical cassettes.

Hypothetically excluding the confirmed video would leave **36 photographs, 484 fronts, eight one-known fronts and zero zero-known fronts**. Those 36 photographs still lack verified source membership. This would alter both sample size and coverage substantially, while failing to resolve initializer exposure. It is not an executed split or a ready independent-video benchmark. The current comparison retains the existing split.

Chronological blocks from this one video can answer a within-video development question if designed explicitly. They cannot supply multiple independent videos. Unknown gaps also prevent converting filename differences into seconds, velocity or a time-based exclusion window. Similar neighboring images may be redundant, while neighboring retained indices may jump to very different views; the source statement alone does not quantify either condition.

## 3. Why the next experiment is a paired seed

The completed [seed-46 label comparison](research-training-label-return-r114.md) is the relevant measured improvement:

| Seed-46 result | Original labels | Corrected labels | Candidate minus control |
|---|---:|---:|---:|
| Misses | 11 | 10 | -1 |
| Duplicate extras | 3 | 0 | -3 |
| Other extras | 18 | 15 | -3 |
| Total extras | 21 | 15 | -6 |
| Complete pairs within 5 pixels, denominator 583 | 567 | 570 | +3 |
| Median error on the same 1211 usable endpoints, pixels | 1.596637 | 1.805324 | +0.208687 |

Both primary detection counts improve, but corner quality is mixed and this exact two-file treatment has one completed paired realization. The [R116 reference amendments](research-annotation-assignment-r116.md) preserve these detection and corner outcomes for the fixed predictions. Repeating the pair under one newly fixed seed asks whether the treatment's direction survives changed order, augmentation and relevant training stochastic state.

Bouthillier and colleagues describe pairing shared random sources within each comparison and changing them between comparisons [S1, Appendix C.2]. Here initialization, dataset and hyperparameters remain fixed. The resulting inference concerns **conditional training variability**, not the full uncertainty of an independently sampled training set or new recording. Two paired seeds support a descriptive consistency check; they do not support a precise win probability or a robust significance claim.

The previous diagnostics do not justify another algorithm merely because errors remain. The low cutoff recovers six fronts at a large extra-output cost; the tested suppression rules and local support do not recover a front without a disadvantage. The completed [R120 study](research-thin-training-r120.md) finds qualifying native assignments for all eight retained thin TRAIN targets in both checkpoints. A second seed addresses a different unresolved question from that completed mechanism study.

## 4. Frozen experiment

The [protocol](evidence/training-seed-r121/protocol.json) declares **one new pair, seed 47**, before execution. The original seed-46 source and receipts remain historical evidence.

| Item | Fixed choice |
|---|---|
| Control | Exact previously consumed TRAIN labels: 142 images, 3999 fronts |
| Candidate | Accepted two-file overlay: same 142 images, 3998 fronts |
| Changed files | `new_000041` and `new_000114` only |
| Initialization | Identical supplied epoch-173 checkpoint in both arms |
| Training | Existing architecture, beta-two QFL, 200 epochs, batch 4, FP32, input size 1280 |
| Optimization budget per arm | 7200 minibatches, 28,400 image presentations, 463 optimizer updates |
| Output checkpoint | Fixed final-epoch native EMA; no best-development checkpoint selection |
| Native monitor | Existing supplied 664-front labels, identical between arms |
| Offline primary reference | Current R116, 666 fronts and 583 complete pairs |
| Offline replication reference | Frozen R111, 666 fronts and 583 complete pairs |
| Inference | Score > 0.25, post-clipping hard NMS at IoU > 0.50, matching IoU >= 0.50, endpoint confidence >= 0.50 |

Both offline references use the same saved predictions from **40 final-checkpoint image forwards**, including both output heads. The second reference adds no detector call. R116 is primary for current reporting; R111 maintains the original replication comparison. The reference is not selected after seeing the outcomes. Native validation during training is separate from these 40 offline evaluation forwards.

Actual consumed image order and augmented pixel tensors must match within the pair. All unaffected-image label tensors must also match; the two corrected images retain both full traces. Nominally equal seeds alone are insufficient proof of pairing. The old R113 profile remains the default and its canonical protocol remains equal to the historical protocol; the explicit new profile is `r121-seed47`.

The [four-cell notebook](../../notebooks/baomai_training_seed_r121.ipynb) separates source, work, cache and persistent completed-arm backups. The runnable release pins an immutable source commit and Python dependency hashes. It preserves interrupted work and verifies compatible completed arms before reusing them. The full pair starts from the supplied initializer, independently of disposable execution-check models.

[Preparation validation](evidence/training-seed-r121/validation.md) passes at source commit `f53abf01aa9e5576f658cd9d859f674e9fa54455`. The actual CPU prefixes each complete two batches, four image presentations and two optimizer updates at 320 input size and batch 2. Initial states and paired consumed inputs agree. Neither corrected image occurs in these four consumed images, so this prefix does not establish the treatment's training effect. Full staged-label censuses pass; the complete run must still verify all amended-image exposures. The notebook repeats its execution checks in the user's runtime and checks full-resolution GPU execution before the measured pair.

The prior L4 pair took 6561.95 and 6572.77 seconds for its two arms, approximately **3 hours 39 minutes of training**, plus setup, checking, evaluation and packaging. This is an estimate for comparable hardware, not a runtime guarantee. No seed 48 is conditionally scheduled based on whether seed 47 looks favorable.

## 5. How to interpret the return

For each seed and each frozen reference, report the original-label control, corrected-label candidate, and paired changes in misses and **total** extras. Keep duplicate and other extras separate beneath that total. The user's preferred result is a decrease in both; also retain one improving while the other stays equal, explicit tradeoffs, unchanged outcomes and regressions.

Compare gained and lost detections by fixed reference identity, and extras by image and geometry. A prediction anchor number is not a physical-object identity across independently trained models. Keep complete-pair denominators fixed, preserve common-endpoint comparisons and report availability changes. The same 666 references seen under two seeds do not become 1332 independent objects or two independent videos.

If the treatment improves both primary counts again, the evidence for its repeatability strengthens under this recipe and reused cohort. If it reverses, the thesis should report seed sensitivity. If only extras improve while misses worsen, report the tradeoff without inventing a penalty ratio. Existing masks, thresholds, checkpoint choices and annotations are not retuned to obtain a preferred answer. No best-seed selection or model promotion is automatic.

## 6. Relevant alternatives and what would make them testable

**Relative score learning.** Rank & Sort Loss explicitly ranks positives above negatives and orders positives by localization quality [S4]. That is relevant to the observed score/geometry disagreement. It is a future candidate, but a minimal adaptation still needs decisions about neighboring-front ownership, the quality definition, zero-known corners, one-to-one versus one-to-many scope and normalization. Those choices would be a different treatment and are not inserted into this pair. Paper benchmark gains do not establish gains here.

**Frame diversity.** Yoon and Choi study uniform and adaptive keyframe sampling using visual or semantic dissimilarity for instance segmentation [S5]. This motivates measuring TRAIN redundancy before changing sampling. It does not establish that reducing this small collection, treating filename gaps as elapsed time, or adding a new sampler will improve the current detector. Ordinary once-per-image-per-epoch exposure remains fixed.

**Independent coverage.** The census makes insufficient independent appearance coverage plausible, especially for incomplete-corner examples, but it does not prove that more data alone resolves all errors. An eventual recording-held-out study needs verified groups, training coverage for the intended task and initialization without exposure to the held-out recording. It remains a separate evaluation project.

The thesis can therefore present a complete bounded investigation without requiring error-free detection: an explicit target definition, reviewed labels, controlled training comparisons, separate failure mechanisms, adverse results, and clearly stated evaluation scope. The seed-47 return will strengthen or qualify one particular improvement. Current guides and research companions are updated; the separately validated R100 report source and Word edition remain historical.

## Sources

- **S1.** Bouthillier et al. (2021), *Accounting for Variance in Machine Learning Benchmarks*, MLSys. [Official paper, especially Appendix C.2](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf). Supports paired comparisons and separating sources of variability; it does not establish cassette-specific effects.
- **S2.** Scikit-learn, [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html), grouped and time-series validation sections, accessed 4 December 2026. Supports keeping a held-out group absent from its paired training fold. It does not manufacture independent groups from one recording.
- **S3.** Götz-Hahn, Hosu and Saupe (2022), [*Critical analysis on the reproducibility of visual quality assessment using deep features*](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0269715), PLOS ONE. Supports checking video identity and exposure through earlier fitting stages. Its measured leakage effects are not estimates for this detector.
- **S4.** Öksüz et al. (2021), [*Rank & Sort Loss for Object Detection and Instance Segmentation*](https://openaccess.thecvf.com/content/ICCV2021/papers/Oksuz_Rank__Sort_Loss_for_Object_Detection_and_Instance_Segmentation_ICCV_2021_paper.pdf), ICCV. A relevant ranking objective, deferred pending an explicit adaptation.
- **S5.** Yoon and Choi (2023), [*Exploring Video Frame Redundancies for Efficient Data Sampling and Annotation in Instance Segmentation*](https://openaccess.thecvf.com/content/CVPR2023W/VDU/papers/Yoon_Exploring_Video_Frame_Redundancies_for_Efficient_Data_Sampling_and_Annotation_CVPRW_2023_paper.pdf), CVPR Workshops. Motivates measuring visual/semantic redundancy; it does not justify removing these TRAIN examples without a controlled study.

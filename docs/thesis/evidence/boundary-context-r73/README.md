# Visible-boundary review and crop-margin comparison

Updated 29 November 2026, Asia/Hong_Kong.

One partial front's right box edge is revised to its visible extent. This changes the current model's failure-stage diagnosis while preserving the reported detection and corner outcomes. A separate fixed comparison of smaller crop margins confirms no removals and supplies no benefit over the full-image baseline.

The [research note](../../research-boundary-context-r73.md) explains the image interpretation, automatic crop trigger and implications. All analyses use the existing photographs. The completed [four-cell CPU notebook](../../../../notebooks/baomai_crop_margin_r73.ipynb) needs no user GPU run.

## 1. Adopted reference and corrected diagnosis

The [r73 manifest](../../../../data/reviews/fronts-2026-11-29-r73/manifest.json) and [amendment](../../../../data/reviews/fronts-2026-11-29-r73/amendment.json) change only `new_000090/R039`'s right box edge, from 620 to 615 pixels. The other sides remain at x = 569, y = 449 and y = 470. The known left corner remains at approximately (572.25, 465.34), and the right corner remains unavailable. The reference contains 658 fronts, with 18/57/583 having zero/one/two known corners and 1,223 known corners in total.

The [independent image review](independent-physical-review.json) adopts the outer visible front extent beside the sloping gripper. The separately delivered one-page PDF contains only the changed photograph. Its [build receipt](pdf-build-receipt.json), [visual review](pdf-visual-review.json) and [validation](pdf-validation.json) bind the original image and highlighted amendment. The PDF is delivered outside the repository.

The [portable replay](replay_case.py) evaluates both nominal right edges, 615 and the user's blue alternative at 611, against frozen records. Its [result](case-replay/result.json), [compact summary](case-replay/summary.json) and [90-row comparison matrix](case-replay/matrix.csv) cover three boundaries across 30 saved configurations: six historical methods, 15 R69 arms, six R72 arms and three current inference views. All reported fixed-threshold counts, target associations and corner outcomes are preserved under both alternatives.

For the adopted 615-pixel edge, the [independent all-target raw-stage replay](independent-reference-stage.json) establishes:

| Current original-view diagnostic | r73 result |
|---|---:|
| Misses with eligible boxes below the confidence cutoff | 13 |
| Misses without a decoded box reaching matching IoU 0.50 | 5 |
| Misses caused by native suppression | 0 |
| Maximum one-to-one matches in the original-view pool above 0.25 | 640 |
| Retained one-to-one matches | 640 |
| Additional matches available through suppression changes alone in that pool | 0 |

At R039, A09354's IoU changes from 0.537459 to 0.484767. The highest-scoring eligible original-view candidate becomes A09353, with confidence 0.246242 and IoU 0.593301. Eight decoded boxes remain eligible, but none exceeds the 0.25 confidence cutoff. The reflected A09365 candidate remains matched at IoU 0.566509. The [standalone verifier](verify_reference_stage.py) reconstructs the complete candidate-stage and maximum-matching results without model inference.

The earlier R69 record under **r67** remains a valid historical result: 12 confidence failures, five geometry failures, one native-suppression loss and a one-match fixed-pool bound. Its interpretation is superseded by the r73 boundary correction for the current report. The existing R72 case PDF also retains that earlier reference. The underlying predictions and historical result archives are preserved.

## 2. Fixed smaller-context experiment

The [protocol](crop-protocol.json), [implementation](../../../../scripts/analyze_crop_margin_r73.py), [notebook builder](../../../../scripts/build_crop_margin_r73_notebook.py) and adopted reference were published before new crop inference at source **`f6c5728afa2ee13ed07e123fce87b0263ba71e14`**.

Both checkpoints retain their R72 full-image records, prediction-only trigger groups, proposed removals and exactly-one crop-confirmation rule. The only changed rule is the requested context window:

- R72 side: `ceil(max(256, 3 × union width, 3 × union height))`.
- New side: `ceil(max(256, 1.2 × union width, 1.2 × union height))`.

The factor 1.2 represents 10% on each side before the square and minimum-size constraints. Windows are translated inside the photograph with the same boundary handling. All nine resulting windows are 256-pixel squares. Six are identical to R72, so their saved crop records are reused exactly. The [geometry ledger](crop-margin/geometry-ledger.json.gz) records the three changes:

| Checkpoint | Photograph and group | R72 square side | New side |
|---|---|---:|---:|
| Reviewed labels | `new_000009/G002` | 309 | 256 |
| Reviewed labels | `new_000089/G001` | 271 | 256 |
| Supplied labels | `new_000009/G004` | 330 | 256 |

The execution makes **two exact old-window control calls before three changed-window calls**. Two separate zero-image calls set up the frozen models. Both controls reproduce their R72 input tensors, unclipped points and mapped records. The [runtime controls](crop-margin/runtime-controls.json.gz) and [five crop traces](crop-margin/inference-calls.json.gz) record these checks. Input size remains 768, so the window change alters surrounding context and object magnification together.

The smaller-window configuration confirms zero of six reviewed-model removal proposals and zero of four supplied-model proposals. Final arrays equal the respective full-image baselines. The wider R72 context had confirmed one reviewed-model removal. For that top-edge pair, the new crop produces two overlapping local candidates, causing the fixed uniqueness condition to abstain. The [decision records](crop-margin/confirmation-decisions.json.gz) retain both candidates. The supplied-model partial-front counterexample remains detected.

## 3. Complete result matrix

The [machine-readable matrix](crop-margin/matrix.csv) contains all 16 rows. r67 and r73 scores agree for each arm. Duplicates are included in extras, and every complete-pair fraction uses the 583 eligible reference fronts.

| Reference | Checkpoint | Arm | Misses | Extras | Duplicates | Both corners ≤5 px | Both ≤10 px |
|---|---|---|---:|---:|---:|---:|---:|
| r67 | Reviewed labels | Full-image baseline | 18 | 50 | 14 | 572/583 | 583/583 |
| r73 | Reviewed labels | Full-image baseline | 18 | 50 | 14 | 572/583 | 583/583 |
| r67 | Reviewed labels | Corner rule | 18 | 44 | 12 | 572/583 | 583/583 |
| r73 | Reviewed labels | Corner rule | 18 | 44 | 12 | 572/583 | 583/583 |
| r67 | Reviewed labels | R72 crop confirmation | 18 | 49 | 13 | 572/583 | 583/583 |
| r73 | Reviewed labels | R72 crop confirmation | 18 | 49 | 13 | 572/583 | 583/583 |
| r67 | Reviewed labels | 10% margin, minimum 256 | 18 | 50 | 14 | 572/583 | 583/583 |
| r73 | Reviewed labels | 10% margin, minimum 256 | 18 | 50 | 14 | 572/583 | 583/583 |
| r67 | Supplied labels | Full-image baseline | 50 | 84 | 6 | 542/583 | 566/583 |
| r73 | Supplied labels | Full-image baseline | 50 | 84 | 6 | 542/583 | 566/583 |
| r67 | Supplied labels | Corner rule | 51 | 81 | 6 | 542/583 | 566/583 |
| r73 | Supplied labels | Corner rule | 51 | 81 | 6 | 542/583 | 566/583 |
| r67 | Supplied labels | R72 crop confirmation | 50 | 84 | 6 | 542/583 | 566/583 |
| r73 | Supplied labels | R72 crop confirmation | 50 | 84 | 6 | 542/583 | 566/583 |
| r67 | Supplied labels | 10% margin, minimum 256 | 50 | 84 | 6 | 542/583 | 566/583 |
| r73 | Supplied labels | 10% margin, minimum 256 | 50 | 84 | 6 | 542/583 | 566/583 |

These rows use the fresh R72 CPU control. Its reviewed-label duplicate counts are 14 at baseline and 12 after the corner rule. The earlier archived L4 counts are 13 and 11. The supplied-label CPU control has 542 five-pixel successes, compared with the earlier L4 result's 541. The [R72 evidence guide](../targeted-crop-r72/README.md) records those pre-treatment runtime differences.

## 4. Execution, independent verification and reproduction

All four actual notebook cells completed unchanged in one local IPython session with clean pinned source and verified cached inputs. Cell times were 0.090, 0.774, 6.928 and 0.096 seconds. The [execution receipt](crop-margin/notebook-execution.json) binds the original notebook, [executed copy](crop-margin/executed-notebook.ipynb), four cell logs, runtime, model states and final archive. Both frozen models used CPU FP32 inference with eight effective intra-op threads and one inter-op thread.

The [independent crop verification](crop-margin/independent-verification.json) and [standalone verifier](crop-margin/verify_results.py) reconstruct all nine windows, six reused groups, three changed groups, two exact repeats, five image rasters and input tensors, ten confirmation decisions and all 16 matrix rows. They use saved native outputs and perform no new model inference.

Optional reproduction uses the [four-cell notebook](../../../../notebooks/baomai_crop_margin_r73.ipynb). Its source pin, runtime packages, checkpoint hashes and fixed inputs are checked before inference. The complete [result archive](crop-margin/baomai-crop-margin-r73-results.zip) is 2,183,510 bytes. The [package manifest](crop-margin/package-manifest.json), [member inventory](crop-margin/inventory.json) and [summary](crop-margin/summary.json) provide the machine-readable bindings. Full paired outcomes, prediction arrays and crop mapping records remain alongside the archive.

| Artifact | SHA-256 |
|---|---|
| Fixed crop protocol | `f73785c0a406377f1e4005b84ad59355d3653b458c453dfa25d9c3638b6ca44e` |
| R73 reference manifest | `34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c` |
| Result archive | `5638270144047d753472aff24f6fa09c7f83ec87e600d5619d8b5ab92c0bc816` |
| Execution receipt | `4592f12383d67732646de80a931ddc9b691bc66982b762328419e951adec7e9b` |
| Independent crop verification | `587ba70a62069923b5bcb810f1557359756cbc0938c884f00c65c86bde185881` |
| Source notebook | `85f72b1904ea0aa59f7dd0b371f818f0b5e2e5014aea66614530b8fda41ccf99` |
| Crop summary | `6c545f72787abb6e2b1b2c08ff3fa58ac12dbfdc05ed740bbde9f07999f14686` |
| Portable boundary replay result | `300f15f62d2dcea58aaf1d8f6b06b056d7bed06e7dd0cfe73503cb1c4f21f855` |

The comparison uses the existing development collection. It changes no training weights or live inference defaults. The smaller crop stage is not selected. The corrected candidate evidence directs the next investigation toward partial-front confidence and box extent.

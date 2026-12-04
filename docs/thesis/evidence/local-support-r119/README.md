# R119: local temporal support for weak current proposals

Completed 4 December 2026, Asia/Hong_Kong. This is a development-only CPU experiment on saved detector outputs and original images.

## Decision and measured result

**Reject this fixed local-support rule and keep current detector settings.** It recovers no front and adds eight extras. The [research companion](../../research-local-support-r119.md) explains the physical assumptions, mechanism and next bounded question. The [scientific review](scientific-review.md) records the interpretation limits.

All conditions use the same 20 photographs, R116 reference with 666 fronts, saved candidate model and unchanged score-ordered post-clipping suppression at IoU greater than 0.50. Counts below are misses, duplicate extras and other extras. Duplicate extras are part of the total extra count.

| Condition | Misses | Duplicate extras | Other extras | Total extras | Returned boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing score greater than 0.25 | 10 | 0 | 15 | 15 | 671 |
| Score greater than 0.10 with explicit positive-area filtering | 4 | 7 | 125 | 132 | 794 |
| Existing high proposals plus locally supported weak proposals | 10 | 2 | 21 | 23 | 679 |

The local rule admits 46 weak proposals before suppression. Thirty-eight are suppressed, 35 by high-score proposals and three by another weak proposal. The remaining eight are extras, comprising two duplicates and six other extras. No reference is gained or lost. Every previously matched anchor and baseline extra identity remains unchanged. All 583 complete fronts remain detected, with 570 pairs within 5 pixels and all 583 within 10 pixels. See [full outcomes](outcomes.json.gz), [summary](summary.json) and the [independent reconstruction](review/README.md).

The positive-area control is explicitly different from R118's unchanged 0.10 pipeline, which returned six additional zero-area outputs and gave 4/7/131. It is not a silent revision of that earlier result.

## Confirmed application facts

The [user confirmation](user-confirmation.json) records currently visible-front output only, a camera mounted on the gripper and cassettes that can move relative to the rack. Prior observations may support an existing weak current proposal. They do not authorize hidden-object output, copied historical boxes or invented corners.

The camera mounting does not prove a particular cassette is rigidly held or identify any fragment in these photographs. Zero displacement and full-image affine displacement are alternative initial guesses for image correspondence. They are not verified held-object and rack labels. Exact capture intervals and recording boundaries remain unresolved.

## Frozen experiment

The [protocol](protocol.json) was frozen before local-tracking execution. The [input audit](input-audit/README.md) stages 1,253 native current proposals above 0.10, including six degenerate rows. It preserves their original boxes, scores, predicted corners, anchors and pool order without evaluation labels. There are 482 weak rows at scores greater than 0.10 and at most 0.25.

The rule selects at most 40 Shi–Tomasi texture points per proposal. These points are not the annotated lower-front pose corners. Tracking uses a 9-by-9 original-resolution window with no pyramid and a conservative 2-pixel endpoint margin. It tests zero displacement and the frozen R118 global affine transform as separate initial guesses. A point must pass both solver statuses, finite-coordinate and footprint checks, forward-backward error at most 1 pixel and normalized patch correlation at least 0.8. Two individually passing hypotheses that disagree by more than 2 pixels cause that point to abstain.

A previous baseline detection qualifies only when it contains the guarded footprints of at least two selected points, separated by at least 3 pixels in both images. Exactly one qualifying previous anchor is required. This does not impose a common rigid transform on the two points. A rectangle may contain background or an occluding surface, and a unique box owner does not verify physical cassette identity.

Only the immediately preceding numeric image is eligible when available. Four starts have no available predecessor. High-score current proposals are always preserved. A weak proposal is admitted only if the local rule supports it. Original current geometry, keypoints, score order and suppression remain unchanged. There is no score boost, recursive history, future support or propagated output.

| First support outcome for a weak row | Rows |
| --- | ---: |
| Previous image unavailable | 68 |
| Degenerate current box | 6 |
| Guarded interior empty | 31 |
| No trackable feature | 7 |
| No qualifying previous owner | 312 |
| Multiple qualifying previous owners | 12 |
| Supported | 46 |
| **All weak rows** | **482** |

The support-status table gives the first applicable reason. Feature extraction was separately recorded for all images, including unavailable predecessors. Its weak-row counts are 34 empty interiors, eight without features, six degenerate boxes and 434 with selected features. These two tables answer different questions.

## Evidence and independent review

| Material | Purpose |
| --- | --- |
| [Input staging and audit](input-audit/README.md) | Source hashes, all candidates, availability and pre-run named-pair observations |
| [Frozen protocol](protocol.json) and [execution start](execution-start.json) | Unchanged parameters, sources, inputs, runtime and sequence of execution |
| [Support arrays](support-arrays.npz) and [records](support-records.json.gz) | All 33,589 per-proposal point records, coordinates, statuses, errors, ambiguity and owner decisions |
| [Support seal](support-seal.json) | Hashes before reference labels were parsed or the scorer imported |
| [Same-image check](same-image-check.json) and [arrays](same-image-check.npz) | Execution control on 1,223 unique points, not a real-motion identity validation |
| [All condition outputs](outcomes.json.gz) and [reference scoring](reference-scoring.json) | Every prediction, anchor, reference match, extra subtype and corner record |
| [Producer receipt](receipt.json) | Original execution artifact hashes and measured processing time |
| [Independent review](review/README.md) | Independent support arithmetic, suppression, matching and corner scoring from retained arrays |
| [Diagnostic case index](diagnostics/README.md) | All eight added extras, all ten baseline misses and named suppression competitors |
| [Publication checksums](checksums.json) and [validation](validation.json) | Final file inventory and integrity checks without new inference |

The independent review passed with zero mismatches. It reconstructs all 1,253 candidate decisions, 33,589 point records and 60 condition/image scores. It authenticates the original solver outputs without rerunning Lucas–Kanade or feature selection. OpenCV grayscale conversion and bilinear patch sampling remain shared numerical primitives. Correlation arithmetic, acceptance decisions, scalar NMS and the full reference/corner scorer are independently implemented. The [verification receipt](review/verification-receipt.json) states this scope precisely.

Point records are per proposal and can repeat the same source image coordinate across overlapping proposals. They are not 33,589 independently observed physical points. Likewise, the 666 fronts are not 666 independent acquisition scenes.

## Reproduction

Verify the published package using ordinary Python with no model or flow execution:

```bash
python -B docs/thesis/evidence/local-support-r119/validation/validate_package.py \
  --repo /path/to/dl \
  --images /path/to/verified/images/val
```

The image option checks all 20 original encoded-image hashes and can be omitted for repository-only integrity checking. Run at this package's publication revision because active entry guides are included in the publication manifest. The preceding R118 manifest remains bound to its historical revision.

The [independent review guide](review/README.md) gives its separate freeze and execution commands. It requires the image-sampling runtime recorded in the review, but no detector checkpoint or GPU.

To rerun the frozen optical-flow experiment, first prepare an empty output directory, copy only this package's `protocol.json` and `source/` into it, and use the exact recorded runtime. Do not overwrite the original evidence. Then run:

```bash
python -B scripts/run_local_support_r119.py \
  --repo /path/to/dl \
  --candidates /path/to/dl/docs/thesis/evidence/local-support-r119/inputs/candidates.json.gz \
  --images /path/to/verified/images/val \
  --output /path/to/separate/r119-replay \
  --protocol-sha d66e0a968ca5ab6de9fafd4d722ea7613fff908b6abcd3b933db6191ffcdfbf3 \
  --run
```

The runner verifies the source, runtime including the OpenCV build, image bytes, candidate inputs, fixed R118 registrations, scorer sources and R116 references. A runtime mismatch must remain an explicit reproduction difference. It is not permission to silently relax a bound. There is no required rerun for the completed study.

## Interpretation and next decision

The result rejects this particular selective-admission rule on the reused development collection. It does not show that all optical flow is ineffective or that a missed front has no recoverable temporal information. Poor texture, changing visible extent, motion outside the local solver's useful range and incomplete previous detections can all produce abstention without identifying a single cause.

Current high-score ranking is unchanged by design. The image-8 high-score suppression pair therefore cannot be repaired by this gate. Image 53's useful dense score is below 0.10, and image 88's remaining missed front lacks eligible dense geometry, so those mechanisms are also outside this admission rule's reach.

Preserve the simple single-frame baseline. The next bounded mechanism question concerns current-frame quality ordering and the previously prepared thin-source TRAIN cohort. The interrupted later thin-TRAIN package was not recovered, so remembered conversation outcomes do not count as verified evidence. A fresh frozen diagnostic must preserve all ten source targets, both dropped cases and the full native batches of the eight survivors before comparing assignment. No training treatment, new notebook or claimed generalization improvement follows automatically from R119.

No new model was loaded, no detector forward ran and no optimizer update occurred in this experiment or its independent review. Model weights, live inference settings, labels and the historical R100 Word manuscript remain at their prior versions.

# R109 evidence: current failure pixels and boundary sensitivity

2 December 2026, Asia/Hong_Kong. Completed development diagnostic. The accepted supplied-start one-to-one result remains **650 matches / 8 misses / 2 duplicate extras / 26 other extras** on the 658-front R102 reference. No detector inference, training, accepted label change or output-rule change occurs.

Read the [research synthesis](../../research-failure-properties-r109.md), [sensitivity explanation](sensitivity-note.md) and [primary-literature/prior-method note](literature-note.md). The separate `cassette-failure-properties-r109.pdf` shows every current miss and extra, with exact source pixels, annotated comparisons and eight detected-partial comparison pages. Its [delivery record](pdf-delivery.json), [coverage record](pdf-coverage.json) and [visual review](pdf-visual-qa.json) identify the delivered file.

## Principal findings

- All eight misses are partial fronts. Four touch an image boundary within one pixel, and the other four lie near the gripper. The source crops and provisional visual descriptions are retained; known-corner count is not an occlusion fraction.
- The eight misses have median encoded brightness 173.91 versus 170.06 for 67 detected partial fronts. Within-photo/corner-group differences have mixed signs. These measurements do not establish a common darkness mechanism or justify global brightening.
- Both current duplicate outputs change subtype in some one-pixel owner-reference settings, while their owners remain detected by the same outputs and the extra boxes stay present.
- Two nominal misses and three detected partials have coverage sensitivity; all 583 complete references remain detected with identical representatives. Six nominal misses stay missed throughout their own grids.
- The 53,298 grid points are hypothetical, one-reference-at-a-time measurement scenarios. No favourable label coordinates are adopted and no detector improvement is claimed.

## Evidence map

| Record | Contents |
| --- | --- |
| [image-recovery.json](image-recovery.json) | All 20 exact encoded PNG and decoded RGB hashes, pinned LFS IDs, sizes and original source paths |
| [image-independent-decode.json](image-independent-decode.json) | Pillow/OpenCV RGB-byte equality for every original image |
| [cases.json.gz](cases.json.gz) | All 658 current references, both primary output sets, all 36 focus cases, saved raw candidates, crops and stages |
| [inventory-packaging.json](inventory-packaging.json) | Exact uncompressed inventory hash and lossless storage mapping |
| [inventory-independent-review.json](inventory-independent-review.json) | Current R102 annotation/identity joins, 40 nominal image/arm replays and 81 displayed prediction occurrences |
| [appearance-protocol.json](appearance-protocol.json) | Frozen R78-compatible pixel, geometry, grouping and geometry-only control rules |
| [all-reference-descriptors.json.gz](all-reference-descriptors.json.gz) | All 658 reference-region measurements and fixed detection outcomes |
| [all-prediction-descriptors.json.gz](all-prediction-descriptors.json.gz) | All 678 supplied final prediction-region measurements; ownership remains unassigned beyond geometry |
| [appearance-summary.json](appearance-summary.json) | Complete/partial and known-corner strata, all same-photo blocks, prediction groups and control summaries |
| [matched-controls.json](matched-controls.json) | All eight selections, candidate-pool sizes, hierarchy tiers, reuse and signed differences |
| [appearance-inputs.json](appearance-inputs.json), [validation](appearance-validation.json), [independent review](appearance-independent-review.json) | Exact input/script hashes, dependency versions and separate pixel-center/sorted-quantile reconstruction |
| [visual-review-notes.json](visual-review-notes.json) | All 36 outcome-aware provisional original-pixel observations, metrics, control captions, methods and primary sources used by the PDF |
| [sensitivity-protocol.json](sensitivity-protocol.json), [freeze](sensitivity-freeze.json) | Scope fixed before new grid execution; prior near-threshold duplicate knowledge disclosed |
| [sensitivity-nominal.json](sensitivity-nominal.json) | Exact nominal identity and category gate before perturbation |
| [sensitivity-summary.json](sensitivity-summary.json) | All eight misses, all 28 extras, both duplicate owners and complete-cohort findings |
| [sensitivity-reference-summary.json.gz](sensitivity-reference-summary.json.gz) | All 658 per-reference summaries |
| [sensitivity-all-cases.jsonl.gz](sensitivity-all-cases.jsonl.gz) | All 81 mappings per reference and every unique stored matching state |
| [sensitivity-execution.json](sensitivity-execution.json), [packaging](sensitivity-packaging.json) | Original execution, runtime, hashes and exact lossless compression mappings |
| [sensitivity-independent-review-plan.json](sensitivity-independent-review-plan.json), [review](sensitivity-independent-review.json) | All-state accounting plus 675 independently implemented selected greedy rematches |
| [review-source/](review-source/) | Byte-preserved executed independent reviewer scripts; original workspace constants are retained for audit |

The appearance protocol SHA-256 is `3c504b05f22eabb0bf3351f6c165bde3d811495518b0dac843419a5db9a9e035`. The sensitivity protocol SHA-256 is `036d336ffdca412c65c35d60868b83fd75937d0b62fdeae413d952478bd7756e`.

## Reproduction

The saved R104 return is described in the [R105 evidence index](../initialization-return-r105/README.md). Its return directory must contain `evaluation/`, `references/r102/` and `inputs/source-manifest.json`. Use a normal checkout with the pinned parent history available. NumPy and Pillow suffice for the appearance study; ReportLab supplies PDF creation, with PyMuPDF/Poppler useful for inspection. The model files and a GPU are not required.

Use a fresh work directory rather than overwrite the published evidence:

```bash
R109_RETURN=/absolute/path/to/return
R109_WORK=/absolute/path/to/fresh-r109-work
R109_EVIDENCE=docs/thesis/evidence/failure-properties-r109
mkdir -p "$R109_WORK"

python scripts/obtain_review_images_r109.py \
  --repo . --return-root "$R109_RETURN" \
  --cache-root /absolute/path/to/original-image-cache \
  --output "$R109_WORK/images" --receipt "$R109_WORK/image-recovery.json"

gzip -dc "$R109_EVIDENCE/cases.json.gz" > "$R109_WORK/cases.json"

python scripts/profile_failure_properties_r109.py \
  --inventory "$R109_WORK/cases.json" --images "$R109_WORK/images" \
  --output "$R109_WORK/appearance"

python scripts/build_failure_properties_pdf_r109.py \
  --cases "$R109_WORK/cases.json" --images "$R109_WORK/images" \
  --notes "$R109_EVIDENCE/visual-review-notes.json" \
  --output "$R109_WORK/cassette-failure-properties-r109.pdf" \
  --manifest "$R109_WORK/pdf-coverage.json"
```

If no exact image cache exists, the recovery script's explicit `--fetch-lfs` option retrieves only missing pinned original images and verifies their hashes. It refuses to replace differing output image bytes. Rebuilding the case inventory directly from the saved dense return is optional:

```bash
python scripts/prepare_failure_cases_r109.py \
  --repo . --return-root "$R109_RETURN" --output "$R109_WORK/rebuilt-cases.json"
```

The frozen appearance protocol checks the uncompressed inventory bytes. Keep the executed preparer unchanged if requiring identical inventory hashing; its own source SHA is embedded in that file.

The reference-grid reproduction has two explicit steps and requires no source image pixels:

```bash
python scripts/probe_reference_sensitivity_r109.py freeze \
  --repo . --return-root "$R109_RETURN" --output "$R109_WORK/sensitivity"
python scripts/probe_reference_sensitivity_r109.py run \
  --repo . --return-root "$R109_RETURN" --output "$R109_WORK/sensitivity"
```

A new freeze records a new timestamp and source receipt; it does not replace the published protocol. The completed production pass used 52,515 perturbed image matches plus 20 nominal matches and took approximately 177.23 seconds. The eight matched-control pages need the current visual notes; no automatic physical interpretation or new annotation is generated by reproduction.

## Verification, costs and limits

Independent appearance verification reconstructs all 1,336 regions using OpenCV RGB arrays, direct pixel-center membership and explicit sorted-sample quantiles. It checks all region/ring counts, all descriptor/rank summaries and all eight control selections. Maximum arithmetic discrepancy is approximately 4.44e-16. Seven comparisons share the photograph; one is cross-photograph, one control is reused, and the long thin strip has a coarse size match.

The independent sensitivity review verifies all 53,298 point mappings, 52,515 stored-state invariants/IoUs, 658 reconstructed reference summaries and 28 original-extra histograms. A separately implemented matcher checks 675 predeclared unique states, not every stored state. Maximum IoU discrepancy is approximately 5.55e-16. The inventory review initially stopped at an empty-reference matrix after 34 completed states; its helper correction and conservative count are retained. Production plus all nominal/review attempts use 53,285 image matching calls within the declared 53,318 cap. No further matching sweep is needed.

The source images, accepted labels and prediction arrays stay unchanged. No model load, forward, backward or optimizer update is performed. A hypothetical reference change can alter a category without recovering any visual information or changing an output. The one-pixel scale is not measured human annotation variance, grid frequencies are not probabilities, and finite-grid extrema do not bound all continuous perturbations.

The PDF retains all cases, sources and control limitations. The main R100 Word manuscript and its earlier validation are preserved. The twenty familiar images remain development evidence; additional plots or repeated arithmetic do not create a new independent test.

# Independent R139 return audit for R141

The authenticated full return passes **613,484 numerical, provenance and trace assertions**. This audit imports only Python's standard library. It performs **zero model forwards, zero backward passes, zero optimizer updates and zero checkpoint deserializations**. It confirms the evidence and execution contract within the limits below. It does not turn the development comparison into independent-recording validation.

The executable source is `scripts/audit_r139_return_r141.py`. Its final output is published here as `training-return-audit.json`.

## Authenticated artifacts

| Artifact | SHA-256 |
| --- | --- |
| Public final-return ZIP | `b5d50cb9cf71276a7313c23fe61803c9e224c1dbc6b2f30b6928dc4f6cc0704a` |
| Private native diagnostic ZIP | `c34df53a6b33a3a917a475a1815a9218af04acf5585f471d7a2175d37ec3da13` |
| Final audit program | `6abda228db3dcf24da2b851bca32e66a6c1a607eb1a8cee9a3e7ea459b21cf7e` |
| Final audit output | `e042537126611ff5f93f00265873a4997cf4eaffc4f1a0087da83624c1ae4e03` |

The native source is pinned to `ecac5cb40ffa6524807f665dabad4ed68c555c91`. All 116 original project source files match the notebook's declared hashes, archived source files and local repository files. All four continuation-overlay files match the notebook's embedded payloads, recorded continuation proof and completed-arm manifests. The native evaluation summary matches its public derivative exactly for every retained common field. The public runtime is an exact retained subset of the native runtime. The original native summary includes the unchanged historical protocol, while the public derivative exposes its frozen evaluation settings separately.

The private diagnostic ZIP authenticates the recorded evidence. The audit additionally hashes all four evaluation evidence members, both full consumed traces, staged label files, available completed-arm manifest members and pilot receipts. It does not load the omitted weight payloads. Final model digests agree across the available declarations, but this audit does not independently verify actual final weight bytes.

## Full execution and pairing

Both roles have exactly 200 recorded epochs, 7,200 batches, 28,400 image presentations and 463 optimizer updates. The update sequence is independently recomputed from the declared batch-four accumulation schedule and 108 warmup batches. The final update remains batch 7,198. The final two-image batch 7,199 has no following optimizer update. This is the native fixed schedule, with no terminal flush introduced by this audit.

All 200 base-image permutations and the 129-image balanced omission order are independently reconstructed using the published hash-seeded private shuffle. The candidate has exactly one declared substitution per pass. All 13 empty photographs retain 200 presentations each. Among the 129 old nonempty photographs, 71 receive 198 candidate presentations and 58 receive 199. The extra photograph receives 200 candidate presentations and none in the reference.

The complete measured traces contain 28,200 shared presentations and 200 declared substitutions. Every shared presentation agrees in source identity, augmentation decisions, consumed image/label tensor descriptors and complete target trace. The 200 substitution slots preserve the same stochastic controls while changing the predeclared source identity. The 7,000 completely untreated batches have identical complete-batch tensor descriptors. Private augmentation RNG state remains continuous across all recorded presentations, including process-restoration boundaries. The CPU and GPU pilot traces also pass these checks for their one-pass budgets.

This checks recorded tensor hashes rather than reconstructing every augmented pixel array. It separately reconstructs the new bank's numeric class, box and keypoint FP32 bytes from the archived target values and verifies their consumed-tensor hashes.

## Observed training exposure

Counts below are target presentations across the full run, not distinct objects or independent samples.

| Quantity | Reference | Candidate | Candidate minus reference |
| --- | ---: | ---: | ---: |
| Source target rows | 799,600 | 801,966 | +2,366 |
| Retained target rows | 791,247 | 793,674 | +2,427 |
| Dropped target rows | 8,353 | 8,292 | −61 |
| Source known-corner slots | 1,451,800 | 1,455,634 | +3,834 |
| Final known-corner slots | 1,432,354 | 1,436,252 | +3,898 |

| Grouping basis | Known corners | Reference | Candidate | Difference |
| --- | ---: | ---: | ---: | ---: |
| Original source rows | 0 | 27,200 | 26,991 | −209 |
| Original source rows | 1 | 93,000 | 94,316 | +1,316 |
| Original source rows | 2 | 679,400 | 680,659 | +1,259 |
| Retained rows, grouped by original source availability | 0 | 25,958 | 25,759 | −199 |
| Retained rows, grouped by original source availability | 1 | 91,340 | 92,641 | +1,301 |
| Retained rows, grouped by original source availability | 2 | 673,949 | 675,274 | +1,325 |
| Final transformed availability | 0 | 27,800 | 27,680 | −120 |
| Final transformed availability | 1 | 94,540 | 95,736 | +1,196 |
| Final transformed availability | 2 | 668,907 | 670,258 | +1,351 |

Every visibility transition is checked against its original row, native affine keep mask and point-slot permutation. A source-unknown corner never becomes known. The reduction in zero-known presentations is a measured property of the treatment. It is not evidence that those reductions caused the newly missed development fronts.

### The extra photograph does provide some small transformed targets

The extra photograph has 43 source fronts, with 33 two-known and 10 one-known, and a minimum source shorter side of 15 pixels. It contributes 8,600 source target presentations. Native filtering retains **8,572**. Human-readable source rows 41 and 42 each retain 196 of 200 presentations, and row 43 retains 180. The other 40 rows retain all 200. Thus, every new source row is observed, but the statement that all 43 rows survive every full-run pass would be incorrect.

After native transformation, the retained bank contributes:

| Final availability | Retained presentations |
| --- | ---: |
| Zero known corners | 93 |
| One known corner | 1,879 |
| Two known corners | 6,600 |

Exactly **25** retained bank target presentations have a shorter side at most 12 pixels. All 25 are zero-known after clipping. Human-readable source rows 39, 41, 42 and 43 supply 1, 5, 4 and 15 of these presentations respectively. The minimum retained shorter side is approximately 4.0278 pixels.

The size calculation uses the numeric **consumed normalized xywh** values multiplied by the actual native image tensor size of **1,280 × 736**, not the original 1,280 × 720 photograph size. The 12-pixel boundary is the existing descriptive coverage boundary. This audit does not sweep thresholds or redefine the evaluation target.

These findings refine the source coverage hypothesis. The new photograph adds no original zero-known or at-most-12-pixel fronts, but existing augmentation produces a small amount of such supervision. This is not a physically verified representation of every gripper, rack, visibility or material-ownership condition. The observed return cannot establish data insufficiency as the sole cause of misses.

## Recognition and corner bookkeeping

The independent public-return arithmetic confirms that the primary comparison is **10 misses / 19 extras → 12 misses / 14 extras** under the fixed one-to-one output policy. There are four newly lost reference identities and two gained identities, producing the two-miss net increase:

- Gains: `new_000010/R034`, `new_000087/R048`.
- Losses: `new_000008/R007`, `new_000008/R033`, `new_000008/R034`, `new_000056/R016`.

All 583 two-known-corner fronts remain detected. Zero-known matched fronts remain 17/23 in both arms. One-known matched fronts change from 56/60 to 54/60. Missing known endpoints improve from 11 to 9, but corner accuracy remains mixed:

- Five-pixel complete-pair successes increase from 564 to 569, from eight gains and three losses.
- Ten-pixel successes decrease from 583 to 582, losing `new_000008/R017`.
- Among the same 1,211 endpoints usable in both arms, mean distance increases from 1.83582 to 1.91226 pixels, and median distance increases from 1.62984 to 1.75965 pixels.

The one-to-many head keeps five misses, with one gain and one loss, while extras increase from 26 to 27. The two evaluation references have identical reported aggregates and transitions on the same predictions. They are sensitivity rescoring, not independent replication. Actual independent re-decoding and reference matching are outside this audit program and are handled separately by the saved-output analysis.

## Exact continuation and timing scope

The observed same-role GPU continuation proof compares an uninterrupted four-pass run with independent-process restores from epochs 1 and 3. The notebook checks saved-boundary component hashes, pending-gradient hashes before the first resumed forward, next-boundary component hashes and every consumed trace row through the compared prefix. This is a concrete proof for those tested boundaries on the recorded Tesla T4 runtime. It is not an independent reproduction of every later restoration boundary in the full measured run. This audit authenticates the published proof declarations and relevant source bytes, rather than rerunning the GPU proof or loading its full state payloads.

The original native delivery's `partial_optimizer_resume_supported: false` describes the unchanged native packaging format. Both full native arm receipts separately identify the continuation overlay and its enabled restoration. These fields should remain distinct rather than rewriting historical receipt semantics.

Both fit CSVs contain exactly one finite row for every epoch 1–200. Their elapsed-time columns restart across processes: 15 downward resets in reference and 16 in candidate. The final CSV time and final receipt elapsed time therefore describe the final process segment, not total 200-epoch runtime. Neither value should be presented as end-to-end training time. Native validation curves use their original monitoring policy and reference. Their local maxima or minima do not retrospectively select a better frozen-evaluation checkpoint, prove overfitting, or justify extra training epochs.

## Reproduction

```bash
python scripts/audit_r139_return_r141.py \
  --repo /path/to/dl \
  --public-zip /path/to/r139-final-verified-diagnostics.zip \
  --native-zip /path/to/baomai-training-real-r139-diagnostics.zip \
  --output /path/to/fresh-audit.json
```

The output destination must be new. Omitting the native ZIP performs the narrower public-artifact audit, whose output must not be described as the full trace audit. Keep the native archive private. This audit reads it without extracting arbitrary ZIP members or loading serialized model code.

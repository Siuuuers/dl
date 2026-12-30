# R144 detector-exclusion feasibility evidence

**Completed return, 30 December 2026:** [R145](../../research-holdout-return-r145.md) authenticates the completed PR223 L4 run, fixed 200-pass trajectory and thirty-photo heldout census. Primary is 79 misses / 49 extras on 910 fronts; 46 of 52 unambiguous useful residuals come from one photograph. No helper is adopted. The preparation and pending-run language below records the state before this return and is historical.

30 December 2026, Asia/Hong_Kong.

## What this release establishes

This release fixes a prospective experiment and supplies executed CPU software evidence. It does **not** contain a completed 200-pass GPU detector, a thirty-photo heldout proposal census, a new helper or a recognition improvement. The accepted application settings and historical R100 manuscript remain unchanged.

The [research note](../../research-detector-holdout-r144.md) explains the hypothesis, literature, exact split, expected budget and limitations. The [protocol](protocol.json) was fixed before any C prediction. The [notebook](../../../../notebooks/baomai_detector_holdout_r144.ipynb) runs the bounded GPU experiment and saves its evidence to Drive. Its [release record](notebook-release.json) binds the generated file to the verified immutable source commit and records the local structure/compilation checks.

## Sources and experimental roles

All 143 image/label pairs in the existing TRAIN source union are authenticated. This union includes the complete reviewed `frame_0127` used by the R139 experiment. Their bytes and labels are unchanged; R144 assigns experimental roles without changing the accepted global TRAIN/DEV release. The new roles are selected only from source prefix and annotation emptiness, using the fixed literal-NUL hash ranking in the protocol.

| Role | Photographs | Empty photographs | Fronts | Known corner points |
| --- | ---: | ---: | ---: | ---: |
| F, detector fitting | 113 | 10 | 3,131 | 5,676 |
| C, excluded from detector training | 30 | 3 | 910 | 1,659 |
| Combined | 143 | 13 | 4,041 | 7,335 |

The old helper split had all thirteen empty images in helper calibration. Directly reusing its fitting group as a detector split would therefore remove every empty training example. This finding does not invalidate earlier detector runs that used the full training collection.

The original generic initializer is downloaded from the pinned official asset URL and checked against SHA256 `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646` before deserialization. The loader transfers compatible native tensors to the existing one-class/two-keypoint architecture. No earlier cassette-trained checkpoint is an allowed initializer for this exclusion study. External generic-pretraining corpus independence has not been proven.

[inputs.zip](inputs.zip) contains exactly 146 members: 143 unchanged TRAIN label files plus the original TRAIN manifest, previous split and native staging metadata. It contains no photographs, weights or DEV label coordinates. Some source metadata names DEV IDs and hashes; these are not DEV pixels or annotations used by this phase. [input-capsule.json](input-capsule.json) records all capsule members. The downloader fetches only the authenticated TRAIN image sources and the exact generic asset.

All `new_*` photographs share a video. No identical encoded/decoded images were found, but photograph separation does not establish independent recordings or verified temporal separation.

## Executed software evidence

The [validation.json](validation.json) summary records executed checks separately from the pending study. The [software-validation.zip](software-validation.zip) archive contains exact recorded source audits, receipts, consumed-tensor traces, native CSV and arguments, the smoke export, independent reviews and preserved failed attempts. [software-archive.json](software-archive.json) binds every member's byte length and SHA256.

| Check | Actual outcome | Meaning |
| --- | --- | --- |
| Source/data tests | 12 tests passed | Four source/split contracts and eight pure-census contracts |
| Input materialization | 143 authenticated image/label pairs; generic asset verified | Offline cache materialization passed; the generic download was exercised live |
| Fresh CPU full-pass gate | 113 photos, 29 batches, ten actual updates, ten empty-photo presentations; native save completed | Reduced-resolution software execution, not the measured detector |
| Original-image smoke export | One forward on F photograph `frame_0127`; both heads; no annotation reads; unchanged model state | Full-resolution native export path works on the pilot checkpoint |
| CPU continuation comparison | Passed 1→2 and 3→4; exact new image/label traces and all fourteen FP32 component digests agree | Six physically executed proof passes; restored prefixes excluded |
| Full-resolution GPU gates and measured fit | Pending | Must execute in the notebook before any C export |
| C30 export and fixed census | Pending | No C detector forward has occurred in this release |

The successful CPU gate uses image size 320 under the same configured 200-pass horizon and the fixed native accumulation/warmup rules. Its model is disposable. The measured run starts fresh from the generic initializer at image size 1280. Constructor stride/shape probes are distinguished from real-photograph forwards.

The continuation proof physically executes 174 training forwards, 678 image presentations and 24 optimizer updates: four uninterrupted passes plus one new pass after each independent restart. Including the successful pilot and preserved failed-save pass, all actual CPU attempts total 232 image-batch forwards, 904 presentations, 44 updates and one original-image smoke forward. No C/DEV detector forward or EMA validation forward occurred. These are software workloads, not recognition evaluations. The independent continuation audit compares recorded digests and traces; the actual runner performs the restricted-load state readback and restoration.

The independent CPU training audit recomputes the source membership and actual consumption from recorded traces, checks all ten empty images, the final single-image batch, native arguments, CSV coverage and optimizer step indices, and confirms zero C, DEV or EMA validation forwards. Its 597 checks audit a software execution; they are not 597 independent recognition trials.

Native EMA exports retain their actual half-precision serialization and are reloaded in FP32 by the fixed inference adapter. Exact optimization continuation uses separate full-FP32 state, including pending gradients and augmentation randomness. The native `last.pt` alone is not an exact continuation checkpoint. Local full model/state files are retained in the execution workspace; this Git archive records their hashes and component digests without adding tensor files to the repository. The notebook persists full recovery states and the completed model in Drive.

## Preserved failures

1. The first staging attempt stopped because the sparse checkout lacked the pinned R125 recipe file. Its log is retained. It performed no model calls. The exact tracked dependency was then materialized.
2. The first actual CPU pass completed 29 batches, 113 image presentations and ten optimizer updates, but native checkpoint saving raised `ModuleNotFoundError: polars`. It has no successful receipt. Its trace, progress, log, arguments, CSV and exact former runner/protocol are retained in the archive. The later runner verifies pinned Polars and a native CSV parse before model work; a fresh full pass then completed saving.

The first failed-save trace and the successful fresh trace are identical, as are their initial constructed states. This supports the diagnosis of a missing save dependency rather than a changed data trajectory; it does not turn the failed attempt into a passed gate.

Older source-review reports remain bound to their own recorded hashes. The protocol delta report identifies the subsequently added package/runtime declarations. Current executed receipts and independent audits bind the final training source; earlier reports are not silently relabeled as reviews of later code.

## What the GPU notebook will do

Select a GPU runtime and run its five collapsed code sections. The default is the full experiment. It preserves the installed compatible Torch/Torchvision pair, installs the pinned remaining dependencies, authenticates inputs and source, runs actual CPU/GPU pilots and a same-runtime continuation proof, then trains one measured detector for exactly 200 passes on F. The notebook saves logs and recoverable states in Drive. A changed runtime cannot silently continue an incompatible optimization state.

The measured budget is 22,600 image presentations, 5,800 batches and 373 optimizer updates. The output is the fixed pass-200 EMA, with no validation-based selection. Actual native validation and final best-checkpoint evaluation are suppressed explicitly; `val=False` alone is insufficient for this native trainer.

After completion, each completed export makes exactly thirty original-image forwards for C and exports both native heads. Completed training and gate artifacts can be restored from Drive after VM loss. The heldout export and census reuse local files while they survive; they may be recomputed after VM loss, with prior Drive deliveries preserved. Thirty is a per-export count, not a lifetime execution total. The scorer then reads the unchanged C annotations and evaluates each alternate proposal as one isolated addition to the fixed primary output. It records new/lost reference identities, extras, ambiguous ownership, invalid geometry and corner consequences. It never treats the union of individually useful additions as a deployed oracle.

The census reports proposal rows, distinct recoverable fronts and distinct positive/negative photographs. Zero useful support closes only this fixed model/pool family. Two photographs per class is merely a minimum planning screen. Even a larger recovery pool could reflect a weaker detector; it does not establish improved recognition or automatically authorize a larger cross-fitting study.

Return the smaller diagnostic ZIP for review. Keep and share the full model/evidence archive in Drive when the experiment completes. A failure also attempts to package diagnostics. Successful source checks, notebook compilation and CPU evidence do not establish native Colab execution or mobile rendering; GPU execution remains prospective.

## Source entry points

- [prepare_detector_holdout_r144.py](../../../../scripts/prepare_detector_holdout_r144.py): authenticated inputs.
- [detector_holdout_data_r144.py](../../../../scripts/detector_holdout_data_r144.py): immutable source audit and roles.
- [train_detector_holdout_r144.py](../../../../scripts/train_detector_holdout_r144.py): fixed F-only training and software gates.
- [detector_holdout_state_r144.py](../../../../scripts/detector_holdout_state_r144.py): exact boundary and completed-artifact persistence.
- [export_detector_holdout_r144.py](../../../../scripts/export_detector_holdout_r144.py): fixed native two-head export without reading labels.
- [census_detector_holdout_r144.py](../../../../scripts/census_detector_holdout_r144.py): pure, authenticated isolated-addition census.
- [audit_detector_holdout_training_r144.py](../../../../scripts/audit_detector_holdout_training_r144.py): independent source/consumption audit.
- [audit_detector_holdout_resume_r144.py](../../../../scripts/audit_detector_holdout_resume_r144.py): independent continuation audit with physical-work accounting.
- [build_detector_holdout_r144_notebook.py](../../../../scripts/build_detector_holdout_r144_notebook.py): notebook pinned to an immutable published source commit.

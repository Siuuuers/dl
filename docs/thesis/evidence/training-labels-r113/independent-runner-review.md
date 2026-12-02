# Independent R113 runner and notebook review

**Disposition: no blocking correctness defect found in the reviewed source.**

Reviewed source commit: `b7b8359c2e812d4beec0a8a5c149707d955120a6`.

- Runner SHA-256: `c1f48363cd61258f4cdd616a29b2a9f17ce627522ddeff2fa6aab2fb1bd24402`.
- Builder SHA-256: `0fcd22ccee9460315905c5a7318a026c459a18bb4dbfc1d58f47dc00b33bf3ac`.
- Both files still match that commit. This review used static inspection and existing staging/CPU-prefix receipts, with no model execution by the reviewer.

## Material contracts checked

**Labels-only comparison.** The runner derives both arms from the same pinned PR137 capsule used by R104, then replaces exactly the two frozen TRAIN files. I independently compared its newly staged control with recovered actual R104 staging: all 162 identities, image/label paths, split fields and image/label hashes agree. The treatment changes 3999 to 3998 TRAIN fronts; 7259 known corners and the native validation labels remain unchanged. The release byte/geometry audit separately verifies the row deletion and all retained corner tokens.

Both roles explicitly call the supplied-cassette initialization policy, with the same checkpoint hash and seed. Initial-state equality is checked before any optimizer work and again across roles. The recipe, beta-two QFL, native augmentation, final architecture, fresh optimizer policy and fixed final epoch are shared. This supports a labels-only intervention; changed box area can still change native pose assignment and loss weights.

**Consumed inputs and deletion alignment.** Batch traces use `batch_idx` to isolate each image's class, box and keypoint tensors. They compare actual augmented image tensors and sample order exactly, require unchanged-image label tensors to agree, and permit label differences only on the two accepted images. Thus deleting an instance does not silently shift comparisons for later instances or other images. Full-run verification additionally requires 200 exposures of each amended image and observed label-tensor differences for both. Native loader checks independently bind every cached coordinate to the immutable staged TXT bytes.

**Budgets and checkpoint policy.** The full schedule checks 200 epochs, 7200 batches, 28400 image presentations and the actual 463 native optimizer-step indices per arm. CPU and GPU prefixes stop after actual batch callbacks, not configured epoch labels, and require real nonzero-gradient parameter updates. The existing CPU receipts independently show two updates at indices 0 and 1, four images per arm, matching initial-state hashes and valid retained-trace hashes. Prefix models are distinct from measured runs. Fixed final native EMA weights avoid selection using the revised offline score.

**Backups and execution source.** Completed backups require a marker with source/staging identity and exact file hashes; incomplete work is preserved and rejected. Restored runs are verified against the current runtime before reuse. The notebook pins the source commit and recursive local Python closure, verifies a clean checkout, keeps source/work/cache/backup paths separate, and records runtime package/provider information. Preserving the installed Torch/Torchvision pair is intentional; each actual runtime still has to pass its own prefixes and source checks.

**R111 evaluation.** The common reference is hash-bound to 666 fronts and 583 complete pairs. Both arms use the same original images, stored normalization statistics, strict score gate, existing native/post-clipping suppression and matching policy. Retained arrays permit score reconstruction. Gained/lost identities, duplicate owners, other unmatched outputs and complete-pair regressions are reported together. No automatic promotion or generalization claim is introduced.

## Qualifications carried forward

1. The two CPU-prefix batches contain `new_000030`, `old_000010`, `new_000069` and `new_000129`; neither amended image is in them. Those receipts therefore do not establish post-augmentation handling of the changed rows. The parent has separately requested a common-RNG native stochastic-augmentation check on both amended images. Full-run trace gates remain necessary.
2. Local CPU success does not establish full-resolution GPU execution, Colab package resolution, training completion or improved detection. The notebook performs GPU prefixes and the complete measured pair before accepting a result. Any improvement would be a single-seed comparison on repeatedly used development images.

No additional architecture or loss change is recommended by this code review.

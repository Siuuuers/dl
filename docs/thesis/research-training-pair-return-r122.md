# R122: the seed-47 return, input pairing, and the next diagnostic

5 December 2026, Asia/Hong_Kong.

**Chronology correction in [R123](research-training-continuation-r123.md):** the user and PR200's later README place the first mismatch after a same-T4 epoch-1 restore, before a later replacement-runtime restore. The original ZIP and its audit remain unchanged. The earlier conditional exclusion of restoration as an initiating cause is withdrawn; actual causation still needs the source and records.

**Decision:** preserve PR200 as a diagnostic return. Its handoff reports that both arms completed 200 epochs and 463 updates, but their consumed augmented images failed the declared pairing check. Recognition evaluation did not run. The next useful work is recovery of the actual execution source and original traces, followed by a short first-divergence replay. Another full training pair is not selected from the present evidence.

The accepted seed-46 candidate remains **10 misses / 0 duplicate extras / 15 other extras** on the fixed development reference. PR200 supplies no new miss, extra or corner measurements, and it is not a second verified label-only pair. The user's preference remains reducing both misses and total extras, while retaining tradeoffs.

## 1. What the public handoff contains

[Draft PR200](https://github.com/Siuuuers/dl/pull/200), head `44be320fb855734309e99e8f8c324b98366b62cd`, adds a README and a 2,282-byte ZIP. The archive contains exactly `README.md`, `audit.json` and `epoch-mismatches.csv`. Its SHA-256 is `598cf72a739e3cdd3fbe46638b82f0cb67d9d47ea4699a2cdb84b625f92e62eb`.

The [completed public audit](evidence/training-pair-return-r122/public-audit/README.md) independently verifies the ZIP bytes, inventory, CRCs, JSON schema and all 200 CSV rows. All rows contain 36 batch comparisons. Their sums reproduce the supplied aggregate. The original consumed traces, backup manifests, per-arm receipts, continuation helpers, model weights and predictions are absent from this public package.

| Item | Handoff reports | Independently available in R122 |
|---|---:|---|
| Completed training epochs per arm | 200 | Summary statement; no original receipts/checkpoints |
| Optimizer updates per arm | 463 | Summary statement; no original update ledger |
| Compared batches per arm | 7200 | CSV arithmetic independently reproduced |
| Different augmented-image tensor hashes | 1050 | CSV sum agrees with summary |
| Different hashes in batches with neither edited image | 1001 | CSV sum agrees with summary |
| Image-order differences | 0 | Summary statement; raw traces absent |
| Image shape/dtype differences | 0 | Summary statement; raw traces absent |
| R111/R116 recognition evaluation | Not run | Explicitly reported; no results supplied |

The public archive's arithmetic is verified; the underlying 7200-pair trace computation has not been independently rerun here. The audit quotes two original trace hashes and says they matched backup manifests. Those assertions are retained as reported because neither the traces nor those manifests are included.

The supervised-label change counts are 200 presentations for `new_000041` and 185 for `new_000114`, with 200 exposures of each image. The README says all supervision differences are confined to these two images. Counts of transformed differences are not automatically counts of deleted rows, and those detailed claims need original traces for reproduction.

## 2. A newly identified pattern across epochs

The unequal hash count is **1050/7200 = 14.5833% of compared batches**. Of those unequal batches, **1001/1050 = 95.3333%** contain neither edited TRAIN image. These fractions describe batches, not changed pixels or the fraction of unique photographs affected.

![Published per-epoch input hash differences](evidence/training-pair-return-r122/figures/epoch-input-mismatches-r122.png)

*Figure R122-1. The original public per-epoch aggregate. The shaded 111–160 interval was selected after inspecting the data; it is not an independently identified restart boundary. No causal effect or recognition change is measured.*

| Descriptive epoch block | Batch comparisons | Unequal image hashes | Unequal hashes without either edited image |
|---|---:|---:|---:|
| 1–110 | 3960 | 765 | 729 |
| 111–160 | 1800 | **0** | **0** |
| 161–200 | 1440 | 285 | 272 |
| Total | 7200 | 1050 | 1001 |

There are 147 epochs containing a mismatch. All contiguous matching intervals are epochs 1, 19, 55 and 111–160; all positive intervals are retained in [epoch-runs.csv](evidence/training-pair-return-r122/public-audit/epoch-runs.csv). The fifty-epoch matching interval makes runtime, transform-object and continuation boundaries worth joining to the detailed records. The aggregate alone does not establish that a restart, package change or intervention occurred at either boundary.

The first unequal hash is reported at epoch 2, global batch index 52, equivalent to the seventeenth batch of that epoch under 36 batches per epoch. The CSV confirms epoch 2 is the first affected epoch, but it cannot verify the exact batch. The original ZIP said this preceded the first resume; PR200's later README clarifies that this meant the first replacement-runtime resume. A same-T4 epoch-1 restore came first. R123 supersedes the earlier chronology-based exclusion of restoration as an initiating cause. Original event logs are still required to independently reproduce that sequence.

## 3. The execution source is not yet authenticated

The original R121 notebook pins execution source `f53abf01aa9e5576f658cd9d859f674e9fa54455`. The returned audit names `5b321bace510f3602e038eaf0d0717edac125ded`.

At review, the public repository's commit endpoint returned 422 for the latter revision and its Git-data commit endpoint returned 404. The planned revision was retrievable. These observations are retained in [source-lookup.json](evidence/training-pair-return-r122/source-lookup.json), separately from the offline archive auditor.

A different revision identifier does not establish a different model or training algorithm. It means the actual files and continuation helpers must be recovered before attributing the run's behavior to the published implementation. References to the public runner or native source below are therefore facts about the prepared implementation, not proof of the uninspected executing version.

## 4. What the public source does and does not explain

### Image hashes measure image-tensor bytes

The published `tensor_description()` moves a tensor to CPU, makes it contiguous and hashes its NumPy bytes, while recording dtype and shape separately. `consumed_trace().image_tensor` describes only `batch['img']`. Labels and the combined consumed-tensor hash have separate fields.

If the returned records were computed this way, two amended label files cannot directly change an image hash through label serialization. A hash difference indicates some unequal image-tensor bytes. It does not reveal how many pixels changed, the size of the change, whether the difference is visible, or whether it harms recognition. Model-output nondeterminism alone is also not an explanation for a trace recorded before the model consumes that batch.

### Optional image-only augmentation is a focused hypothesis

The exact pinned native `augment.py` has SHA-256 `802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3`; the pinned trainer has `7016131a47b61a8b9b9ea51ef5a9e59b0fb896a328eed4901c89ac7a83169655`. Fresh retrieval of the official pinned source reproduces both hashes [S3].

The default optional Albumentations path contains image-only Blur, MedianBlur, ToGray and CLAHE, each with probability 0.01. The published runtime receipt records several framework and imaging packages, but omits Albumentations and albucore; the notebook does not explicitly pin either. Thus equal recorded runtime dictionaries do not establish equal optional augmentation implementations or private generator state.

This is a concrete provenance gap. Together with the reported preservation of unaffected-image supervision, it makes image-only processing a sensible first inspection point. It does not identify Albumentations as the cause. Different transformed pixels on untreated batches also do not rule out an indirect, label-dependent change to later random-state consumption.

### The native wrapper already seeds supported Albumentations versions

The pinned wrapper calls `set_random_seed(torch.initial_seed())` when that method is available and its stored seed differs. Consequently, calling it an unseeded wrapper, or blaming construction before the final seed reset, would be unsupported.

`torch.initial_seed()` denotes the initial seed of the default CPU generator [S4]. It is not a snapshot of the current private transform state. Albumentations documents that its Compose object has its own generators, and reproducing a sequence requires its policy and invocation sequence as well as a seed [S2]. Those concepts motivate inspection of actual state and call order. New APIs in current documentation are not assumed to exist in the historical runtime.

Ordinary GPU dropout consumption does not by itself change that initial CPU seed or the private augmentation generator. A specific coupling must be demonstrated before assigning the cause to the model. Likewise, the public runner uses `workers=0`, so a generic multiworker explanation needs evidence that the executed configuration differs.

The native data sampler has a separate generator, while active geometric and color augmentation use other random sources. Image-order equality can therefore coexist with augmentation inequality. The current observations constrain the diagnosis without completing it.

## 5. Smallest useful next investigation

### Recover the records needed to reproduce the handoff

First obtain both original `consumed-batches.jsonl` files (gzip is supported by the new auditor), their receipts/progress records and backup manifests, the actual executed source plus continuation helpers, and the epoch/segment chronology. Include the effective transform representation and installed Albumentations/albucore versions for each runtime segment if those were recorded. Present runtime metadata cannot retrospectively establish an earlier runtime.

Model weights and image files are unnecessary for this first descriptor audit. The [new stdlib trace auditor](../../scripts/audit_training_trace_pair_r122.py) compares every record, rejects silent length truncation, separates image/order/shape/label differences, records every offending batch and can require exact agreement with the trace hashes already published in PR200. Its [validation](evidence/training-pair-return-r122/trace-auditor-validation.json) uses seven synthetic checks and the existing two-row R121 CPU-prefix records. The returned full traces are still unavailable, so a full PR200 trace result is not claimed.

### Locate the first differing operation

Use a replay that reaches beyond global batch 52 and crosses the first epoch boundary: at least two complete epochs under the actual runtime and recorded order. Begin with the data pipeline alone. Capture per-image hashes and, at the first divergence, the actual arrays and applied parameters immediately before and after affine transformation, optional Albumentations, HSV, flips, formatting and device normalization.

Record the relevant Python, NumPy, sampler and transform-local generator states or state digests. Inspect the preceding matching batch, the first differing batch and the transition between epochs. A hash identifies a difference; the saved arrays quantify its magnitude. If the data-only replay matches, a short reproduction preserving training/validation callback order is the next way to test whether that interleaving perturbs a shared state. A loader-only pass cannot rule out a training-coupled path it never executes.

Join the documented runtime and continuation boundaries to the 111–160 matching block. If continuation is involved, compare interrupted and uninterrupted execution under the same complete restoration policy. Diagnose one operation before choosing a repair.

### Improve the early failure check

The original CPU and GPU prefixes cover two and four batches per arm. They establish execution at those points; they cannot encounter the reported failure at batch 52. The published full comparison also checks paired inputs only after both measured arms finish.

A future corrected execution should require a paired check extending beyond the known first divergence and an intended continuation boundary. During the candidate run, compare each consumed record with its retained reference record before the corresponding model update, stopping at the first unauthorized difference. This changes when a failure is detected without relaxing the promised input equality. Implementation must be adapted to the actual recovered continuation code rather than patched into an assumed version.

No arbitrary augmentation removal, constant per-image seed reset, hash tolerance or changed model loss is selected here. A per-presentation deterministic seed or explicit augmentation replay could be considered if a stream-state problem is demonstrated; either would need a declared protocol and preserved augmentation diversity.

## 6. How the completed checkpoints could still be useful

The reported completed models need not be discarded. If the original final weights, references, source and receipts are recovered, their fixed R116/R111 recognition outcomes can be evaluated as a separately identified descriptive comparison with imperfectly matched augmentation.

That comparison can establish the misses, extras and corner errors of those checkpoints on the reused development images. This one pair cannot separate a label-treatment effect from the observed augmentation differences, and cannot be counted as the intended second verified paired seed. Shared image order and other controls remain informative, so describing every aspect as entirely unpaired would also lose precision.

The original failed pairing result remains part of the record. Offline evaluation would not retroactively pass it. Current source-video overlap and initializer exposure also continue to limit independent-recording claims. Bouthillier et al. motivate corresponding random sources for paired comparisons; the fact that other experimental designs are possible does not authorize silently changing the declared design after its result [S1].

## 7. Thesis consequence and completion boundary

R122 contributes a verified public-artifact audit, a temporal pattern in the reported mismatch counts, a concrete optional-runtime provenance gap, a source-aware diagnosis plan and a tested original-trace auditor. There are no new model loads, training updates or recognition evaluations in this investigation.

The thesis retains one verified paired label-treatment result at seed 46. Seed 47 is recorded as reported completed training whose paired-input validation failed and whose recognition results are unavailable. This distinction preserves a useful experiment and a clear account of what remains unresolved. The separately validated R100 Word edition remains historical; current guides and research companions carry this update.

## Primary sources

- **S1.** Bouthillier et al. (2021), *Accounting for Variance in Machine Learning Benchmarks*, MLSys, especially Appendix C.2. [Official paper](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf). Supports the paired-comparison rationale and limits of incomplete variation control; it does not diagnose this execution.
- **S2.** Albumentations, [Reproducibility in Albumentations](https://albumentations.ai/docs/4-advanced-guides/reproducibility/), accessed 5 December 2026. Supports separate generator state, invocation order and replay concepts. Current APIs and package versions are not assumed present in the returned runtime.
- **S3.** Ultralytics, exact commit `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`: [augmentation source](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/data/augment.py) and [trainer source](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/engine/trainer.py). Fresh SHA-256 checks match the prepared runner's source pins. This authenticates the reference implementation, not the inaccessible reported execution revision.
- **S4.** PyTorch, [`torch.initial_seed`](https://docs.pytorch.org/docs/2.15/generated/torch.initial_seed.html) and [Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html), accessed 5 December 2026. Supports distinguishing an initial seed from evolving generator state and accounting for separate libraries. The documentation version is not a claim about the returned environment.

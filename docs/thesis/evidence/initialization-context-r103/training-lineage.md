# R103 training lineage and initialization audit

## Finding

The project has already trained a cassette model from a generic COCO pose initializer. The repository declares that this original run produced the supplied epoch-173 checkpoint. Later experiments restart optimization from that learned cassette checkpoint. They are fresh fine-tuning sessions, with fresh optimizer and schedule state, rather than randomly initialized models.

There is **no completed controlled comparison of generic COCO versus domain epoch-173 initialization under the current reviewed training labels**. There is also no returned random-initialization experiment establishing that discarding learned weights improves or worsens attainable recognition accuracy. A useful next question is the same-architecture, same-reviewed-142-photo comparison between the verified original generic initializer and epoch 173. It needs an explicit initialization protocol and an adequate declared budget.

This audit inspected repository evidence, retrieved the exact native source, verified data-lineage hashes and recomputed the existing update-budget arithmetic. It constructed no model, ran no neural inference and performed no optimizer update. The machine-readable record is [training-lineage.json](training-lineage.json).

## 1. What the supplied model has already learned

[The model card](../../../../metadata/model_card.json), [training configuration](../../../../metadata/training_config.json) and [checkpoint metadata](../../../../weights/cassette_lower_epoch173.json) identify:

| Property | Recorded value |
|---|---|
| Architecture | YOLO26s-Pose, one cassette-front class, two three-component keypoints |
| Domain checkpoint | `cassette_lower_epoch173.pt` |
| Domain checkpoint SHA-256 | `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e` |
| Original training population | 137 photographs with supplied annotations |
| Original monitoring/selection population | 20 validation photographs, 664 fronts |
| Declared original initializer | Official COCO YOLO26s-Pose; not the earlier cassette epoch-127 model |
| Declared original initializer SHA-256 | `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646` |
| Original schedule | Train to epoch 200, then resume the full state through epoch 300 |
| Selected epoch | 173, from minimum summed validation losses across the completed run |
| Original initial learning rate / batch / seed | 0.001 / 8 / 42 |

The domain checkpoint's Git LFS pointer agrees with its recorded SHA-256 and 106,838,542-byte size. A previous independent CPU-loading receipt is preserved. The complete domain checkpoint is not materialized in this sparse checkout.

**Provenance qualification:** the COCO ancestry and original generic hash above are repository declarations. This audit did not retrieve the original generic weight bytes or reconstruct the original 300-epoch run. The declarations should be reported as such; the hash by itself is not independent proof of a pretraining dataset. Conversely, describing the repository as containing no stated generic ancestry would overlook the current training configuration and README.

The original run is therefore relevant evidence that this architecture has been trained from a generic initializer. It is not a current controlled initialization result: its labels, learning-rate settings, schedule and checkpoint-selection rule differ from later experiments.

## 2. Which training sets differ

| Training population | Photographs | Fronts | Known corners | Unavailable slots | Empty photographs |
|---|---:|---:|---:|---:|---:|
| Original supplied labels | 137 | 3,772 | 6,839 | 705 | 13 |
| Frozen reviewed labels on the original photographs | 137 | 3,784 | 6,837 | 731 | 13 |
| Reviewed set plus five supplementary photographs | 142 | 3,999 | 7,259 | 739 | 13 |

The supplied-versus-reviewed 137-photo comparison changes 92 training-label files, with image membership fixed. The current 142-photo cohort contains **exactly those same 137 reviewed label hashes**, plus `frame_0146`, `frame_0160`, `frame_0178`, `frame_0371` and `frame_0383`. The additions contain 215 fronts, 422 known corners and eight unavailable corner slots. This shared-label equality was checked directly between the actual R98 staging manifest and the frozen R37 effective-label manifest.

The R77 returned plan also uses the 137-photo, 3,784-front reviewed population. A difference between a 137-photo result and a 142-photo result cannot automatically be attributed to the loss, initialization or seed: five photographs and the exposure/update budget also differ. The [controlled training-label result](../../training-label-results.md) and [additional-photo audit](../../../../scripts/audit_additional_front_pilot_r47_results.py) preserve those distinctions.

R101 and R102 amend development reference annotations. They do not silently amend either training cohort. The present R102 evaluation contains 658 fronts and 1,224 known corners on the same familiar 20 photographs.

### What the native validation curves mean

The actual R98 returned `staging.json` has SHA-256 `e99320d759cebea32d7be25b5efe07fb3b4c9b91012dbbec72cc10272d00f959`; both final training receipts bind to this file. **Every one of its 20 validation-label hashes agrees with the original supplied `data/manifest.json`.** Both roles use 664 fronts, 1,227 known corners, 101 unavailable slots and three empty validation photographs.

Consequently, native `results.csv` validation losses concern the supplied **664-front training monitor**, not R50 and not the corrected R102 one-to-one recognition evaluation. Early/late loss summaries can describe a trace within that run. They cannot alone establish overfitting, corrected-reference accuracy or a causal explanation for a particular miss. The fixed final-epoch recognition replay remains a separate measurement.

## 3. What has actually been compared

| Study | Starting weights | Main intervention | Initialization comparison? |
|---|---|---|---|
| Original 200→300-epoch run | Declared generic COCO pose weights | Cassette training on supplied 137-photo annotations | No current paired comparison |
| PR133 / PR137 additional-photo pilots | Epoch 173 independently for each arm | 137→138 and 138→142 photographs, with exposure differences recorded | No |
| PR157 native versus QFL | Same epoch-173 weights, 142 photographs | Classification objective | No |
| PR158 supplied versus reviewed labels | Same epoch-173 weights, 137 photographs | Frozen training annotations | No |
| R76/R77 branch schedule and later 137-photo loss studies | Same epoch-173 weights | Loss schedule/strength and paired training seeds | No |
| R94/R95/R98 paired studies | Same epoch-173 weights, 142 photographs | Background objective and bounded optimizer observation | No |

Sources include [QFL results](../../quality-focal-results.md), [training-label results](../../training-label-results.md), [branch-schedule replication](../../branch-schedule-results-r77.md) and [R95 results](../../research-r95-return-r97.md). Varying a seed while retaining the same learned initializer tests variation in the randomized training process; it is not a comparison of different pretrained models.

## 4. Exact native support for the proposed options

The pinned package is **Ultralytics 8.4.182**. Its [PyPI release provenance](https://pypi.org/project/ultralytics/8.4.182/) identifies publishing commit `ee00414e1d86e111ab17fe2aa12a29452eb4b55d`. Relevant files were retrieved at that exact commit. The fetched `engine/trainer.py` hashes to `7016131a47b61a8b9b9ea51ef5a9e59b0fb896a328eed4901c89ac7a83169655`, exactly matching the project's native-source guard.

### Generic pretrained weights

The pinned [download code](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/utils/downloads.py) recognizes `yolo26s-pose.pt` and the other model scales. Its default official route is:

<https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt>

The source supports obtaining that model; **the bytes currently served at this URL were not downloaded or hash-verified here**. Before describing a future arm as using the *original* generic initializer, verify them against the declared `a083adb…` hash. A different file must be identified as a different generic initializer.

The generic pose task has 17 human keypoints, whereas this project's target has two cassette corners. The pinned [PoseTrainer](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/models/yolo/pose/train.py) rebuilds the model using the dataset's class count, channel count and keypoint shape before loading weights. [Weight loading](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/nn/tasks.py) transfers compatible tensor names and shapes, with conditional class-name remapping.

Do not assume that only the final keypoint layer changes. The pinned [Pose26 head](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/nn/modules/head.py) also makes the hidden keypoint-branch width depend on keypoint shape. A future construction receipt should list the tensors transferred and those left initialized. Likewise, equal one-class output dimensions do not make human-person and cassette-front semantics identical.

The repository's [target architecture](../../../../models/cassette_lower_yolo26s_pose.yaml) specifies scale `s`, class count 1, keypoint shape `[2,3]`, RGB input, `Pose26`, `end2end: true` and `reg_max: 1`. It uses P3/8, P4/16 and P5/32 outputs. Both initializer arms must end with this same architecture; switching to a different scale or family would add another factor.

### Random initialization

This exact native version supports random initialization. Its [Model implementation](https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/engine/model.py) explicitly passes no weights when `pretrained=False`, including when the model object was initially loaded from a `.pt` checkpoint. `reset_weights()` also sets the no-pretraining override. This is a version-specific finding from the pinned code, not an assumption based on another Ultralytics release.

For a clear future random-initialization contract, construct the target YAML and use `pretrained=False, resume=False`. Merely calling a later fine-tuning run “fresh” does not make it random.

A seeding detail also needs a deliberate choice. Constructing the target YAML and calling `.load(generic_checkpoint)` before trainer seeding can leave unmatched tensors with their earlier random values. Use an explicit pre-construction seed, or load the generic checkpoint and let `PoseTrainer` rebuild the target model under its recorded seed. Either route requires a verified initial-state receipt.

These are source-supported paths. They were not instantiated or trained during this audit.

## 5. Why 30 epochs means only 80 updates

The current recipe uses batch size 4, nominal batch size 64 and native gradient accumulation. After warmup, the accumulation target is 16 batches per optimizer update. Over the first three epochs it ramps from 1 to 16. Recomputing the existing schedule gives:

| Photographs | Batches per epoch | Epochs | Total batches | Image presentations | Optimizer updates |
|---:|---:|---:|---:|---:|---:|
| 137 | 35 | 30 | 1,050 | 4,110 | 78 |
| 142 | 36 | 30 | 1,080 | 4,260 | 80 |

An epoch counts an image pass, not a parameter update. The current 30-epoch recipe also uses initial learning rate 0.0001, developed for fine-tuning a cassette-trained model. The original generic-to-cassette run used a different learning rate and much longer schedule.

A 30-epoch paired initialization experiment can answer which initializer performs better under that **particular short budget**. It cannot establish that a random or generic start has converged, or that one initializer has a better ultimate accuracy ceiling. A convergence question needs a longer schedule declared before evaluation, matched within the pair, and reported with actual updates, image presentations and runtime. This audit does not invent a universally sufficient epoch count from the number of photographs.

## 6. Smallest reusable next experiment

The next proposed pair should compare **domain epoch 173** with the **verified original generic COCO initializer**, using the same reviewed 142-photo cohort and final target architecture. Hold the loss policy identical—if the question concerns the selected QFL method, retain beta-two QFL in both arms. Also fix the seed, consumed image and augmentation schedule, optimizer/update schedule, checkpoint-selection rule and common R102 evaluation procedure.

The [R94 runner](../../../../scripts/run_one2one_background_r94.py) supplies useful existing staging, loader, receipt, checkpoint-packaging and evaluator components. The R98 optimizer observer is additional machinery and is not required to isolate initialization. Reusing an existing runner unchanged would be incorrect, however:

- Current guards require the epoch-173 source hash and `pretrained=True`.
- Current paired-loss contracts require identical initial parameter-state hashes. Initializer arms should intentionally have different initial states, while retaining identical final architecture and paired inputs.
- A pre-training two-corner model check rejects the generic 17-keypoint source. The new contract must verify its source identity separately, then verify the rebuilt training model's two-corner target shape.
- The actual transfer inventory, source hashes, random seed and initial parameter/buffer hashes need their own receipt.

This is an explicit new initialization policy, not a reason to bypass existing guards. No new full trainer is validated or launched in this turn.

Concrete prerequisites remain: materialize and verify the domain checkpoint and target YAML; obtain the generic checkpoint and verify whether it is the original hash; install the pinned runtime; and perform a bounded real construction/loader/finite-update preflight. The audit Python currently has neither Torch nor Ultralytics installed. That does not block source analysis, but it prevents claiming a completed runtime compatibility check.

Finally, the familiar 20 development photographs participated in the original checkpoint selection and repeated later review. This pair would answer a bounded development question. A genuine unseen-capture claim requires capture groups excluded from the entire cassette-training history, including the initializer's history.

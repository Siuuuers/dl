# R103: initialization choices and a fair training comparison

Research recommendation, 1 December 2026. This note audits the recorded initialization lineage and two relevant primary papers. It reports no new cassette accuracy result, launches no training, changes no labels and does not select a new model.

## Recommendation

A fresh training run is reasonable as a controlled experiment, but “from the start” must identify which weights are present at the start. The most practical first comparison is the supplied cassette checkpoint versus a fresh start from its compatible generic COCO pose initializer, using the same final cassette architecture and supervision. This tests whether the supplied task-specific starting point helps the current training recipe. Random initialization is a different, more demanding hypothesis and must have its own arm if the claim concerns training entirely from scratch.

Keep the visible-front target fixed during that comparison. Enlarging labels into rack material would change the requested output geometry at the same time, making an initialization effect inseparable from a target-definition change. Neither paper establishes that a new initialization will improve this particular project.

## What the recorded lineage establishes

The repository records the following chain:

| Stage | Recorded source | Interpretation |
| --- | --- | --- |
| Original generic initialization | [Training metadata](../../../../metadata/training_config.json) identifies official COCO YOLO26s-Pose. The [model card](../../../../metadata/model_card.json) records initializer SHA-256 `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646`. | The supplied model already inherited generic pose pretraining before cassette training. |
| Supplied cassette model | The same model card records the cassette epoch-173 checkpoint and SHA-256 `e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e`. | A task-trained initialization, not random weights or an untouched COCO model. |
| Recent paired experiments | [R95 protocol](../one2one-background-r95/protocol.json) and [R98 inherited protocol](../optimizer-observer-r98/protocol.json) use that supplied initializer. The [training contract](../../../../scripts/pose_checkpoint.py) declares `resume=False`. | Each full arm starts fresh from the supplied checkpoint rather than continuing the preceding experimental model's optimizer state. |

The original metadata explicitly distinguishes this lineage from the earlier cassette epoch-127 model. Thus repeated experiments do not necessarily form a chain of successively fine-tuned candidates. However, the retrieved generic initializer must still be checked against its recorded identity before a new run. A current download with a familiar filename is insufficient provenance.

The supplied checkpoint was selected using validation losses on the project's development photographs. A comparison against a newly initialized arm on those same photographs remains a development study with prior selection history. It cannot establish independent-capture generalization.

## What the primary literature supports

### Random initialization can work, but convergence and data regime matter

He, Girshick and Dollár [1] found that appropriately normalized, longer-trained Mask R-CNN models could match ImageNet-initialized counterparts on COCO. Pretraining accelerated early convergence. Their small-data experiments also found a substantial pretraining advantage with 1,000 and 3,500 COCO training images, and their VOC scratch model did not catch up despite longer training. Those dataset-specific results provide no universal minimum image count. Their normalization discussion also warns against carrying frozen pretrained batch statistics into scratch training. The paper supports investigating optimization and initialization under controlled conditions, not assuming that random weights improve accuracy on a small cassette collection. It compares ImageNet initialization with random weights, not our supplied cassette checkpoint with its original COCO pose checkpoint.

### A relevant source domain matters, but does not determine this winner

Mensink and colleagues [2] studied transfer across appearance domains and structured tasks, including detection and keypoints. They found source-domain coverage to be important and showed that task-specific sources can outperform generic ImageNet initialization. Their protocol transfers backbones and initializes new task heads. This supports retaining the supplied cassette initialization as a meaningful control while testing a generic alternative. It does not rank these complete pose checkpoints, prove that inherited cassette labels are harmful, or guarantee that the more specialized checkpoint wins. Head transfer and normalization policies must be recorded explicitly.

The existing [R90 discussion](../../research-detection-priorities-r90.md#45-optimization-budget-before-architecture-expansion) already cites [1] to motivate checking actual optimizer updates and learning curves. It explicitly does not prescribe a scratch-training schedule for this dataset.

## Minimal defensible experiment

This is a proposed project design, not a published result from either paper.

Use one architecture, one reviewed training-label version, one photograph split, one loss/output recipe and one frozen evaluation reference. Preserve the actual lower-corner semantics and partial-front inclusion. Separate these arms by initialization:

- **Supplied-start control:** load the verified supplied cassette checkpoint, then create a fresh optimizer, scheduler and EMA state under the declared training recipe.
- **Generic-start candidate:** construct the same final cassette model and load the verified compatible COCO initialization according to an explicit tensor-transfer map. Record which backbone, neck and head tensors transfer and which are initialized afresh.
- **Optional random-start arm:** construct the same final architecture with no learned tensors loaded, including no inherited normalization statistics. Include this only when testing the scratch hypothesis explicitly and budgeting for its optimization.

The first two arms answer the practical initialization question with the smallest new comparison. They do not answer whether random initialization is better. If that is the intended research question, the random arm is necessary rather than renaming generic pretraining “scratch.”

A generic human-pose checkpoint need not have a task-compatible cassette head. Do not silently copy incompatible channels or assume similarly named landmarks have the same meaning. A full-checkpoint comparison legitimately includes head-initialization differences, but must be described as an initialization-policy comparison. A narrower backbone-only claim would need the same head-reset policy in both arms and a separate control for retaining the supplied head.

Verify loaded tensor identities and the post-construction state. A configuration word such as `pretrained=False` is not, by itself, evidence that previously loaded trained tensors were erased. Likewise, `resume=False` establishes a fresh training run, not random model weights.

Pair data order and augmentation draws while allowing initial weights to differ. Use separate random streams, or restore the data-generator state after model construction, so differences in initialization do not silently alter later samples. Check consumed-batch identities where available instead of assuming that equal seeds guarantee them. Hold normalization behaviour, effective batch size, optimizer, loss weights and inference rules fixed for the initial comparison. If another normalization policy or optimizer recipe is necessary, identify that as an additional intervention.

## Fairness of the schedule

There are two different questions, and one endpoint cannot automatically answer both:

| Question | Defensible comparison | Limit |
| --- | --- | --- |
| Which initialization is more useful within the available training budget? | Same target-data optimizer-update budget, sample presentations and schedule, with measured runtime and memory. | A weaker result may reflect incomplete convergence. |
| Which initialization reaches the better attainable result under the tested recipe? | Predeclare longer schedules and terminal checkpoints, inspect learning curves and allow sufficient optimization. Report each arm's actual compute. | Unequal compute cannot be presented as equal-cost superiority. |

Specify schedules in optimizer updates and presentations as well as epochs. A fine-tuning learning rate and a short schedule should not be assumed adequate for newly initialized heads or a random backbone. Conversely, more epochs alone do not establish useful learning or remove overfitting. A resource smoke test verifies execution, not convergence.

Choose a bounded initial budget and any longer follow-up schedule before inspecting recognition outcomes. Do not compare a selected best checkpoint from many scratch runs with one fixed fine-tuned endpoint. If hyperparameters are tuned, give both initialization policies a declared, comparable search opportunity and report that the experiment compares tuned recipes. Confirm a promising direction with another paired seed rather than treating one stochastic result as a stable ranking.

Separate the cost already embodied in publicly available pretrained weights from the target-training cost incurred now. The supplied checkpoint embodies additional cassette training. These differences are part of the practical resource comparison, not a reason to label all starts equally expensive.

## Keep input context separate from the target box

The [R38 input-context audit and explanation](../../../front-review-r38.md#should-a-cassette-label-include-the-rack-or-environment) establish that the full camera image supplies surrounding rack and neighbouring fronts. Tightening the label does not crop those pixels out of the input. Availability of context does not prove that a network uses it successfully, but enlarging the reference rectangle is not the operation that supplies more input context.

Under the [current target definition](../../../annotation-definition.md), a box encloses visible material owned by the front. Extending it into rack changes regression targets, box overlap and the meaning of a successful match. Any future input-context experiment should preserve that target and be compared separately. Keep this question out of the initialization pair so its results remain interpretable.

## Decision after the run

Compare missed fronts, duplicate extras and other extras under the same reference and output rule, with corner availability and coordinate quality retained as secondary outcomes. Inspect gained and lost identities, partial fronts and empty scenes. Report trade-offs rather than inventing an exchange rate between error types. Preserve the current model until the new experiment supplies evidence for a change. No performance benefit, data-shortage diagnosis or new default follows from the literature alone.

## Primary references and verification scope

[1] K. He, R. Girshick and P. Dollár, “Rethinking ImageNet Pre-Training,” *ICCV*, 2019, doi: 10.1109/ICCV.2019.00502. [CVF paper](https://openaccess.thecvf.com/content_ICCV_2019/papers/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.pdf), [CVF metadata](https://openaccess.thecvf.com/content_ICCV_2019/html/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.html), [IEEE record](https://ieeexplore.ieee.org/abstract/document/9010930). Relevant passages are Sections 3–4 on normalization/convergence and the small-data discussion on PDF page 8. CVF pagination is 4918–4927.

[2] T. Mensink, J. Uijlings, A. Kuznetsova, M. Gygli and V. Ferrari, “Factors of Influence for Transfer Learning across Diverse Appearance Domains and Task Types,” accepted TPAMI author manuscript, 2021, arXiv:2103.13318v2. [Author manuscript](https://www.mensink.nu/pubs/mensink21pami_arxiv.pdf), [versioned arXiv record](https://arxiv.org/abs/2103.13318v2), [author-institution publication record](https://research.google/pubs/factors-of-influence-for-transfer-learning-across-diverse-appearance-domains-and-task-types/). The cited version explicitly states acceptance in November 2021. Its transfer protocol is Section 3.1 and its domain/task conclusions are in the abstract and concluding analysis.

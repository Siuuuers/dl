# R111: distinguish visible extent, candidate ranking and classifier competition

3 December 2026, Asia/Hong_Kong. These primary sources guide the current diagnostic. They do not establish a new cassette detector improvement.

## 1. A corrected reference can make the same model score worse

[ObjectLab](https://arxiv.org/html/2309.00832v1) distinguishes overlooked objects, misplaced boxes and incorrect classes, and uses detector disagreement to prioritize human review. Its experiments use out-of-sample predictions, including five-fold cross-validation. Our user-marked development review is not such an independent test: the same photographs have been repeatedly inspected, and historical exposure of the supplied initializer remains unresolved. The model proposes questions; original pixels and an explicit user ownership decision determine the accepted labels. We accept adverse changes too.

The earlier [R110 literature and TRAIN-membership audit](../annotation-amendments-r110/literature-note.md) explains why evaluation labels and consumed TRAIN labels have different effects. R111 changes only a separately versioned evaluation reference. The three new instances and the narrowed boxes can increase misses immediately without changing any prediction. Another 200-epoch run with unchanged TRAIN supervision would not be a controlled test of these evaluation amendments.

## 2. Two kinds of overlap answer two different questions

An evaluation duplicate is an extra prediction eligible to match an already matched reference. Pairwise non-maximum suppression instead compares predictions with each other. Both predictions can overlap one reference above the matching threshold while overlapping each other below the suppression threshold. No theorem makes those tests equivalent.

The [YOLOv10 paper](https://arxiv.org/html/2405.14458v2), especially section 3.1, describes consistent one-to-many and one-to-one assignments for end-to-end inference. It motivates studying which candidate is selected and how alternatives are trained. It does not guarantee that this project's trained one-to-one branch returns exactly one box per physical cassette. This project also applies its own saved output pipeline. Its actual behavior must be established from the pinned source and retained stage records, rather than inferred from the architecture name.

For each current duplicate owner, the bounded diagnostic therefore keeps both the retained representative and the extra anchor. Studying only the retained box could miss the extra anchor's score direction. Neither a native-background assignment nor a geometric owner group proves that the pixels depict physical background.

## 3. Individual score requests and shared parameter directions

[Generalized Focal Loss](https://arxiv.org/abs/2006.04388) introduces continuous quality targets. The project uses its own pose-aware, assignment-normalized targets; they must not be equated with plain evaluation IoU. For an anchor with score p and fixed target q, the scalar classification derivative describes the request of that term. The classifier parameters receive the sum of many terms, so that scalar request does not determine the combined response of a selected logit.

Our first-order directional quantity is

\[
D_k=-\nabla_\theta z_a^T\nabla_\theta L_k,\qquad
D_{\mathrm{all}}=\sum_k D_k.
\]

Here z_a is the selected anchor's logit, theta is the one-to-one classifier block, and L_k is a mutually exclusive classification component. Positive D means an infinitesimal ordinary-gradient descent step on that component raises the selected logit. This is our chain-rule interpretation, not an observed AdamW update, finite-step result or detection recovery. The components must reconstruct the native objective and gradient before they are interpreted. An eligible but unassigned alternative is not a foreground positive; its direct scalar term can request a decrease while shared parameters produce another direction.

The relevant proposed groups are target-owned foreground, other foreground, and native-background anchors geometrically owned by the same reference, another reference, or no reference at the existing IoU threshold. The last group is a residual geometric category. It is not certified empty physical background.

## 4. Fix inference statistics before connecting derivatives to current errors

[PyTorch 2.14 BatchNorm2d documentation](https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm2d.html) distinguishes per-batch training statistics from stored running statistics used in ordinary evaluation. Switching a module into training mode merely to expose raw head tensors would change the question. The first R111 classifier diagnostic keeps inference statistics, unchanged checkpoint tensors and original input preprocessing, with a declared correspondence gate against the saved dense outputs before any gradient calculation.

This is a fixed-state, single-image hypothetical objective on development photographs. It does not reconstruct the final training batches, their augmentation, optimizer moments or historical gradients. A separate training-statistics comparison would require a new frozen protocol. No normalization sweep is hidden inside this study.

## 5. The minimum useful next treatment depends on the failure stage

If a front has no dense box meeting the existing IoU threshold, raising scores alone cannot recover that particular set of boxes. If an eligible box exists but its score is low, inspect its native assignment, quality target and classifier competition. If a suitable scored box is removed later, inspect its recorded selection/suppression competitor. If two returned boxes share an owner, inspect both candidates and the distinction between reference overlap and prediction-pair overlap.

A treatment should be chosen only after the measured mechanism is retained across the preselected failure cases and controls. Any later trained comparison must preserve all fronts, the frozen reference, missed/duplicate/other-output reporting, known-corner outcomes, empty-scene behavior and equal initialization/update budgets. These requirements support simple, testable changes rather than an open-ended architecture or threshold search.

## Source access and interpretation

The four primary sources above were opened on 3 December 2026 (Asia/Hong_Kong). ObjectLab supports review triage; YOLOv10 supports the assignment/ranking question; GFL supports the continuous-target distinction; versioned PyTorch documentation supports normalization-mode control. The diagnostic design and cassette-specific conclusions are project reasoning and measurements, not claims borrowed from those papers.

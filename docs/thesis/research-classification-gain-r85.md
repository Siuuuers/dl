# Native classification strength: prepared paired experiment

**Status update, 30 November 2026:** both predeclared pairs have returned. [Seed 46 in PR163](classification-gain-results-r88.md) and [seed 47 in PR164](classification-gain-results-r89.md) are independently replayed. Their miss and five-pixel effects reverse under the corrected reference, and duplicate totals are unchanged within both pairs. The stronger coefficient is not selected. Both notebooks remain available for reproduction, with no rerun needed. The design and notebook-delivery record below remain the original predeclared protocol.

## Ready notebooks

The [seed-46 notebook](../../notebooks/baomai_classification_gain_r85_seed46.ipynb) and [seed-47 notebook](../../notebooks/baomai_classification_gain_r85_seed47.ipynb) now deliver the four-cell workflow. Both pin executable source to `efc690a470b234c0e6acffaa2c7f986b53408dcb`. The [delivery checks](evidence/classification-gain-r85/notebook-delivery-validation.json) include exact cell-one execution from fresh source and repeat execution, all source hashes, the native recipe contrast and archived CPU-guard provenance. Cells two through four were not executed during that delivery. The subsequent seed-46 and seed-47 returns are recorded in the status update above. Use the [run guide](experiments.md#next-training-comparison-native-classification-strength).

## Question and rationale

Does increasing the native classification gain from 0.5 to 1.0 improve the balance between missed cassette fronts and unmatched predictions while preserving corner quality?

This is a prepared training comparison, not a completed improvement result. The intervention changes the strength of classification relative to the box and corner tasks. It preserves the native relative weighting of foreground and background classification terms. It introduces no new loss function, assignment rule, architecture, label, or inference threshold.

The earlier partial-foreground classification experiment increased the weighting of selected positive terms and produced more unmatched outputs. The present comparison is different: it scales all classification terms together, including background terms, in both native branches. That distinction makes the experiment informative, but does not establish that it will succeed. A duplicate that already receives a positive training target can receive a stronger upward gradient as well.

The current assignment diagnostic examines whether missed-front candidates and unmatched predictions have native score targets that encourage useful or unsuitable changes. Those observations motivate a hypothesis about relative task strength. They do not prove that the classification term is too small, identify a universally suitable gain, or predict the outcome of training.

## What the scalar changes

For score logit z, probability p = sigmoid(z), and detached native soft target q, binary cross-entropy gives

\[
\frac{\partial L_{\mathrm{BCE}}}{\partial z}=p-q.
\]

With the native batch multiplier B, branch weight w, classification gain c, and denominator D = max(sum(q), 1), the corresponding direct logit derivative is

\[
\frac{\partial L_{\mathrm{classification}}}{\partial z}
=\frac{Bwc}{D}(p-q).
\]

At identical predictions and targets, changing c from 0.5 to 1.0 doubles that derivative. It does not change its direction or the target q. Both upward and downward corrections become stronger. The CPU guard checks the actual native loss and derivatives rather than relying only on this formula.

This equality is not a claim that every parameter update doubles. The model shares features between tasks, the optimizer combines gradients and maintains state, and subsequent predictions and assignments can change. The box and corner loss formulas remain native, but future box and corner predictions may change through training.

Task-aligned learning explicitly connects classification targets to localization quality [1]. Quality Focal Loss also has its minimum at the supplied continuous target, so changing modulation does not repair an unsuitable target by itself [2]. These references motivate inspecting the learning signal. Neither paper predicts that a classification gain of 1.0 is optimal for cassette detection.

## Fixed comparison

| Item | Both arms |
| --- | --- |
| Training images | The same 137 reviewed photographs |
| Training annotations | 3,784 fronts, including 13 empty photographs |
| Initializer | The same supplied epoch-173 checkpoint, verified by SHA-256 |
| Training duration | 30 epochs, using only the final checkpoint for evaluation |
| Budget per arm | 1,050 batches, 4,110 image presentations, 78 expected optimizer updates |
| Batch and input setting | Batch 4, native rectangular loading with image size 1,280 |
| Optimizer | The existing FP32 AdamW recipe |
| Native branch schedule | One-to-many weight decays from 0.8 to 0.1 in both arms, with complementary one-to-one weight |
| Assignment and losses | Native Pose26 assignment, soft targets, box, keypoint, visibility and residual likelihood terms |
| Trainer validation | The same supplied 664-front labels |
| Evaluation | Existing one-to-many inference, original and established two-view corner outputs |
| Primary reference | The reviewed 658-front development reference |
| Sensitivity checks | The existing supplied and historical reference sets |

The only within-seed recipe difference is `cls=0.5` versus `cls=1.0`. Seeds 46 and 47 are both declared before training. Each seed has its own complete control/candidate pair and result archive. Run seed 46 first. The separately prepared seed-47 pair can confirm a useful result. Retain the seed-46 outcome even if seed 47 differs.

The four-batch GPU resource trial is separate from each full training arm. It records four optimizer updates and its resulting weights are discarded. Both full arms begin again from the supplied initializer. Neither resource trials nor full GPU training were executed when this experiment was prepared.

## Implementation and checks

The implementation uses native `cls` configuration. It does not wrap BCE, replace the criterion's loss bodies, or change the native branch schedule. Frozen earlier helpers supply the exact image/label staging, reference parsing, scoring and evidence packaging. An isolated adapter adds treatment-specific metadata and validation. Existing experiment files are unchanged.

The legacy recipe checker requires `cls=0.5`. Rather than weakening that checker, this experiment declares a local complete settings contract with the one permitted change. It verifies every resolved trainer key and value. Recipes are hashed separately for each seed and arm.

Before GPU training, the CPU guard checks the real native training and validation datasets, every cached label coordinate, and paired first augmented batches. A smaller mixed-visibility fixture plus an empty image exercises the native loss at the first and final branch weights. It verifies native-control equality, exactly doubled classification loss and logit gradients, identical soft targets and assignments, and unchanged box, corner, visibility, auxiliary and flow terms. It performs no optimizer update.

During actual training, the runner records and compares the initial state, image order, every consumed augmented tensor batch, the native branch weights and classification gain, and optimizer update indices. A partial or changed run is retained rather than silently reused. Final result packaging replays all saved measurements from the prediction records.

## Reading the result

Report misses, all unmatched outputs, counted duplicates, both-corner successes within 5 and 10 pixels, partial-front outcomes and empty-image outputs together. Identify gained and lost fronts, rather than relying on a single aggregate score. TIDE explains why duplicate, localization, background and missed-object errors should be distinguished [3].

This training contrast uses the established inference path. The separately evaluated corner-qualified suppression rule is not folded into the treatment. That preserves attribution of any measured difference to the training comparison.

The same development photographs have already been examined repeatedly. A favorable result is development evidence. Two predeclared seeds add a replication check but do not establish performance on independent captures. No model is automatically promoted and no confidence threshold or checkpoint is selected from favorable results.

## References

[1] C. Feng et al., “TOOD: Task-Aligned One-Stage Object Detection,” in *Proc. IEEE/CVF International Conference on Computer Vision*, 2021. https://arxiv.org/abs/2108.07755

[2] X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” in *Advances in Neural Information Processing Systems*, 2020. https://papers.nips.cc/paper_files/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html

[3] D. Bolya, S. Foley, J. Hays, and J. Hoffman, “TIDE: A General Toolbox for Identifying Object Detection Errors,” in *Proc. European Conference on Computer Vision*, 2020. https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf

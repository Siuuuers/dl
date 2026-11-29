# Branch-weight result: research and smallest next test

29 November 2026, Asia/Hong_Kong.

## Decision from the completed result

The [verified R76 comparison](branch-schedule-results-r76.md) recovers two partial fronts and removes five extras, including three duplicates, under the corrected reference. Five-pixel complete-pair successes decrease from 573 to 570, ten-pixel successes remain 583, and mean maximum-corner error improves slightly. All seven five-pixel changes retain the same cassette and unambiguous reflected partners.

The immediate question is whether that mixture of effects recurs. The next notebook repeats the identical two-arm comparison with predeclared seed 47. No crop stage, extra output rule, new model head or new loss is added. This retains the project's preference for a simple inference procedure and gives the next design decision a measured basis.

## What the branch weights actually change

For backbone and neck parameters W upstream of the detached one-to-one inputs, the pinned implementation gives

\[
\nabla_W L = w_{\mathrm{many}}\nabla_W L_{\mathrm{many}}.
\]

At the same parameters, inputs and assignments, split the one-to-many gradient into detection and corner contributions. The same positive scalar multiplies both. Their norms scale together, while their relative norms and cosine remain unchanged at that fixed state. R76 therefore does not directly rebalance detection against corner supervision inside this branch. It changes the total contribution and the subsequent optimization trajectory.

Shared residual-likelihood flow parameters are a separate case, because both heads can contribute gradients there. Native clipping and AdamW also mean a fixed-state eightfold derivative ratio is not an eightfold update. Equal sums of branch weights do not preserve total gradient magnitude.

The result alone does not establish gradient conflict, an optimization failure, or a universal detection-versus-corner trade-off.

## Primary research and transfer limits

### Paired replication

X. Bouthillier et al., “Accounting for variance in machine learning benchmarks,” Proceedings of Machine Learning and Systems, vol. 3, 2021, pp. 747–769. [Publisher](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html), [paper](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf).

Appendix C.2 explains pairing methods under the same randomized conditions within each comparison and varying those conditions between comparisons. The cassette replication retains the same initializer, photographs, hyperparameters and training budget. It changes one predeclared seed and verifies matching consumed augmented tensors within that new pair. This is a limited check of variation induced by the controlled random training process. It does not reproduce the paper's broader treatment of dataset sampling, initialization and hyperparameter-search variation.

One additional pair is not evidence of seed stability. The same twenty development photographs do not become forty independent photographs when two seeds are evaluated. The second seed is fixed before its outcomes are observed, and final-epoch selection remains unchanged.

### Measure gradient influence before changing task weights

Z. Chen, V. Badrinarayanan, C.-Y. Lee and A. Rabinovich, “GradNorm: Gradient normalization for adaptive loss balancing in deep multitask networks,” ICML 2018, PMLR 80. [Paper](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf).

GradNorm measures weighted task-gradient norms on a common parameter subset and considers relative training rates. This supplies a useful diagnostic principle: scalar loss values alone do not measure each objective's influence on shared parameters. Equal gradient norms are not automatically the desired balance. A frozen checkpoint probe would measure current gradients, not recover historical training rates or reproduce GradNorm training.

### Distinguish gradient conflict from an outcome trade-off

T. Yu et al., “Gradient surgery for multi-task learning,” NeurIPS 2020. [Paper](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf).

PCGrad defines conflicting gradients through a negative inner product and modifies them by projection. The paper explicitly distinguishes conflict alone from combinations involving unequal magnitudes and high curvature that can harm optimization. Three fewer five-pixel successes do not measure a gradient inner product. Even a few negative gradient cosines would not establish the cause of the cassette outcome. No gradient-surgery implementation is selected.

## A conditional later diagnostic

If replication leaves a persistent raw-corner problem, inspect native detection and corner gradient contributions on eight fixed batches of four training photographs. Select those batches before seeing gradient results, covering complete and partial fronts and empty images where available. Use a fixed backbone/neck parameter subset, unchanged native assignments and detached targets. Record weighted and unweighted norms, cosine and each corner gradient's projection on the combined direction. Measure the shared residual-likelihood flow parameters separately.

This probe would use no optimizer updates and preserve model state. It would describe the final checkpoints, not prove what caused their historical training. A consistent adverse combined direction, weak corner contribution and corresponding raw-coordinate degradation could motivate one fixed native corner-coefficient comparison. The present evidence does not yet select a coefficient or justify another adaptive optimization mechanism.

## Blind spots retained in the decision

- A detection recovery with no known corner cannot establish positioning accuracy.
- Correct known corners can coexist with an overwide front box, as the corrected-boundary sensitivity case demonstrates.
- Saved post-filter outputs cannot identify missing pre-filter support. A current-checkpoint stage diagnosis requires its own decoded candidate trace.
- Threshold counts and continuous errors answer different questions. The declared tolerance must not be changed after the result to favour a candidate.
- View association is unambiguous in the seven reviewed changes, but this does not certify every future crowded scene.
- Repeated use of the same development photographs limits any generalization claim. Existing-data development can continue while new captures are unavailable.
- Physical tolerance and downstream handling of unavailable coordinates remain integration requirements. They do not block this bounded vision comparison.

The user has already set aside crop inference and imposed no latency or hardware constraint. Those choices remain in force. No architectural clarification is needed before the second paired comparison.

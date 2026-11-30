# R96: current supervision of the nine lost fronts

## Decision

The nine newly lost fronts in PR168 are not simply absent from the current native one-to-one positive set. In a frozen CPU diagnostic of the returned checkpoints, **all nine have a positive assigned to the same anchor in both models**. Every candidate positive has ordinary reference IoU at least 0.50 and a score below its current quality target. The pointwise foreground objective already asks those scores to increase.

Keep the running exponent-one experiment as the focused test of background-gradient allocation. This new observation does not justify raising quality targets or replacing the assignment algorithm solely because the nine fronts fell below the output cutoff. It also does not prove which gradients caused the training outcome.

## Completed measurement

The [reproducible diagnostic](evidence/returned-assignments-r96/README.md) uses the complete final PR168 control and half-BCE/QFL checkpoints. It makes sixteen frozen CPU forwards: two models on eight original photographs covering the nine newly lost fronts, the R056 suppression pair and the R057/R060 geometry cases. The fixed R73 annotations condition native one-to-one assignment. There is no augmentation, optimizer update or model backward pass.

The table describes each front's **assigned positive**, which may differ from the highest-scoring eligible box:

| Front | Positive anchor in both models | Control score | Candidate score | Candidate target |
|---|---:|---:|---:|---:|
| new_000008/R007 | 14877 | 0.2764 | 0.1394 | 0.7279 |
| new_000008/R035 | 17357 | 0.3619 | 0.2175 | 0.8122 |
| new_000010/R014 | 17161 | 0.2847 | 0.2153 | 0.7499 |
| new_000010/R033 | 11129 | 0.2943 | 0.0387 | 0.7541 |
| new_000011/R058 | 9207 | 0.1985 | 0.1422 | 0.8695 |
| new_000056/R016 | 14454 | 0.3833 | 0.2245 | 0.6844 |
| new_000087/R048 | 9209 | 0.2869 | 0.1644 | 0.9273 |
| new_000089/R042 | 9514 | 0.3890 | 0.1989 | 0.8855 |
| new_000090/R040 | 9833 | 0.3799 | 0.2265 | 0.9232 |

Seven of the candidate's highest-scoring eligible boxes are these assigned positives. Two are native background alternatives. For R033, anchor 11128 has score 0.0581, while the assigned positive 11129 has score 0.0387. For R058, background anchor 17004 has score 0.2047 and IoU 0.6105, while positive 9207 has score 0.1422 and IoU 0.8718. In the control, R058 was detected through the background alternative at score 0.2808 even though its native positive was below the cutoff. Thus an inference match and a native positive are different relationships.

## Suppression and geometry remain distinct

For `new_000009/R056`, candidate anchor 10155 is the native positive: score 0.2628, target 0.7923 and ordinary IoU 0.6004. Its worse suppressor, anchor 10156, is native background: score 0.5901, target 0 and IoU 0.4311. The current classification objective already asks the first score up and the second down. A ranking-loss proposal therefore needs evidence about the combined parameter update, not an assertion that the existing targets request the wrong order.

For `new_000011/R057`, the assigned positive has ordinary IoU 0.4829, clamped CIoU 0.4756 and known-corner OKS 0.9467. The native mixed quality target is 0.7112. This directly illustrates how accurate known-corner geometry can accompany an oversized box whose ordinary IoU is below the evaluation threshold. Merely increasing its score would not correct its extent.

For `new_000011/R060`, no raw candidate box reaches IoU 0.50. The best-IoU candidate, anchor 9526 at IoU 0.4651, is background. The assigned positive 9527 has score 0.1046, target 0.3810 and IoU 0.3900. The control assigns a different positive, anchor 9686. This is a separate extent/assignment case rather than another instance of adequate geometry removed only by the confidence gate.

## What this changes, and what it does not establish

The new evidence narrows the next question to how the combined learning signals affect useful predictions. A nonzero foreground residual does not by itself prove insufficient training time. Classification parameters are shared across anchors, and normalized losses and global clipping affect their combined update. Direct logit derivatives cannot establish the direction or magnitude of the full shared-parameter update.

If the running comparison leaves the trade-off unresolved, a bounded next measurement would decompose foreground and background contributions on fixed **training batches**, including their parameter-gradient directions and clipping effects. Such a measurement should precede a new coefficient, target swap or pairwise loss. It is not implemented or claimed as an improvement here.

The observations are current, label-conditioned development diagnostics. They do not reconstruct historical masks on augmented training images, prove that CPU and T4 assignment masks would be identical, establish probability calibration, or measure generalization. The selected model, physical annotations and R95 training implementation are unchanged.

## Numerical correspondence and execution scope

The CPU reconstructions use identical photograph tensor hashes, checkpoint hashes and native source versions. Across all raw anchors, the largest coordinate difference from the saved T4 return is 0.0010605 pixels, and the largest probability difference is 0.00002903. The latter exceeds the prespecified 0.00001 probability bound in seven of sixteen image/model records. That bound was retained and its failure recorded.

All 36 distinct diagnostic-anchor records satisfy the original bounds: their maximum coordinate difference is 0.0001221 pixels and maximum probability difference is 0.000001788. All sixteen final selected-anchor sets and matched-reference identity sets are unchanged. These agreements support the case correspondence, without being described as bitwise GPU replay.

An initial check stopped after one forward when it encountered the whole-array probability-bound exceedance. The complete diagnostic then made sixteen forwards while reporting both whole-array and selected-anchor differences. **Total investigation cost: seventeen image forwards, zero optimizer updates and zero model backward passes.** The [execution validation](evidence/returned-assignments-r96/validation.json) preserves both counts and the unchanged bound.

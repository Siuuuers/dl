# Current model assignment and box correction

29 November 2026, Asia/Hong_Kong.

The completed diagnostic retains the current regression loss. Every training front has an assignment with a positive supervision weight in the frozen current checkpoint. The fixed half-CIoU, half-NWD mixture does not provide the stronger correction at missed-front candidates that motivated it. No new trained model or recognition improvement is claimed.

## Completed experiment

All four cells of [the CPU notebook](../../notebooks/baomai_current_assignment_r74.ipynb) ran unchanged from published source `1b830a895493aace746188552b12e83d9948f18b`. The [execution receipt](evidence/current-assignment-r74/execution-receipt.json) records the run. The [independent verifier](evidence/current-assignment-r74/independent-validation.json) imports neither project nor Ultralytics implementation code.

The exact PR158 reviewed-label checkpoint was evaluated on its 137 training photographs and 20 development photographs, with the groups kept separate. There were 157 image forwards, no augmentation, no parameter updates and no model-parameter backward pass. Both native branches were recorded from each forward. The ordinary one-to-many inference branch is primary. Box derivatives use independent decoded-coordinate tensors with detached native owner weights.

| Quantity | Training | Development |
| --- | ---: | ---: |
| Photographs | 137 | 20 |
| Reference fronts | 3784 | 658 |
| Fronts with positive-weight assignment in each branch | 3784 | 658 |
| Primary assigned anchors | 37543 | 6543 |
| Primary assigned anchors for one-known-corner targets | 4465 | 545 |

The independent replay reconstructs all 314 branch/image observations, 8884 target records, 44086 primary foreground anchors and 81 fixed case roles. It reproduces foreground ownership and normalized targets exactly, and reproduces the cached native and candidate coordinate derivatives. The [full result summary](evidence/current-assignment-r74/summary.json) and [gradient summary](evidence/current-assignment-r74/gradient-summary.json) retain all strata and controls.

## What the score diagnostic says

The [saved-output analysis](evidence/partial-front-r74/findings.md) records 18 misses, 50 extras including 14 duplicates, and 572/583 complete pairs within five pixels under the corrected 658-front reference. These are the existing recognition measurements, not new outcomes from the assignment diagnostic.

Twelve of the thirteen highest-scoring eligible candidates for the confidence misses are assigned to the intended development reference. Every one of those twelve has a predicted score below its reconstructed supervision target. Their scores range from 0.00908 to 0.24624 and their targets from 0.51160 to 0.89507. The median difference between target and prediction on the same anchor is 0.66745. The remaining selected candidate, for `new_000053/R022`, is unassigned, although that reference has ten other assigned anchors.

Thus assignment exists for every reference, but not for every useful candidate. A local gradient-descent step on the twelve selected logits would raise their scores under the current classification loss. This does not identify why the final model has not learned those scores. The development targets are reconstructed now from development labels, not retrieved historical training signals.

Of the 50 extra outputs, 37 receive foreground assignments and 13 are unassigned. Thirty-four foreground owners agree with the greatest-overlap descriptive reference and three differ. Overall, 39 of the 50 predictions exceed their actual assigned score target, so a local gradient-descent step on their logits would lower their scores. Treating all extras as missing negative examples would misdescribe these records.

Among the 29 one-corner nonduplicate extras, 25 are foreground-assigned. Twenty-two own the descriptive reference, three own another reference, and four are unassigned. Seven of the 29 have a target above their prediction even though they fail the visible-box overlap criterion. The native mixture of box and corner quality matters for these cases, but it is not a universal explanation for every extra. Native OKS is area-normalized with the pinned sigma values and must not be equated with the separate five-pixel corner criterion.

## What the box-gradient comparison says

The actual Pose26 configuration has `reg_max=1`. Its native box objective uses CIoU and normalized L1. There is no active distribution-focal box term in this checkpoint, despite the legacy `dfl` name of the L1 gain.

The predeclared candidate replaces half of CIoU with Normalized Wasserstein Distance and preserves L1, native assignments and their detached weights. Its normalization scale, 66.66758 input pixels, is derived only from the 3784 unique training boxes. The [research note](research-partial-front-r74.md) distinguishes this project adaptation from the assignment and regression experiments in the NWD papers.

| Change from native loss for one-known-corner anchors | Training | Development |
| --- | ---: | ---: |
| Mean correction at the opposite horizontal side | -15.15% | -15.45% |
| Mean total corrective projection | -28.41% | -30.59% |
| Mean relative share on the opposite horizontal side | +10.34% | +12.31% |
| Mean gradient magnitude at nearly aligned edges | -46.87% | -44.94% |

The mixture directs a greater share of its smaller gradient toward the opposite side. That relative allocation must not be reported as stronger absolute correction. All 26 assigned miss-selector records have weaker total corrective projection, and none of the assigned one-corner miss selectors gains opposite-side correction. Five unassigned selector records retain zero box supervision. Some extra-output edges do gain correction, so the result does not show that the mixture worsens every case.

These are local derivatives with respect to decoded box coordinates. They are not neural-network parameter gradients, training trajectories or recognition accuracy measurements. The fixed mixture is not selected for GPU training because its proposed stronger-edge-correction rationale is not supported.

## A separate fixed L1 feasibility check

After the frozen diagnostic, one retrospective calculation retained CIoU and increased the existing normalized-L1 gain from 1.5 to 6.0. The coefficient was fixed before its training calculation, with development results evaluated afterwards. This was not part of the predeclared NWD protocol and did not run another image forward or optimizer update.

The change increases mean opposite-side correction by only 1.62% on training one-corner anchors and 1.42% on development anchors. It also increases gradients at nearly aligned edges, by 1.08% and 1.04%, respectively. The horizontal allocation barely changes. This fixed candidate is not selected for training. Its [separate evidence](evidence/current-assignment-r74/l1-supplement/README.md) preserves the distinction from the original protocol.

## The remaining design question

The fixed above-cutoff original-view pool already reaches its maximum of 640 matches. Suppression can remove outputs but cannot recover another front from that pool. In five of fourteen duplicate cases, the lower-scoring box has better reference IoU, so reducing duplicates and preserving the better-localized box are separate goals.

The pinned end-to-end training schedule gradually moves branch weights from 0.8/0.2 to 0.1/0.9 for one-to-many/one-to-one. Ordinary inference uses one-to-many. This is an implemented design choice, not proof of an error. It motivates first comparing the already-trained branches on this current checkpoint before changing the training schedule. The earlier one-to-one experiment used a different checkpoint, older references and confidence 0.13, so its adverse result remains relevant history rather than a measurement of the current model.

The live inference path and annotations remain unchanged. The repeated development photographs support these bounded design decisions. They do not provide an independent generalization test.

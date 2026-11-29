# R74–R76: evidence for the next minimal training change

The completed work supports retaining the established inference path and testing one training-schedule parameter. R74 did not support the proposed NWD mixture, and R75 found a substantial reduction in extra outputs accompanied by lost partial fronts. R76 is a prepared comparison, with no recognition result yet. The purpose of the literature below is to identify the relevant mechanism and the limits of each inference.

## 1. Diagnose the type of error before choosing an intervention

[TIDE, Section 2.2](https://dbolya.com/tide/paper.pdf) separates localization, duplicate, background and missed-object errors. This distinction is useful here: an unmatched box can cover real cassette material with the wrong extent, and one extent error can contribute both an extra output and a missed reference. Our fixed-IoU evaluation borrows that distinction; it is not a reproduction of TIDE's oracle-based error attribution.

The [corrected R73 replay](evidence/boundary-context-r73/independent-reference-stage.json) places 13 of the current model's 18 misses at confidence filtering and five at decoded-box geometry. Native suppression removes no further reference coverage from the fixed above-cutoff candidate pool. Stronger suppression can remove extras, but cannot recover another front from that pool. These are locations in the inference pipeline, not established training causes.

## 2. R74: available supervision does not establish successful learning

[TOOD, Section 3.2](https://arxiv.org/pdf/2108.07755) combines classification and localization when assigning positives and constructs normalized quality targets. The pinned cassette implementation already uses related task-aligned machinery, with a pose-specific overlap combining box quality and agreement with known corners. Adding “task alignment” therefore does not describe a new intervention. [GFL, Section 3](https://proceedings.neurips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf) further distinguishes learning a continuous quality target from changing what that target means: its Quality Focal Loss is minimized at the supplied quality value. A different modulation does not automatically correct the target definition.

The [completed R74 diagnostic](current-assignment-results-r74.md) gives every one of 3,784 training fronts and 658 development fronts a positive-weight assignment in each native branch. Twelve of the thirteen selected confidence-miss candidates have their intended reference as owner and predicted score below their detached target. Thirty-nine of the 50 unmatched outputs have score above target. Many concerning scores therefore already receive a locally useful correction in this snapshot.

These are final-checkpoint assignments on fixed inputs. They do not reconstruct historical assignments, augmentation draws, minibatch competition or optimization. Development-label assignments are counterfactual diagnostics, not evidence that development photographs supplied training supervision. Nor does assignment of a reference imply assignment of every candidate associated with it.

The [verified native loss contract](../../scripts/quality_focal_r61.py) is also consequential: this exact Pose26 checkpoint uses `reg_max=1`, **CIoU plus normalized L1**, and no active distributional focal regression loss. The configuration name `dfl=1.5` weights the native L1 branch here. NWD would modify an existing geometric learning signal, rather than provide the first direct coordinate correction.

## 3. Why the measured NWD mixture is not selected

[Wang et al.'s NWD study](https://arxiv.org/pdf/2110.13389) models boxes as Gaussians and evaluates the distance in assignment, suppression and regression. Those are different interventions; its aggregate tiny-object gains cannot be transferred to a regression-only cassette change. Its Table 1 separates those uses and motivates checking the particular proposed loss against the actual native objective.

R74 compares the existing box objective with a fixed half-CIoU/half-NWD mixture, retaining normalized L1, native assigned owners and detached weights. With its training-derived scale, the mixture reduces mean correction at the horizontal side opposite the known corner by **15.15% in training and 15.45% in development**. Its proportional allocation toward that side improves, but absolute correction weakens; all 26 assigned miss-selector records have lower total corrective projection. [Protocol, derivation and completed interpretation](research-partial-front-r74.md#4-reassessing-the-conditional-nwd-experiment)

This result rejects the stated rationale for this fixed mixture as the next training run. It neither proves that NWD generally fails nor predicts the outcome of every NWD coefficient, assignment rule or trained model. These are local decoded-box derivatives, not measured neural-network parameter updates or final accuracy.

## 4. R75: test the trained alternative before adding a new one

[YOLOv10, Section 3.1](https://arxiv.org/html/2405.14458v2#S3.SS1) motivates consistent dual assignment: richer one-to-many supervision and a one-to-one inference branch. This supplies a reason to inspect the two heads already present in the cassette checkpoint. It does not guarantee one output per physical cassette or preserved corner accuracy.

The [completed R75 comparison](evidence/current-heads-r75/results.md) uses the same frozen checkpoint, shared input tensors and fixed cutoffs. Both heads retain the common postclip suppression and two-view corner method, so the complete candidate pipeline is not described as suppression-free.

| Native head and output | Misses | Extras | Duplicates within extras | Both corners ≤5 px | Both corners ≤10 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-to-many, original | 18 | 50 | 14 | 570/583 | 582/583 |
| One-to-many, two-view | 18 | 50 | 14 | 572/583 | 583/583 |
| One-to-one, original | 22 | 17 | 2 | 572/583 | 581/583 |
| One-to-one, two-view | 22 | 17 | 2 | 570/583 | 582/583 |

One-to-one removes 33 extras, including 12 duplicates, but gains two partial fronts and loses six. Both heads still match all 583 two-known-corner fronts. The candidate also loses one ten-pixel complete pair in each output mode. Original and two-view results must remain separate: selecting the better row for each metric would manufacture a method that was not tested. The joint result retains one-to-many inference; fewer extras alone does not justify promotion.

## 5. R76: a bounded hypothesis, not a claimed improvement

The [published R76 protocol](evidence/branch-schedule-r76/protocol.json), fixed in source commit `0d1987eabac059ae740fa4bb0ccc3dd0a0cdbbed`, compares the native one-to-many weight declining from 0.8 to 0.1 against retaining 0.8 throughout 30 epochs. The one-to-one weight remains the complement. The only intervention is native `E2ELoss.final_o2m`; both arms share the initializer, 137-photograph reviewed training package, paired seed, recipe, assignment rules, loss bodies, presentations and update budget. Evaluation retains ordinary one-to-many inference and the fixed original/two-view methods.

The hypothesis is that retaining supervision weight on the branch used for inference may improve its learned outputs. The [pinned implementation checks](../../scripts/branch_schedule_r76.py) establish that one-to-one training receives detached backbone inputs. The intervention therefore changes backbone/one-to-many gradient scale and reduces relative one-to-one-head emphasis. Equal branch-weight sums do **not** imply equal gradient norms, and this is not an isolated test of assignment or a new regression formula. GPU training and recognition comparison remain pending; no accuracy benefit or automatic model promotion is claimed.

## 6. What the development evidence can support

[Cawley and Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) show that optimizing choices against a finite model-selection sample can overfit that selection criterion. The repeatedly inspected 20 photographs therefore remain development evidence. Fixed protocols, paired comparisons, preserved failures and independent scoring improve the validity of each reported comparison, but do not make the sample independent of method selection. Another training seed measures optimization variability; new acquisition groups are needed to examine generalization beyond this repeatedly used set.

The contribution at this stage is a traceable sequence of narrowed hypotheses: diagnose the failure, inspect the actual supervision, reject an unsupported geometric modification, measure the already-trained alternative, then prepare one controlled schedule change. The papers motivate these questions; the cassette measurements determine the present decision.

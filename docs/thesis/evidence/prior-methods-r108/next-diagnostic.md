# Next diagnostic: connect classifier mechanisms to current recognition failures

**R111 completion update, 3 December 2026:** the [current-case study](../../research-annotation-clarifications-r111.md) executes the inference-correspondence and classification-component portions below under the subsequently clarified R111 reference. It retains all 11 current misses, the current duplicate pair, fixed controls and two prospectively added suppressors; nine inference-statistics graphs complete with no optimizer update. The original R102 identities and counts below describe this earlier design. Training/batch-statistics sensitivity remains a [separate prospective diagnostic](../annotation-clarifications-r111/next-diagnostic.md), not a completed mode sweep.


Prepared 2 December 2026, Asia/Hong_Kong. **Design only: no new model execution, trained candidate or ready-to-run notebook is claimed here.**

## Purpose

The R108 training-batch probes show classification competition but contain no under-target partial probe with an adverse baseline direction. They cannot establish why the current detector misses seven score-limited fronts. The next bounded study should connect actual inference candidates to the classifier mechanism before choosing another loss treatment.

Retain the R104 supplied-start final checkpoint, R102 reference, current output policy and visible-front/unknown-corner definitions. The available photographs remain development data. The stripped final EMA cannot reconstruct historical AdamW updates.

## Reuse the completed evidence first

R105 already localizes all eight supplied-model misses: seven are score-limited and one is lost to the added suppression. R106 already shows that all current reference fronts have native positives and that the assigned scores of the missed fronts are below their quality targets. Its box-only reassignment and rejected score-sharing experiment should not be repeated as new discoveries. The R108 duplicate-pair audit identifies both formal duplicate owners and explains why pairwise hard NMS retains them.

Before any new forward pass, publish a fixed identity list of these eight misses, both duplicate owners, their relevant dense anchors, and detected partial controls. Select controls by reference corner availability, box scale and classifier level under a declared deterministic rule; retain failures to find a matched control. Do not choose controls after inspecting the new derivative signs. Report the complete identity list rather than only successful examples.

## Three separate measurements

1. **Inference correspondence.** Reproduce the retained dense outputs with exactly the saved preprocessing, head, input precision and inference BatchNorm statistics. Preserve the selected anchor, eligible alternative, suppression competitor and final output fate. A model-load or preprocessing discrepancy must be resolved before interpreting derivatives. Matching a reference and matching another prediction are separate overlap relations.

2. **Classification contributions.** At the fixed state, retain the selected target's own contribution, other foreground contributions, and native-background contributions. For the background partition, use the existing 0.50 box-overlap criterion to distinguish candidates overlapping the same annotated front, candidates overlapping other annotated fronts, and remaining candidates. Declare mutually exclusive ownership and deterministic tie handling before execution. These are geometric groups, not assertions that the last group is verified physical background. Preserve assignment masks, detached quality targets, gains and the original normalization. Verify scalar and gradient reconstruction against the complete classifier objective.

3. **Normalization-mode sensitivity.** Distinguish a direction under native training BatchNorm from a direction under stored inference statistics. Fix images and checkpoint values, save and restore buffers, and retain anchor correspondence. If native assignments change with mode, report that change separately from a frozen-target comparison. PyTorch documents the different statistics in [BatchNorm2d](https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm2d.html). A mode difference would establish local sensitivity, not the cause of the historical trained error.

Any finite classifier perturbation requires an explicit step-size rule, its own budget and comparison with the first-order approximation. Ordinary gradient directions must not be called AdamW updates. A full-model feature-change experiment would be separate from this classifier-only measurement.

## How a result would change the next implementation

| Observation | Smallest justified follow-up |
| --- | --- |
| The desired alternative receives unsuitable quality or ownership despite better visible-front extent | Review that target-construction or assignment mechanism under one controlled change, keeping labels and recognition scoring fixed |
| Same-front alternative anchors dominate the opposing background contribution | Investigate a narrowly defined assignment or relative-ranking treatment; retain duplicate penalties and neighbouring fronts |
| Other foreground dominates the opposition | Review shared representation and group composition before changing background weight |
| The sign changes mainly with normalization mode | Measure the train/inference statistics discrepancy before introducing a normalization change |
| No repeatable mechanism distinguishes failures from controls | Retain the current recipe and report the negative diagnostic; do not launch a broad parameter search |

## Recognition acceptance remains a separate test

A later trained candidate must use a paired control with the same initializer, images, labels, consumed inputs where feasible, budget and output policy. Record missed fronts, duplicate extras, other unmatched outputs, complete-pair accuracy, gained/lost identities and concentration by image. Preserve changes to representative boxes and corners even when detection counts agree. A duplicate removed by losing its owning front is a trade-off, not a cost-free gain.

No outstanding robot-control or acquisition decision blocks this recognition study. Existing requirements already specify a moving camera, no new photographs, identifiable partial fronts, unknown hidden corners and downstream action checks outside this project. Remaining uncertain annotation ownership belongs in an original-pixel review with stable row identities; it must not be silently resolved from prediction agreement.

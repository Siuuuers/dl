# Proposed next study: alternate-head selection feasibility

**Completion update:** The fixed follow-up is now executed in [R142](../../research-head-selector-r142.md): R139 candidate 12 misses / 14 extras becomes 9 / 18. It recovers three fronts but adds four extras and is not adopted. Export, helper fitting and sealed DEV evaluation are complete; no notebook is pending. The original prospective R141 text follows.

Original R141 status: **proposed and unexecuted**, 30 December 2026, Asia/Hong_Kong. R141 fitted no selector, selected no admission threshold and produced no fused recognition result. This document is a bounded design for the next implementation, not a run-ready notebook or an inference default.

## Question

Can the R139 candidate's two heads provide enough information to admit useful alternate-head proposals while retaining the primary output's precision advantage?

The completed development diagnosis motivates this question: the alternate head contains all 654 primary detections and seven additional detections, including the four new primary losses. It also produces 27 extras versus 14. A reference-aware maximum matching confirms that selecting from the two already accepted output sets cannot recover more than 661 of the 666 fronts. Those development labels must never enter the actual selector's features.

This asks a different question from R133–R136, which used crop appearance to verify one head's proposals. It adds a second trained head's scores and geometric agreement. The new information may still fail to distinguish an adequately placed visible-front box from overlapping confusers.

## Smallest implementation to qualify

Keep the trained R139 candidate checkpoint, original image preprocessing, both heads, candidate floors and postprocessing fixed. Authenticate candidate model bytes against `b38ac3a99f63f8669776e00689ad5a4c24e6378b4e0bf09d0de5d67d53b5277d` before any export. Do not combine the experiment with the R140 statistics refresh, another data treatment or a second detector.

The primary accepted records are retained unchanged and in order. Consider only already accepted alternate-head outputs as possible additions. Use the existing 0.25 score cutoff and existing suppression constants. Define duplicate/conflict handling, deterministic ordering and all output limits before the first fit. Retaining primary records is not a mathematical guarantee that a greedy evaluation matcher will retain the same reference identities, so explicitly audit matching changes.

Use one small regularized linear classifier as the initial hypothesis. Potential inputs are the alternate-head score, nearby primary-head score, box agreement, relative width/height and normalized image-edge distance. Final feature equations, numerical floors, regularization, target construction and conflict handling must be fixed and source-pinned before fitting. No minimum-size rule, complete-corner requirement, hidden-extent completion or development-selected edge cutoff is justified. A logistic output is a ranking score until reliability has been assessed, not an established probability of correctness.

For example, cross-head agreement can be measured without reference labels by

\[
a(b)=\max_j s_j^{(o)}\operatorname{IoU}(b,b_j^{(o)}),
\]

where \(b\) is an alternate-head proposal and \(b_j^{(o)}\) are primary-head proposals from the same frame. This is only one prospective feature. It is not the diagnostic quantity that overlaps a proposal with a ground-truth box. A large agreement score can also occur for a shared error.

## Fit, calibration and sealing

Reuse the existing R133 whole-photograph split of the original 142 TRAIN images, rather than selecting new partitions using the changed development cases. The exact split is recorded in `docs/thesis/evidence/proposal-verifier-r133/fit/split.json`. Keep its thirty calibration photographs separate from helper fitting. Put the new `frame_0127` in fitting only, yielding 113 fit photographs and thirty calibration photographs if the recorded split verifies. All these photographs trained the detector, so the calibration is held out from the helper, not from the complete pipeline. Source-video overlap remains.

Export the two heads on those photographs with the model frozen. Reuse authenticated outputs where already available. Verify native parity against the recorded candidate before trusting a new runtime, with a numerical tolerance fixed before execution and exact discrete admission/output identities. Do not reconstruct the new model's TRAIN outputs from old R127 arrays.

Positive and negative examples should denote **proposal adequacy for one visible front**, not simply whether any cassette material appears in a crop. Keep ambiguous ownership, duplicates and partially overlapping examples explicitly categorized. Fit feature normalization and classifier parameters on fitting photographs only. Do not learn from development images, development miss identities or annotated development border coordinates.

Choose the admission rule on the thirty calibration photographs. The default acceptance gate is at least one recovered calibration front, no increase in total extras, and no lost previously detected reference identity. Report any change in corner availability or matching. Include abstention as an explicit policy. Predeclare tie-breaking among feasible thresholds and stop if none qualifies. Do not proceed through repeated new feature families on development data until one happens to look favorable.

Seal the model, features, policy and complete calibration record before one development evaluation. Evaluate all twenty images, both R116 and R111 references on shared outputs, all gains and losses, and all corner denominators. Reproduce the same decisions through an inference adapter that receives only image/model information. The immutable primary records should remain byte-identical, while every newly admitted record and any matching reassignment is retained in the audit.

An improvement from R139 candidate 12/14 is an incremental helper result. It is not automatically an improvement over historical R127 7/19 or optional R133 7/18. Report those separately and retain the joint error criterion for any broader recommendation. No automatic application promotion follows from a favorable reused-development result.

## Stopping rules and alternatives

If calibration abstains, retain the negative result and keep the simple existing pipeline. The current development oracle is then a useful statement about available information, not evidence that a cheap selector can extract it.

The next data question would be a separately reviewed treatment covering border-truncated visible fronts as well as small and zero-known-corner examples. Source-only coverage does not measure the actual augmented exposure: R139 already produces 93 zero-known and 25 shorter-side-at-most-twelve-pixel retained new-bank targets. Do not claim that regime was entirely absent. Qualify source material and visible ownership, preserve held photographs, and define the entire sampling and transform contract before a long run.

No new Colab notebook is needed for the completed R141 analysis. The helper feasibility stage needs frozen-model outputs and a small fit, not a new 200-pass detector pair. If a later detector-training contrast is justified, reuse the proven continuation framework with its runtime/source gates instead of asking the user to repeat R139.

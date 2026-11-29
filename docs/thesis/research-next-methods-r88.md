# After the first classification-gain result: a focused next diagnostic

30 November 2026, Asia/Hong_Kong.

## Decision

Retain the established model and finish the already running seed-47 pair. Seed 46 supplies a small detection improvement and a small five-pixel corner regression, with unchanged duplicate counts. It does not select a new classification gain. The useful immediate output experiment is the unchanged, previously defined corner-qualified suppression rule, evaluated separately on both returned arms. The next research measurement proposed here addresses a different question: **would restoring some native BCE pressure help the actual QFL error cases, or would it strengthen positively supervised alternatives as well?**

This note specifies that diagnostic and its decision limits. It does not implement a new training loss, run a model, launch another training experiment, or claim that the proposed mixture improves recognition. The existing [R87 scalar probe](evidence/qfl-gradient-r87/gradient-algebra.json) already establishes the relevant fixed-target algebra. What remains missing is its connection to the exact QFL development cases and their actual native owners and targets.

## 1. What seed 46 adds

The [PR163 return](https://github.com/Siuuuers/dl/pull/163), immutable commit `3a9114dd389d4296109beb7fe3c95af3f4db8b60`, executes the [R85 protocol](research-classification-gain-r85.md). Its evidence ZIP has SHA-256 `d0562da2c2b55135db5a21e72a44749d3b418f02c901ec08e5eab011325ba151`. The [R88 return audit](evidence/classification-gain-r88/) independently reproduces the saved measurements. Both arms use the same 137 training photographs, 3,784 fronts, initial state and consumed augmented inputs, with 30 epochs and 78 optimizer updates. Classification gain changes from 0.5 to 1.0; the other settings remain paired.

| Corrected r73 reference, established two-view output | Native gain 0.5 | Gain 1.0 | Candidate minus control |
| --- | ---: | ---: | ---: |
| Missed fronts | 18 | 17 | −1 |
| All extra outputs | 50 | 48 | −2 |
| Duplicate subset | 13 | 13 | 0 |
| Other extras | 37 | 35 | −2 |
| Complete pairs within 5 px | 572 / 583 | 570 / 583 | −2 |
| Complete pairs within 10 px | 583 / 583 | 583 / 583 | 0 |
| Individual known corners within 5 px | 1,196 / 1,223 | 1,194 / 1,223 | −2 |
| Individual known corners within 10 px | 1,209 / 1,223 | 1,210 / 1,223 | +1 |

The candidate recovers `new_000008/R007`, with no lost reference match. It has one known corner, whose error is about 8.01 px, so the recovered detection is not a five-pixel known-corner success. The gain does not justify claiming that all recovered front coordinates are sufficiently accurate. The thirteen duplicate outputs retain the same eleven reference-owner identities and multiplicities in this comparison. These are owner identities, not persistent prediction identities across separately trained networks.

The net loss of two five-pixel complete pairs comprises one gain and three losses. `new_000008/R004` improves from 5.2824 to 4.8713 px. `new_000008/R032`, `new_000059/R002` and `new_000059/R006` cross in the other direction, from 4.9589 to 5.0493, 4.6191 to 5.0859, and 4.7091 to 5.3248 px. Small coordinate changes near a fixed tolerance can change the count; the count alone does not prove a large geometric degradation or an underlying optimization conflict.

The returned inference cache starts above the operating confidence cutoff. It cannot reveal whether a missed front had an eligible lower-score proposal, whether a suitable proposal was removed earlier, or which historical training target caused a final prediction. Those questions require a separately recorded raw-output or assignment observation.

### The existing corner rule remains a separate comparison

The [fixed-rule replay](evidence/classification-review-r88/summary.json) applies the existing conditions: box IoU greater than 0.60, both predictions returning two accepted corners, and both corresponding corner distances at most 5 px. It preserves every matched output identity and known-corner outcome under all four references in this return.

| r73 two-view arm | Before: misses / extras / duplicates | After the existing corner rule |
| --- | ---: | ---: |
| Gain 0.5 | 18 / 50 / 13 | 18 / 44 / 11 |
| Gain 1.0 | 17 / 48 / 13 | 17 / 45 / 11 |

The different extra reductions show why both arms need the same output rule. After this rule, the candidate has one fewer miss but one more extra than its paired control. Classification gain and output restriction should therefore be reported as separate factors. The box-only comparison loses the one-known-corner front `new_000056/R014` in both arms; the complete-pair denominator would hide that loss.

## 2. Separate score pressure from the target itself

Let a fixed logit be \(z\), its predicted score \(p=\sigma(z)\), and the detached native soft target \(q\). Native BCE has derivative \(p-q\). Increasing its gain multiplies both useful and unsuitable directions. The new seed-46 result is consistent with several mechanisms and does not distinguish them.

An unwanted output can have a zero target, a positive target below its score, or a positive target above its score. A positive target can also lie above the operating cutoff even when the present score is being pushed downward. Consequently, a downward derivative is not a guarantee that minimization will reject the output. Likewise, a counted duplicate can be a legitimate positive training sample under one-to-many assignment. Evaluation ownership and training assignment answer different questions.

TOOD motivates task-aligned assignment and continuous score targets [1]. Our pinned pose implementation also includes agreement at known corners. The project uses the mean of clamped CIoU and known-only OKS when a reference has a known corner, and clamped CIoU when it has none. Subsequent alignment normalization produces \(q\); this target is not raw evaluation IoU. Missing corner slots stay unavailable and supply no invented coordinates.

These project claims are grounded in exact Ultralytics `v8.4.182` [assignment source](https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/utils/tal.py), SHA-256 `7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd`, matching the experiment's [native-source guard](../../scripts/quality_focal_r61.py). The file was fetched and its digest checked during R88 research. Current online documentation describes a later pose-assignment implementation and must not replace this pinned source when explaining the completed experiments.

## 3. One proposed comparison: QFL against a fixed BCE/QFL mixture

The original QFL paper defines continuous-target modulation and establishes its fixed-target minimum at \(p=q\) [2]. The current project has already measured the strengths and costs of an exponent-two adaptation. A normalized mixture is a small way to test the modulation mechanism while preserving that fixed target:

\[
C(p,q)=-q\log p-(1-q)\log(1-p),\qquad d=p-q,
\]

\[
L_{\mathrm{QFL}}=d^2C,
\qquad
L_{\mathrm{mix}}=\tfrac12 C+\tfrac12 d^2C.
\]

The coefficient one half is fixed here for a diagnostic, before evaluating this comparison on actual cases. It is a transparent intermediate point between the two existing objectives, not a value optimized on the development photographs or recommended by the original paper. This is a project adaptation, not a new result attributed to GFL.

Differentiating the score-dependent modulator gives

\[
g_{\mathrm{QFL}}=d\left[d^2+2p(1-p)C\right],
\qquad
g_{\mathrm{mix}}=\tfrac12d+\tfrac12g_{\mathrm{QFL}}.
\]

For a fixed zero target and \(p=0.25\), exponent-two QFL has 0.17038 times the native BCE derivative. The proposed mixture has 0.58519 times that derivative. These are algebraic values, not measured gradients from an extra-output case. As \(p\) approaches zero, the mixture retains a leading \(0.5p\) term, whereas pure exponent-two QFL behaves as \(3p^3\). The mixture does not strengthen every negative example: when the QFL derivative already exceeds BCE, averaging the two reduces that derivative.

Both objectives retain the sign of \(p-q\), with a common fixed-target minimum at \(p=q\). The mixture therefore cannot resolve an unsuitable positive target merely by rescaling its pressure. This is the reason to inspect actual ownership before another GPU run. It also avoids treating “extra output” as a synonym for “background training example.”

The native target-sum denominator, classification gain, branch context and any class weights must be identical for the within-checkpoint objective comparison. The modulator must remain differentiable. Dividing by a newly modulated target sum would introduce another intervention. The alternative expression \((d^2+\epsilon)C/(1+\epsilon)\) equals the general mixture with native-BCE weight \(\epsilon/(1+\epsilon)\); an unnormalized additive floor changes overall gain as well.

This normalization makes the coefficients sum to one; it does not equalize the total classification gradient across objectives or hold its strength relative to geometry fixed. The diagnostic must report that magnitude change instead of describing the proposed training comparison as a pure redistribution at equal task strength.

## 4. Concrete diagnostic scope

Use the exact native and QFL final checkpoints from PR157, rather than silently substitute either R85 checkpoint. The checkpoints are different experimental populations: PR157 used 142 training photographs and 3,999 fronts; R85 uses 137 and 3,784. A diagnostic on PR157 answers why its measured QFL trade-off merits, or does not merit, a subsequent method comparison.

The proposed frozen pass needs **40 original-image forwards**: two checkpoints times the same twenty development photographs. Each forward returns both native heads, giving eighty branch/image observations. It uses CPU FP32 evaluation, no augmentation and no optimizer. Reflection need not be repeated for this score diagnostic because the existing two-view method keeps the original boxes and scores. Archived averaged-corner outcomes remain descriptive case metadata; assignment must use the actual original-view predicted corners.

The exact native/QFL checkpoint hashes are respectively `15d7c97d5c58f16e40462807231c7bb01a5ee9a719225cb756493e1b41714d67` and `8760602df814f47685dde25a2e389a554f623a7280473c90d5e94a0f30fe519f`. The [R87 complete case ledger](evidence/qfl-case-audit-r87/) supplies the frozen role inventory. Freeze that inventory and its hashes before running, including every operating extra, every missed-reference selector, all six recoveries and the ten-pixel corner regression; do not select only favorable examples afterwards.

The primary assignment reference should remain r50, matching the original six-recovery analysis. A separately labeled r73 reference sensitivity calculation can reuse the same raw predictions without another model call. It recomputes assignments and targets under that reference; it does not assume that old \(q\) values survive changed labels.

For each fixed case, retain the following:

| Field | Why it changes the decision |
| --- | --- |
| Checkpoint, image, native branch and anchor index | Prevents transferring a target to a different prediction |
| Actual logit, score, foreground mask, native owner and normalized target | Distinguishes background pressure from positively supervised alternatives |
| Evaluation owner and greatest-overlap descriptive reference, stored separately | Avoids confusing scored identity with training ownership |
| Clamped CIoU, known-only OKS and combined assignment quality | Shows whether a good known corner coexists with poor box extent |
| BCE, QFL and fixed-mixture scalar derivatives with one common normalizer | Measures the proposed change at identical predictions and targets |
| Box dimensions, reference IoU, known-corner errors and acceptance | Keeps the score argument connected to the required output |
| Saved-output correspondence and numeric differences | Detects fused/unfused or clipping differences before case attribution |

Keep zero/one/two-known-corner groups, duplicates and other extras separate. Retain all empty-image anchors when describing zero-target pressure. An aggregate derivative sum can be reported, but it must not replace the case ledger or be called a shared-parameter gradient norm. The two branches receive different supervision and must not be pooled into a fictitious single assignment.

The existing R65 cache supplies useful training-foreground records for the earlier 142 photographs. It did not observe the twenty development images and does not retain every unassigned training logit. It therefore cannot supply the missing development cases or a full all-background mixture replay by itself. Reuse its supported observations without presenting summary statistics as complete raw data.

Before interpretation, reproduce the relevant original-view output identities or disclose any numerical discrepancy and changed decision. The previous saved native inference can differ from an unfused diagnostic. If an archived case cannot be linked unambiguously to a current raw anchor, retain it as unavailable instead of borrowing the nearest convenient record. Parameter and buffer hashes must remain unchanged throughout. These checks establish a sound diagnostic, not a second recognition trial.

### What would make this diagnostic informative?

If the extra outputs are predominantly zero- or low-target cases with sharply weakened QFL downward pressure, the mixture has a specific local rationale worth testing. Report whether that change is accompanied by greater upward pressure on positively assigned extras and whether the six useful recoveries receive reduced or increased pressure. A favorable balance would justify designing one new matched training comparison; it would not establish an accuracy gain.

If duplicate outputs instead retain above-cutoff positive targets, the mixture preserves those target optima. The evidence would direct attention toward assignment and representation, not support claiming that a loss floor solves duplication. No assignment-top-k intervention is selected here: reducing positives can also remove useful supervision from partial fronts. The diagnostic has succeeded even when it prevents an unnecessary training run.

Development targets reconstructed now are diagnostic labels, not the historical signals that trained either network. This scope cannot prove why a model learned its final outputs. Any later training comparison must keep the current dataset, initializer, budgets, inference and reference fixed, use a fresh matched control, and assess misses, all extras, duplicates, complete pairs and individual known corners together.

## 5. Why larger changes are not first in the queue

The architecture already has one-to-many and one-to-one heads. The [completed R75 comparison](evidence/current-heads-r75/results.md) reduces extras by 33 with one-to-one inference, but loses four net partial-front matches and one ten-pixel pair. The [two branch-weight pairs](branch-schedule-results-r77.md) repeat a duplicate reduction but reverse the recall and five-pixel effects across seeds. YOLOv10 explains how dual assignments combine richer training supervision with one-to-one prediction [3]; that principle does not erase this project's observed trade-offs. Repeating these options as unexplored remedies would add no new diagnosis.

A conditional additional question arises if seed 47 repeats a detection gain with precise-corner loss: do classification and corner learning conflict in shared parameters? PCGrad defines conflict using negative gradient inner products and studies interacting optimization conditions [4]. Aggregate count changes and sums of logit derivatives do not measure that conflict. A bounded measurement would use prespecified training batches, the actual classification and geometry losses, shared-backbone parameter norms and cosine similarities, with native weights and assignments recorded. The one-to-one head receives detached shared features here, so it cannot be treated as another direct backbone gradient. Such a measurement could motivate a later optimizer comparison; PCGrad training is not selected now.

Ordered frames remain useful future input, but the existing photographs are not a verified temporal sequence. Neither reflection averaging nor repeated evaluation creates temporal evidence. A tracker can preserve a recurring false positive as well as a real cassette, so temporal consistency needs sequence identities and measured association quality before it becomes a duplicate remedy.

## References

[1] C. Feng, Y. Zhong, Y. Gao, M. R. Scott, and W. Huang, “TOOD: Task-Aligned One-Stage Object Detection,” in *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 2021, pp. 3510–3519. [Primary paper](https://openaccess.thecvf.com/content/ICCV2021/html/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.html). Used for the distinction between assignment and continuous score learning; it does not prescribe our proposed mixture.

[2] X. Li et al., “Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection,” in *Advances in Neural Information Processing Systems*, vol. 33, 2020. [Primary paper](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf), Eq. (2) and Table 1(c). Used for continuous-target QFL and its fixed-target optimum. The original exponent comparison used ATSS/ResNet-50 on COCO; it does not choose a cassette-specific coefficient or verify the project adaptation.

[3] A. Wang et al., “YOLOv10: Real-Time End-to-End Object Detection,” in *Advances in Neural Information Processing Systems*, vol. 37, 2024. [Primary paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/c34ddd05eb089991f06f3c5dc36836e0-Paper-Conference.pdf), Section 3.1. Used for dual-assignment motivation; the actual Pose26 implementation and cassette outcomes are established separately by pinned code and project experiments.

[4] T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, and C. Finn, “Gradient Surgery for Multi-Task Learning,” in *Advances in Neural Information Processing Systems*, vol. 33, 2020. [Primary paper](https://proceedings.neurips.cc/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf), Sections 2–3. Used to define a possible shared-parameter measurement. It supplies neither evidence of conflict in these cassette models nor a guarantee of improved joint detection and corner accuracy.

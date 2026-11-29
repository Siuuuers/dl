# QFL: existing output rules and matched native controls

This review consolidates completed experiments. It does not introduce another
threshold, combine rules, run a model, train, change labels or promote a default.
The [replay](replay.py) reproduces **64 existing matrix rows, comprising 44 distinct
arm/reference/rule rows**, and checks changed-reference identities against the
original R66, R68 and R69 ledgers. The seven inspected PR157 archive members are
verified against the archive's pinned SHA-256. See [summary.json](summary.json)
for input hashes and the loss-source audit.

## 1. Same output rule, matched training control

The table uses the reviewed **r50 reference: 654 fronts and 583 complete corner
pairs**. Counts in each detection cell are **misses / extras / duplicate subset**.
Duplicates are already included in extras. Each condition starts from its own
arm's completed two-view output. The union is the separately completed R68 rule.

| Existing output rule | Native control | QFL | QFL recoveries from its original six retained |
| --- | ---: | ---: | ---: |
| Unchanged two-view output | 18 / 49 / 4 | 12 / 83 / 17 | 6/6 |
| Require existing mutual reflected-view box support | 22 / 25 / 2 | 16 / 46 / 5 | 5/6 |
| Additional hard suppression at IoU > 0.60 | 22 / 35 / 0 | 14 / 58 / 4 | 6/6 |
| Additional hard suppression at IoU > 0.50 | 23 / 26 / 0 | 16 / 42 / 0 | 4/6 |
| Suppression at IoU > 0.60, qualified by both accepted corners within 5 px | 18 / 45 / 4 | 12 / 77 / 16 | 6/6 |
| Add unpaired reflected outputs, then existing IoU > 0.70 suppression | 12 / 61 / 9 | 8 / 116 / 33 | 6/6 |

Under **every identical rule**, QFL retains fewer misses and more extras than
its native control. A comparison between QFL plus a rule and unchanged native
outputs evaluates a full recipe; it does not isolate the QFL training change.
For example, QFL plus 0.50 suppression has 16/42/0 versus unchanged native
18/49/4, but native plus that same suppression has 23/26/0. These are different
coverage/extra-output tradeoffs, not one universally superior setting.

All six native rows retain **568/583 within 5 px and 583/583 within 10 px**. All
six QFL rows retain **570/583 and 582/583**. The identical aggregate corner
counts do not establish preservation of partial-front detection or of every
known individual corner. [Full matrix](matrix.csv) ·
[Changes between arms under each identical rule](paired-native-qfl-changes.json).

## 2. Exactly which recovered or previously detected fronts are lost

The six r50 detections recovered by unchanged QFL relative to its paired native
control are:

| Reference ID | Known reference corners |
| --- | ---: |
| `new_000008/R001` | 1 |
| `new_000010/R014` | 0 |
| `new_000010/R030` | 1 |
| `new_000010/R032` | 0 |
| `new_000011/R059` | 1 |
| `new_000089/R043` | 1 |

The following IDs are all qualified by **r50**. Original r50 row IDs must not be
silently substituted for row IDs from another annotation version.

| QFL rule | Detections lost relative to unchanged QFL | Intersection with the six recoveries |
| --- | --- | --- |
| Mutual view support | `new_000011/R059`, `new_000056/R014`, `new_000056/R016`, `new_000087/R048` | `new_000011/R059` |
| Additional IoU > 0.60 | `new_000010/R031`, `new_000089/R042` | None |
| Additional IoU > 0.50 | `new_000010/R030`, `new_000010/R031`, `new_000089/R042`, `new_000089/R043` | `new_000010/R030`, `new_000089/R043` |
| Corner-qualified IoU > 0.60 | None | None |
| Unpaired reflected union | None | None |

The union adds four further QFL detections: `new_000008/R033`,
`new_000008/R034`, `new_000010/R033` and `new_000011/R056`. It increases extras
by 33 and duplicates by 16. The last recovered front has a known left corner,
but its returned score is below the 0.50 corner-acceptance threshold. Recovering
a box is therefore not the same as recovering an accepted corner.

The matched native union recovers six fronts, three of which belong to QFL's
original six: `new_000010/R014`, `new_000010/R032` and `new_000089/R043`.
Consequently, with the union applied to both arms, QFL's detection advantage is
four fronts, rather than the original six. All case identities and changes are
in the [within-arm ledger](rule-target-changes.json) and
[between-arm ledger](paired-native-qfl-changes.json).

## 3. Hidden costs of rematching and incomplete corners

QFL's 0.60 and 0.50 suppression both remove the original match for
`r50/new_000056/R014`. The scorer assigns a different surviving output, so the
front remains detected. Its known left-corner error worsens from
**2.4345127614 px to 15.2629210504 px**, crossing both reporting tolerances.
The original completed-output identity changes from `O021` to `O024` in that
image. The R66 ledger uses `P021` and `P024` for the same original indices.
These are completed-list ordinal labels. An archived `primary_prediction_id`
is a separate field and can differ after filtering or suppression; it must not
be inferred from an `O` or R66 `P` label.

Both rules also rematch `r50/new_000087/R048` from `O057` to `O060`.
Its known-corner error changes from **0.6152922926 px to 1.5343757579 px**,
remaining within both tolerances. Neither front is in the 583-complete-pair
denominator. This explains why unchanged complete-pair scores can conceal a
material known-corner deterioration. [Detailed replay](rule-target-changes.json).

Across all **1,220 known reference corners**, including partial fronts:

| Existing output rule | Native corners within 5 / 10 px | QFL corners within 5 / 10 px |
| --- | ---: | ---: |
| Unchanged | 1189 / 1206 | 1194 / 1208 |
| Mutual view support | 1186 / 1203 | 1191 / 1205 |
| Additional IoU > 0.60 | 1186 / 1203 | 1192 / 1206 |
| Additional IoU > 0.50 | 1185 / 1202 | 1190 / 1204 |
| Corner-qualified IoU > 0.60 | 1189 / 1206 | 1194 / 1208 |
| Unpaired reflected union | 1192 / 1209 | 1195 / 1210 |

The corner-qualified rule removes **six QFL outputs: one baseline duplicate
and five other extras**. It leaves all r50/r67 matches, matched-output identities
and known-corner outcomes unchanged. The corresponding native rule removes
four other extras and no duplicates.

Bare 0.60 QFL suppression removes 27 outputs: four baseline matches, eleven
baseline duplicates and twelve other extras. Two removed matches are replaced
by surviving outputs, producing two net lost detections. Its duplicate total
falls by thirteen rather than eleven because rematching changes the categories
of surviving outputs. The [removal summary](summary.json) distinguishes removed
output identities from final evaluation category totals.

Preservation is **reference-specific**. Under each older supplied664/frozen666
reference, the corner-qualified rule loses `new_000009/R052`, a one-known-corner
target, in both native and QFL arms. QFL's supplied counts change from
44/105/19 to 45/100/16; frozen counts change from 32/91/19 to 33/86/16.
Under r67, QFL's unchanged/corner-qualified rows are 15/82/17 and 15/76/16.
The references are sensitivity analyses of the same photographs, not
independent tests. [All-reference matrix](matrix.csv).

The later [R73 boundary alternatives](../boundary-context-r73/case-replay/matrix.csv)
re-score the archived QFL outputs and R69 rules; they are not new output rules.
Other later experiments use different checkpoints: [R71 crops](../crop-context-r71/protocol.json)
use the PR158 reviewed-label model, [R72 crop confirmation](../targeted-crop-r72/protocol.json)
uses the two PR158 label-comparison models, and [R82 corner-rule transfer](../current-corner-rule-r82/protocol.json)
uses the four R76/R77 branch-schedule models. Their results must not be presented
as measured QFL crop or later-checkpoint transfer results.

## 4. What original/reflected association does

The original and reflected pools are independently filtered at confidence
strictly above 0.25 and receive the existing postclip suppression. Same-class
mutual-best predicted-box partners with IoU at least 0.50 are associated.
Coordinates are averaged only when both records have two accepted corners.
The original boxes, box scores and corner scores remain unchanged. This step
does not add reflected boxes or require every original box to have a partner.

| Arm | Original completed outputs | Averaged | No mutual box partner | Original pair unavailable | Reflected pair unavailable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native control | 685 | 647 | 28 | 5 | 5 |
| QFL | 725 | 668 | 41 | 9 | 7 |

The support gate keeps all existing box links, including links whose corners
cannot be averaged. The union only adds reflected records unused by any such
box link. “Corner pair unavailable” does **not** mean “unpaired box.” The
[R68 QFL counterexample](../partial-detection-r68/paired-counterexample.json)
records an eligible reflected box that is already paired and is therefore not
added; its stronger original partner would also suppress it in a full union.

Original-view complete-pair scores are 567/583 at 5 px and 582/583 at 10 px
for both arms. Averaging changes native scores to 568/583 and 583/583, and QFL
to 570/583 and 582/583. It changes no detection count. Within QFL, averaging
gains six and loses three five-pixel targets; within native, it gains five and
loses four. The detailed IDs are retained in [summary.json](summary.json).
Aggregate improvement does not imply every averaged corner improves.

## 5. Exact loss, derivative and normalization

The completed candidate replaces each native classification BCE term by

\[
B(z,y)\,(p-y)^2,\qquad p=\sigma(z).
\]

The native detached soft target is \(y\). With \(e=p-y\), the exact derivative
before the native scaling factors is

\[
\frac{\partial}{\partial z}\left[e^2 B(z,y)\right]
=e^3+2e\,p(1-p)B(z,y).
\]

The second term exists because the modulator is differentiable. A detached
modulator would leave only \(e^3\) and would implement a different method.
The source guard explicitly detects that mistake. The actual branch gradient
then multiplies by

\[
\frac{w_b\,N\,g_{\mathrm{cls}}\,w_c}
{\max\left(\sum_j y_j,1\right)}.
\]

Here \(w_b\) is the native branch weight, \(N\) the actual batch size,
\(g_{\mathrm{cls}}=0.5\) in both completed arms, and \(w_c\) the native class
weight when present. The denominator sums the **original unweighted target
scores**; it does not sum QFL-modulated targets or losses. Foreground and
background terms in both native branches are modulated. The original branch
schedule, class-weight path and nonclassification losses are retained.
The recorded guard and current source bytes match the executed archive.
[Loss source](../../../../scripts/quality_focal_r61.py) ·
[Derivative and native-normalization guard](../../../../scripts/check_quality_focal_r61.py).

For fixed logits and detached targets, the QFL derivative has the same sign
as the BCE derivative. Its magnitude is **not** simply BCE's gradient times
\(e^2\). For nonzero \(e\), their ratio is
\(e^2+2p(1-p)B\). For example, a synthetic negative with \(y=0,p=0.9\)
has ratio approximately **1.2245**, even though its loss multiplier is 0.81.
For an easy negative with small \(p\), QFL's gradient is approximately
\(3p^3\), versus native BCE's \(p\). These are mathematical properties, not
measurements proving why the trained candidate produced its extras.

The inspected completed QFL source has **no additive BCE term and no residual
floor**: beta 0 returns the native BCE tensor; beta 2 uses pure modulation.
A repository search of training scripts and experiment notes found no completed
additive/floor-QFL trial. This is separate from the pending R85 comparison,
which changes the native classification gain rather than implementing QFL.

For a future hypothesis, an additive form \(B+\lambda e^2B\) or a mixture
\([\alpha+(1-\alpha)e^2]B\), \(0<\alpha<1\), would preserve a BCE component.
The mixture's derivative is \(\alpha e+(1-\alpha)\partial(e^2B)/\partial z\).
Those forms require a newly declared controlled training experiment. They
change emphasis and effective scale; the existing evidence does not establish
which coefficient improves this detector. No such implementation or run is
added by this review.

## 6. Necessary global-score boundary on the unchanged QFL cache

The [score-separation diagnostic](score-separation.json) separately protects
all **642 baseline matched r50 reference IDs** and the **six QFL recoveries**.
Both sets have the same limiting confidence:
**0.26294946670532227**, belonging to `r50/new_000011/R059`.
Its completed-output index is **65** (zero based), ordinal **66** (R68 `O066`,
R66 `P066`), while its **archived `primary_prediction_id` is 67**.

Every cached output eligible for every protected reference was enumerated.
The limiting reference has exactly **one** eligible output, with box IoU
**0.7435006862**. No alternative retained output can replace it at or above
that boundary. Exact greedy replay immediately below the boundary preserves
every original match and its prediction identity.

| Evaluated strict confidence filter | Outputs | Misses | Extras | Duplicates | Complete pairs within 5 / 10 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| `confidence > 0.25` | 725 | 12 | 83 | 17 | 570 / 582 |
| `confidence > 0.2629494667053222` | 719 | 12 | 77 | 14 | 570 / 582 |

Only these two conditions were evaluated. The second value is the float64
predecessor of the exact limiting confidence. It removes **six extras: three
duplicates and three other extras**, while retaining all matched-reference and
known-corner outcomes. At the exact limiting confidence, the strict comparison
necessarily excludes the recovered `R059` case; that first loss follows from
its sole cached support, without evaluating another threshold grid.

Mathematically the admissible thresholds have an **excluded upper endpoint**,
not a largest real value. The JSON also records the float32 predecessor:
casting the float64 predecessor back to float32 would round to the excluded
endpoint. This is a necessary separability bound, **not a proposed operating
threshold**. It applies to the unchanged completed cache after existing NMS;
it cannot recover suppressed hypotheses or establish what would happen when
combined with other output rules. Reproduce with
`python -B docs/thesis/evidence/qfl-output-review-r87/score_separation.py`.

## Reproduction and limits

```bash
python -B docs/thesis/evidence/qfl-output-review-r87/replay.py \
  --qfl-raw /path/to/qfl_case_audit_r87/raw
```

The verified `baomai-quality-focal-r61-results.zip` must be in the parent of
`raw`. Its expected SHA-256 is
`cf7b7b71349b9412bd5272001f5071afcf8d3b356423deb6c233cb1e6c326c4a`.
The script uses the saved outputs and existing scorer. It performs no
acquisition, image loading, checkpoint loading, inference, optimization or
threshold search. It audits the archived derivative guard; it does not rerun
that guard or claim a fresh training result.

An evaluation extra does not by itself establish a physical negative. The
fixed rules were tested on reused development images. None of these counts
establishes new-capture performance, instance identity from geometry alone, or
the causal training mechanism behind the QFL tradeoff.

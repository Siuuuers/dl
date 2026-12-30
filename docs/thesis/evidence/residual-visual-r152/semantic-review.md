# R152 semantic review and retained uncertainty

## What the pixels support

The full selected review comprises 121 zero-overlap extra records and
19 reference identities lost by the orientation candidate. Across the
extra records, the primary reviewers judged **119 selected regions to
contain non-front material** and retained **two unresolved selected
regions**, both in the candidate cohort. They found no definite
identifiable-front omission candidate. Every lost reference identity is
supported as a visible cassette front.

The non-front observations include room and desk surfaces, keyboard and
computer hardware, bottle or paper material, broad rack-support structures,
perforated rack edges and gripper material. One selected region contains a
perforated cassette top/back surface rather than the target front face.
This distinction matters: a detector output on an actual cassette can still
be wrong for this particular visible-front task. These descriptions summarize
the saved pixel observations; they are not new semantic classes or released
training labels.

The arm totals are 39/39 reference extras judged non-front and 80/82
candidate extras judged non-front, with the remaining two candidate regions
unresolved. This supports a visible-material failure diagnosis for the
selected zero-overlap extras. It does not prove why the orientation treatment
changed the detector, establish that more data alone would fix it, or exclude
annotation problems elsewhere. The exact accounting is in
[results.json](results.json).

## Two unresolved selected image regions

The uncertainty is retained in two separately selected regions from two
photographs. Neither receives a new label, negative label or changed score.

| Observed situation | Primary judgment | Second inspection | Retained disposition |
|---|---|---|---|
| Small gray patch in a gripper aperture, with dark rack bars and an opening | Ownership not securely established | Rack/background and gripper material; no identifiable front in the region | Unresolved; the disagreement is preserved |
| Bright cassette-like rim clipped by the top image boundary | A separate visible-front owner is not established | The strip remains ambiguous after the full original context is revisited | Unresolved; no omitted front is confirmed |

The gripper-aperture case demonstrates why the secondary inspection is
useful without becoming a vote that erases uncertainty. The initial reviewer
could not securely assign ownership; the second reviewer found rack and
background structure. Both observations remain available in the private
ledger. The reported total keeps the conservative unresolved disposition.

For the clipped rim, the image boundary removes information that would help
separate a distinct front from another surface or rim of an adjacent cassette.
The review does not extrapolate geometry above the image, infer a cassette
from stack spacing, or assign an unseen corner. This is an unresolved
ownership question, not a definite omitted annotation.

One review-independence qualification applies to that clipped-rim case.
The second reviewer's raw observation and first paired-overlay inspection
preceded a message reporting the first reviewer's uncertainty. The message
arrived before the final full-source revisit and saved category. Completely
independent final categorization is therefore not claimed for that case.

## The lost identities remain targets

The primary judgments for the 19 lost references comprise 12 supported
identifiable fronts and seven visible fronts whose exact reference
boundaries remain uncertain. The latter category preserves support for the
object identity. It is not an unsupported-reference category.

Several difficult fronts are shaded, partly behind a gripper or thumb, or
represented by small visible fragments. The target definition concerns an
identifiable visible cassette front. It does not require two locatable
lower corners. Known corner coordinates and unavailable corner states have
separate meanings; an unavailable endpoint cannot be turned into a reason
to remove the front. The current [annotation policy](../../../annotation-policy.md)
and [target definition](../../../annotation-definition.md) establish those
distinctions.

Disconnected visible pieces can belong to one front. Their enclosing
axis-aligned box can include intervening gripper pixels without changing
the object's ownership. Conversely, a pale or dark patch in an aperture
does not become a front merely because a prediction overlaps it. Ownership
must be supported by the actual image context.

Seven lost-reference cases received a second assistant inspection. In two,
the initial reviewer retained a boundary-uncertain category while the second
used the supported-front category and still acknowledged occlusion or blur.
The reported result keeps the original boundary-uncertain judgments. Both
reviewers support the front identity; precise extent is not certified by
their categorical difference. No lower corner was created, relocated or
made known during this review. Five pixels remains a diagnostic reporting
level, not a new operational tolerance or annotation acceptance rule.

## Historical authority is specific

The private historical-policy index binds all 26 source contexts and the
same label hashes used in the review. Its 15 topic notes distinguish project
policy, explicit user adjudication, assistant inference and superseded
pending status. The historical lookup is recorded separately from the
pixel observations and does not silently rewrite them.

The following distinctions control its use:

- A user decision about a displayed box or named field applies to that
  specific decision. It does not certify every row or every unboxed region
  in the photograph.
- An unchanged label file establishes byte preservation. It does not, by
  itself, establish semantic completeness or user review of every field.
- Some historical blanket holds were later resolved. Their older pending
  wording is not treated as a newly opened issue.
- A prior assistant inference about an upper fixture remains an assistant
  inference. It is not upgraded to a user-confirmed material ruling.
- Prior approval of an occluded front supports its established identity;
  a current note about visible-boundary uncertainty does not authorize
  deleting that front or undoing an approved annotation.

The source containing the clipped-rim uncertainty has a specific earlier
user decision restoring an original reference-box field. That decision is
honored. It does not settle ownership of every unmatched strip elsewhere
in the photograph. The two-region unresolved count therefore neither
overturns an approved row nor relies on a claim that an entire source file
was semantically certified.

## What this review can and cannot establish

The primary assignments were disjoint: 72 records for one assistant and
68 for the other. Ten selected cases received cross-review, including
three extras and seven lost references. This is additional assistant
inspection, not independent human annotation or an inter-annotator
agreement study. The selected cases were already known detector outcomes,
and reference overlays can influence interpretation even when raw context
is inspected first.

The category wording also exposed a small rubric ambiguity. One reviewer
used “nearby front” for a separate front anywhere in the crop; the other
used it only for direct adjacency. The original counts are retained, while
the substantive arm comparison combines both non-front subcategories.
This keeps the conclusion dependent on the selected material rather than
on inconsistent uses of proximity language.

The 140 records come from 26 photographs, and more than one output can
revisit the same scene material. They are not 140 independent regions or
recordings. Review selection includes only the zero-overlap extras and
lost identities declared in the protocol. It cannot estimate the frequency
of annotation errors among all 910 supplied references, certify label
completeness, or rule out errors in other geometric categories.

Northcutt, Athalye and Mueller distinguish algorithmically flagged possible
label errors from errors validated through further annotation, and show
that evaluation-label problems can affect benchmark interpretation. Their
study concerns classification datasets, so its reported prevalence does
not transfer to cassette detection. The applicable lesson here is to
separate a review candidate from an established correction and to retain
uncertainty rather than relabel cases to improve a model's result.
[Primary source: NeurIPS Datasets and Benchmarks 2021](https://arxiv.org/abs/2103.14749).

## Consequence for the next hypothesis

The review supports investigating the candidate's increased responses to
non-front material while preserving the 19 lost fronts as a real measured
regression under the current target definition. It does not support
discarding difficult partial fronts or explaining the entire extra increase
as missing labels.

The next numerical question can be investigated from the already saved
arrays: whether a common scalar confidence cutoff offers a useful measured
trade-off across all photographs and the declared subgroups. R153 addresses
that separate question. A threshold frontier is reference-aware exploratory
evidence; it is not probability calibration or an independently validated
operating point. The official
[scikit-learn threshold guide](https://scikit-learn.org/stable/modules/classification_threshold.html)
separates score learning from decision-threshold selection and warns against
tuning on the same data used for fitting. Its binary-classification examples
do not prove the detection pipeline's score-prefix property; R153 checks
that property against this project's actual suppression and matcher.

No additional application output group follows from this review. Its
uncertainty records are internal research evidence, and all inference
settings remain unchanged. Any later use of these source regions as
supervision would require an explicit data-role and annotation protocol.
R152 releases no such supervision, changes no original evaluation label,
and requires no new notebook or user adjudication to finish the analysis.

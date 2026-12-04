# Independent R119 retained-output review

The review passed with **zero mismatches**. It independently reconstructed all
1,253 candidate decisions, all 33,589 retained source-point records with both
hypotheses, and every output and reference record in the three conditions.
The review executed no new LK calls, feature extraction, registration fitting,
model loads or model forwards.

| Condition | Final predictions | Misses | Duplicate extras | Other extras |
| --- | ---: | ---: | ---: | ---: |
| Baseline, strict score >0.25 | 671 | 10 | 0 | 15 |
| Positive-area control, strict score >0.10 | 794 | 4 | 7 | 125 |
| Local-support admission | 679 | 10 | 2 | 21 |

The local rule admitted 46 weak candidates. Stable score-based suppression
removed 38: 35 were suppressed by high-confidence candidates and three by weak
candidates. The eight final additions were two duplicate extras and six other
extras. No reference was recovered or lost, and all original matched anchors
and extra identities remained unchanged. These results do not support adopting
this local gate as a detector improvement.

## What was checked

The frozen reviewer is `scripts/review_local_support_r119.py`; an identical copy
is retained in this directory. It imports neither the producer nor any previous
project evaluator. It checks the producer's immutable file inventory, all 20
original PNG hashes, the 32 directed registration records, reference label
hashes, phase timestamps and support seal.

For every retained point, it reconstructs the declared initial coordinates,
attempted/unattempted status coverage, forward/backward distance, guarded
footprints, patch variances, NCC and acceptance. It reconstructs hypothesis
disagreement, ambiguity exclusions, selected coordinates, every proposed
previous owner, separation witnesses, unique-owner decisions and admission.
Source points are checked for integer centers, uniqueness, count and guarded
current-box containment. Empty and failed cases remain represented.

An independently written scalar suppression and reference scorer then compares
all 60 condition/image sets and 1,998 reference-case records, including complete
prediction geometry, scores, keypoints, native and final anchor identities,
suppression ownership, greedy matches, extra identities/subtypes, endpoint
availability/errors and pair metrics. Output geometry, scores, keypoints,
anchors, suppression, reference scores and case records matched exactly.
All 583 complete reference pairs remained available in each condition, with
570 within five pixels and all 583 within ten pixels.

The comparison covered 944,984 numeric values and 515,137 other exact values,
including 301,007 paired missing-value comparisons. The maximum NCC difference
between scalar summation and the producer was `5.551115123125783e-16`;
forward/backward distance and hypothesis-distance differences were at most
`1.1368683772161603e-13`; patch-variance differences were at most
`1.8189894035458565e-12`. All Boolean decisions matched. The source freeze
declared numeric absolute/relative tolerances of `1e-12`, a patch-variance
absolute tolerance of `1e-8`, and at most one float32 step for independently
evaluated affine initializations. Initializations in fact matched exactly.

The saved same-image execution control was also reviewed without rerunning it:
all 1,223 unique retained points passed both statuses, with zero displacement,
zero FB error and NCC exactly one. Source branches and retained statuses imply
1,960 forward and 1,912 reverse support calls, plus one call in each direction
for that execution control. These are **reconstructed call counts**, not
runtime instrumentation.

## Named ranking cases

Image 58's A9687 and A9527 had eight and eleven retained current features,
respectively. Neither initialization produced an accepted point for either
candidate. Both were therefore rejected by the local gate. In the broad
positive-area control, A9527 still suppresses A9687 at mutual IoU
`0.7765736521833453`; R020 remains missed.

Image 8's A239 and A14759 each had two accepted zero-initialization points and
no accepted affine points. Neither acquired a qualifying previous owner.
Both already pass the high cutoff and remain admitted, so A14759 still
suppresses A239 at IoU `0.7914185998778343`. The weaker A238 had one accepted
point and no qualifying owner. R001 remains missed. All these traces preserve
`physical_identity: null`; numerical correspondence is not verified cassette
identity.

## Freeze, execution and reproduction

The source was frozen before the reviewer's first access to the R119 retained
arrays or numerical outcomes. The producer had already completed its own
prospectively frozen run. A collaborator sent its numerical summary after this
review-source freeze and before review execution; no reviewer code, parameters
or tolerances changed in response. This is an independent implementation check,
not a claim that all reviewers remained blind throughout execution.

An initial freeze command using the default Python stopped at `import cv2`
because that interpreter lacked OpenCV. It wrote no freeze, read no retained
outcomes and performed no numerical review. The successful freeze and single
numerical review used
`/workspace/scratch/f0caf40aa0bb/pr101/env/bin/python`, the producer's existing
Python/OpenCV environment. There was no numerical retry or source amendment.

From the repository root, reproduce into a new output directory:

```bash
R119_PYTHON=/workspace/scratch/f0caf40aa0bb/pr101/env/bin/python
R119_IMAGES=/workspace/scratch/2f546f6364db/recovered-r113/images/val
R119_REVIEW=/tmp/r119-independent-review

"$R119_PYTHON" -B scripts/review_local_support_r119.py \
  --main docs/thesis/evidence/local-support-r119 \
  --candidates docs/thesis/evidence/local-support-r119/inputs/candidates.json.gz \
  --images "$R119_IMAGES" --output "$R119_REVIEW" --freeze

"$R119_PYTHON" -B scripts/review_local_support_r119.py \
  --main docs/thesis/evidence/local-support-r119 \
  --candidates docs/thesis/evidence/local-support-r119/inputs/candidates.json.gz \
  --images "$R119_IMAGES" --output "$R119_REVIEW" --run
```

The reviewer preserves existing outputs. Restore the original PNGs as described
in the R118 recovery note if using another workspace; do not substitute
converted JPEGs. The command imports guards that prohibit flow, feature and
model APIs and existing project scoring/support modules.

| Artifact | SHA256 |
| --- | --- |
| Review source | `94fa4e4ad3a7d29447ff3974f1b66d376055ae95e3586b97696397c7ecbcd6de` |
| Source freeze | `3036e2899a82b3b35aaba0f5ab8f813cffbc79c65cd86cef56bd95ffea456837` |
| Main protocol | `d66e0a968ca5ab6de9fafd4d722ea7613fff908b6abcd3b933db6191ffcdfbf3` |
| Verification receipt | `1a98f0ef7ee8259337553af755d588442382f436f536bd289d241b171c6193f4` |

`verification-receipt.json` records the comparison scope, maxima, hashes and
zero-mismatch result. `independent-support-records.json.gz` and
`independent-outcomes.json.gz` preserve the reconstruction. The summary and
named traces provide smaller entry points. This README was written after the
receipt to explain the already-frozen review; it changes no scientific output.

## Limits

PIL decoding, OpenCV grayscale conversion and the float32 bilinear 9×9 sampler
are shared numerical primitives. Correlation arithmetic and all decisions are
separate scalar implementations. Raw LK solutions are authenticated and
internally checked, not independently re-solved; feature detection is not
rerun. Endpoint guards do not certify every internal LK iteration or a single
physical surface. Numeric adjacency does not establish recording identity or
frame interval. This development-set result does not establish a general limit
of temporal methods.

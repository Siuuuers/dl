# Independent source review before inspecting R119 outcomes

This note records the reviewer's source assessment before loading the R119
retained LK arrays, support decisions or score outcomes. The producer had
already completed its prospectively frozen execution when this note was saved.
R118 cutoff results, the input cohort and the named-pair ORB audit were known.

The reviewed producer is `scripts/run_local_support_r119.py`, bound by protocol
SHA256 `d66e0a968ca5ab6de9fafd4d722ea7613fff908b6abcd3b933db6191ffcdfbf3`.
No blocking source issue was identified.

## Coverage and phase separation

The producer retains every one of the 1,253 native lower-cutoff candidates,
including degenerate boxes, unavailable earlier frames and empty feature sets.
Each candidate supplies a contiguous offset and length into the shared point
axis. Both initialization hypotheses retain forward and reverse initial
coordinates, returned coordinates, status values, defined solver errors and
derived acceptance statistics. Failed and unattempted points remain present.
Owner candidates include local point indices and the separation witness, so the
unique-owner rule can be reconstructed without rerunning a tracker.

The support records and arrays are saved and hashed before the reference
scorer is imported. Reference file bytes are checked earlier for integrity; this
is distinct from parsing their boxes or using them to select support. The seal
and phase timestamps can be checked, while the actual absence of an external
side channel rests on the reviewed source and process record.

## Scope of the geometric guard

Selected current points have their floor/ceil envelope at center ±6 pixels
inside the current proposal and image. An accepted owner also requires the
mapped envelope inside the previous proposal. The source, forward endpoint and
returned backward endpoint are checked against their images. These are endpoint
and sampled-patch checks. They do not inspect every internal LK iteration, and a
rectangle can contain an occluder, reflection or multiple surfaces. No physical
cassette identity follows from these tests.

## Policy and numerical review

The rule selectively admits weak current candidates and preserves all existing
high-confidence candidates, scores and ranking. Consequently it cannot repair
the already-high A239 versus A14759 suppression on image 8. The image 58 pair
could be distinguished only if the support decision differs between its two
weak candidates; the rule contains no learned or reference-derived ranking
adjustment.

The independent reviewer will block LK, feature extraction, transform fitting,
model imports, the producer module and all existing project evaluators. It will
reuse RGB decoding, grayscale conversion and the float32 bilinear patch sampler
as numerical primitives, then reconstruct correlation, footprint checks,
selection, owners, admission, suppression and reference scoring in separate
scalar code. Raw tracker outputs will be authenticated and checked, not
independently solved. Any reconstructed tracker-call count will be explicitly
described as source-derived, rather than runtime instrumentation.

The review source will be frozen before its first numerical review. It will
preserve mismatches and compare all three complete output conditions, including
anchors, suppression ownership, match identities, extras and corner records.

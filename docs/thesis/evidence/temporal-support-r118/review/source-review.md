# Independent source and numerical review

The reviewed production source is `scripts/analyze_temporal_candidates_r118.py`, SHA-256 `8cfe3835d9853b24d0dbba44901693b16085e6dbff36046c4ff805ba72aaf369`. Its completed protocol has SHA-256 `e1ba187ed6188ad45e3a244f56d174bf8500c4eac70d547d40f07b1b27a2273b`. This review found no blocking scientific or numerical issue within the declared two-cutoff, saved-output scope.

## Scientific implementation

Both conditions use the same candidate checkpoint outputs, native top-300 anchor identities and order, original float32 inverse mapping, R116 references and matching rules. The lower cutoff is the only inference setting varied. The production suppressor is class-agnostic, which is equivalent to the independently implemented same-class suppressor for this verified single-class dataset; this equivalence should not be generalized to a future multiclass application.

The source retains zero-area mapped boxes and includes them in the invalid-output and other-extra counts. Consequently the reproduced lower-cutoff result is **4 misses, 7 duplicate extras and 131 other extras**, including six invalid outputs. The prior conversational figure of 125 other extras is kept as prior knowledge. Its gap equals those six invalid outputs, but the missing earlier source prevents establishing how that earlier code performed its accounting. No zero-area removal policy was adopted here.

The primary reconstruction verifies original saved native records and identities, then checks the amended-reference outcome records against the published R116 baseline. The source preserves high-score retained outputs, checks that complete-reference case records remain unchanged, and reports every gained front and every added extra. Its miss diagnostics distinguish score gating, native-pool eligibility, suppression and absence of eligible geometry. These are diagnoses of saved current-frame predictions, not historical training assignment or temporal-tracking results.

## Full comparison

`compare_production.py` compares the independently reconstructed records with the production files. The comparison includes all 40 condition/image sets, 1,332 reference case records, native and final predictions, anchor identities, suppression owners and retained indices, per-image matches, all duplicate owners and unmatched outputs, all corner outcomes and aggregate measurements. Native and final prediction records and all discrete identities agree exactly. All 10 baseline-miss diagnoses and their suppression links were also reconstructed from dense arrays using independent scalar geometry.

The comparison checked **68,902 numeric values and 16,162 nonnumeric values**. Maximum absolute numeric difference was **4.440892098500626e-16**, within the established absolute/relative tolerance of **1e-12**. The difference is consistent with equivalent scaled and direct-union IoU arithmetic. See `crossimplementation-receipt.json` and `comparison-inputs.json` for complete scope and hashes.

The production preliminary exact-float comparison stopped before scoring. Its source, protocol and failure record remain preserved in `../cutoff/preliminary/`. The later tolerance amendment follows the already established R116 tolerance and changes no confidence cutoff, overlap threshold, label, output identity or scientific accounting rule.

## Interpretation boundaries

A suppressor with reference IoU below 0.50 is ineligible for that reference under the fixed matcher. This does not by itself establish that the suppressor is physical background or identify its physical cassette. The two named anchor traces therefore retain null physical identity in `independent-case-traces.json`.

The observations are retrospective development evidence. They do not reproduce the missing unpublished TRAIN/temporal experiment, establish performance on independent recordings, justify a new threshold, or promote a model. This numerical review performs no model import, load, forward, assignment or optimizer update.

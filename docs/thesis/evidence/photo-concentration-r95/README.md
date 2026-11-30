# Photograph concentration diagnostic

This exploratory audit asks whether the fixed published changes are spread across the twenty development photographs. It uses saved outputs and the existing annotation references. No model was run or retrained, and no threshold, label or recipe was selected by these results.

The protocol was written before deriving the per-photograph comparisons. Published aggregate results and input schemas were already known. This is not a confirmatory preregistered study.

## Method

The main benchmark is freshly rematched from its saved final boxes against the fixed 654-front labels, with exact prediction/reference identities checked against the saved ledger. The later head comparisons reconstruct counts and identities from the published 658-front head ledgers. They do not independently regenerate head outputs. Every count is checked against the relevant published aggregate, and every input byte stream is hashed in summary.json.

Differences are candidate minus control, so negative counts are improvements. The primary vector is (misses, duplicate extras, other extras). Total extras include duplicates. A photograph-level win or loss below refers to one stated metric. Joint vector classifications preserve opposing changes without assigning an exchange rate.

All comparisons include 20 photographs: 17 with annotated fronts and 3 empty. Empty photographs are also reported separately. These photographs are not established independent capture sessions. Fronts within them are not treated as independent observations.

## Fixed comparisons

| Comparison | Control vector | Candidate vector | Difference vector | Paired gained / lost fronts |
| --- | --- | --- | --- | --- |
| main_supplied_vs_adapted | 34/5/56 | 18/5/46 | -16/0/-10 | 18 / 2 |
| qfl_one_to_one_vs_native_existing | 21/4/44 | 21/1/27 | 0/-3/-17 | 4 / 4 |
| qfl_one_to_one_vs_qfl_one_to_many | 19/0/41 | 21/1/27 | 2/1/-14 | 4 / 6 |

## Distribution across nonempty photographs

Win/tie/loss counts use the 17 nonempty photographs. The three empty photographs are not included in these counts.

| Comparison | Metric | Win / tie / loss | Largest single-photo reduction | Gross reductions / increases |
| --- | --- | --- | --- | --- |
| main_supplied_vs_adapted | misses | 8 / 9 / 0 | 5 (new_000090) | 16 / 0 |
| main_supplied_vs_adapted | duplicate_extras | 3 / 11 / 3 | 1 (new_000008, new_000009, new_000053) | 3 / 3 |
| main_supplied_vs_adapted | other_extras | 5 / 8 / 4 | 5 (new_000090) | 15 / 5 |
| qfl_one_to_one_vs_native_existing | misses | 3 / 11 / 3 | 1 (new_000009, new_000010, new_000089) | 3 / 3 |
| qfl_one_to_one_vs_native_existing | duplicate_extras | 4 / 12 / 1 | 1 (new_000011, new_000059, new_000087, new_000090) | 4 / 1 |
| qfl_one_to_one_vs_native_existing | other_extras | 6 / 8 / 3 | 12 (new_000009) | 23 / 6 |
| qfl_one_to_one_vs_qfl_one_to_many | misses | 2 / 10 / 5 | 2 (new_000089) | 3 / 5 |
| qfl_one_to_one_vs_qfl_one_to_many | duplicate_extras | 0 / 16 / 1 | 0 (none) | 0 / 1 |
| qfl_one_to_one_vs_qfl_one_to_many | other_extras | 8 / 7 / 2 | 5 (new_000009) | 16 / 2 |

## Leave-one-photograph-out sensitivity

These ranges omit each of the 20 photographs in turn from the same fixed results. They are descriptive deletion ranges, not confidence intervals, significance tests or retraining. Negative differences favour the candidate. The nonempty and empty groups have their own separately labelled deletion results in summary.json.

| Comparison | Miss difference range | Duplicate difference range | Other-extra difference range |
| --- | --- | --- | --- |
| main_supplied_vs_adapted | -16 to -11 | -1 to 1 | -12 to -5 |
| qfl_one_to_one_vs_native_existing | -1 to 1 | -4 to -2 | -20 to -5 |
| qfl_one_to_one_vs_qfl_one_to_many | 1 to 4 | 0 to 1 | -15 to -9 |

## Empty photographs

- main_supplied_vs_adapted: control {'misses': 0, 'duplicate_extras': 0, 'other_extras': 0, 'total_extras': 0}, candidate {'misses': 0, 'duplicate_extras': 0, 'other_extras': 0, 'total_extras': 0}, vector outcomes {'identical': 3}.
- qfl_one_to_one_vs_native_existing: control {'misses': 0, 'duplicate_extras': 0, 'other_extras': 0, 'total_extras': 0}, candidate {'misses': 0, 'duplicate_extras': 0, 'other_extras': 0, 'total_extras': 0}, vector outcomes {'identical': 3}.
- qfl_one_to_one_vs_qfl_one_to_many: control {'misses': 0, 'duplicate_extras': 0, 'other_extras': 0, 'total_extras': 0}, candidate {'misses': 0, 'duplicate_extras': 0, 'other_extras': 0, 'total_extras': 0}, vector outcomes {'identical': 3}.

## Scope and reproduction

The observations describe this reused development collection and the already published selections. They do not establish performance on new captures or deployments. Net zero misses can conceal different gained and lost front identities, which are retained in per-photo.json and summary.json.

Run python docs/thesis/evidence/photo-concentration-r95/audit.py from the repository. It writes summary.json, per-photo.json and this README in its own directory. It requires only the Python standard library. The protocol, input hashes, assertion counts, exact per-photo vectors and all omitted-photo results are retained for review.

No thesis table, bibliography, notebook, recognition default or publication state is changed by this audit.

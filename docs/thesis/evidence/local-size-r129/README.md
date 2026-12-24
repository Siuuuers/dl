# R129 local-size feasibility

24 December 2026, Asia/Hong_Kong.

The [research synthesis](../../research-size-occlusion-r129.md) joins two completed zero-forward studies. They test the simple neighbouring-size hypothesis without changing model weights or inference defaults.

## Completed evidence

| Study | Interpretation | Protocol | Results and reproduction |
| --- | --- | --- | --- |
| TRAIN geometry | Oracle leave-one-out donor dimensions fit two-known fronts well but overestimate zero-known visible widths | [TRAIN protocol](train-protocol.json) | [TRAIN note](train-note.md), [results](train-results.json), [inputs](train-inputs.json), [all instances](train-instances.json.gz), [checks](train-validation.json) |
| DEV weak proposals | Fixed score >0.10 recovers five fronts and adds 82 extras. Recovered fragments are often less typical-sized than extras | [DEV protocol](dev-protocol.json) | [DEV note](dev-note.md), [results](dev-results.json), [label-free features](dev-features.json), [joined outcomes](dev-feature-outcomes.json), [full scoring](dev-details.json.gz) |

Both protocols were written before their respective new measurements. DEV features were sealed before parsing the evaluation labels and joining outcomes. That is a computation control, not an independent-data claim. Every baseline prediction, match and suppression record reproduces the R128 primary result exactly. Both study scripts load no model and perform no forward or optimizer update.

The [separate gripper preview](../occlusion-preview-r129/README.md) is proposed preparation, not an accepted training treatment. The all-case R128 failure review and historical references remain unchanged.

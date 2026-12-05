# R123 source-derived epoch-one boundary audit

This standard-library CPU audit checks the frozen R121 recipe and the exact pinned
Ultralytics trainer bytes. It performs no training, image processing or numerical
gradient comparison. It does not diagnose PR200 or authenticate unavailable source
`5b321ba` or its checkpoint repair.

After the first 36 batches, the uninterrupted schedule has made 13 optimizer
updates, most recently at zero-based global batch 34. The two-image batch 35 has
backpropagated after that update. Its gradient contribution remains pending on the
ordinary training path; numerical gradient values/nonzero status are not measured.
The next uninterrupted updates are 41, 49, 58, 68. A hypothetical restart preserving
the absolute batch clock but resetting `last_opt_step=-1` updates at 36, 43, 51, 60, 71.
Both complete schedules have 463 updates, despite 450 differing update ordinals.
Thus the aggregate update count does not verify continuation. The prepared recipe
has `amp=False`, so its native autocast and GradScaler are disabled.

The native save path stores `model=None` and a half-precision EMA snapshot.
However, `utils/torch_utils.py:convert_optimizer_state_dict_to_fp16` expressly
excludes `step`, `exp_avg`, `exp_avg_sq` and `square_avg` from conversion. Ordinary
AdamW moments therefore stay FP32; the helper name alone does not support a claim
that they are rounded to FP16. The exact helper SHA256 and source path are in the
JSON; this helper was not in the prepared runner's four-file runtime pin set.

One additional state is the QFL criterion's native branch schedule. A fresh
`E2ELoss` starts with `updates=0` and one-to-many gain 0.8. After epoch 1 the pinned
native update makes `updates=1` and gain approximately 0.7964824121 for the configured
200 epochs. Native resume reconstructs this position. Replacing that criterion
with a fresh QFL wrapper afterward would reset it unless the count/gains are also
restored. This is a state requirement to inspect in the missing helper, not an
observed failure of that helper. No loss or tensor computation is performed.

`boundary-audit.json` records source hashes, located native statements, the recipe,
arithmetic checks and limits. `optimizer-cadence.csv` contains all 463 update
positions for both the uninterrupted schedule and the stated counterfactual.
The check uses the prepared budget function and an independent rational-arithmetic
pending-batch counter; both must reproduce the complete frozen protocol schedule.

To reproduce, obtain `ultralytics/engine/trainer.py` from the exact native commit
linked in the JSON. The script rejects any different SHA256. Run from this repository:

```bash
python scripts/audit_training_boundary_r123.py --native-trainer /path/to/ultralytics/engine/trainer.py --native-torch-utils /path/to/ultralytics/utils/torch_utils.py --native-loss /path/to/ultralytics/utils/loss.py
python scripts/audit_training_boundary_r123.py --native-trainer /path/to/ultralytics/engine/trainer.py --native-torch-utils /path/to/ultralytics/utils/torch_utils.py --native-loss /path/to/ultralytics/utils/loss.py --check
```

Keep `epochs=200` for a later short continuation rehearsal and stop through an
explicit diagnostic boundary. Setting `epochs=2` changes the training schedule.

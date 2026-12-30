# R150 evidence — paired orientation warm-start screen

**The full 1472-pixel L4 pair and C30 comparison are complete.** The
[returned receipt](colab-result-receipt.json) records primary misses / total
extras of **93 / 66** for the contemporary reference and **47 / 117** for
the candidate. The fixed joint-improvement criterion fails and no model
is promoted. Read the [R151 analysis](../../research-orientation-return-r151.md)
and [return evidence](../orientation-return-r151/README.md) for the archive
audit, saved-output diagnosis and limitations. This directory preserves
the original protocol and local software validation separately from that
scientific result. The preceding
[R149 visual review](../rotation-visual-r149/README.md) is complete.

Read [the research note](../../research-orientation-training-r150.md) for
the hypothesis, comparison and limits. Use the
[source-pinned notebook](../../../../notebooks/baomai_orientation_training_r150.ipynb)
for execution. Its metadata and first code cell identify the immutable
runtime-source commit; the notebook is published only after that commit
exists and its complete source mapping is checked.

## Fixed comparison

Both arms start from the same authenticated final R144 EMA with a **fresh
optimizer and restarted head-loss schedule**. The scheduler, scaler and
native EMA tracker are also newly initialized; only the shared model
weights are carried over. Each has 35 complete passes
over F113: 3,955 image presentations, 1,995 batches and 76 optimizer
updates. Batch two and nominal batch 64 are fixed. The final update is the
last batch, with no leftover accumulated gradient.

The reference always uses the centered zero canvas. The candidate uses
the fixed source-phase −20°/0°/+20° schedule, with 1,318/1,319/1,318 image
presentations before the shared horizontal flip. Both preserve original pixel size on a 1472-square canvas;
neither randomly resizes or translates the image. Realized photometric and
flip draws are paired. This is a finite warm-start treatment, not R144
optimizer continuation or a claim about optimal augmentation strength.

The full native target path must retain the expected front and
known/unknown-slot inventory for every consumed source. R149's visual
qualification is an explicit extrapolation from eight photographs, not
visual certification of every F113 transformed target. The targets remain
approximate box enclosures.

## Original notebook execution instructions

The returned experiment is complete. These instructions reproduce the
sealed R150 run. They are not a request for another training execution.

1. Select **A100** when available, or **L4**. The notebook uses a fixed
   batch of two and performs an actual memory/runtime gate. It does not
   silently change batch, resolution or hardware class.
2. Run all six code cells and authorize the usual Google Drive mount.
   The existing R144 final checkpoint is authenticated at its recorded
   Drive location. A missing or different checkpoint stops with an explicit
   message; no alternate initializer is selected.
3. Leave `RUN_FULL_TRAINING` enabled to complete the measured pair after
   its software gates. Disabling it runs only the declared gates and makes
   no recognition claim.
4. After a disconnect, reconnect the same GPU/runtime and run all again.
   Completed arms and exports are reused only after verification; partial
   training resumes from a complete FP32 epoch boundary. Changed source,
   data, runtime or gate identity stops continuation and preserves evidence.
5. Return the downloaded diagnostic ZIP for analysis. The full final
   model/evidence archive and exact recovery states remain in Drive.

A fresh run includes 70 measured full-resolution passes, 14 GPU gate-pass
equivalents, two CPU320 pilot passes, and 60 forwards for the completed
original-view exports. Failed or interrupted attempts add physical work
and are retained separately. The notebook reports actual pilot time and
storage, plus a coarse fresh-pair training estimate. Allow several GB for
full optimizer/gradient/EMA states and proof records.

## Recovery and validation contract

The full state includes model, EMA, optimizer, scheduler, scaler, pending
gradients, accumulation cursor, loader/generator state, criterion schedule
and global/private random state. Each epoch is committed only after file
readback and identity verification. The latest two distinct epochs are
retained; duplicate final-epoch generations must not discard the preceding
usable boundary. A native half-precision `last.pt` alone is not an exact
optimizer resume.

The GPU continuation proof uses independent processes: a four-pass
uninterrupted prefix, one continuation after pass one, and another after
pass three. It compares the complete state and consumed input/draw traces
under the fixed 35-pass horizon. Local CPU checks validate software on that
CPU runtime; they do not establish GPU, Colab or Drive parity.

The source and notebook reviews also verify role binding, actual
post-native visibility, exporter/scorer source coverage, paired export
runtimes, failed-export retry and durable completed-arm restoration. These
static reviews remain distinct from executed proofs. A failed complete
artifact never becomes a successful result merely because its file exists.

## Completed local pilot execution

Both CPU320 pilots complete successfully under the second source seal.
They are software checks at a reduced input size, not recognition results
or substitutes for the actual full-resolution GPU target gate.

| Recorded quantity | Reference | Candidate |
|---|---:|---:|
| Complete fitting passes | 1 | 1 |
| Source presentations | 113 | 113 |
| Training forwards / complete dual-head forwards | 57 / 57 | 57 / 57 |
| Optimizer updates | 13 | 13 |
| EMA-validation, C and DEV forwards | 0 | 0 |
| Local wall seconds | 384.68 | 383.18 |

The pair verifier confirms identical loaded initializer state, source
order and realized nonrotation draws across all 57 batches. The elapsed
times describe this CPU execution and do not estimate Colab GPU speed.
Independent-process continuation is a separate check with its own saved
states and physical-work accounting.

The candidate's fresh-process continuation proof now passes both **1 → 2**
and **3 → 4** boundaries. All 14 recorded state components match at
restoration and after continuation, and the reconstructed consumed traces
are byte-identical to the uninterrupted prefixes. The proof physically
executes six passes: four uninterrupted, then one new pass in each fork.
With the two pilots, successful local execution totals **456 training
forwards, 904 source presentations and 51 optimizer updates**. Restored
prefixes are not counted again as new physical work.

[software-validation.json](software-validation.json) binds the source,
runtime, actual receipts, comparisons and preserved failures. These are
checks of the same implementation in fresh processes. They are not an
independently implemented trainer or a GPU reproduction. The notebook
still requires full-resolution GPU pilots and both arms' same-runtime
continuation proofs before measured training.

## Reproduction commands

The notebook handles downloads, source verification, runtime pins,
durable backups and evidence packaging. The underlying CLI can also be
used with authenticated inputs and a fresh private directory outside Git.

```bash
python -B scripts/orientation_training_r150.py budget
python -B scripts/orientation_training_r150.py prepare \
  --inputs "$R150_INPUTS" --checkpoint "$R150_R144_CHECKPOINT" \
  --work "$R150_WORK"
python -B scripts/orientation_training_r150.py verify-stage --work "$R150_WORK"

python -B scripts/orientation_training_r150.py cpu-pilot \
  --work "$R150_WORK" --role reference
python -B scripts/orientation_training_r150.py cpu-pilot \
  --work "$R150_WORK" --role candidate
python -B scripts/orientation_training_r150.py verify-pair \
  --work "$R150_WORK" --mode cpu-pilot

python -B scripts/orientation_training_r150.py gpu-pilot \
  --work "$R150_WORK" --role reference
python -B scripts/orientation_training_r150.py gpu-pilot \
  --work "$R150_WORK" --role candidate
python -B scripts/orientation_training_r150.py verify-pair \
  --work "$R150_WORK" --mode gpu-pilot
python -B scripts/orientation_training_r150.py resume-proof \
  --work "$R150_WORK" --role reference --device 0
python -B scripts/orientation_training_r150.py resume-proof \
  --work "$R150_WORK" --role candidate --device 0

python -B scripts/orientation_training_r150.py train \
  --work "$R150_WORK" --role reference --backup-dir "$R150_BACKUP/reference"
python -B scripts/orientation_training_r150.py train \
  --work "$R150_WORK" --role candidate --backup-dir "$R150_BACKUP/candidate"
python -B scripts/orientation_training_r150.py verify-pair --work "$R150_WORK"

python -B scripts/export_orientation_training_r150.py export \
  --work "$R150_WORK" --role reference
python -B scripts/export_orientation_training_r150.py export \
  --work "$R150_WORK" --role candidate
python -B scripts/export_orientation_training_r150.py score --work "$R150_WORK"
```

For a CPU software continuation proof, use `resume-proof --device cpu`;
it cannot satisfy the required GPU gate. The notebook's restoration
orchestrator should be used for interrupted Drive runs instead of manually
guessing a checkpoint or deleting an existing directory.

## Fixed recognition decision

The primary head is evaluated on all 30 original C photographs and all
910 fronts. Candidate misses and total extras must both be no greater
than the contemporary reference, with at least one lower, to meet the
paired criterion. A separate flag compares the candidate with historical
R144's same-C30 **79 misses / 49 extras**. The dominant scene and remaining
29 are both shown, while all 30 remain in the main result.

The historical flag reuses the authenticated R144 aggregate without a new
R144 forward. The new paired exports require equal runtime records; this
does not newly establish numerical parity with the historical runtime.

Corner availability, continuous error, complete pairs and historical
5/10-pixel summaries are secondary. Five pixels is not an operational
tolerance. Both heads' full FP32 numeric decoders are retained for later
saved-array diagnosis. C30 is reused developmental evidence, and there is
no automatic threshold change or model promotion.

## Focused synthetic software tests

```bash
python -B -m unittest discover -s tests -p 'test_orientation_training_r150.py'
```

The five tests check the aligned optimizer budget/finite schedule, all six
notebook code cells, original-scale finite raster/target behavior with
unknown-slot and horizontal-flip checks, recovery retention across repeated
final-epoch saves, and the distinction between dual-head training capability
and the saved inference toggle. They do not substitute for the actual native
CPU/GPU pilots or independent-process continuation proofs.

## Preserved implementation correction

The first attempt passed staging and then stopped before training: the
initial local environment lacked the declared augmentation packages, and
the subsequent correctly provisioned runtime exposed an overly strict
inference-toggle assertion. The former was resolved in a separate local
environment without changing the historical inference environment. The
latter is recorded in [implementation-amendment-02.json](implementation-amendment-02.json).

The pinned native training path returns both heads independently of the
saved inference toggle. The corrected guard preserves that toggle and
requires the full authenticated 879-tensor state, complete trainable
branches, and both FP32 raw outputs on each consumed batch. The original
[seal](pre-execution-seal.json) remains unchanged; the
[second seal](pre-execution-seal-02.json) binds the reviewed correction
before a fresh staging attempt. The scientific protocol is unchanged.

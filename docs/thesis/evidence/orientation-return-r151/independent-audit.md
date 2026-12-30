# R151 — Independent audit of the R150 returned evidence

31 December 2026, Asia/Hong_Kong.

## Outcome and scope

The returned diagnostic archive is authentic against the published R150 receipt,
its recorded training work agrees with the frozen protocol, and its complete
numeric decoder arrays agree with the export hashes. The compact public result
is an exact projection of the authenticated evaluation artifacts. The candidate
fails the predeclared joint-improvement rule: primary misses decrease from
**93 to 47**, while total extras increase from **66 to 117**.

This audit uses an independent standard-library/NumPy implementation. It loads
no model, imports no Torch or Ultralytics runtime, makes no detector forward,
and performs no optimizer update. It verifies recorded component digests and
consumed traces; it does not recompute omitted model or optimizer tensors.

The machine-readable audit receipt is [return-audit.json](return-audit.json). The reproducible program
is `audit_orientation_return_r151.py`. Its source digest is recorded in the
receipt. All exported audit summaries omit scene identifiers, coordinates,
storage account identifiers and private storage paths.

## Archive and immutable source bindings

The independent audit verifies:

- Diagnostic archive size **102,406,090 bytes** and SHA256
  `100f2ffad7b3dbe6b2b4828e534c12157db9cb0ce226bf487ecc044fa8d11142`.
- All ZIP CRCs, safe ordinary member paths, unique member names and exact
  inventory membership.
- All **143 inventoried members**, checking both their byte lengths and SHA256
  values in the ZIP and in the extraction. The **144th member is the inventory
  itself**, whose separately published digest also matches.
- All **141 runtime-source files** against the immutable source manifest.
  Every checked local file exactly matches its expected hash; no Git fallback
  was needed in the successful audit. Changes to unrelated thesis documents do
  not change this source closure.
- The source commit, source manifest, staging receipt, role manifest, recorded
  initializer identity and frozen protocol bindings.
- Frozen protocol SHA256
  `e00df1e938c8502ce09867afda31926136ed3391ee6cf3a49058723c3eb4c02a`.

The protocol's text was also compared through GitHub at original source commit
`3df05f5e4fe732574672154dd7e1cdba0a4a53c9` and returned PR227 head
`d564c39645b24cad1fe1a0878833f727591f4a46`: it is unchanged. The returned commit
adds the compact result receipt only.

## Recorded training trajectory and target accounting

The archive contains twelve run receipts: two measured arms, two CPU pilots,
two GPU pilots, two uninterrupted proof baselines and four proof continuations.
For every run, the independent audit checks the contiguous epoch ledger,
expected batch and source counts, optimizer-update indices, saved CSV epoch
sequence, finite CSV values, declared recipe, source/staging bindings, criterion
boundaries, dual-head training ledger and zero C/DEV training exposure.

| Measured quantity | Reference | Candidate |
|---|---:|---:|
| Complete passes | 35 | 35 |
| Source presentations | 3,955 | 3,955 |
| Batches | 1,995 | 1,995 |
| Optimizer updates | 76 | 76 |
| Empty-source presentations | 350 | 350 |
| Consumed front-target presentations | 109,585 | 109,585 |
| Consumed known-endpoint presentations | 198,660 | 198,660 |
| Observed horizontal flips | 1,908 | 1,908 |

These are repeated target presentations, not independent photographs. Every
recorded full-resolution source consumption preserves its staged front count,
known-endpoint count and expected visibility-slot hash after the observed
horizontal permutation. The staged source roles reproduce F113, including ten
empty photographs, 3,131 front targets and 5,676 known endpoints. Original C30
contains 910 references and remains excluded from detector fitting.

The candidate's finite-angle counts before horizontal flipping reproduce the
planned **1,318 / 1,319 / 1,318** at −20°/0°/+20°. After the observed flips, the
signed finite-rotation counts are **1,293 / 1,319 / 1,343**. These describe the
finite transform's sign after flipping, not measured front-edge angles or
camera roll. The pre-flip schedule matches the declaration exactly; observed
random flips need not yield equal post-flip sign counts.

The independent accumulation calculation reproduces every optimizer-update
index, including the last update at zero-based batch **1,994**. The paired
measured trajectory comprises **70 passes, 3,990 batches, 7,910 source
presentations and 152 updates**.

All **1,995 measured batch pairs** have identical source order and complete
recorded nuisance-augmentation observations, including native draws and private
augmentation RNG boundaries. Each pair of CPU and GPU pilots also matches over
57 batches. Loaded-initialization digests and full recorded training runtimes
agree across the two arms.

The target audit establishes agreement between the recorded consumed tensors
and the authenticated staged census. Original pixels and staged raster/label
files are omitted from this diagnostic ZIP. This audit therefore does not
rerender the views or certify approximate rotated enclosures as exact visible
silhouettes.

## Continuation evidence and its limits

Both GPU proof bundles bind the measured run's source, staging and complete
recorded runtime. For each arm, the independent audit compares the saved
four-pass baseline against both the **1→2** and **3→4** continuation:

- The fourteen state-component digests agree at the restored boundary and at
  the subsequent comparison boundary.
- The continued trace prefixes are byte-identical to the uninterrupted
  baseline: 114 rows through epoch two and 228 rows through epoch four.
- The measured run binds the exact verified proof and pilot receipt hashes.

The fourteen component categories are criterion, EMA, EMA-update count, epoch,
trainer fields, gradients, accumulation cursor, loaders, model, optimizer, RNG,
scaler, scheduler and stopper. Across four forks and two boundaries, this checks
112 component-digest comparisons, as well as the complete trace prefixes.

The measured reference receipt records restoration after epoch **27**, and the
candidate after epoch **25**. Their retained traces cover the complete epoch
1–35 trajectories. The `wall_seconds` field describes the last process segment;
it must not be presented as total training time.

Raw recovery checkpoints, ready-marker blobs and optimization tensors are not
inside this diagnostic subset. Consequently, this audit verifies the recorded
proof digests and traces, not newly computed digests of the raw tensor state.
It also cannot independently re-open the measured epoch-27/25 recovery state.
The native half-precision final model is an inference artifact, not an exact
optimizer-resume substitute; no native FP16 resume is recorded.

The protocol requires 84 full-resolution pass equivalents for a fresh
successful run, including gates, plus two CPU320 pilots and the two completed
exports. The diagnostic subset does not reconstruct all failed or discarded
physical work after interruptions, so this planned count is not asserted to be
a lifetime execution total.

## Export and evaluation evidence

The audit independently authenticates both complete exports, every exported
artifact digest, exact original C30 order and thirty-forward ledger, and the
training-to-export model/run bindings. The full recorded CPU export runtimes
match, including package versions and native source mappings. All thirty
recorded input-tensor hashes also match across arms.

All **60 NPZ files** contain both complete decoder branches: **120 numeric
FP32 arrays**, each shaped **1 × 11 × 19,320**, representing 102,009,600 decoded
numeric bytes. Every value is finite, and every complete numeric array digest
matches its recorded forward trace. NPZ loading disables pickle. This removes
the earlier primary top-300 storage limitation for subsequent saved-array
analysis.

The compact receipt exactly agrees with the authenticated aggregate evaluation
artifact, its private embedded public copy, and every published subgroup
count. The independent implementation also repeats the **87 public arithmetic
and contract comparisons** completed before archive access: global count
partitions, subgroup sums, identity gains/losses, corner availability/bin
changes, finite-angle exposure and optimizer schedule.

| Head and cohort | Reference misses / extras | Candidate misses / extras |
|---|---:|---:|
| Primary, all 30 | 93 / 66 | 47 / 117 |
| Primary, dominant photograph | 58 / 2 | 3 / 4 |
| Primary, other 29 | 35 / 64 | 44 / 113 |
| Alternate, all 30 | 67 / 104 | 44 / 195 |
| Alternate, dominant photograph | 34 / 4 | 6 / 5 |
| Alternate, other 29 | 33 / 100 | 38 / 190 |

The dominant photograph's 55-miss reduction is partly offset by nine additional
misses elsewhere, leaving the global reduction of 46. Candidate primary extras
are one duplicate and 116 other extras, compared with two and 64 for the
reference. The added extras are predominantly nonduplicates under this scorer;
that category does not by itself distinguish background confusion from poor
overlap/localization.

Primary complete-pair availability improves **718→762/772**, while five-pixel
pair counts decrease **646→635** and ten-pixel counts increase **708→736**.
Conditional endpoint median and p95 errors increase from **1.78662/5.48366 px**
to **2.18069/7.20138 px**. Among 1,501 shared available endpoints, 611 improve
and 890 worsen. The degradation therefore cannot be attributed solely to
newly recovered difficult endpoints. Error-change magnitudes require the
underlying ordered measurements. Five and ten pixels remain descriptive bins.

The alternate candidate has one known endpoint unavailable despite a matched
single-known-corner box. Its 1,621 returned endpoints are consistent with the
separate confidence/finite-coordinate/in-bounds availability gate; matched box
counts alone would imply 1,622 potentially available known endpoints.

This audit does not independently recompute reference-to-prediction geometric
matching or corner distances from source labels. It authenticates the inputs
and recorded results for that separate numerical replay. No historical R144
model rerun or historical runtime parity is claimed. Against the authenticated
historical 79/49 aggregate, the candidate has 32 fewer misses and 68 more extras.

## Reproduction

With the diagnostic ZIP and a repository checkout containing the pinned source
files, run:

```bash
python scripts/audit_orientation_return_r151.py \
  --archive /path/to/r150-diagnostics.zip \
  --repo /path/to/dl \
  --output /path/to/return-audit.json
```

The program safely extracts the archive into a temporary directory, verifies
it, and removes the temporary extraction. `--extracted` can reuse an existing
extraction while still comparing its files with the ZIP. The optional
`--public-receipt` and `--protocol` arguments override their standard repository
locations. A mismatching current source file is retrieved from the pinned Git
commit when that object is available; mismatching bytes stop the audit.

## Scientific interpretation

The return establishes completion of this bounded paired experiment and a
failure of its declared adoption criterion. It provides a large recovery in
the selected tilted scene, accompanied by additional extras, degradation on
the other 29 photographs and poorer conditional corner accuracy. Orientation,
interpolation, positions and approximate enclosing-box targets change together
in this treatment; the result does not isolate camera roll alone.

The evidence supports saved-output diagnosis before another training run. It
does not establish independent-recording generalization, prove that insufficient
data is the sole cause, or authorize a threshold/angle/head search using C30.
No model promotion or inference-interface change follows from this audit.

# R77: one additional paired seed for the branch-weight comparison

## Status and purpose

**Completed in [PR160](https://github.com/Siuuuers/dl/pull/160).** The [independent result audit](branch-schedule-results-r77.md) verifies the execution contract, checkpoint bytes and saved predictions. Seed 47 gives 15→16 misses, 54→52 extras and 14→11 duplicates, with averaged five-pixel successes 571→573 of 583 and all 583 within ten pixels. Duplicate reduction repeats across the two seeds, but the miss and five-pixel effects reverse. The established schedule remains the control.

The four-cell notebook remains pinned to published source
`4587a24b1b94d8668f2665a6a26a73e29b57d293` for optional reproduction.
Its repository cells are intentionally unexecuted. The returned execution,
rather than those notebook cell states, supplies the completed results.
The original preparation and protocol details below remain the run guide.

R76's independently replayed primary two-view results showed a tradeoff:
the constant-one2many arm reduced missed fronts from 18 to 16, unmatched
outputs from 51 to 46 and duplicates from 15 to 12, while complete corner
pairs within five pixels fell from 573/583 to 570/583. Both arms retained
583/583 pairs within ten pixels. These are R76 seed-46 observations, not R77
results, and three fewer successful pairs do not demonstrate gradient conflict.

R77 repeats the same two arms with the predeclared training seed **47**.
Using the same seed within a comparison pair and a different seed for the
next pair follows the paired design discussed by Bouthillier et al.,
[Appendix C.2](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf).
One additional pair can reveal whether the direction of the observed tradeoff
recurs under different randomized training conditions. It cannot establish
seed stability, statistical significance or generalization to new captures.
The initializer is deliberately fixed across arms and seeds, so initializer
variation is not tested.

## Fixed contrast

| Item | R77 specification |
| --- | --- |
| Native arm | The existing native one2many weight decreases from 0.8 to 0.1 over 30 epochs. |
| Constant arm | The same native criterion retains one2many weight 0.8. |
| Complement | In both arms, one2one weight is one minus one2many weight. |
| New condition relative to R76 | Training seed 46 becomes 47; every other recipe field is identical. |
| Inputs | The same fixed epoch-173 initializer, 137 reviewed training photographs, 3,784 fronts and 13 empty photographs. |
| Budget per arm | 30 epochs, 4,110 image presentations, 1,050 batches and 78 expected optimizer updates. |
| Selection | The final epoch of each arm; no checkpoint, threshold or seed search. |
| Evaluation | The same 20 development photographs, ordinary one2many inference and original/two-view outputs; R73 is primary and the three older references remain sensitivity comparisons. |

The architecture, native loss bodies, assignments, augmentations, AdamW
settings, batch size, validation inputs and inference thresholds stay fixed.
The pinned native head detaches one2one backbone inputs; changing these
weights therefore changes backbone/one2many gradient scale as well as
one2one-head emphasis. A common positive multiplier does not itself alter the
relative direction of box and corner gradients at the same model state and
inputs. Neither branch-weight sums nor this replication establish a mechanism
for the detection/corner tradeoff. Jointly retain missed fronts, all unmatched
outputs, duplicates, five/ten-pixel pairs, partial fronts, invalid predictions,
empty-scene outputs and paired gained/lost identities.

## Reuse, gates and execution

The new driver loads an isolated copy of the immutable R76 driver. Explicit
adapters change experiment identifiers, run-plan recipe, source binding and
result provenance. The original training, data staging, scoring and replay
bodies are reused. All four R76 implementation files and the recipe registry
are checked against their original hashes; none is edited. Source closure
covers both the new wrappers and the frozen dependencies.

The PR158 archive remains a byte-identical seed-46 input document. R77 validates
that original plan first, then constructs an explicit seed-47 run plan while
retaining image/label inventories, references, initializer and budget. Each arm
starts afresh. Existing receipts verify initialization, consumed image order,
augmented tensors, branch schedules and optimizer update indices within the
new pair. A new precondition also binds the CPU guard to the R77 plan and source.

The unchanged native CPU guard uses its original **diagnostic fixture seed 46**
and makes no optimizer update. It is implementation validation, separate from
training seed 47. The final notebook runs that guard, a four-batch GPU resource
trial whose weights are discarded, both full arms, inference and result replay.
No R77 model is promoted automatically. Repeated development-set use remains
an explicit limitation, even if both paired seeds agree.

The local non-tensor validation command is:

```bash
python -B scripts/validate_branch_schedule_r77.py \
  --cache-dir /workspace/scratch/feca962dcc27/r76-return/evidence/inputs \
  --output docs/thesis/evidence/branch-schedule-r77/prepublication-validation.json
```

It checks the actual archive and derived plan, exact seed-only recipe delta,
all 60 arm/epoch schedule entries, preserved producer bodies, complete source
closure, strict recipe/guard/source rejection paths and four unexecuted notebook
cells. Metadata rejection fixtures are synthetic and explicitly labeled.
The current environment has no torch; native losses, gradients, training and
inference have **not** been tested here. The receipt distinguishes those
unexecuted gates from the checks that passed.

Regenerate the published notebook with its fixed commit:

```bash
python -B scripts/build_branch_schedule_r77_notebook.py \
  --source-commit 4587a24b1b94d8668f2665a6a26a73e29b57d293 \
  --output notebooks/baomai_branch_schedule_r77.ipynb
```

The builder compares its source closure and protocol against that commit's
Git objects before saving. The historical prepublication receipt remains
unchanged; `published-notebook-validation.json` records the subsequent positive
source check, derived plan, source hashes and final notebook hash.
Set a distinct `BAOMAI_BRANCH_REPLICATION_BASE` if retaining notebook work
across sessions, then choose a GPU runtime and run all four cells. Incomplete
or different existing runs are preserved rather than silently resumed.

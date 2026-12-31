# R155 orientation-mixture preparation evidence

This directory records preparation of one fresh full-dose/reduced-dose comparison. See the [research note](../../research-orientation-mixture-r155.md) for motivation and interpretation, and [protocol.json](protocol.json) for the fixed design.

**There is no R155 native execution result here.** Static checks, synthetic fixtures, source authentication and reference-capsule validation do not establish a CPU320 pilot, a full-resolution GPU pilot, an exact continuation proof, or a measured training result. Those remain mandatory notebook stages.

## Published source and notebook

| Item | Binding |
|---|---|
| Runtime source commit | `b53bde3c19ea8e852b00ce0bf0dbc342376201b5` |
| R154 parent/reference publication | `a9e0d2b34b08f98227ef017943ad63028cb245d5` |
| Notebook | [baomai_orientation_mixture_r155.ipynb](../../../../notebooks/baomai_orientation_mixture_r155.ipynb) |
| Notebook bytes | 69,637 |
| Notebook SHA256 | `96ceffb3898488eea24c0b9b2bd391acec76e0bd3068462e4481c48e436585b7` |
| Notebook execution state | Six unexecuted code cells; no recognition result |
| Runtime closure | 145 source/data files, authenticated by the notebook |

The notebook may be published in a later documentation commit while its runtime pin remains the commit above. The builder checks every runtime dependency against that immutable Git object. A visibly disabled draft is not a release notebook.

## Evidence and implementation

- [protocol.json](protocol.json): fixed schedules, source and reference bindings, budget, outcome rules and stopping conditions.
- [software-validation.json](software-validation.json): preparation checks and their execution scope.
- [independent-audit.md](independent-audit.md) and [independent-audit.json](independent-audit.json): separate static/synthetic review, reference authentication and explicit native-execution limits.
- [orientation_mixture_r155.py](../../../../scripts/orientation_mixture_r155.py): runner, six-slot schedule, per-image shared-input verification, source/work checks and R155 completed-archive adapters.
- [export_orientation_mixture_r155.py](../../../../scripts/export_orientation_mixture_r155.py): private reference authentication, original-view export and saved-array scoring.
- [build_orientation_mixture_r155_notebook.py](../../../../scripts/build_orientation_mixture_r155_notebook.py): source-bound six-cell notebook generation.
- [audit_orientation_mixture_r155.py](../../../../scripts/audit_orientation_mixture_r155.py): reproducible static/synthetic independent review.
- [Runner tests](../../../../tests/test_orientation_mixture_r155.py) and [exporter/notebook tests](../../../../tests/test_export_orientation_mixture_r155.py): focused contract and mutation checks.

Historical R150 training, state and trace modules remain unchanged. R155 reuses their native epoch-boundary recovery and nuisance observation mechanisms while recording a distinct execution identity. Its completed-archive adapter rejects R150 receipts.

## Reproduce preparation checks

Run from the repository root in a Python environment with the preparation dependencies, including NumPy. The checkout must contain the exact tracked runtime closure; a sparse checkout missing inherited protocol/data files will fail authentication. Restore those exact Git objects rather than weakening a pin. These commands do not need a GPU or load a detector:

```bash
python3 -B -m unittest discover -s tests -p 'test_orientation_mixture_r155.py' -v
python3 -B -m unittest discover -s tests -p 'test_export_orientation_mixture_r155.py' -v
python3 -B scripts/orientation_mixture_r155.py budget
```

The tests include exhaustive schedule coordinates, mixed-batch shared-input rejection, actual synthetic per-image byte hashing, nuisance mismatches, target visibility, source coverage, reference bindings, completed-archive isolation and notebook compilation. Synthetic tensor stand-ins do not replace native Torch validation.

Rebuild a review copy in a fresh private directory. The command preserves the repository notebook and executes none of its cells:

```bash
R155_REVIEW_DIR="$(mktemp -d "${TMPDIR:-/tmp}/r155-preparation.XXXXXX")"
python3 -B scripts/build_orientation_mixture_r155_notebook.py \
  --source-commit b53bde3c19ea8e852b00ce0bf0dbc342376201b5 \
  --output "$R155_REVIEW_DIR/baomai_orientation_mixture_r155.ipynb"
sha256sum "$R155_REVIEW_DIR/baomai_orientation_mixture_r155.ipynb"
```

The resulting SHA256 should equal the notebook binding above. Existing output files are preserved by default; use a fresh review directory for another build. `--draft` instead creates an explicitly disabled preparation draft with no claimed runtime commit.

### Owner-only independent reference audit

The complete independent audit also authenticates the private R154 reference inputs. Set `R155_PRIVATE_ROOT` to the authorized private R154 evidence directory. It must contain these relative paths:

- `frozen/cassette-evaluation-reference-r154.zip`
- `recovered/return/work/staging.json`
- `recovered/source-inputs/` with the authenticated original reference labels.

Then run, using a fresh output path:

```bash
R155_PRIVATE_ROOT="/absolute/path/to/private-r154-evidence"
python3 -B scripts/audit_orientation_mixture_r155.py \
  --repo . \
  --private-root "$R155_PRIVATE_ROOT" \
  --runtime-commit b53bde3c19ea8e852b00ce0bf0dbc342376201b5 \
  --output "$R155_REVIEW_DIR/independent-audit.json"
```

This command reads private labels and the capsule but performs no camera-image decoding, checkpoint loading, detector forward or training update. It checks all 3,955 schedule coordinates, shared-input contracts, fixed-policy declarations, the six unexecuted notebook cells, the source closure, inherited native trainer methods and exact R154 reference compatibility. Public receipts contain aggregate checks and hashes; source identities and label contents remain private.

## Fixed experiment contract

| Property | Fresh reference | Fresh candidate |
|---|---|---|
| Six slots | `[-20,0,+20,-20,0,+20]` | `[-20,0,0,0,0,+20]` |
| −20 / 0 / +20 presentations | 1,318 / 1,319 / 1,318 | 659 / 2,637 / 659 |
| Sources | F113, including all ten empty photographs | Same |
| Passes / presentations | 35 / 3,955 | Same |
| Batches / optimizer updates | 1,995 / 76 | Same |
| Initialization | Same authenticated R144 final EMA; fresh optimization state | Same |

The common phase is `(epoch_one_based - 1 + source_sorted_index % 6) % 6`. There are 2,637 shared-angle presentations and 1,318 changed presentations. Shared slots must have identical final per-image input and label descriptors even in mixed batches. Changed slots may legitimately have identical tensors, so inequality is not required. Unknown corner slots stay unknown; flips swap complete endpoint records. Rotated rectangle enclosures remain approximate targets under the inherited sampled qualification.

The primary all-C30 flag requires neither candidate misses nor extras to increase against the fresh full-dose control, with at least one decreasing. The separate preservation flag requires other-29 joint improvement and no increase in dominant-photo misses. The saved R150 zero-only comparison uses R154's same-reference other-29 **36 / 64** counts; it remains historical. No unreplayed R144 superiority flag is produced. Five-pixel bins remain descriptive.

## Separate private reference and current handoff boundary

The immutable source split remains C30/910. Scoring uses the separately sealed `R154-C30-911` reference: 30 photographs, 911 fronts, 1,659 known endpoints and 772 complete pairs. Its capsule permits exactly one appended front while preserving all original rows and the F113 source membership.

| Private artifact binding | Value |
|---|---|
| Generic archive filename | `cassette-evaluation-reference-r154.zip` |
| Archive bytes / members | 38,302 / 32 |
| Archive SHA256 | `dc9fb6ee357f56778733637d9d6cb08d4e4e500be84d99665b37bc38faef93db` |
| Manifest SHA256 | `f30aa9057d9aba289b0899666a44ec35a200d00d3490cfe89f4ee2012a387a64` |

The ZIP is saved in Library. Automatic approval review blocked its transfer to Drive, so that external transfer remains pending explicit user authorization. No private Drive identifier, source-image identifier or exact reference row is embedded in this public guide.

For the future notebook run, the authenticated R144 `last.pt` and this generic ZIP must be available in mounted MyDrive. Cell 2 selects matching bytes by hash and stages the reference before any pilot. It does not substitute another checkpoint or reference version. The notebook carries the remaining preparation, gates, measured runs, fixed export and evidence delivery in six cells.

## Native stages still pending

Each new arm must pass a CPU320 pilot, a fixed-batch 1472 GPU pilot and independent-process `1→2` and `3→4` continuation checks against an uninterrupted four-pass prefix with the same 35-pass horizon. A100 is preferred; L4 is accepted only if the real gate succeeds. Old R150 gate bundles cannot certify R155.

A fresh execution plans 70 measured full-resolution passes, 14 GPU gate pass equivalents and two CPU320 pilots, followed by 60 original-view CPU FP32 detector forwards. Both measured arms finish before C30 export. Full FP32 recovery states retain pending gradients, accumulation position, loader and RNG state; a native half-EMA inference checkpoint alone is insufficient for exact continuation. Failures and additional work are preserved rather than silently restarted or removed from accounting.

No native stages have been executed for this preparation. C30 remains reused developmental evidence, the contrast has one seed and one ratio, and no detector is adopted by this release.

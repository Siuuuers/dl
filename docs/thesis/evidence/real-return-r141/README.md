# R141: authenticated R139 return and saved-output diagnosis

The completed [PR219](https://github.com/Siuuuers/dl/pull/219) is fixed at commit `38da7bbfaebd45f3875b82f072085382c5909d8f`. The primary paired result is **10 misses / 19 total extras → 12 / 14**. There are two recovered fronts and four lost fronts. The historical R127 7/19 is a different comparator. Read [the research interpretation](../../research-real-return-r141.md) for the complete tradeoff, limitations and next question.

R141 performs **zero new model forwards, backward passes, optimizer updates or checkpoint deserializations**. It does not tune a threshold, modify a training annotation, create a fused output policy, change an application default or merge a PR.

## Evidence

| File | Content |
| --- | --- |
| `training-return-audit.json` | 613,484 passed assertions across public/native source bindings, continuation declarations, complete slot orders, recorded inputs and target exposure |
| `TRAINING_AUDIT.md` | Verification scope, actual transformed coverage, continuation and timing limitations |
| `failure-diagnostic-public.json` | 1,489 passed checks, all head/role/reference metrics, changed identities, failure stages, geometric extra categories and reference-aware union bounds |
| `FAILURE_DIAGNOSIS.md` | Readable case-level diagnosis and the limits of head selection |
| `report-manifest.json` | HTML identity and original-image bindings |
| `report-source-audit.json` | Original PNG byte checks, case inventory and twenty-image totals |
| `report-control-audit.json` | Execution of actual inline report JavaScript against a parsed DOM, with 84,177 assertions |
| `next-study.md` | Original prospective selector specification; completed separately in [R142](../../research-head-selector-r142.md), with 12/14 to 9/18 and no adoption |

The original compact PR219 derivative remains at `../training-real-r139/final-return/r139-final-verified-diagnostics.zip`. Its SHA-256 is `b5d50cb9cf71276a7313c23fe61803c9e224c1dbc6b2f30b6928dc4f6cc0704a`.

The authorized private native diagnostics ZIP is `baomai-training-real-r139-diagnostics.zip`, 152,311,320 bytes, SHA-256 `c34df53a6b33a3a917a475a1815a9218af04acf5585f471d7a2175d37ec3da13`. Its 541 members contain the source, labels, complete consumed traces and saved evaluation arrays. No checkpoint payload is needed by the R141 audits.

Original photographs, full labels, raw prediction arrays, private file identifiers and checkpoint payloads are not copied into this public derivative. The public case ledger omits original-coordinate annotations and selected prediction records. The private case ledger is regenerated from the authenticated input for the HTML review. Hash verification checks data integrity, not independent image annotation or the physical truth of a reference.

## Reproduce the numerical audits

Use a fresh output directory. The training-return audit uses the Python standard library. The saved-output diagnostic additionally uses NumPy and the unchanged project label/scoring modules named in its source receipt. Neither imports Torch or a model. The recorded NumPy and Python versions are included in the diagnostic JSON.

```bash
python scripts/audit_r139_return_r141.py \
  --repo /path/to/dl \
  --public-zip /path/to/r139-final-verified-diagnostics.zip \
  --native-zip /path/to/baomai-training-real-r139-diagnostics.zip \
  --output /fresh/training-return-audit.json

python scripts/diagnose_r139_return_r141.py \
  --repo-root /path/to/dl \
  --native-root /path/to/authenticated/native \
  --archive /path/to/baomai-training-real-r139-diagnostics.zip \
  --output /fresh/private/failure-diagnostic.json \
  --public-output /fresh/failure-diagnostic-public.json
```

The diagnostic independently replays the native above-0.25 admitted subset, not the entire below-cutoff 0.001 alternate-head NMS pool. Original-coordinate reconstruction, postclip suppression, independent matching and original-scorer comparison cover all 80 role/head/image records. Both R116 and R111 use the same recorded forwards. A maximum bipartite match on both heads is a label-aware capacity check, not an inference implementation.

## Rebuild the visual review

The standalone `cassette-real-data-r141.html` is privately saved with the delivered review. It contains thirteen authenticated, unchanged original PNGs and forty-seven case entries: fourteen distinct missed/recovered front identities, fourteen candidate extras and nineteen reference extras. All twenty photographs remain in its numerical table. The case browser supports original pixels, reference annotations and each primary model's outputs, with full-image/focused views and a measured-data download.

Supply the original PNG files whose identities appear in `report-manifest.json`. Their byte digests must agree with the native staging records and evaluation traces. The generator embeds those original bytes and draws separate SVG overlays without resampling them.

```bash
python scripts/report_real_return_r141.py \
  --native /path/to/authenticated/native \
  --images /path/to/authenticated/original-pngs \
  --public-zip /path/to/r139-final-verified-diagnostics.zip \
  --diagnostic /fresh/private/failure-diagnostic.json \
  --training-audit /fresh/training-return-audit.json \
  --output /fresh/cassette-real-data-r141.html
```

The delivered HTML is 13,005,624 bytes, SHA-256 `73bd1f2e5888097240971d48c29b7fc5ef365ba58742c5b660a86701a3c0ba9f`. Native browser rendering was unavailable because the installed Chromium launcher lacked its browser binary. Actual inline JavaScript was executed in Node against DOM objects reconstructed from the generated HTML. The check exercised 409 case/view combinations, 13,783 rectangle coordinates, 24,912 available-point checks and the navigation/download handlers. This does not certify native desktop/mobile layout.

The exact report audit sources are also included. Run them in sequence on a fresh private audit directory, which temporarily contains the parsed HTML and embedded photographs:

```bash
python scripts/audit_real_return_report_r141.py \
  /fresh/cassette-real-data-r141.html \
  --images /path/to/authenticated/original-pngs \
  --out /fresh/private/report-audit

node scripts/audit_real_return_report_r141.cjs /fresh/private/report-audit
```

## Interpretation limits

The final training audit checks 28,200 shared presentations and 200 deliberate substitutions. Recorded tensor descriptors and target arrays match under the declared controls. It does not recreate every original pixel tensor or load the full model/recovery state. The existing exact-continuation proof covers independent-process same-role boundaries 1→2 and 3→4 on the recorded runtime, not a new reproduction of every later restore.

Keep source target counts, retained targets and final visibility groups separate. The new bank's 8,600 source presentations yield 8,572 retained targets, including 93 zero-known and 25 shorter-side-at-most-twelve-input-pixel targets. Existing augmentation therefore supplies some of that regime, despite the source-bank composition. These repeated exposures do not measure independent visual diversity or establish the cause of any miss.

The same twenty development images have been repeatedly used and share a source recording with part of TRAIN. One paired seed, two annotations of shared outputs and exact software accounting do not establish unseen-recording generalization. The source-bound R100 manuscript remains unchanged.

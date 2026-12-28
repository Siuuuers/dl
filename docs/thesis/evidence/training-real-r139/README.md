# R139 execution evidence

28 December 2026, Asia/Hong_Kong.

## Outcome and source

The fixed-budget data comparison is implemented. Both final native CPU passes and their local checkpoint backups pass. **There is no new recognition result, GPU execution or completed 200-pass arm.** See [the research note](../../research-training-real-r139.md) and [the notebook](../../../../notebooks/baomai_training_real_r139.ipynb).

The notebook and final CPU execution use immutable code commit `ecac5cb40ffa6524807f665dabad4ed68c555c91`, tree `1687a02b6bc6628a4c73fc6c0d09a904eb77b612`. The [publication map](publication-source-map.json) explains the earlier engineering version's identical local/published trees. Notebook and documentation publication is a later commit; the executed code remains pinned.

## Evidence map

| Evidence | Purpose |
| --- | --- |
| [protocol.json](protocol.json), [bank-manifest.json](bank-manifest.json) | Frozen one-photo treatment, exact source bytes and controlled budget |
| [execution-summary.json](execution-summary.json) | All four executed CPU arms, scope, source pins and counters |
| [baomai-training-real-r139-diagnostics.zip](baomai-training-real-r139-diagnostics.zip) | Full final staging/provenance, both exact traces, source scripts, actual receipts/logs, labels/YAML and native CSVs |
| [archive-inventory.json](archive-inventory.json), [delivery.json](delivery.json) | Exact 515-member archive inventory, hashes and explicit pilot-only scope |
| [native-pilot-v2-audit.json](native-pilot-v2-audit.json) | Independent source-row accounting, paired tensors, numeric point and original-pixel replay |
| [epoch-backup-v2-audit.json](epoch-backup-v2-audit.json) | Actual persisted native checkpoint/index/trace/source/receipt bindings |
| [pilot-v1-v2-numerical-comparison.json](pilot-v1-v2-numerical-comparison.json) | Byte-identical consumed traces across engineering hardening; no independent seed claim |
| [native-pilot-v1-audit.json](native-pilot-v1-audit.json), `cpu-v1/` | Earlier executed engineering pair, exact receipts and source/staging records |
| `cpu-v2/` | Final receipts and source/staging records outside the ZIP for convenient review |
| [notebook-final-source-smoke.json](notebook-final-source-smoke.json) | Actual clean sparse-checkout/source-plan exercise of the released notebook pins |
| [sampler-fixture/native-loader-fixture.json](sampler-fixture/native-loader-fixture.json) | Two actual native-loader passes using synthetic 32×32 tensors, without a model |
| [source-target-exposure.json](source-target-exposure.json), [independent-source-exposure-audit.json](independent-source-exposure-audit.json) | Prospective repeated source-row counts, separately recomputed |
| [bank-descriptive-sizes.json](bank-descriptive-sizes.json) | Ten new one-known fronts, none with shorter source side at most twelve pixels |
| `audit-scripts/` | Exact independent audit implementations; some retain this execution workspace's absolute paths |

The v1 consumed files have exactly the same bytes as the corresponding v2 trace files in the diagnostics ZIP, so they are stored once. Each v1 receipt retains its original trace hash. Its staging/source records and logs remain separate. The CPU pilot checkpoints were generated and their bytes were verified but are not versioned here; they are disposable engineering outputs, not selected recognition models. The final notebook's complete recognition bundle will include final trained models only after the full pair and evaluation pass.

## Executed scope

Each final CPU arm consumes 142 images in 36 batches, makes thirteen optimizer updates, validates twenty native monitor images and saves epoch one under a configured 200-pass recipe. All thirteen empty photographs are presented. The candidate's sole new photo retains all 43 rows and 76 known corners; ten unknown slots stay unknown. Native affine filtering drops 36 old rows per arm at size 320. The independent audit rehashes all bank target arrays, reconstructs keypoint coordinates and replays its consumed image tensor byte-for-byte. It makes no model call.

The older engineering pair and final backup-enabled pair together contain 144 instrumented training forwards, twelve EMA validation forward calls and 52 updates. These are engineering executions, not four independent recognition experiments. Final checkpoint tensors were not compared across versions. The fixed full-resolution evaluation has not run.

The required GPU pilot uses size 1280 and must separately establish actual retained-row coverage, runtime, memory and pairing on that device. Local checkpoint persistence does not establish Google Drive filesystem behavior. Partial optimizer continuation and completed-arm restoration remain unsupported.

## Reproduce the release pilot

Use the source-pinned notebook for installation, authenticated downloads, staging and native gates. Its default Run all is bounded to paired CPU/GPU pilots and diagnostics. After the measured GPU estimate, the full-training checkbox can start the fresh matched comparison directly.

For CLI use, check out the pinned code and run `source-check`, `download`, `prepare`, then `run-pair --mode cpu-pilot` with separate source, work, input-cache and backup directories. The notebook supplies the exact command arguments. The historical frozen scripts remain unchanged.

Native monitor CSVs use the inherited 664-row dataset. They are pilot diagnostics, not a replacement for final fixed-operating-point scoring against R116's 666 fronts. The final comparison uses the same 40 original-image forwards for R116 and R111, preserves both output heads and reports misses/extras and corner coverage without a post-outcome threshold search.

## Interpretation

The 200-pass plan has 7,200 batches, 28,400 image presentations and 463 expected native updates per arm. The treatment reallocates 200 old nonempty-image slots to one reviewed photo and protects the empty photos. It changes object exposure as recorded: zero-known source presentations fall by 209. No new zero-known or at-most-twelve-pixel one-known fronts are introduced. This is a narrow data contrast with one seed and reused development material, not evidence that data scarcity caused all remaining errors.

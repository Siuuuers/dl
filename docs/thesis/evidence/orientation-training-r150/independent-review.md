# R150 independent source review

The review is performed by another assistant agent. It is not independent
human adjudication, a GPU execution, or an independent reproduction of the
future training result.

## Scope

The review examines the new training, state, augmentation-trace and export
code, followed by the six-cell notebook builder and inherited bootstrap
helpers. The reviewed design uses identical R144 weights, a fresh optimizer
and criterion schedule, equal F113 presentations, the same canvas, and a
fixed source-phase finite-angle treatment. The source review distinguishes
warm-start fine-tuning from R144 optimizer continuation.

The private initial source-review record has SHA256
`49397141ccb786526a14498278756bee707c7843b5a40bb750344e7c4b2ae557`.
The subsequent notebook/restart review has SHA256
`b3035ffba9db99ec873d1373881189420880a06cae119ec3b6e1284b43ed47b0`.
Each record identifies its inspected file snapshots. The separate
pre-execution seal binds the complete source closure used for execution.

## Concrete issues corrected before the first source seal

| Finding | Resulting behavior |
|---|---|
| Native identity-affine staging probe lacked required original shape | Probe supplies the pinned native shape contract |
| Stage counts alone did not establish exact F/C membership | Each staged record and path is rebound to the immutable role audit |
| Input-label identity did not prove post-native retention | Actual full-resolution consumed target counts and visibility-slot hashes are checked |
| Recovery pointer could name a pruned generation | Publication preserves and verifies the committed destination before setting the pointer |
| Repeated final-epoch publication could remove the earlier usable epoch | Retention protects distinct epochs, including the preceding resumable boundary |
| Export/scoring entry point was not explicitly bound into the source closure | Exporter and its local dependencies enter the complete source mapping |
| Paired exports could have different runtime contracts | Scoring requires equal recorded export runtimes |
| Arm-prefixed prediction IDs made an ownership statistic misleading | Gained/lost reference identities remain; spurious same/different owner counts are removed |
| Criterion schedule needed an execution-boundary check | Actual head-loss weights and counters are checked and included in recovery |
| Failed export receipt blocked notebook retry | Failed/partial export evidence is archived durably before retrying only that arm |

The notebook review also checks that completed arms restore their bound
pilot/proof bundles, source files are verified against an immutable commit,
and final ZIP inventories are checked before publication. A completed but
inconsistent artifact fails verification rather than becoming a successful
result by existence alone.

## Synthetic and execution boundaries

The reviewer inspects the four synthetic test definitions, including the
unknown-slot rejection and repeated-final-generation cases, but does not
claim to have run them. The executing agent and root run the tests in the
local environment; that evidence is recorded separately.

The initial source review finds no remaining static freeze blocker. That
does not establish runtime correctness. Local CPU pilots and independent
process forks must be reported as actual executions with their input size,
package/runtime identity and failures. Full-resolution GPU pilots and
same-runtime continuation proofs remain mandatory in the notebook before
the two measured 35-pass runs.

The planned fresh GPU workload is 70 measured passes plus 14 software-gate
pass equivalents. Two CPU320 pilots and 60 forwards for the two completed
original-view C30 exports are additional. Failed attempts and repeated work
after interruptions must remain separately visible.

## Post-seal warm-start assertion correction

The first execution stopped before a training batch because the saved
inference toggle was incorrectly treated as proof of training capability.
The independent review checked the pinned native `Detect.forward`,
`PoseModel.init_criterion`, R104 architecture contract and QFL loss source.
The native training return supplies both raw branches before consulting the
inference toggle. The correction therefore preserves the saved false
toggle while checking the actual architecture and loaded-state identity.

The reviewed implementation retains the exact checkpoint and loaded FP32
state digests, 879 state tensors, all five one-to-one branch modules, and
the unfused model. All ten primary/alternate head modules must contain
trainable parameters. An observational hook requires both complete FP32
gradient-bearing raw outputs on every training batch. The counter is
verified and restored; hooks are removed before native serialization.

The private correction-review receipt has SHA256
`1c51aca4157cf5d5c50f469eb3397529433783488f1160739dc3736db44c9abf`.
It reviews trainer SHA256
`e8d9c77027f718a684b611f4dd16789a1b3ee988c3cda406110447a52d242335`.
This reviewer did not load the checkpoint or execute the tests. The
executing agent separately passed five synthetic tests and a checkpoint
regression with zero forwards or optimizer updates. The unchanged
scientific protocol, preserved failure and fresh source seal are recorded
in [implementation-amendment-02.json](implementation-amendment-02.json) and
[pre-execution-seal-02.json](pre-execution-seal-02.json).

## Review of the executed-evidence summary

The separate reviewer inspected the private summary generator without
executing it. Its count check separates the two pilots, the four-pass
baseline, and the one new pass in each restored fork. The successful
local total is eight physical passes, 456 training forwards, 904 image
presentations and 51 updates. The stored prefixes in the fork receipts
are not additional executions.

The review requested explicit binding of the stored pair receipt and the
first-pass reproduction receipt to their actual inputs. It also requested
fresh-process wording to distinguish repeated execution of the same
trainer from an independently implemented numerical audit. These changes
apply to the private evidence summarizer; they do not change the sealed
runtime source or scientific protocol.

The executing agent then completed both restart branches and generated
[software-validation.json](software-validation.json) only after all
receipt, component and trace checks passed. The local proof covers the
candidate at 320 pixels. Both full-resolution GPU proofs and the C30
comparison remain pending.

The root's final artifact check verifies all 141 source-file identities,
five run receipts, both recorded component/trace comparisons, and all 23
local links in the new notes and evidence indexes. It independently
recomputes the physical-work totals from the saved trajectories. This is
file/record verification with zero model loads or forwards, not a second
training execution. Its private receipt has SHA256
`973fcdb94082b119710e18914b21ea87543e09a942f640081f2219151793f53e`.

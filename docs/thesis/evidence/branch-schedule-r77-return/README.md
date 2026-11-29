# R77 seed-47 return: independent verification and paired interpretation

This directory preserves the compact returned evidence, independent replay, and
descriptive comparison with the frozen R76 seed-46 pair. R77 changes the paired
training seed from 46 to 47. Its treatment remains native branch-weight decay
versus a constant one-to-many weight. The checkpoint initializer, labels,
architecture, loss implementation, final-epoch selection, and inference rules
remain fixed.

## Provenance and audit scope

- Return: [PR160](https://github.com/Siuuuers/dl/pull/160), immutable head
  `f81fa28d41b189cb961467558190c193ca5cf72c`.
- Training source: `4587a24b1b94d8668f2665a6a26a73e29b57d293`.
- Published notebook: `fb19fa16499f0eabefe54e187342b14f15e0f454`, SHA-256
  `badac46a63c41e5a2905ad18166b9f6fe40c0bf048c6b48801cb893b85037b2c`.
- Evidence ZIP: 3,806,365 bytes, SHA-256
  `40b48566cb148213c651718b3545e1323f23e98cd4c099b222f856add801c7b9`.
- Actual training seed: 47. The separate, unchanged CPU implementation guard
  uses fixture seed 46; it is not the training or recognition experiment.

`verify-execution-contract-independent.py` uses the standard library and does
not import the project implementation. It verifies all seven returned Git
blobs; all 144 ZIP members; the exact source closure of 100 scripts and 23
protocol/label files; the unchanged 118 inherited R76 source files; complete
actual trainer settings; and the explicitly declared seed-only recipe change.
The two checkpoint byte streams are reconstructed, hashed, and ZIP-CRC checked
without unpickling either checkpoint. Each is 21,704,750 bytes.

The recorded full runs each contain 30 epochs, 1,050 consumed batches, 4,110
image presentations and 78 optimizer updates. The independent audit reconstructs
the expected optimizer indices and checks 2,104 consumed schedule records,
including the four-batch resource trial. Within the seed-47 pair, initialization,
per-epoch sample order, and consumed augmented-input hashes match. Across the
two paired seeds, initialization remains identical while all 30 epoch-order and
all 30 consumed-input hashes differ. The returned runtime records match across
seeds.

These are checks of immutable artifacts and recorded execution. No training,
detector forward, native NMS kernel, or numerical gradient computation was rerun
for this audit. The outer upload ZIP is absent from Git, so its reported hash is
not independently verified.

`verify-outcomes-independent.py` adapts the frozen R76 independent scorer by
changing only the R77 archive/protocol paths and receipt identities. Scoring
arithmetic is unchanged. It reconstructs reflection, common postclip
suppression, mutual box association, coordinate averaging, greedy reference
matching, duplicate/other extras, and corner outcomes from 2,794 archived native
records. All 16 reference/arm/view comparisons, 320 image scores and 10,568
reference-case rows match the returned results. The largest floating-point
difference is `8.881784197001252e-16`.

## Primary corrected reference: results stay paired within each seed

All rows use the same 20 development photographs, 658 visible-front references,
and 583 references with two observed lower corners. Duplicates are included in
extras. Two-view averaging changes corner coordinates while preserving the
original boxes and detection outcomes.

| Seed | Training schedule | Misses | Extras | Duplicates | Other extras | Original pairs within 5 px | Two-view pairs within 5 px | Two-view pairs within 10 px |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 46 | Native decay | 18 | 51 | 15 | 36 | 571/583 | 573/583 | 583/583 |
| 46 | Constant one-to-many weight | 16 | 46 | 12 | 34 | 568/583 | 570/583 | 583/583 |
| 47 | Native decay | 15 | 54 | 14 | 40 | 570/583 | 571/583 | 583/583 |
| 47 | Constant one-to-many weight | 16 | 52 | 11 | 41 | 570/583 | 573/583 | 583/583 |

The seed-46 detection benefit does not repeat: its two recovered references,
`new_000008/R007` and `new_000010/R032`, are respectively detected by both
seed-47 arms and missed by both seed-47 arms. Seed 47 gains no primary reference
and loses the one-known-corner front `new_000090/R039`. Its native control retains
a box at IoU 0.613497 and confidence 0.262405. The candidate's best retained box
has confidence 0.738623 but IoU 0.456579. The native matched box's observed left
corner error is 0.268799 px in the original view and 0.798142 px after averaging.
The hidden right corner remains unavailable in the reference.

The returned native record pool does not preserve every decoded pre-confidence
and pre-NMS candidate. This evidence establishes the final box-match outcome;
it does not establish which internal confidence or suppression stage produced
the candidate miss.

## Corner thresholds and continuous errors answer different questions

Seed 47 has two two-view threshold gains and no losses:

| Reference | Native maximum corner error | Candidate maximum corner error |
|---|---:|---:|
| `new_000010/R027` | 5.249173 px | 4.912891 px |
| `new_000087/R054` | 5.166701 px | 4.972801 px |

Both references remain matched with accepted endpoints. Their cross-arm boxes
are mutual geometric best matches, with IoUs 0.991630 and 0.989225, respectively.
Each selected original/reflected association has exactly one eligible partner
in both directions. The observed threshold changes are coordinate changes,
without a box-match or reflection-association switch in these cases.

The original-view count is unchanged at 570: `new_000010/R020` improves from
5.648556 to 4.897178 px, while `new_000056/R018` worsens from 2.812920 to
6.272050 px. These two cases also retain mutual-best cross-arm boxes and unique
eligible reflected partners. All 583 complete-reference matched boxes are
mutual geometric best matches across arms in each seed. This geometric
correspondence does not prove persistent decoded-anchor identity.

The two-view mean of the maximum error of the two corners moves in opposite
directions across the paired seeds:

| Seed | Native mean | Candidate mean | Candidate minus native | Pairs improved / worsened |
|---|---:|---:|---:|---:|
| 46 | 2.120478 px | 2.112123 px | -0.008355 px | 324 / 259 |
| 47 | 2.155257 px | 2.171366 px | +0.016109 px | 249 / 334 |

Thus the seed-47 increase in the number within 5 px coexists with a slightly
higher overall mean error. Neither statistic replaces the other.

## Partial fronts and duplicate attribution

The complete-pair denominator excludes 75 references. Coverage by observed
corner count remains explicit:

| Seed and arm | Zero known corners matched / 18 | One known corner matched / 57 | Two known corners matched / 583 |
|---|---:|---:|---:|
| 46 native | 13 | 44 | 583 |
| 46 constant | 14 | 45 | 583 |
| 47 native | 13 | 47 | 583 |
| 47 constant | 13 | 46 | 583 |

Twelve references are missed by all four models, and 20 are missed by at least
one. Exact identifiers and the per-run missed sets are retained in
`two-seed-case-analysis.json` for the separate size/brightness investigation.

The aggregate duplicate decrease of three occurs in both seeds, but the local
changes differ. The diagnostic assigns each duplicate once to its highest-IoU
already-matched reference and retains all eligible owners. This attribution is
not a persistent prediction identity across models.

- At seed 46, duplicate-owner counts fall at `008/R011`, `009/R050`, `059/R018`
  and `089/R041`, while rising at `089/R043`.
- At seed 47, counts fall at `009/R050` (2 to 1), `010/R024` (1 to 0), and
  `011/R058` (1 to 0).

Only the `009/R050` decrease occurs in both pairs. Seed 47 also has one more
other extra and one more missed reference. The duplicate reduction therefore
does not establish a uniform or recall-neutral improvement.

## Sensitivity and decision

All four reference versions remain replayed. Under the older r50 boundary,
seed 47 has 12 misses in both arms; under the corrected r73 boundary it has 15
versus 16. Under frozen666 and supplied664, its candidate loses
`new_000057/R013`; no corresponding detection gain occurs. These comparisons
remain sensitivity analyses, not substitutes for the corrected primary target.

The constant-weight schedule has not earned promotion. Retain the native
schedule and the unchanged inference design while examining the persistent
partial-front misses and unmatched outputs. Two paired seeds with a fixed
initializer on repeatedly reused development photographs establish neither
seed stability nor independent-capture generalization, and do not identify a
gradient-conflict mechanism.

## Reproduction and file roles

Preserve the seven returned files from the pinned PR160 tree in a `pack`
directory. After the contract audit verifies the archive, extract that verified
evidence ZIP into an `evidence` directory. Run from the repository root:

```bash
python docs/thesis/evidence/branch-schedule-r77-return/verify-execution-contract-independent.py \
  --pack /path/to/pack --repo /path/to/dl \
  --output /path/to/independent-execution-contract.json
python docs/thesis/evidence/branch-schedule-r77-return/verify-outcomes-independent.py \
  --pack /path/to/pack --evidence /path/to/evidence \
  --output-dir /path/to/independent-outcomes
python docs/thesis/evidence/branch-schedule-r77-return/analyze-two-seeds-independent.py \
  --repo /path/to/dl --evidence /path/to/evidence \
  --replay /path/to/independent-outcomes \
  --contract /path/to/independent-execution-contract.json \
  --output /path/to/two-seed-case-analysis.json
```

The contract audit needs the return, source, and notebook-publish Git objects.
The numerical replay needs NumPy; the contract and case analysis use the
standard library. None needs Torch or Ultralytics. The new files leave all
frozen R76 evidence unchanged.

`independent-execution-contract.json`, `independent-outcome-validation.json`,
and `two-seed-case-analysis.json` record identities and limitations. Returned
`summary.json`, native/final predictions, per-image scores, cases, associations,
suppression, source/plan/guard records, and compact training receipts remain
unaltered copies. The larger archive and checkpoint parts remain at the
immutable return commit rather than being duplicated here.

# R154 independent numerical audit

**Result: PASS.**

The independent implementation authenticated the frozen inputs and reproduced every historical, amended, and frozen sensitivity snapshot, including ownership, ordered endpoint errors, and original point slots.

## Scope and reconstruction

- No imports or calls to the production analyzer, historical scorer, label parser, or matching helpers.
- All 120 original photo/arm/head snapshots and original aggregate counts passed before amended scoring began.
- All 120 amended snapshots matched production exactly; all 116 snapshots from the 29 unaffected photographs remained unchanged.
- All 28 frozen geometries were reported and checked. This auditor independently scored all 112 affected photo/arm/head snapshots, including the nominal case; production reuses nominal snapshots and scores 108 additional snapshots.
- Every source label was rechecked. The complete new reference copy preserves the eight original affected rows byte for byte and appends one row with two unknown corner slots.

## Reference denominators

| Edition | Photographs | Fronts | Known endpoints |
|---|---:|---:|---:|
| R144-C30-910 | 30 | 910 | 1659 |
| R154-C30-911 | 30 | 911 | 1659 |

## Independently reconstructed fixed-.25 counts

| Edition | Group | Head | Arm | TP | Misses | Total extras | Duplicate extras | Returned endpoints |
|---|---|---|---|---:|---:|---:|---:|---:|
| historical | all30 | one2one | reference | 817 | 93 | 66 | 2 | 1524 |
| historical | all30 | one2one | candidate | 863 | 47 | 117 | 1 | 1616 |
| historical | all30 | one2many | reference | 843 | 67 | 104 | 0 | 1571 |
| historical | all30 | one2many | candidate | 866 | 44 | 195 | 4 | 1621 |
| historical | dominant | one2one | reference | 2 | 58 | 2 | 0 | 3 |
| historical | dominant | one2one | candidate | 57 | 3 | 4 | 0 | 103 |
| historical | dominant | one2many | reference | 26 | 34 | 4 | 0 | 46 |
| historical | dominant | one2many | candidate | 54 | 6 | 5 | 0 | 98 |
| historical | other29 | one2one | reference | 815 | 35 | 64 | 2 | 1521 |
| historical | other29 | one2one | candidate | 806 | 44 | 113 | 1 | 1513 |
| historical | other29 | one2many | reference | 817 | 33 | 100 | 0 | 1525 |
| historical | other29 | one2many | candidate | 812 | 38 | 190 | 4 | 1523 |
| amended | all30 | one2one | reference | 817 | 94 | 66 | 2 | 1524 |
| amended | all30 | one2one | candidate | 863 | 48 | 117 | 1 | 1616 |
| amended | all30 | one2many | reference | 843 | 68 | 104 | 0 | 1571 |
| amended | all30 | one2many | candidate | 866 | 45 | 195 | 4 | 1621 |
| amended | dominant | one2one | reference | 2 | 58 | 2 | 0 | 3 |
| amended | dominant | one2one | candidate | 57 | 3 | 4 | 0 | 103 |
| amended | dominant | one2many | reference | 26 | 34 | 4 | 0 | 46 |
| amended | dominant | one2many | candidate | 54 | 6 | 5 | 0 | 98 |
| amended | other29 | one2one | reference | 815 | 36 | 64 | 2 | 1521 |
| amended | other29 | one2one | candidate | 806 | 45 | 113 | 1 | 1513 |
| amended | other29 | one2many | reference | 817 | 34 | 100 | 0 | 1525 |
| amended | other29 | one2many | candidate | 812 | 39 | 190 | 4 | 1523 |

## Nominal amendment effects

Semantic confirmation of an omitted front does not force a true positive. The same confidence cutoff, IoU threshold, confidence ordering, tie rules, and accepted outputs determine whether any prediction owns the added reference.

| Head | Arm | Change in TP | Change in misses | Change in extras | Added reference matched | Existing owners reassigned | Existing matches lost |
|---|---|---:|---:|---:|---:|---:|---:|
| one2one | reference | 0 | 1 | 0 | 0 | 0 | 0 |
| one2one | candidate | 0 | 1 | 0 | 0 | 0 | 0 |
| one2many | reference | 0 | 1 | 0 | 0 | 0 | 0 |
| one2many | candidate | 0 | 1 | 0 | 0 | 0 | 0 |

## Frozen sensitivity range

All cases are retained. These are discrete sampled geometry checks; their range is not annotator precision, a probability interval, or a continuous robustness guarantee.

| Head | Arm | All30 misses, minimum–maximum | All30 extras, minimum–maximum | Added reference matches, minimum–maximum |
|---|---|---:|---:|---:|
| one2one | reference | 94–94 | 66–66 | 0–0 |
| one2one | candidate | 48–48 | 117–117 | 0–0 |
| one2many | reference | 68–68 | 104–104 | 0–0 |
| one2many | candidate | 45–45 | 195–195 | 0–0 |

## Bindings

| Artifact | SHA256 |
|---|---|
| protocol_sha256 | `1306c12867ca716367d0f5055ffebc12b138edeba857c2e9faefe7307e10f39a` |
| annotation_delta_sha256 | `86022010b4ef58500dea0f6fcb89408167ee1c39f46ac9d98dcc83e6daceaec5` |
| auditor_sha256 | `a196132ca53b46ca0f3e8f4ad6483187c0cf4adeb594010e3ad0113c8ab042b1` |
| production_public_sha256 | `ba74a723b3a574c58b0be74ec2b0780898276f32e9c3320e4e6d8a0cb125d634` |
| production_private_sha256 | `2f944fbfe47461f4a80bea0d74334ea78d9756eac9eda7ab57a97fceb2c1d891` |
| independent_private_sha256 | `d3f06aa5c4af13c44bca22dd1de3180ae326daa8c1f68468cd7b683506a2a30a` |

## Attempts and limits

Preserved failed numerical audit attempts before this successful run: **0**.


- This is independent saved-output numerical reconstruction and authentication, not a GPU rerun, a second training run, or fresh detector inference.
- Model identities are authenticated through supplied receipts and exports; checkpoint tensor bytes were not loaded or newly hashed. Native decoder selection and suppression were not rerun.
- The user's material-identity decisions and frozen assistant-placed geometry are inputs. This audit does not independently certify pixel semantics, human inter-annotator agreement, or measured annotation precision.
- Both appended corners remain unknown. The historical 1659 known-endpoint denominator and original point slots are preserved.
- The same 30 reused related photographs are retained. Reference and endpoint counts do not establish independent recordings or new generalization evidence.
- The 28 predeclared geometries are finite sensitivity samples, not an uncertainty distribution, winner selection, or continuous robustness certificate.
- R153 score-frontier intervals remain historical 910-front results. No amended frontier, unreplayed R144 comparison, model adoption, or output-group adoption is inferred.

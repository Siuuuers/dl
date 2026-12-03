# Recording provenance and prospective thin-front comparison

3 December 2026, Asia/Hong_Kong. See the [research synthesis](../../research-recording-validation-r117.md).

The user confirms that some source video recordings cross the current 142 TRAIN / 20 development split. Exact image identity remains disjoint, and the recording membership is unresolved. The existing 10 misses / 0 duplicate extras / 15 other extras is a development measurement. No new detector forward, native assignment, optimizer update or recognition evaluation is performed here.

## Evidence

| File | Purpose |
| --- | --- |
| [user-confirmation.json](user-confirmation.json) | Exact current question, answer and bounded interpretation |
| [recording-lineage-report.md](recording-lineage-report.md) | Inspected provenance, initializer history and remaining unknowns |
| [recording-lineage-audit-r117.json](recording-lineage-audit-r117.json) | Source hashes, inventory equality and header-inspection receipt |
| [recording-membership-template-r117.json](recording-membership-template-r117.json) | Exact 162-image inventory with unresolved recording/session/frame/evidence fields |
| [source/build_recording_membership_template.py](source/build_recording_membership_template.py) | Saved provenance-inventory builder, with its original inputs explicit |
| [thin-protocol/README.md](thin-protocol/README.md) | Prospective study and saved-transform findings |
| [thin-protocol/protocol.json](thin-protocol/protocol.json) | Fixed source cohort, complete native batches, estimands and future execution budget |
| [thin-protocol/augmentation-audit.json](thin-protocol/augmentation-audit.json) | Independent arithmetic on saved matrices and source labels, including both dropped fronts |
| [thin-protocol/freeze.json](thin-protocol/freeze.json) | Protocol and preparation-source hashes before detector execution |
| [thin-protocol/prepare_thin_protocol.py](thin-protocol/prepare_thin_protocol.py) | Preparation arithmetic only, with no model or assigner imports |

## Verification

The [editorial review](review/editorial-review.json) binds the reviewed documents and checks their claim scope, links and protocol consistency. The [independent thin-protocol review](review/thin-protocol-review.json) re-derives the ten-source cohort from all 142 labels, checks the seven complete batches from the recorded augmentation trace and reconstructs the two dropped boxes using separate scalar affine arithmetic. Its [standard-library reviewer](review/review_thin_protocol_r117.py) performs no model or native assignment calls. The [root delivery check](review/root-delivery-validation.json) records output reproduction, format checks and preservation of prior Git blobs.

## Interpretation

The recording inventory does not assign groups from the `new`/`old` buckets, filename order, visual similarity or export time. Partial externally verified memberships can be added in a later version, preserving the current empty template and evidence. A null recording value means unknown and must not be treated as a unique independent group.

The thin-front protocol is a separate TRAIN mechanism study. Its ten source targets include eight survivors and two boxes transformed fully above the image in the saved pass. The selected seven full batches contain 28 photographs and 907 targets per checkpoint. Fourteen detector forwards are planned across the two checkpoints, but none has been run. A dedicated reviewed runner, regenerated tensor parity and execution-input freeze remain prerequisites.

The original model card already documents use of these 20 development photographs for epoch-173 checkpoint selection. A future recording-held-out comparison must consider that history as well as later fine-tuning. Newly grouping the inspected collection does not make it an untouched final test. The source-bound R100 manuscript and all earlier evidence receipts remain intact.

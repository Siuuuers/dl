# R101 annotation and frozen-output validation

**Result: pass.** Independently parsed the R73 and R101 label text, compared their bytes with Git HEAD and the recorded hashes, and checked the saved output records against their source archives. No labels were changed by this audit.

## Amendment fidelity

- All four amended references match the mark-mapping proposal. The other **654 rows are byte-for-byte unchanged**.
- Unmarked fields within amended rows are unchanged apart from normalized-text serialization: maximum observed coordinate difference **0 original pixels**. Maximum discrepancy from any requested coordinate is **3.2e-10 pixels**.
- All R73 reference files and their manifest match their tracked Git HEAD bytes. No tracked historical-reference or training-label changes are present.
- The revised set contains **20 images, 658 fronts, 1,224 known individual corners and 583 complete pairs**. R013 changes zero-known to one-known; the complete-pair denominator stays 583.

## Frozen outputs and transfer sensitivity

All eight saved output sets preserve their output counts before and after re-scoring. For the three PDF models, every exported prediction coordinate, score, keypoint and class matches its frozen source record, in the same order. No model was run.

The grid includes exactly the nine changed coordinate components across three images, excludes visibility flags and keeps all unmarked fields fixed: **9 + 243 + 9 = 261** image/reference positions and **2,088** model/image replays. The saved grid reports constant miss, duplicate and other-extra counts for all eight models. Some five-pixel corner counts vary. This audit checks component selection and the saved result; it does not independently repeat the complete matching grid.

## R032 and prediction P036

The source photograph and the human mark identify the narrow fragment between the gripper jaws. The old broad box includes gripper material. The same already-returned prediction changes category solely because the reference box is corrected.

| Model | Output score, unchanged | IoU with R73 | IoU with R101 | Category change |
|---|---:|---:|---:|---|
| main_qfl | 0.256693 | 0.184813 | 0.555189 | other extra → matched R032 |
| fresh_reference | 0.259594 | 0.181955 | 0.561588 | other extra → matched R032 |

Both predictions remain above IoU 0.5 when R032 xmin is individually set to 691, 693 or 695. Their boxes and scores do not change. Both true lower corners of this fragment remain unavailable. Passing the overlap criterion does not establish exact visible-extent reproduction.

The precise checks, source digests, per-file hashes and numeric IoUs are recorded in [annotation-validation.json](annotation-validation.json). The interpretation is a reference effect and must remain separate from any claim of learned recognition improvement.

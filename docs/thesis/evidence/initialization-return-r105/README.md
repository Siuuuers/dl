# R105: PR181 return and saved-output evidence

Completed 2 December 2026, Asia/Hong_Kong. Read the [research note](../../research-initialization-return-r105.md) for the decisions and scientific limits. This folder records the audit of both R104 initialization arms and three subsequent fixed-output diagnostics. It contains no new trained checkpoint. All work here uses returned files and original image pixels, with **zero model deserializations, forwards or optimizer updates**.

## Immutable inputs

| Item | Identity |
| --- | --- |
| Returned PR | [PR181](https://github.com/Siuuuers/dl/pull/181) |
| Result commit | `e6a08a907bf674f25ede7ee793621e5311230297` |
| Result folder | `results/t4/baomai-initialization-r104-t4-001/` |
| Executable source | `007cecb6e3918b1a1299c31a647648915aa2f0e0` |
| Driver SHA-256 | `86132486c11682b0ccab22765c5e83bd00bb708fd6a7ba81f527266bb69beb34` |
| Source/notebook delivery | `79caf3bbce9ba6c698a259523ad237e412e4b3cd` |
| Evaluation reference | R102: 658 fronts, 1224 known corners, 583 complete pairs on 20 familiar development photographs |

The [original return manifest](return-manifest.json) is copied byte-for-byte from the immutable result. The [reassembly receipt](reassembly-validation.json) records all wrapper and member checks. The large archives and models remain in PR181 rather than being duplicated in this research commit.

| Reassembled file | Bytes | SHA-256 |
| --- | ---: | --- |
| Evidence ZIP | 94002584 | `8e2c825bd0d67627ceeeec2cdb764dfac2a334ceb2ed309d1079b921fe8986d8` |
| Supplied/reference final model | 21740718 | `532faf2b091a9dcd24859c5819bf5a9e5fe1776d311296a95d08eb3204c629b3` |
| Generic/candidate final model | 21740718 | `55e072fd0ca985c5437e66a5a61d68889514a202510af735fcee02574b127b2a` |

## Completed checks and findings

| Evidence | Scope |
| --- | --- |
| [Return audit](return-audit.json), [script](../../../../scripts/audit_initialization_return_r105.py) | 111 source Python files, model/file/reference identities, exact original-scorer replay, independent matching and pair counts, and 80 saved stage reconstructions. |
| [Training audit](training-audit.md), [JSON](training-audit.json), [helper](training-audit.py) | Both 200-epoch/463-update arms, 7200 identical consumed batches, per-epoch coverage, prefix receipts, 324 copied label files, training durations and native monitor interpretation. |
| [Supplied CSV](training-reference.csv), [generic CSV](training-candidate.csv), [curve figure](training-curves.png) | Byte-preserved returned CSVs and a monochrome rendering of native supplied664 monitor curves; no best epoch selected. |
| [Case note](cases-note.md), [summary](cases-summary.json), [script](../../../../scripts/audit_initialization_cases_r105.py) | Miss-stage counts, gained/lost identities, duplicate ownership, other-extra overlap profile and complete-pair exchanges. |
| [Stage ledger](cases-stage-ledger.json) | All four arm/head outcomes for the 17 reference identities missed by at least one output, with selected candidates and suppressors. |
| [Extra ledger](cases-extra-ledger.json) | Every extra's box, score, validity, overlap and duplicate ownership. Geometric association is not certified physical ownership. |
| [Case source validation](cases-source-validation.json) | Input hashes and independent NumPy native-stage checks. |
| [Diagnostic protocol](cases-diagnostic-protocol.json), [results](cases-diagnostics.json), [Soft-NMS trace](cases-soft-nms-trace.json) | Three rules fixed after baseline inspection and before replay: omit added NMS, substitute linear Soft-NMS, or separately remove nonpositive-area outputs. No parameter sweep or combination. |
| [Suppression figure](cases-suppression-example.png), [source record](cases-suppression-example-source.json) | Unenhanced original image-89 crop and exact R102/prediction overlays, with one known corner. No annotation edit. |
| [Reassembly helper](../../../../scripts/obtain_initialization_return_r105.py), [validation](reassembly-helper-validation.json) | Portable pinned download/reassembly, safe extraction and preservation of existing files; two actual cache-reuse runs plus six bounded negative checks. |
| [Delivery validation](delivery-validation.json) | Final artifact hashes, modified local links, source/model/label scope and independent-review record. |

The hash-verified native NPZ contains 400 arrays, including 80 decoded arrays with individually recorded hashes. The independent NumPy calculations reproduce above-cutoff rows and selected-anchor identities. One-to-one uses and validates the saved top-300 pool; it does not reconstruct Torch top-k tie behavior. One-to-many suppression is reconstructed in NumPy, not by rerunning Torchvision. No fresh image inference occurs.

Primary supplied versus generic results are **8/2/26 versus 13/0/30** (misses/duplicate extras/other extras). All 583 complete-corner fronts are detected in both. Supplied primary's eight misses divide into seven score-limited cases and one additional-suppression case. Omission of additional NMS gives **7/95/41 versus 11/171/39**. Linear Soft-NMS returns exactly the baseline outputs. Positive-area filtering changes only generic other extras, from 30 to 28, preserving all matches and corners.

## Reproduce the audit without a GPU

Run from a checkout containing this branch's files. Use a work directory outside the repository for downloaded evidence and separate audit outputs. The scripts need Python, NumPy and the repository's existing scoring dependencies; Matplotlib and Pillow render the figures. The download helper uses only the standard library. PyTorch, Ultralytics and checkpoint loading are not required for these audits.

```bash
python3 -B scripts/obtain_initialization_return_r105.py --work-dir /tmp/cassette-r105
git fetch --depth=1 origin 007cecb6e3918b1a1299c31a647648915aa2f0e0

python3 -B scripts/audit_initialization_return_r105.py \
  --return-root /tmp/cassette-r105/return \
  --models-dir /tmp/cassette-r105/models \
  --reassembly-receipt /tmp/cassette-r105/reassembly-validation.json \
  --output /tmp/cassette-r105/audit/return-audit.json

python3 -B docs/thesis/evidence/initialization-return-r105/training-audit.py \
  --return-root /tmp/cassette-r105/return \
  --models-root /tmp/cassette-r105/models \
  --output /tmp/cassette-r105/audit

python3 -B scripts/audit_initialization_cases_r105.py \
  --return-root /tmp/cassette-r105/return \
  --output /tmp/cassette-r105/audit
```

The last command generates all numerical case and diagnostic outputs. To regenerate the optional suppression figure, also pass `--image-root` pointing to a directory containing the original `new_000089.png`; the script verifies its hash before drawing. Its immutable source path and pixel hash are in the figure source record. The helper refuses conflicting cached files rather than silently overwriting them. Return-file identities and numerical conclusions should agree; local paths, local Python version and renderer-dependent figure bytes may differ in a fresh environment.

The executed audit did not download or reconstruct historical augmented training tensor bytes. Agreement of their retained hashes supports the paired-input record but is not a fresh augmentation replay. The reference arm's original full training console log is absent: its final session log records reuse, while its complete CSV, receipt, consumed trace and final model are present.

## Boundaries

The initialization pair uses one seed and the same repeatedly inspected development photographs. Both new arms use 200 epochs and learning rate 0.001; comparison with older 30-epoch, 0.0001 runs changes more than duration. Native supplied664 validation and reviewed R102 recognition remain separate. Only final checkpoints were returned, so shorter-budget R102 accuracy is unknown. No label deletion, rack padding, application-checkpoint promotion or new long training run is included.

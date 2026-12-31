# R154 reference amendment and unchanged-output replay

The [research note](../../research-reference-amendment-r154.md) explains the user adjudication, nominal geometry, versioned accounting and implications. The user confirms one non-front region and one separate visible front. The new reference adds one row; all original rows remain unchanged.

## Result

| Head / arm | Frozen 910-front misses / extras | New 911-front misses / extras |
|---|---:|---:|
| Primary / zero-view reference | 93 / 66 | 94 / 66 |
| Primary / rotation candidate | 47 / 117 | 48 / 117 |
| Alternate / zero-view reference | 67 / 104 | 68 / 104 |
| Alternate / rotation candidate | 44 / 195 | 45 / 195 |

All 28 frozen geometry cases preserve these outcomes. Existing matches, owners and corner records are unchanged. The added front remains unmatched; semantic confirmation never forces a true positive. Known endpoints remain 1,659 and complete pairs remain 772.

## Evidence

- [protocol.json](protocol.json): frozen before amended scoring; separate reference editions and fixed sensitivity.
- [results.json](results.json): both heads, both arms, all 30 photographs and the dominant/other-29 subgroups; all sensitivity cases.
- [independent-audit.md](independent-audit.md) and [independent-audit.json](independent-audit.json): separate numerical reconstruction with exact full-snapshot parity.
- [reference-capsule-binding.json](reference-capsule-binding.json): hash and census of the private portable 911-front evaluation reference.
- [publication-validation.json](publication-validation.json): artifact, privacy, focused software and unchanged-history checks.
- [publication-manifest.json](publication-manifest.json): public changed-file byte bindings; excludes itself.

The original R152 review and R153 frontier are frozen historical records. The new adjudication does not rewrite them. No new score frontier, detector execution, fitting admission or model promotion occurs.

## Reproduce the fixed-output analysis

Use the authenticated R150 diagnostic archive, its extracted files, original R144 source-input capsule and the separately saved private R154 annotation delta. The private `cassette-evaluation-reference-r154.zip` contains the delta, reference manifest and all 30 new-edition labels; it contains no detector. It is not a replacement for the immutable R144 fitting/source capsule.

From the repository root, with `R154_WORK` pointing at a private working directory:

```bash
python scripts/analyze_reference_amendment_r154.py \
  --protocol docs/thesis/evidence/reference-amendment-r154/protocol.json \
  --protocol-sha256 1306c12867ca716367d0f5055ffebc12b138edeba857c2e9faefe7307e10f39a \
  --annotation-delta "$R154_WORK/frozen/annotation-delta.json" \
  --archive "$R154_WORK/recovered/r150-diagnostics.zip" \
  --return-dir "$R154_WORK/recovered/return" \
  --labels-root "$R154_WORK/recovered/source-inputs" \
  --amended-labels-root "$R154_WORK/reproduction/reference-labels" \
  --public "$R154_WORK/reproduction/results.json" \
  --private "$R154_WORK/reproduction/private-results.json.gz"
```

Use a fresh output directory. Existing evidence is immutable and is not overwritten. Authentication must pass for every historical snapshot before the amended scorer runs. Public outputs contain aggregates and hashes; the private ledger contains source identities, coordinates and complete owner/endpoint records.

The independent auditor has its own parser and numerical scorer. Its CLI requires the same protocol, annotation delta, archive and source directories, the production public/private outputs, the generated amended-label root, and separate audit output paths. Run `python scripts/audit_reference_amendment_r154.py --help` for the exact current argument names. It checks all 28 affected geometries itself, including nominal, rather than sharing the production scorer.

Focused software checks:

```bash
python -m unittest discover -s tests -p 'test_*reference_amendment_r154.py'
```

## Bindings and interpretation

| Input | SHA256 |
|---|---|
| Frozen protocol | `1306c12867ca716367d0f5055ffebc12b138edeba857c2e9faefe7307e10f39a` |
| Private annotation delta | `86022010b4ef58500dea0f6fcb89408167ee1c39f46ac9d98dcc83e6daceaec5` |
| Private user-adjudication record | `f5a598a78828b09ded84bca123a0171335a96ef2713341861352d2e396e9a919` |
| R150 diagnostic archive | `100f2ffad7b3dbe6b2b4828e534c12157db9cb0ce226bf487ecc044fa8d11142` |
| Original R144 input capsule | `2eaa60c5cab5b1718381fc95e7fd59eaac08545c55fc73a9a0ddb3c6f3ef3693` |
| Private R154 evaluation capsule | `dc9fb6ee357f56778733637d9d6cb08d4e4e500be84d99665b37bc38faef93db` |

The user adjudicates material identity; assistant inspections place nominal boundaries and retain both unavailable corners. The numerical audit does not certify pixel semantics or human annotation precision. The 28 discrete cases do not imply continuous robustness or an uncertainty distribution. All photographs remain reused developmental evidence. Existing accepted inference and the historical rendered R100 manuscript stay unchanged.

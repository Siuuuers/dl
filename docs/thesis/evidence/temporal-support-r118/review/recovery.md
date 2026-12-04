# Published input recovery

This note documents recovery of the **published R113 evaluation archive** and original development photographs. It does **not** recover the later interrupted thin-front TRAIN assignment or temporal-history package. Their unpublished source, settings and training arrays remain unavailable; no result from that missing package is certified here.

## Immutable archive inputs

Repository: `Siuuuers/dl`. Published result commit: `b8afadf45667d936866471ad812a8bdc502f7b69`.

The exact six wrapper paths at that commit are:

```text
results/l4/baomai-training-labels-r113-l4-001/baomai-training-labels-r113-results.part000001.zip
results/l4/baomai-training-labels-r113-l4-001/baomai-training-labels-r113-results.part000002.zip
results/l4/baomai-training-labels-r113-l4-001/baomai-training-labels-r113-results.part000003.zip
results/l4/baomai-training-labels-r113-l4-001/baomai-training-labels-r113-results.part000004.zip
results/l4/baomai-training-labels-r113-l4-001/baomai-training-labels-r113-results.part000005.zip
results/l4/baomai-training-labels-r113-l4-001/baomai-training-labels-r113-results.part000006.zip
```

Every wrapper's byte count, SHA-256, sole member name, member byte count and member SHA-256 are recorded in the existing [R114 recovery manifest](../../training-label-return-r114/evidence-recovery.json). That manifest also inventories the extracted files.

The reassembled `baomai-training-labels-r113-results.zip` is **99,762,390 bytes**, SHA-256 **`4058794c17ac7fc75cdc23bf2b5d3051fb0c9fa849c22de8da896de21d2c14d1`**. Recovery verified all six wrappers and members, concatenated their members in ascending `index` order, verified the complete archive, and verified all **506 inventoried files** among its **507 entries** before safe extraction. No model checkpoint was required or executed.

## Restoration procedure

The actual recovery downloaded the immutable raw GitHub wrapper URLs with three download workers, verified every hash, and extracted only after validation. The following equivalent procedure can be run from the repository root, supplying a separate scratch destination. It does not execute any recovered Python source.

```bash
python3 - /absolute/scratch/recovered-r113 <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, sys, urllib.request, zipfile

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
m = json.loads(Path('docs/thesis/evidence/training-label-return-r114/evidence-recovery.json').read_text())
assert m['source_commit'] == 'b8afadf45667d936866471ad812a8bdc502f7b69'
base = ('https://raw.githubusercontent.com/Siuuuers/dl/' + m['source_commit'] +
        '/results/l4/baomai-training-labels-r113-l4-001/')
digest = lambda b: hashlib.sha256(b).hexdigest()

def obtain(part):
    path = out / part['file']
    if not path.exists():
        with urllib.request.urlopen(base + part['file'], timeout=45) as response:
            payload = response.read()
        assert len(payload) == part['bytes'] and digest(payload) == part['sha256']
        path.write_bytes(payload)
    payload = path.read_bytes()
    assert len(payload) == part['bytes'] and digest(payload) == part['sha256']
    with zipfile.ZipFile(path) as wrapper:
        assert wrapper.namelist() == [part['member']]
        member = wrapper.read(part['member'])
    assert len(member) == part['member_bytes'] and digest(member) == part['member_sha256']
    return member

with ThreadPoolExecutor(max_workers=3) as pool:
    archive_bytes = b''.join(pool.map(obtain, sorted(m['parts'], key=lambda p: p['index'])))
assert len(archive_bytes) == m['bytes'] and digest(archive_bytes) == m['sha256']
archive = out / 'baomai-training-labels-r113-results.zip'
archive.write_bytes(archive_bytes)
extracted = out / 'extracted'; extracted.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as evidence:
    assert len(evidence.namelist()) == m['archive_entries']
    for item in m['files']:
        payload = evidence.read(item['path'])
        assert len(payload) == item['bytes'] and digest(payload) == item['sha256']
    for info in evidence.infolist():
        assert (extracted / info.filename).resolve().is_relative_to(extracted.resolve())
        assert ((info.external_attr >> 16) & 0o170000) != 0o120000
    evidence.extractall(extracted)
print(extracted)
PY
```

The saved-output analysis reads `extracted/evaluation/`, `extracted/source/`, `extracted/references/r111/` and `extracted/staging.json`. The R118 replay uses the separately published R116 label reference; archive recovery does not amend those labels. Complete archive and wrapper bytes remain outside this evidence directory, avoiding another large duplicate.

## Original development photographs

All twenty original PNGs were available under `/workspace/scratch/f0caf40aa0bb/dl/data/images/val/`. Their encoded-byte SHA-256 values were checked against the [R117 membership manifest](../../recording-validation-r117/recording-membership-template-r117.json), whose SHA-256 is `4395093a897614e3112b4deb3277d07270a3e7b291797c4f3bc4f8ad252fe2db`.

| Verified filenames in `data/images/val/` | Count |
| --- | ---: |
| `new_000007.png`, `new_000008.png`, `new_000009.png`, `new_000010.png`, `new_000011.png` | 5 |
| `new_000053.png`, `new_000054.png`, `new_000055.png`, `new_000056.png`, `new_000057.png`, `new_000058.png`, `new_000059.png` | 7 |
| `new_000086.png`, `new_000087.png`, `new_000088.png`, `new_000089.png`, `new_000090.png` | 5 |
| `new_000146.png`, `new_000147.png`, `new_000148.png` | 3 |

**20/20 encoded hashes matched exactly.** Verified copies were placed unchanged in `/workspace/scratch/2f546f6364db/recovered-r113/images/val/`; no conversion or re-encoding occurred. For restoration on another machine, the membership manifest identifies these same repository-relative paths at source commit `8c7f90e01bdc7ee757dc56f3a316b4e113f1ebda`. Validate each file against its `encoded_sha256` before use. The five supplementary TRAIN JPEGs and their nested archive locators are unrelated to this twenty-image development recovery.

## Unchanged receipts

The original execution receipts were copied byte-for-byte from the scratch recovery directory:

- [Archive recovery receipt](../recovery/recovery-verification.json), SHA-256 `fff822656b9be9e92021d02803dee1727001db0cf0761006729191b209c97583`.
- [All twenty image hash checks](../recovery/image-verification.json), SHA-256 `5b4f805a15c04b81ec542d6d3fa1e38ffc6dc716e67289a4b5ab5668472ebe5b`.

Their absolute paths describe this recovery execution, while their commit identities, relative paths and hashes support reconstruction elsewhere. This documentation adds no model binaries, changes no frozen result, reruns no recognition analysis and supplies no evidence for the missing interrupted package.

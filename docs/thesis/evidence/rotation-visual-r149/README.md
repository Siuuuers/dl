# R149 evidence — completed visual qualification

The fixed eight-photo F-panel review is complete. All 146 source targets and
438 transformed target/view cells are recorded, including ten incomplete
fronts and both empty photographs. No whole photograph/view is held by this
review. The resulting qualification permits one **exploratory all-F113
treatment**, using explicitly approximate source-box enclosures. It does
not certify every F113 target, release annotations or measure recognition.

Read [the research note](../../research-rotation-visual-r149.md) for the
interpretation. [R150](../orientation-training-r150/protocol.json) is the
separate prospective training comparison.

## Public files

| File | Purpose |
|---|---|
| `protocol.json` | Review scope and decision rules fixed before new pixel inspection |
| `pre-render-seal.json` | Protocol, renderer and two synthetic fixtures bound before rendering |
| `render-receipt.json` | Sanitized rendering counts and hashes; rendering alone did not adjudicate labels |
| `results.json` | Anonymous coverage, judgment categories, measured summaries and qualification |

The complete private record contains original/warped images, source mapping,
all per-target judgments, boundary readings and the targeted cross-review.
Those files remain outside Git. Public hashes authenticate their recorded
versions; hashes alone do not make the private pixels available to a reader.

## Measurement coverage

The predeclared first/middle/last plus incomplete-row subset has 25 source
fronts and 75 transformed records. There are 48 complete approximate boxes
(16 per view), 27 partial records, 248 supported boundary coordinates and
52 null coordinates. One source fragment has all four coordinates null in
each view; its physical identity is supported, but tight geometry is not.

IoU and relative-size summaries use only complete boxes. Boundary summaries
use only supported coordinates with their own denominators. No null is
replaced with zero, and no numerical metric is an eligibility gate. Nominal
readings followed overlay inspection and may be anchored; their plausible
intervals are not confidence intervals or independent human agreement.

## Reproduce the sealed rendering

Supply the authenticated R146 private panel manifest, R144 role audit and
the eight original images. The manifest and source hashes must match the
published protocol. Use a fresh output directory outside this repository.

```bash
python -B scripts/prepare_rotation_visual_r149.py \
  --protocol docs/thesis/evidence/rotation-visual-r149/protocol.json \
  --protocol-sha256 8d8521c21651dcb8681b70bcc697b0bffabd96fd61b314c71cde413804c73b17 \
  --roles "$R149_PRIVATE/roles/audit.json" \
  --panel-manifest "$R149_PRIVATE/panel-source-private.json" \
  --images "$R149_PRIVATE/images" \
  --output "$R149_PRIVATE/reproduction-render"
```

The renderer checks encoded/decoded image identity, reads only the selected
F label members and preserves every target/view cell. It creates review
material, **not completed review judgments**. Another reviewer must inspect
the original and transformed pixels before supplying a review ledger.

## Recompute the recorded public summaries

With the exact three private ledgers and their matching render metadata:

```bash
python -B scripts/analyze_rotation_visual_r149.py \
  --protocol docs/thesis/evidence/rotation-visual-r149/protocol.json \
  --layout "$R149_PRIVATE/render-01/review-layout-private.json" \
  --render-receipt "$R149_PRIVATE/render-01/render-receipt.json" \
  --review "$R149_PRIVATE/review-P01-P07.json" \
  --review "$R149_PRIVATE/review-P02-P08.json" \
  --review "$R149_PRIVATE/review-P03-P04-P05-P06.json" \
  --r148-results docs/thesis/evidence/rotation-targets-r148/results.json \
  --eligibility-cross-review "$R149_PRIVATE/r149-eligibility-cross-review.json" \
  --qualify-exploratory-all-f \
  --output-dir "$R149_PRIVATE/recomputed-public" \
  --private-receipt "$R149_PRIVATE/recomputed-aggregation-receipt.json"
```

The explicit qualification option records the research decision; it does
not derive that decision from a tolerance. The analyzer rejects missing or
repeated cells, a changed fixed subset, inconsistent visibility/intervals
and private source identifiers in the public export. It recomputes the
numerical summaries from the manually recorded readings. It does not load
camera pixels or infer judgments from target coordinates.

## Focused verification

```bash
python -B -m unittest discover -s tests -p 'test_prepare_rotation_visual_r149.py'
python -B -m unittest discover -s tests -p 'test_analyze_rotation_visual_r149.py'
```

The two rendering fixtures cover exact zero-canvas pixels/coordinates and
complete target-view coverage with unavailable slots. The aggregate
fixture covers missing/repeated cells, null handling and privacy. These
software checks are distinct from the actual assistant visual review and
from the future native training/runtime gates.

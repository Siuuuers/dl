# R126 descriptive reference-edge orientation census

The full R116 DEV reference contains **666 fronts in 20 images**, including
3 empty images. Both lower corners are known for 583 fronts;
60 have one known corner and 23 have none. The latter 83 angles
are **unobserved**, never zero-filled.

For the 583 measurable fronts, median absolute projected lower-edge slope is
**3.052722°** and the nearest-rank absolute-angle p95 is
**8.035031°**. Signed slopes range from
-12.678468° to 8.615649°.

| Predeclared descriptive band | Measurable fronts | Fraction |
| --- | ---: | ---: |
| ≤ 1° | 101/583 | 17.32% |
| ≤ 3° | 281/583 | 48.20% |
| ≤ 5° | 500/583 | 85.76% |

These bands describe annotated lower edges. They are not operating tolerances, model acceptance
criteria, or suggested inference thresholds. The pooled summary weights each measurable front once;
`per-image.csv` also reports all 20 images, with null/blank statistics for empty groups. Fronts and
frames are correlated, and this census reports no confidence intervals or independent sample claim.

## Measurement and reproducibility

The frozen design is `protocol.json`. For normalized left/right lower-corner coordinates, calculate
`dx = 1280 * (right_x - left_x)` and `dy = 720 * (right_y - left_y)`, then
`degrees(atan2(dy, dx))`. Using normalized coordinates directly would distort the angle because the
image axes have different scales. Screen y increases downward, so positive slope is clockwise.
All measured rows must have right x greater than left x; an unexpected order aborts the audit.
Only visibility value 2 is known. Calculations and band membership use unrounded floats; files
round reported angles and pixel coordinates to nine decimal places. The absolute-angle p95 uses
one-based sorted position `ceil(0.95*n)`.

Run from the repository root:

```bash
python docs/thesis/evidence/descriptive-seed47-r126/orientation/source/analyze_reference_angles.py --check
```

Without `--check`, the script regenerates the four output files beside the protocol. It verifies the
pinned R116 manifest, every label's SHA-256/byte/row count, and the pinned descriptive result used only
to identify the two context cases. A sparse checkout can read missing inputs from Git HEAD, still
subject to those exact hashes. `summary.json` records the protocol, script, source and CSV hashes.
No source labels are modified, no images are loaded, and no augmentation or model runs occur.

## Previously reported complete-front losses: context only

These two IDs were selected from the returned seed47 report before computing their angles, and both
are retained regardless of slope. They were detected by the reference one-to-one head and missed
by the candidate one-to-one head. The returned training runs failed image-pairing checks; these
descriptions cannot identify a label-change effect or explain either missed front.

| Preselected reference ID | Signed slope | Absolute slope |
| --- | ---: | ---: |
| `new_000007/R050` | -7.666804° | 7.666804° |
| `new_000059/R009` | 0.332201° | 0.332201° |

## What the census can and cannot answer

A landscape picture is wider than it is tall. Its cassette edges can still slope. This measurement is
the **projected annotated lower-edge slope, not camera roll**: camera pose and 3D perspective, rack
pose, individual cassette tilt and annotation uncertainty can contribute. A single global deskew
does not generally correct all of those effects. The 83 partial fronts may have different geometry
from the measurable subset. All 20 images come from one video with trimmed intervals/time jumps,
and this already-inspected DEV cohort does not establish future operating orientation coverage.

The proposed `degrees=5` to `degrees=0` experiment would stop adding synthetic random rotations
during training. It would preserve real slants already present in the source images and would add
no automatic inference rotation. This post-hoc census does not validate or select that experiment,
show that rotation caused a miss, or supply new independent validation data.

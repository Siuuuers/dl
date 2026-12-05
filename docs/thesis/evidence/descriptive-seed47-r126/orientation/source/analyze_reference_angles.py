#!/usr/bin/env python3
"""Reproduce the frozen R126 reference-edge census using only the standard library.

No images, predictions, augmentation or model are executed. Missing sparse-checkout
inputs may be read from Git HEAD, but all source bytes must match their pinned hashes.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import subprocess


HERE = Path(__file__).resolve()
MANIFEST_SHA256 = "db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_source(repo, relative, expected_hash):
    path = repo / relative
    data = path.read_bytes() if path.is_file() else subprocess.check_output(
        ["git", "show", f"HEAD:{relative}"], cwd=repo
    )
    need(sha256(data) == expected_hash, f"Source SHA-256 differs: {relative}")
    return data


def rounded(value):
    return None if value is None else round(value, 9)


def describe(angles, bands):
    absolute = sorted(abs(x) for x in angles)
    n = len(absolute)
    return {
        "count": n,
        "median_absolute_angle_degrees": rounded(statistics.median(absolute)) if n else None,
        "p95_absolute_angle_degrees_nearest_rank": rounded(absolute[math.ceil(0.95 * n) - 1]) if n else None,
        "minimum_signed_angle_degrees": rounded(min(angles)) if n else None,
        "maximum_signed_angle_degrees": rounded(max(angles)) if n else None,
        "minimum_absolute_angle_degrees": rounded(absolute[0]) if n else None,
        "maximum_absolute_angle_degrees": rounded(absolute[-1]) if n else None,
        "cumulative_absolute_angle_bands": [
            {"maximum_degrees": bound,
             "count": sum(x <= bound for x in absolute),
             "denominator_two_known_fronts": n,
             "fraction": rounded(sum(x <= bound for x in absolute) / n) if n else None}
            for bound in bands
        ],
    }


def csv_bytes(rows, fields):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def build(repo, protocol_path):
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    ref = protocol["reference"]
    need(ref["manifest_sha256"] == MANIFEST_SHA256, "Unexpected reference manifest pin")
    geometry = protocol["geometry"]
    width, height = geometry["original_image_width_px"], geometry["original_image_height_px"]
    need((width, height) == (1280, 720), "Original image dimensions differ")
    bands = protocol["descriptive_statistics"]["absolute_angle_bands_degrees"]
    need(bands == [1, 3, 5], "Predeclared descriptive bands differ")
    manifest = json.loads(read_source(repo, ref["manifest_path"], MANIFEST_SHA256))
    case_spec = protocol["preselected_context_cases"]
    reported = json.loads(read_source(repo, case_spec["source_path"], case_spec["source_sha256"]))
    cases = set(case_spec["reference_ids"])
    need(len(cases) == 2, "Expected exactly the two preselected context cases")
    label_root = Path(ref["manifest_path"]).parent
    all_rows, image_rows, sources, all_angles = [], [], [], []
    groups = {str(k): 0 for k in range(3)}
    context = []
    complete_ids = set()
    for image, spec in sorted(manifest["files"].items()):
        relative = (label_root / spec["path"]).as_posix()
        data = read_source(repo, relative, spec["sha256"])
        need(len(data) == spec["bytes"], f"Label byte count differs: {image}")
        lines = data.decode("utf-8").splitlines()
        need(len(lines) == spec["rows"], f"Label row count differs: {image}")
        sources.append({"image": image, "path": relative, "sha256": spec["sha256"],
                        "bytes": len(data), "rows": len(lines)})
        image_angles = []
        image_groups = {str(k): 0 for k in range(3)}
        for index, line in enumerate(lines, 1):
            identity = f"{image}/R{index:03d}"
            values = [float(x) for x in line.split()]
            need(len(values) == 11 and all(math.isfinite(x) for x in values),
                 f"Invalid pose row: {identity}")
            need(values[0] == 0 and values[7] in (0, 2) and values[10] in (0, 2),
                 f"Unexpected class or visibility: {identity}")
            points = [values[5:8], values[8:11]]
            for x, y, visibility in points:
                need((visibility == 0 and x == y == 0) or
                     (visibility == 2 and 0 <= x <= 1 and 0 <= y <= 1),
                     f"Invalid known/unknown corner coordinates: {identity}")
            known = sum(p[2] == 2 for p in points)
            image_groups[str(known)] += 1
            groups[str(known)] += 1
            left, right = points
            dx = dy = angle = None
            if known == 2:
                dx = width * (right[0] - left[0])
                dy = height * (right[1] - left[1])
                need(dx > 0, f"Unexpected left/right slot order: {identity}")
                angle = math.degrees(math.atan2(dy, dx))
                image_angles.append(angle)
                all_angles.append(angle)
                complete_ids.add(identity)
            row = {
                "reference_id": identity, "image": image, "row_1based": index,
                "known_corners": known,
                "left_visibility": int(left[2]), "right_visibility": int(right[2]),
                "left_x_px": rounded(left[0] * width) if left[2] == 2 else None,
                "left_y_px": rounded(left[1] * height) if left[2] == 2 else None,
                "right_x_px": rounded(right[0] * width) if right[2] == 2 else None,
                "right_y_px": rounded(right[1] * height) if right[2] == 2 else None,
                "dx_px": rounded(dx), "dy_px": rounded(dy),
                "signed_angle_degrees": rounded(angle),
                "absolute_angle_degrees": rounded(abs(angle)) if angle is not None else None,
                "preselected_seed47_lost_complete_front": int(identity in cases),
            }
            all_rows.append(row)
            if identity in cases:
                need(known == 2, f"Context case lacks two known corners: {identity}")
                context.append(row)
        image_rows.append({"image": image, "fronts": len(lines),
                           "known_corner_groups": image_groups,
                           "angles_unobserved": image_groups["0"] + image_groups["1"],
                           "angle_statistics": describe(image_angles, bands)})
    counts = {"images": len(image_rows), "empty_images": sum(x["fronts"] == 0 for x in image_rows),
              "fronts": len(all_rows), "known_corner_groups": groups,
              "known_corners": groups["1"] + 2 * groups["2"],
              "angles_observed": len(all_angles), "angles_unobserved": groups["0"] + groups["1"]}
    for key in ("images", "empty_images", "fronts", "known_corner_groups", "known_corners"):
        need(counts[key] == ref[f"expected_{key}"], f"Cohort count differs: {key}")
    for key in ("images", "fronts", "known_corner_groups", "known_corners"):
        need(counts[key] == manifest["expected_counts"][key], f"Manifest count differs: {key}")
    lost_ids = set(reported["measurement"]["paired_changes"]["r116"]["one2one"]["lost_reference_ids"])
    need(lost_ids & complete_ids == cases, "Preselected cases differ from reported lost complete fronts")
    need({r["reference_id"] for r in context} == cases, "A preselected case was not found")
    pooled = describe(all_angles, bands)
    flat_images = []
    for row in image_rows:
        stats = row["angle_statistics"]
        flat = {"image": row["image"], "fronts": row["fronts"],
                "zero_known": row["known_corner_groups"]["0"],
                "one_known": row["known_corner_groups"]["1"],
                "two_known": row["known_corner_groups"]["2"],
                "angles_unobserved": row["angles_unobserved"]}
        flat.update({k: v for k, v in stats.items() if k != "cumulative_absolute_angle_bands"})
        for band in stats["cumulative_absolute_angle_bands"]:
            suffix = band["maximum_degrees"]
            flat[f"absolute_le_{suffix}_degrees_count"] = band["count"]
            flat[f"absolute_le_{suffix}_degrees_fraction"] = band["fraction"]
        flat_images.append(flat)
    outputs = {"all-fronts.csv": csv_bytes(all_rows, list(all_rows[0])),
               "per-image.csv": csv_bytes(flat_images, list(flat_images[0]))}
    summary = {
        "schema": "reference-edge-orientation-census-r126-v1",
        "descriptive_only": True, "image_or_model_execution": False,
        "protocol_sha256": sha256(protocol_bytes), "script_sha256": sha256(HERE.read_bytes()),
        "reference_manifest_path": ref["manifest_path"], "reference_manifest_sha256": MANIFEST_SHA256,
        "descriptive_case_source": case_spec, "source_labels": sources,
        "image_bytes_verified": False, "original_image_size_px": {"width": width, "height": height},
        "counts": counts, "pooled_front_weighted_angle_statistics": pooled,
        "per_image": image_rows, "preselected_context_cases": context,
        "csv_sha256": {k: sha256(v) for k, v in outputs.items()}, "limits": protocol["limits"],
    }
    outputs["summary.json"] = (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    band_lines = "\n".join(
        f"| ≤ {b['maximum_degrees']}° | {b['count']}/{b['denominator_two_known_fronts']} | {100*b['fraction']:.2f}% |"
        for b in pooled["cumulative_absolute_angle_bands"])
    case_lines = "\n".join(
        f"| `{r['reference_id']}` | {r['signed_angle_degrees']:.6f}° | {r['absolute_angle_degrees']:.6f}° |"
        for r in context)
    readme = f"""# R126 descriptive reference-edge orientation census

The full R116 DEV reference contains **{counts['fronts']} fronts in {counts['images']} images**, including
{counts['empty_images']} empty images. Both lower corners are known for {counts['angles_observed']} fronts;
{groups['1']} have one known corner and {groups['0']} have none. The latter {counts['angles_unobserved']} angles
are **unobserved**, never zero-filled.

For the {counts['angles_observed']} measurable fronts, median absolute projected lower-edge slope is
**{pooled['median_absolute_angle_degrees']:.6f}°** and the nearest-rank absolute-angle p95 is
**{pooled['p95_absolute_angle_degrees_nearest_rank']:.6f}°**. Signed slopes range from
{pooled['minimum_signed_angle_degrees']:.6f}° to {pooled['maximum_signed_angle_degrees']:.6f}°.

| Predeclared descriptive band | Measurable fronts | Fraction |
| --- | ---: | ---: |
{band_lines}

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
{case_lines}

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
"""
    outputs["README.md"] = readme.encode("utf-8")
    return outputs, counts, pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[6])
    parser.add_argument("--output-dir", type=Path, default=HERE.parent.parent)
    parser.add_argument("--check", action="store_true", help="Recompute and require exact output bytes; write nothing")
    args = parser.parse_args()
    outputs, counts, pooled = build(args.repo.resolve(), HERE.parent.parent / "protocol.json")
    if args.check:
        for name, data in outputs.items():
            path = args.output_dir / name
            need(path.is_file() and path.read_bytes() == data, f"Generated output differs: {path}")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, data in outputs.items():
            (args.output_dir / name).write_bytes(data)
    print(json.dumps({"status": "verified" if args.check else "generated",
                      "counts": counts, "pooled_angle_statistics": pooled}, sort_keys=True))


if __name__ == "__main__":
    main()

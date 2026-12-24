#!/usr/bin/env python3
"""Trace a user-marked screenshot to the existing R130 review assets.

This verifies a post-hoc image correspondence. It does not run a detector,
recover hidden detail, edit pixels or produce amended training labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
SHAPE = ROOT / "docs/thesis/evidence/front-shape-r131"
FIXTURE = ROOT / "docs/thesis/evidence/occlusion-fixture-r130"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_rgb(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError("Source differs: " + path.name)
    return np.asarray(Image.open(path).convert("RGB"), dtype=float) / 255


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", required=True, type=Path,
                   help="Directory containing the authenticated original/proposed R130 review PNGs")
    p.add_argument("--labels", required=True, type=Path,
                   help="Original R113 TRAIN new_000080 TXT")
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    shape_meta = json.loads((SHAPE / "provenance.json").read_text())
    fixture = json.loads((FIXTURE / "fixture-results.json").read_text())
    shot = read_rgb(SHAPE / shape_meta["retained_file"], shape_meta["sha256"])
    if shot.shape != (742, 1536, 3):
        raise ValueError("Screenshot dimensions differ")
    raw_labels = a.labels.read_bytes()
    if sha(raw_labels) != fixture["source_label_sha256"]:
        raise ValueError("R113 source labels differ")
    proposed_labels = (a.fixture / "C01-proposed-labels.txt").read_bytes()
    if sha(proposed_labels) != fixture["assets"]["C01-proposed-labels.txt"]["sha256"]:
        raise ValueError("C01 proposed labels differ")
    source_lines, proposed_lines = raw_labels.splitlines(), proposed_labels.splitlines()
    changed = [i+1 for i, (old, new) in enumerate(zip(source_lines, proposed_lines)) if old != new]
    if len(source_lines) != len(proposed_lines) or changed != [11,12]:
        raise ValueError("C01 label-change scope differs")
    rows = []
    for line in raw_labels.decode().splitlines():
        _, x, y, w, h, lx, ly, lv, rx, ry, rv = map(float, line.split())
        rows.append({"bbox_xyxy": [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720],
                     "keypoints": [[lx*1280, ly*720, int(lv)], [rx*1280, ry*720, int(rv)]]})

    # Descriptive registration fixed after source discovery, not a prospective
    # inference setting or calibrated match probability. R130 rendered a
    # nearest-neighbour 4x crop with source origin (530,292).
    ax, ay, bx, by = .40075, .4004, 695.64, 29.15
    yy, xx = np.mgrid[:742, :1536]
    coords = [ay*yy + by, ax*xx + bx]
    orange = ((shot[:, :, 0] > .5) & (shot[:, :, 0] > 1.3*shot[:, :, 1]) &
              (shot[:, :, 1] > 1.4*shot[:, :, 2]))
    predicted = []
    asset_records = []
    for filename in ("C01-original-review.png", "C01-proposed-review.png"):
        expected = fixture["assets"][filename]["sha256"]
        image = read_rgb(a.fixture / filename, expected)
        image = gaussian_filter(image, [.5, .5, 0])
        predicted.append(np.stack([map_coordinates(image[:, :, c], coords,
            order=1, mode="nearest") for c in range(3)], axis=2))
        asset_records.append({"filename": filename, "sha256": expected})
    different = (np.max(abs(predicted[0] - predicted[1]), axis=2) > .06) & ~orange
    if not np.any(different):
        raise ValueError("No visible original/composite-discriminating pixels")
    for record, pixels in zip(asset_records, predicted):
        record["rgb_mae_in_discriminating_pixels"] = float(np.mean(abs(pixels-shot)[different]))
    best = min(asset_records, key=lambda record: record["rgb_mae_in_discriminating_pixels"])
    if best["filename"] != "C01-proposed-review.png":
        raise ValueError("Descriptive correspondence no longer supports proposed asset")
    row8, row12 = rows[7], rows[11]
    overlap = [max(row8["bbox_xyxy"][0], row12["bbox_xyxy"][0]),
               max(row8["bbox_xyxy"][1], row12["bbox_xyxy"][1]),
               min(row8["bbox_xyxy"][2], row12["bbox_xyxy"][2]),
               min(row8["bbox_xyxy"][3], row12["bbox_xyxy"][3])]
    result = {"schema": "shape-source-trace-r132-v1", "date": "2026-12-24",
        "script_sha256": sha(Path(__file__).read_bytes()),
        "screenshot_sha256": shape_meta["sha256"], "screenshot_size": [1536,742],
        "source_image_id": "new_000080", "source_split": "TRAIN",
        "source_image_sha256": fixture["source_image_sha256"],
        "source_label_sha256": fixture["source_label_sha256"],
        "proposed_label_sha256": sha(proposed_labels), "C01_changed_source_rows": changed,
        "matching_review_asset": best["filename"], "asset_comparison": asset_records,
        "comparison_scope": "Post-hoc correspondence check restricted to non-orange pixels where the two existing review assets differ; not a recognition result or probability.",
        "alignment": {"screenshot_to_review_xy": {"x_scale":ax,"y_scale":ay,"x_offset":bx,"y_offset":by},
            "review_to_source": "x_source=x_review/4+530; y_source=y_review/4+292",
            "blur_sigma_review_pixels":.5,"interpolation":"bilinear",
            "approximate_source_crop_xyxy":[530+bx/4,292+by/4,530+(ax*1536+bx)/4,292+(ay*742+by)/4],
            "orange_exclusion_rule":"r>0.5 and r>1.3*g and g>1.4*b in normalized screenshot RGB",
            "comparison_difference_floor":.06,"discriminating_nonorange_pixels":int(different.sum())},
        "renderer_provenance": {"path":"scripts/build_occlusion_fixture_r130.py",
            "boxes_rgb":[0,225,250],"known_corner_rgb":[0,255,100],"shown_source_rows":[8,11,12],
            "meaning":"Cyan rectangles and row numbers display saved annotation geometry; green dots display known corner labels. They are not detector predictions or confidence estimates."},
        "row_8_original":row8,"row_12_original":row12,"box_overlap_xyxy_original_px":overlap,
        "interpretation": "The outer cyan box is source row 8. The horizontal cyan line crossing its lower portion is the top of neighbouring row 12's overlapping axis-aligned box. It does not split row 8 into two targets.",
        "row_8_changed_by_C01":False,
        "precise_screenshot_container_or_export_chain_verified":False,
        "container_limit":"The pixels identify the existing C01-proposed review asset; they do not establish whether the user cropped its PNG, the R130 PDF, or another export of those same pixels.",
        "annotation_changes":0,"model_forwards":0,"optimizer_updates":0}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"source":"new_000080/source row 8","asset":best["filename"],
        "discriminating_pixels":int(different.sum()),"mae":{r["filename"]:r["rgb_mae_in_discriminating_pixels"]for r in asset_records}}))


if __name__ == "__main__":
    main()

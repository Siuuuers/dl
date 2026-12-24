#!/usr/bin/env python3
"""Reproduce a reviewed label-semantics fixture, explicitly excluded from training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from evaluate_pose import parse_pose_labels


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def build(image_path, label_path, output, repo):
    protocol_path = repo / "docs/thesis/evidence/occlusion-fixture-r130/protocol.json"
    raw_protocol = protocol_path.read_bytes()
    spec = json.loads(raw_protocol)
    assert spec["training_eligibility"] is False
    raw_image, raw_label = image_path.read_bytes(), label_path.read_bytes()
    assert sha(raw_image) == spec["source"]["image_sha256"], "Source image differs"
    assert sha(raw_label) == spec["source"]["label_sha256"], "Source labels differ"
    im = Image.open(image_path).convert("RGB")
    assert im.size == (1280, 720)
    old = parse_pose_labels(raw_label.decode(), *im.size, spec["source"]["image_id"])
    output.mkdir(parents=True, exist_ok=True)

    donor_mask = Image.new("L", im.size)
    ImageDraw.Draw(donor_mask).polygon([tuple(p) for p in spec["mask"]["polygon_xy"]], fill=255)
    offset = tuple(spec["mask"]["translation_xy"])
    moved_mask = Image.new("L", im.size)
    moved_mask.paste(donor_mask, offset)
    shifted = Image.new("RGB", im.size)
    shifted.paste(im, offset)
    composite = Image.composite(shifted, im, moved_mask)
    outside = ImageChops.multiply(ImageChops.difference(composite, im),
                                  ImageChops.invert(moved_mask).convert("RGB"))
    assert outside.getbbox() is None, "Change outside intended mask"

    decisions = {r["source_row"]: r for r in spec["reviewed_proposal"]}
    affected, covered = [], []
    for row, item in enumerate(old, 1):
        x1, y1, x2, y2 = item["bbox_xyxy"]
        region = (max(0, math.floor(x1)), max(0, math.floor(y1)),
                  min(1280, math.ceil(x2)), min(720, math.ceil(y2)))
        if moved_mask.crop(region).getbbox():
            affected.append(row)
        for slot, (x, y, v) in enumerate(item["keypoints"]):
            if v == 2 and moved_mask.getpixel((round(x), round(y))):
                covered.append([row, slot])
    assert affected == sorted(decisions) == [8, 11, 12], "Collateral-target set changed"
    assert covered == [[11, 1], [12, 0]], "Corner-coverage set changed"

    lines = raw_label.decode().splitlines(keepends=True)
    original_lines = list(lines)
    for row, decision in decisions.items():
        change = decision["changes"]
        if not change:
            continue
        fields = lines[row - 1].split()
        if "ymax" in change:
            ymin, ymax = old[row - 1]["bbox_xyxy"][1], change["ymax"]
            fields[2], fields[4] = f"{(ymin + ymax) / 1440:.10f}", f"{(ymax - ymin) / 720:.10f}"
        for slot in change.get("unavailable_corner_slots", []):
            assert [row, slot] in covered
            start = 5 + 3 * slot
            fields[start:start + 3] = ["0", "0", "0"]
        lines[row - 1] = " ".join(fields) + "\n"
    proposed_bytes = "".join(lines).encode()
    new = parse_pose_labels(proposed_bytes.decode(), *im.size, "C01")
    assert len(old) == len(new) == 20
    changed_rows = [i + 1 for i, (a, b) in enumerate(zip(original_lines, lines)) if a != b]
    assert changed_rows == [11, 12]
    for row, (a, b) in enumerate(zip(old, new), 1):
        for slot, (pa, pb) in enumerate(zip(a["keypoints"], b["keypoints"])):
            if [row, slot] in covered:
                assert pb == [0, 0, 0]
            else:
                assert pa == pb
        for x, y, v in b["keypoints"]:
            if v == 2:
                x1, y1, x2, y2 = b["bbox_xyxy"]
                assert x1 - 1e-4 <= x <= x2 + 1e-4 and y1 - 1e-4 <= y <= y2 + 1e-4

    im.save(output / "C01-original.png")
    composite.save(output / "C01-composite.png")
    donor_mask.save(output / "C01-donor-mask.png")
    moved_mask.save(output / "C01-pasted-mask.png")
    (output / "C01-proposed-labels.txt").write_bytes(proposed_bytes)
    for name, picture, targets in [("C01-original-review.png", im, old),
                                    ("C01-proposed-review.png", composite, new)]:
        review = picture.copy()
        d = ImageDraw.Draw(review)
        for row in affected:
            item = targets[row - 1]
            d.rectangle(item["bbox_xyxy"], outline=(0, 225, 250), width=1)
            x, y = item["bbox_xyxy"][:2]
            d.text((x, y - 10), str(row), fill=(0, 225, 250))
            for px, py, v in item["keypoints"]:
                if v == 2:
                    d.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(0, 255, 100))
        review.crop((530, 292, 875, 450)).resize((1380, 632), Image.Resampling.NEAREST).save(output / name)

    before_known = sum(p[2] == 2 for t in old for p in t["keypoints"])
    after_known = sum(p[2] == 2 for t in new for p in t["keypoints"])
    assert (before_known, after_known) == (38, 36)
    result = {
        "schema": "occlusion-label-fixture-r130-results-v1",
        "protocol_sha256": sha(raw_protocol), "script_sha256": sha(Path(__file__).read_bytes()),
        "source_image_sha256": sha(raw_image), "source_label_sha256": sha(raw_label),
        "fronts_before_after": [20, 20], "known_corners_before_after": [before_known, after_known],
        "affected_source_rows": affected, "changed_label_rows": changed_rows,
        "newly_unavailable_corners": covered, "unchanged_source_lines": 18,
        "pixel_changes_confined_to_mask": True,
        "identity_map": [{"source_row": i, "proposed_row": i} for i in range(1, 21)],
        "decisions": spec["reviewed_proposal"],
        "assets": {p.name: {"sha256": sha(p.read_bytes()), "bytes": p.stat().st_size}
                   for p in sorted(output.iterdir()) if p.name.startswith("C01-") and p.suffix in {".png", ".txt"}},
        "training_eligibility": False, "training_exclusion_reason": spec["training_exclusion_reason"],
        "native_pipeline_executed": False, "model_forwards": 0, "optimizer_updates": 0,
    }
    write_json(output / "fixture-results.json", result)
    print(json.dumps({k: result[k] for k in ["fronts_before_after", "known_corners_before_after",
          "affected_source_rows", "changed_label_rows", "training_eligibility"]}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    build(args.image, args.labels, args.output, args.repo)

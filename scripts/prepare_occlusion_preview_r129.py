#!/usr/bin/env python3
"""Build a review-only gripper-material preview. Never export training labels."""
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


def build(repo, evidence, image_path, output):
    protocol_path = repo / "docs/thesis/evidence/occlusion-preview-r129/protocol.json"
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    source = protocol["source"]
    image_bytes = image_path.read_bytes()
    assert sha(image_bytes) == source["image_sha256"], "Original TRAIN image differs"
    staging = json.loads((evidence / "staging.json").read_text())
    entries = [r for r in staging["roles"]["candidate"] if r["id"] == source["image_id"]]
    assert len(entries) == 1 and entries[0]["split"] == "train", "Not a unique TRAIN source"
    entry = entries[0]
    assert entry["image_sha256"] == source["image_sha256"]
    label_bytes = (evidence / "datasets/candidate" / entry["label"]).read_bytes()
    assert sha(label_bytes) == entry["label_sha256"], "Historical source labels differ"
    original = Image.open(image_path).convert("RGB")
    assert original.size == (1280, 720)
    targets = parse_pose_labels(label_bytes.decode(), *original.size, source["image_id"])
    output.mkdir(parents=True, exist_ok=True)
    mask = Image.new("L", original.size, 0)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in protocol["mask"]["polygon_xy"]], fill=255)
    mask.save(output / "gripper-mask.png")
    cutout = original.convert("RGBA")
    cutout.putalpha(mask)
    cutout.save(output / "gripper-cutout.png")
    original.save(output / "original.png")
    cases = []
    for spec in protocol["cases"]:
        offset = tuple(spec["translation_xy"])
        shifted = Image.new("RGB", original.size)
        shifted.paste(original, offset)
        moved_mask = Image.new("L", original.size, 0)
        moved_mask.paste(mask, offset)
        composite = Image.composite(shifted, original, moved_mask)
        difference = ImageChops.difference(composite, original)
        outside = ImageChops.multiply(difference, ImageChops.invert(moved_mask).convert("RGB"))
        assert outside.getbbox() is None, "Pixels changed outside the pasted mask"
        filename = spec["id"] + "-preview.png"
        composite.save(output / filename)
        affected = []
        for row, target in enumerate(targets, 1):
            box = target["bbox_xyxy"]
            pixel_box = (max(0, math.floor(box[0])), max(0, math.floor(box[1])),
                         min(1280, math.ceil(box[2])), min(720, math.ceil(box[3])))
            if moved_mask.crop(pixel_box).getbbox() is None:
                continue
            covered = []
            for slot, point in enumerate(target["keypoints"]):
                if point[2] != 2:
                    continue
                x, y = min(1279, max(0, round(point[0]))), min(719, max(0, round(point[1])))
                if moved_mask.getpixel((x, y)):
                    covered.append(slot)
            affected.append({"source_row": row, "original_bbox_xyxy": box,
                             "original_keypoints": target["keypoints"],
                             "covered_known_corner_centres": covered,
                             "status": "visible_extent_and_identity_need_review"})
        cases.append({**spec, "preview_file": filename,
                      "preview_sha256": sha((output / filename).read_bytes()),
                      "pasted_mask_pixels": sum(moved_mask.histogram()[1:]),
                      "affected_box_count": len(affected), "affected_targets": affected,
                      "covered_known_corner_centres": sum(len(r["covered_known_corner_centres"]) for r in affected),
                      "replacement_labels_exported": False,
                      "pixel_change_confined_to_mask": True})
    result = {"schema": "gripper-material-preview-r129-results-v1",
              "status": "review_only_not_training_data", "protocol_sha256": sha(protocol_bytes),
              "script_sha256": sha(Path(__file__).read_bytes()),
              "image_id": source["image_id"], "source_image_sha256": source["image_sha256"],
              "source_label_sha256": entry["label_sha256"], "source_fronts": len(targets),
              "source_label_bytes_preserved": True, "model_forwards": 0, "optimizer_updates": 0,
              "cases": cases, "training_ready": False,
              "limits": [protocol["interpretation"], protocol["targets"], protocol["claim_limits"]]}
    write_json(output / "preview-manifest.json", result)
    print(json.dumps({"cases": len(cases), "affected_boxes": [c["affected_box_count"] for c in cases],
                      "covered_known_corners": [c["covered_known_corner_centres"] for c in cases],
                      "training_ready": False}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    build(args.repo, args.evidence, args.image, args.output)

#!/usr/bin/env python3
"""Prepare authenticated F-only, prediction-free rotation target review sheets.

Every image, coordinate and source identity is written only to a fresh private
directory outside the repository. The caller must supply the approved protocol
hash. Image bytes are read only after protocol, source code and source metadata
authentication. This renderer does not make annotation decisions or load a model.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
HELPER_SHA256 = "0c90229974f4c97f5d6fb37ef78eb50290368ba23f6e9d6aeef77148ff1ac6d8"
PARSER_SHA256 = "3f80bd09efbe97327b705ffe6ad3e662111f3e2bc71b69b51a9d38d7baa90ce0"
PANEL_MANIFEST_SHA256 = "e287e74f74d9e224535b9cf3f544b2646480f22fe012cbc649a299c5d61ac19d"
CAPSULE_SHA256 = "2eaa60c5cab5b1718381fc95e7fd59eaac08545c55fc73a9a0ddb3c6f3ef3693"
ROLES_SHA256 = "6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385"
VIEWS = (("original", None), ("cw_minus20", -20), ("canvas_zero", 0), ("cw_plus20", 20))
VIEW_LABELS = {"original": "Original", "cw_minus20": "Canvas -20 deg CW",
               "canvas_zero": "Canvas 0 deg", "cw_plus20": "Canvas +20 deg CW"}
CONTEXT_PIXELS = 18
TARGETS_PER_SHEET = 4
BACKGROUND = (246, 248, 249)
INK = (31, 43, 49)
BOX_COLOR = (0, 205, 114)
POINT_COLORS = ((0, 218, 255), (255, 201, 30))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), "Input must be a regular nonsymlink file: " + path.name)
    raw = path.read_bytes()
    need(sha(raw) == expected, "Authenticated bytes differ: " + path.name)
    return raw


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    path.chmod(0o600)


def load_geometry():
    checked(ROOT / "scripts/orientation_sensitivity_r146.py", HELPER_SHA256)
    checked(ROOT / "scripts/evaluate_pose.py", PARSER_SHA256)
    import orientation_sensitivity_r146 as geometry
    return geometry


def crop_bounds(box, image_width, image_height, context=CONTEXT_PIXELS):
    """Integer raster crop with source/view-coordinate origin retained."""
    x0, y0, x1, y1 = box
    bounds = [max(0, math.floor(x0) - context), max(0, math.floor(y0) - context),
              min(image_width, math.ceil(x1) + context), min(image_height, math.ceil(y1) + context)]
    need(bounds[2] > bounds[0] and bounds[3] > bounds[1], "Target crop has no area")
    return bounds


def target_view_records(gold_by_view, rasters):
    """Metadata only; no annotation correction or target-dependent view choice."""
    counts = {len(gold) for gold in gold_by_view.values()}
    need(len(counts) == 1, "Target cardinality changes between views")
    result = []
    for row_index in range(next(iter(counts))):
        views = []
        for name, _ in VIEWS:
            target = gold_by_view[name][row_index]
            raster = rasters[name]
            box, points = target["bbox_xyxy"], target["keypoints"]
            views.append({"view": name, "bbox_xyxy": box, "keypoints": points,
                          "raster_size_width_height": [raster.shape[1], raster.shape[0]],
                          "crop_xyxy": crop_bounds(box, raster.shape[1], raster.shape[0])})
        result.append({"row_zero_based": row_index, "row_label": f"R{row_index + 1:03d}", "views": views})
    return result


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def target_overlay(raw_crop, target, crop, scale):
    """Draw after integer nearest-neighbour enlargement; raw companion is intact."""
    enlarged = raw_crop.resize((raw_crop.width * scale, raw_crop.height * scale), Image.Resampling.NEAREST)
    marked = enlarged.copy()
    draw = ImageDraw.Draw(marked)
    x0, y0 = crop[:2]
    box = target["bbox_xyxy"]
    local_box = [(box[0] - x0) * scale, (box[1] - y0) * scale,
                 (box[2] - x0) * scale, (box[3] - y0) * scale]
    draw.rectangle(local_box, outline=BOX_COLOR, width=1)
    for index, (x, y, visibility) in enumerate(target["keypoints"]):
        if visibility != 2:
            continue
        cx, cy = (x - x0) * scale, (y - y0) * scale
        draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=POINT_COLORS[index], outline=(0, 0, 0), width=1)
    return enlarged, marked


def fmt_target(target):
    box = target["bbox_xyxy"]
    point_strings = []
    for name, point in zip(("L", "R"), target["keypoints"]):
        point_strings.append(f"{name}=({point[0]:.1f},{point[1]:.1f})" if point[2] == 2 else name + "=unknown")
    return ["box " + ", ".join(f"{v:.1f}" for v in box), "  ".join(point_strings)]


def write_contact_sheet(path, panel_label, rows, rasters, detail=False):
    """Four view columns; each has an unmarked crop above its marked companion."""
    cell_width = 460 if not detail else 650
    target_height_budget = 180 if not detail else 290
    layout_rows = []
    max_crop_width = max((v["crop_xyxy"][2] - v["crop_xyxy"][0] for r in rows for v in r["views"]), default=1)
    # Never downsample a target crop; unusually wide crops increase the page.
    cell_width = max(cell_width, max_crop_width + 24)
    for row in rows:
        width = max(v["crop_xyxy"][2] - v["crop_xyxy"][0] for v in row["views"])
        height = max(v["crop_xyxy"][3] - v["crop_xyxy"][1] for v in row["views"])
        scale = max(1, min(4 if not detail else 6, (cell_width - 24) // width, target_height_budget // height))
        image_band_height = height * scale
        row_height = 104 + image_band_height * 2
        layout_rows.append((row, scale, image_band_height, row_height))
    columns = 2 if detail else 4
    bands_per_target = len(VIEWS) // columns
    page = Image.new("RGB", (cell_width * columns + 24,
                            98 + sum(r[3] * bands_per_target for r in layout_rows) + 30), BACKGROUND)
    draw = ImageDraw.Draw(page)
    heading = f"{panel_label}  " + ", ".join(row["row_label"] for row in rows)
    draw.text((14, 10), heading, fill=INK, font=font(23, True))
    draw.text((14, 42), "Raw crop above / same crop with proxy box + known corners below. Boxes are review proxies.",
              fill=INK, font=font(17))
    draw.text((14, 65), "Green: source-box enclosure; cyan/yellow: known L/R. All coordinates are view pixels; unknowns stay unknown.",
              fill=INK, font=font(15))
    placements = []
    y = 98
    for row, scale, image_band_height, row_height in layout_rows:
        for start in range(0, len(row["views"]), columns):
            for col, record in enumerate(row["views"][start:start + columns]):
                crop = record["crop_xyxy"]
                raw = Image.fromarray(rasters[record["view"]][crop[1]:crop[3], crop[0]:crop[2]])
                unmarked, marked = target_overlay(raw, record, crop, scale)
                cell_x = 12 + col * cell_width
                image_x = cell_x + (cell_width - unmarked.width) // 2
                raw_y = y + 64
                marked_y = raw_y + image_band_height + 16
                draw.text((cell_x + 6, y + 2), f"{row['row_label']} | {VIEW_LABELS[record['view']]} | {scale}x nearest",
                          fill=INK, font=font(16, True))
                for line, value in enumerate(fmt_target(record)):
                    draw.text((cell_x + 6, y + 25 + 18 * line), value, fill=INK, font=font(14))
                page.paste(unmarked, (image_x, raw_y))
                page.paste(marked, (image_x, marked_y))
                placements.append({"row_zero_based": row["row_zero_based"], "view": record["view"],
                                   "crop_xyxy": crop, "display_integer_scale": scale,
                                   "raw_display_top_left_xy": [image_x, raw_y],
                                   "overlay_display_top_left_xy": [image_x, marked_y],
                                   "mapping": "display=(view_coordinate-crop_top_left)*scale+display_top_left; source raster samples use nearest-neighbour enlargement"})
                if col:
                    draw.line((cell_x, y, cell_x, y + row_height - 8), fill=(213, 221, 224), width=1)
            y += row_height
            draw.line((12, y - 5, page.width - 12, y - 5), fill=(198, 209, 214), width=1)
    draw.text((14, page.height - 23), "Private review preparation. No detector predictions, box corrections or annotation admission.", fill=INK, font=font(13))
    page.save(path)
    path.chmod(0o600)
    return {"file": path.name, "size_width_height": list(page.size), "placements": placements}


def mark_full(rgb, gold):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for index, target in enumerate(gold):
        box = target["bbox_xyxy"]
        draw.rectangle(box, outline=BOX_COLOR, width=1)
        draw.text((box[0] + 2, box[1] + 1), f"R{index + 1:03d}", fill=(255, 255, 255), font=font(12), stroke_width=1, stroke_fill=(0, 0, 0))
        for slot, (x, y, visibility) in enumerate(target["keypoints"]):
            if visibility == 2:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=POINT_COLORS[slot], outline=(0, 0, 0))
    return image


def overview(path, panel_label, images, caption):
    """Navigation only; full-resolution rasters and target sheets are separate."""
    panel = 736
    page = Image.new("RGB", (panel * 2 + 36, panel * 2 + 114), BACKGROUND)
    draw = ImageDraw.Draw(page)
    draw.text((14, 10), f"{panel_label} | {caption}", fill=INK, font=font(22, True))
    draw.text((14, 39), "Overview is reduced for navigation; inspect full rasters and integer-enlarged target sheets for boundaries.", fill=INK, font=font(14))
    for index, (name, _) in enumerate(VIEWS):
        col, row = index % 2, index // 2
        x, y = 12 + col * (panel + 12), 64 + row * (panel + 20)
        draw.text((x + 3, y), VIEW_LABELS[name], fill=INK, font=font(17, True))
        im = images[name].copy()
        im.thumbnail((panel, panel - 24), Image.Resampling.LANCZOS)
        page.paste(im, (x + (panel - im.width) // 2, y + 24 + (panel - 24 - im.height) // 2))
    page.save(path)
    path.chmod(0o600)
    return {"file": path.name, "size_width_height": list(page.size)}


def decode_authenticated(path, record):
    import cv2
    raw = checked(path, record["image_sha256"])
    need(len(raw) == record["image_bytes"], "Encoded source byte count differs")
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    need(bgr is not None and bgr.shape == (720, 1280, 3) and bgr.dtype == np.uint8,
         "Decoded image shape/type differs")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    typed = b"r144-decoded-rgb-v1\0" + (1280).to_bytes(4, "big") + (720).to_bytes(4, "big") + rgb.tobytes()
    need(sha(typed) == record["decoded_rgb_sha256"], "Decoded RGB source hash differs")
    return rgb


def prepare(args):
    # This guard precedes every source-image read and output write.
    protocol_raw = checked(args.protocol, args.protocol_sha256)
    protocol = json.loads(protocol_raw)
    need("r149" in protocol.get("schema", "").lower(), "Not an R149 protocol")
    geometry = load_geometry()
    checked(args.capsule, CAPSULE_SHA256)
    checked(args.roles, ROLES_SHA256)
    manifest = json.loads(checked(args.panel_manifest, PANEL_MANIFEST_SHA256))
    aggregate, selected, gold_by_id = geometry.select_panel(args.capsule, args.roles)
    source_records = {r["id"]: r for r in manifest["records"]}
    need(len(source_records) == 8 and set(source_records) == {r["id"] for r in selected}, "Panel manifest membership differs")
    for record in selected:
        retained = source_records[record["id"]]
        for key in ("image_sha256", "decoded_rgb_sha256", "label_sha256", "front_count", "known_corners", "width", "height"):
            need(record[key] == retained[key], "Panel manifest source identity differs")
        need(record["role"] == "detector_fit" and record["image_file"] == Path(record["image_file"]).name,
             "Source role or image path differs")
    need(aggregate["totals"] == {"photographs": 8, "occupied_photographs": 6, "empty_photographs": 2,
                                "fronts": 146, "known_endpoints": 278, "corner_counts": {"0": 4, "1": 6, "2": 136}},
         "Fixed panel census differs")
    output = args.output.resolve()
    need(not output.is_relative_to(ROOT), "Private image/coordinate output must remain outside the repository")
    need(not output.exists(), "Preserve previous renders; use a fresh private output directory")
    output.mkdir(parents=True, mode=0o700)
    photos, rendered = [], []
    for record in selected:
        label = record["panel_label"]
        photo_dir = output / label
        photo_dir.mkdir(mode=0o700)
        rgb = decode_authenticated(args.images / record["image_file"], record)
        gold = gold_by_id[record["id"]]
        rasters, targets, matrices = {}, {}, {}
        for name, angle in VIEWS:
            if angle is None:
                raster, matrix = rgb, [[1., 0., 0.], [0., 1., 0.]]
                view_gold = gold
            else:
                raster, matrix = geometry.render_view(rgb, angle)
                view_gold = geometry.transform_gold(gold, matrix)
            need(len(view_gold) == len(gold), "A source target disappeared")
            need([[p[2] for p in row["keypoints"]] for row in view_gold] == [[p[2] for p in row["keypoints"]] for row in gold],
                 "An endpoint availability flag changed")
            rasters[name], targets[name], matrices[name] = raster, view_gold, matrix
        target_records = target_view_records(targets, rasters)
        raw_images, marked_images = {}, {}
        raster_records = []
        for name, _ in VIEWS:
            raw_images[name] = Image.fromarray(rasters[name])
            marked_images[name] = mark_full(rasters[name], targets[name])
            for kind, im in (("raw", raw_images[name]), ("proxy", marked_images[name])):
                path = photo_dir / f"{name}-{kind}.png"
                im.save(path)
                path.chmod(0o600)
            raster_records.append({"view": name, "affine_source_to_view": matrices[name],
                                   "rgb_sha256": sha(rasters[name].tobytes()),
                                   "size_width_height": [rasters[name].shape[1], rasters[name].shape[0]],
                                   "raw_file": f"{name}-raw.png", "proxy_file": f"{name}-proxy.png"})
        navigation = [overview(photo_dir / "overview-raw.png", label, raw_images, "Unmarked pixels"),
                      overview(photo_dir / "overview-proxy.png", label, marked_images, "Proxy boxes and known corners")]
        sheets, details = [], []
        for start in range(0, len(target_records), TARGETS_PER_SHEET):
            rows = target_records[start:start + TARGETS_PER_SHEET]
            path = photo_dir / f"sheet-{start + 1:03d}-{start + len(rows):03d}.png"
            sheets.append(write_contact_sheet(path, label, rows, rasters))
        for row in target_records:
            path = photo_dir / f"detail-{row['row_zero_based'] + 1:03d}.png"
            details.append(write_contact_sheet(path, label, [row], rasters, detail=True))
        photo = {"panel_label": label, "source_id": record["id"], "source_image_file": record["image_file"],
                 "image_sha256": record["image_sha256"], "decoded_rgb_sha256": record["decoded_rgb_sha256"],
                 "label_sha256": record["label_sha256"], "source_fronts": len(gold),
                 "source_known_endpoints": sum(p[2] == 2 for item in gold for p in item["keypoints"]),
                 "rasters": raster_records, "target_records": target_records, "overviews": navigation,
                 "sheets": sheets, "details": details}
        write_json(photo_dir / "review-layout.json", photo)
        photos.append(photo)
        rendered.append({"panel_label": label, "fronts": len(gold), "sheets": len(sheets), "details": len(details),
                         "target_view_cells": len(target_records) * len(VIEWS)})
    coverage = Counter((p["panel_label"], r["row_zero_based"], v["view"]) for p in photos for r in p["target_records"] for v in r["views"])
    need(len(coverage) == 584 and set(coverage.values()) == {1}, "Target/view coverage is incomplete or repeated")
    need(sum(r["sheets"] for r in rendered) == 38, "Four-target sheet inventory differs")
    private = {"schema": "r149-private-visual-review-layout-v1", "protocol_sha256": args.protocol_sha256,
               "source_panel": aggregate, "photographs": photos,
               "review_status": "unreviewed; generated images and coordinates are working diagnostic material"}
    write_json(output / "review-layout-private.json", private)
    import cv2
    receipts = []
    for path in sorted(output.rglob("*")):
        if path.is_file():
            raw = path.read_bytes()
            receipts.append({"file": path.relative_to(output).as_posix(), "bytes": len(raw), "sha256": sha(raw)})
    receipt = {"schema": "r149-visual-render-receipt-v1", "status": "rendered-unreviewed",
               "created_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": args.protocol_sha256,
               "renderer_sha256": sha(Path(__file__).read_bytes()),
               "source_authentication": {"panel_manifest_sha256": PANEL_MANIFEST_SHA256,
                    "capsule_sha256": CAPSULE_SHA256, "roles_sha256": ROLES_SHA256,
                    "r146_geometry_helper_sha256": HELPER_SHA256, "source_parser_sha256": PARSER_SHA256},
               "source_panel": aggregate, "views": [{"name": name, "clockwise_degrees": angle} for name, angle in VIEWS],
               "counts": {"source_images_decoded": len(photos), "source_labels_parsed": len(photos),
                          "other_role_labels_parsed": 0, "raster_views": len(photos) * len(VIEWS),
                          "source_targets": 146, "target_view_cells": len(coverage),
                          "four_target_contact_sheets": sum(r["sheets"] for r in rendered),
                          "single_target_detail_sheets": sum(r["details"] for r in rendered),
                          "overview_pages": len(photos) * 2, "detector_forwards": 0, "training_updates": 0},
               "display": {"crop_context_view_pixels": CONTEXT_PIXELS, "target_enlargement": "integer nearest-neighbour; no target downsampling",
                           "overview_reduction": "Pillow LANCZOS for navigation only", "overlay": "one-pixel enclosure after enlargement; known points only; unmarked companion retained"},
               "runtime": {"numpy": np.__version__, "opencv": cv2.__version__, "Pillow": importlib.metadata.version("Pillow")},
               "per_photo_render_counts": rendered, "private_artifacts": receipts,
               "limits": ["Rendering does not adjudicate visible-front boundaries or source annotation correctness.",
                          "All rotated boxes are source-AABB enclosures, not independently reviewed silhouettes.",
                          "Original and zero-canvas are separate controls; their source pixels coincide exactly.",
                          "No new labels are admitted, no inference policy is changed, and no model improvement is measured."]}
    write_json(output / "render-receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--capsule", type=Path, default=ROOT / "docs/thesis/evidence/detector-holdout-r144/inputs.zip")
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--panel-manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = prepare(args)
    print(json.dumps({"status": receipt["status"], "counts": receipt["counts"], "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()

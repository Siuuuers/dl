#!/usr/bin/env python3
"""Profile exact current development pixels and fixed outcomes, without inference.

R78's pixel-center rectangle, integer encoded-luma coefficients and five-pixel
ring are retained. The frozen protocol makes the reference/prediction distinction
and geometry-only comparison selection explicit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
from PIL import Image, __version__ as pillow_version

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/thesis/evidence/failure-properties-r109/appearance-protocol.json"
PROTOCOL_SHA = "3c504b05f22eabb0bf3351f6c165bde3d811495518b0dac843419a5db9a9e035"
FIELDS = ("width_px", "height_px", "shorter_side_px", "area_px2", "aspect_ratio",
          "brightness_median", "brightness_p90_p10", "ring_median",
          "ring_difference_signed", "ring_difference_absolute",
          "height_within_image_known_rank", "brightness_within_image_known_rank",
          "range_within_image_known_rank", "contrast_within_image_known_rank")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def save(path, value):
    path = Path(path)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def rectangle(box, width, height):
    # The same center inclusion rule as R78, not floor/ceil box coverage.
    return tuple(max(0, min(limit, math.ceil(float(edge) - .5)))
                 for edge, limit in zip(box, (width, height, width, height)))


def region_features(plane, box):
    left, top, right, bottom = map(float, box)
    width, height = right - left, bottom - top
    need(width > 0 and height > 0, "Nonpositive source region")
    image_h, image_w = plane.shape
    distances = {"left": left, "top": top, "right": image_w - right, "bottom": image_h - bottom}
    border_sides = [side for side, distance in distances.items() if distance <= 1.00001]
    x0, y0, x1, y1 = rectangle(box, image_w, image_h)
    inside = plane[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else np.empty(0)
    rx0, ry0, rx1, ry1 = rectangle([left - 5, top - 5, right + 5, bottom + 5], image_w, image_h)
    ring_region = plane[ry0:ry1, rx0:rx1]
    mask = np.ones(ring_region.shape, dtype=bool)
    if inside.size:
        mask[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = False
    ring = ring_region[mask]
    median = float(np.median(inside)) if inside.size else None
    ring_median = float(np.median(ring)) if ring.size else None
    difference = median - ring_median if median is not None and ring_median is not None else None
    quantiles = np.quantile(inside, [.1, .9], method="linear") if inside.size else [None, None]
    return {
        "bbox_xyxy": [left, top, right, bottom], "width_px": width, "height_px": height,
        "shorter_side_px": min(width, height), "area_px2": width * height, "aspect_ratio": width / height,
        "minimum_border_distance_px": min(distances.values()), "border_touch": bool(border_sides),
        "border_sides": border_sides, "pixel_slice_xyxy": [x0, y0, x1, y1],
        "ring_outer_slice_xyxy": [rx0, ry0, rx1, ry1], "region_pixels": int(inside.size),
        "ring_pixels": int(ring.size), "brightness_median": median,
        "brightness_p10": None if quantiles[0] is None else float(quantiles[0]),
        "brightness_p90": None if quantiles[1] is None else float(quantiles[1]),
        "brightness_p90_p10": None if quantiles[0] is None else float(quantiles[1] - quantiles[0]),
        "ring_median": ring_median, "ring_difference_signed": difference,
        "ring_difference_absolute": abs(difference) if difference is not None else None,
    }


def iou(first, second):
    overlap = max(0., min(first[2], second[2]) - max(first[0], second[0])) * max(
        0., min(first[3], second[3]) - max(first[1], second[1]))
    if overlap == 0:
        return 0.
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in (first, second)]
    scale = max(areas)
    return (overlap / scale) / (sum(a / scale for a in areas) - overlap / scale)


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"n": 0, "min": None, "q25": None, "median": None, "q75": None, "max": None}
    need(all(math.isfinite(v) for v in values), "Nonfinite descriptor")
    q = np.quantile(values, [0, .25, .5, .75, 1], method="linear")
    return {"n": len(values), **dict(zip(("min", "q25", "median", "q75", "max"), map(float, q)))}


def summarize(rows, fields=FIELDS):
    return {"n": len(rows), "images": len({row["image"] for row in rows}),
            "border_touch_count": sum(row["border_touch"] for row in rows),
            "known_corner_counts": dict(Counter(str(row.get("known_corners")) for row in rows)),
            "features": {field: distribution(row.get(field) for row in rows) for field in fields}}


def midranks(rows, source, destination):
    values = [row[source] for row in rows]
    need(all(value is not None for value in values), "An empty reference pixel region prevents ranking")
    for row in rows:
        value = row[source]
        row[destination] = (sum(x < value for x in values) + .5 * sum(x == value for x in values)) / len(rows)


def choose_controls(rows):
    detected = [row for row in rows if row["known_corners"] < 2 and row["detected"]]
    missed = [row for row in rows if not row["detected"]]
    selections = []
    for target in missed:
        tiers = [
            [r for r in detected if r["image"] == target["image"] and r["known_corners"] == target["known_corners"] and r["border_touch"] == target["border_touch"]],
            [r for r in detected if r["image"] == target["image"] and r["known_corners"] == target["known_corners"]],
            [r for r in detected if r["image"] == target["image"]],
            [r for r in detected if r["known_corners"] == target["known_corners"] and r["border_touch"] == target["border_touch"]],
            detected,
        ]
        tier, pool = next((i + 1, pool) for i, pool in enumerate(tiers) if pool)
        def distance(row):
            return math.hypot(math.log(row["width_px"] / target["width_px"]), math.log(row["height_px"] / target["height_px"]))
        chosen = min(pool, key=lambda row: (distance(row), row["reference_id"]))
        selections.append({"miss_reference_id": target["reference_id"], "control_reference_id": chosen["reference_id"],
                           "tier": tier, "pool_size": len(pool), "log_dimension_distance": distance(chosen),
                           "same_image": target["image"] == chosen["image"],
                           "same_known_corners": target["known_corners"] == chosen["known_corners"],
                           "same_border_touch": target["border_touch"] == chosen["border_touch"],
                           "miss": target, "control": chosen,
                           "miss_minus_control": {field: target[field] - chosen[field] for field in FIELDS}})
    reuse = Counter(row["control_reference_id"] for row in selections)
    for row in selections:
        row["control_use_count"] = reuse[row["control_reference_id"]]
    return selections


def run(args):
    need(sha(PROTOCOL) == PROTOCOL_SHA, "Frozen appearance protocol differs")
    protocol = read(PROTOCOL)
    need(sha(args.inventory) == protocol["inventory_sha256"], "Case inventory differs from protocol")
    inventory = read(args.inventory)
    need(inventory["counts"]["reference_fronts"] == 658 and len(inventory["images"]) == 20, "Wrong cohort")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    references, predictions, image_inputs = [], [], []
    for image_id, entry in sorted(inventory["images"].items()):
        image_path = args.images / entry["image_file"]
        need(sha(image_path) == entry["image_sha256"], f"Original image differs: {image_id}")
        with Image.open(image_path) as source:
            need(source.mode == "RGB" and source.size == (1280, 720), f"Unexpected original mode or size: {image_id}")
            rgb_bytes = np.asarray(source, dtype=np.uint8)
            rgb = rgb_bytes.astype(np.uint32)
        plane = (rgb @ np.array([2126, 7152, 722], dtype=np.uint32)).astype(np.float64) / 10000.
        image_inputs.append({"image": image_id, "encoded_sha256": sha(image_path),
                             "decoded_rgb_sha256": hashlib.sha256(rgb_bytes.tobytes()).hexdigest(),
                             "reference_label_sha256": entry["reference_label_sha256"],
                             "size": [1280, 720], "bytes": image_path.stat().st_size})
        image_rows = []
        model = entry["models"]["reference"]
        for ref in entry["references"]:
            outcome = model["reference_cases"][ref["id"]]
            generic = entry["models"]["candidate"]["reference_cases"][ref["id"]]
            row = {"reference_id": ref["id"], "image": image_id, "known_corners": ref["known_corners"],
                   "detected": outcome["detected"], "anchor": outcome["anchor"],
                   "prediction_index": outcome["prediction_index"], "generic_detected": generic["detected"],
                   **region_features(plane, ref["bbox_xyxy"])}
            image_rows.append(row)
        for known in (0, 1, 2):
            block = [row for row in image_rows if row["known_corners"] == known]
            for row in block:
                row["image_known_block_size"] = len(block)
            for source, destination in (("height_px", "height_within_image_known_rank"),
                                        ("brightness_median", "brightness_within_image_known_rank"),
                                        ("brightness_p90_p10", "range_within_image_known_rank"),
                                        ("ring_difference_absolute", "contrast_within_image_known_rank")):
                midranks(block, source, destination)
        references.extend(image_rows)
        for index, prediction in enumerate(model["predictions"]):
            overlaps = [iou(prediction["bbox_xyxy"], ref["bbox_xyxy"]) for ref in entry["references"]]
            best_index = int(np.argmax(overlaps)) if max(overlaps, default=0.) > 0 else None
            best = image_rows[best_index] if best_index is not None else None
            features = region_features(plane, prediction["bbox_xyxy"])
            predictions.append({"image": image_id, "anchor": prediction["anchor"], "prediction_index": index,
                                "category": prediction["category"], "confidence": prediction["confidence"],
                                "best_overlap_iou": overlaps[best_index] if best is not None else 0.,
                                "best_overlap_reference_id": best["reference_id"] if best else None,
                                "known_corners": best["known_corners"] if best else None,
                                "width_ratio_to_best_reference": features["width_px"] / best["width_px"] if best else None,
                                "height_ratio_to_best_reference": features["height_px"] / best["height_px"] if best else None,
                                **features})
    need(len(references) == 658 and len(predictions) == 678, "Row counts differ")
    need(sum(not r["detected"] for r in references) == 8, "Miss count differs")
    need(sum(r["known_corners"] == 2 for r in references) == 583, "Complete cohort differs")
    category_counts = Counter(row["category"] for row in predictions)
    need(category_counts == {"matched": 650, "duplicate": 2, "other": 26}, f"Prediction categories differ: {category_counts}")
    need(all(row["known_corners"] < 2 for row in references if not row["detected"]), "Unexpected complete miss")
    grouped = {}
    for name, group in (("all", references), ("missed_partial", [r for r in references if not r["detected"]]),
                        ("detected_partial", [r for r in references if r["detected"] and r["known_corners"] < 2]),
                        ("detected_complete", [r for r in references if r["detected"] and r["known_corners"] == 2])):
        grouped[name] = summarize(group)
    strata = {str(known): {state: summarize([r for r in references if r["known_corners"] == known and r["detected"] == detected])
                           for state, detected in (("missed", False), ("detected", True))} for known in (0, 1, 2)}
    block_rows = []
    for image_id in inventory["images"]:
        for known in (0, 1, 2):
            block = [r for r in references if r["image"] == image_id and r["known_corners"] == known]
            missed, detected = [r for r in block if not r["detected"]], [r for r in block if r["detected"]]
            if missed and detected:
                block_rows.append({"image": image_id, "known_corners": known, "misses": len(missed), "detected": len(detected),
                                   "missed_ids": [r["reference_id"] for r in missed],
                                   "missed_minus_detected_median": {field: float(np.median([r[field] for r in missed]) - np.median([r[field] for r in detected])) for field in FIELDS}})
    controls = choose_controls(references)
    summary = {"schema": "failure-properties-r109-appearance-summary-v1", "development_only": True,
               "protocol_sha256": PROTOCOL_SHA, "images": 20, "references": 658, "primary_predictions": 678,
               "primary_outcomes": dict(category_counts), "reference_groups": grouped, "known_corner_strata": strata,
               "within_photo_known_blocks": block_rows,
               "block_differences": {field: distribution(b["missed_minus_detected_median"][field] for b in block_rows) for field in FIELDS},
               "prediction_groups": {category: summarize([r for r in predictions if r["category"] == category], FIELDS[:10] + ("best_overlap_iou", "width_ratio_to_best_reference", "height_ratio_to_best_reference")) for category in category_counts},
               "control_summary": {"n": len(controls), "unique_controls": len({c["control_reference_id"] for c in controls}),
                                   "tiers": dict(Counter(str(c["tier"]) for c in controls)),
                                   "same_image": sum(c["same_image"] for c in controls),
                                   "differences": {field: distribution(c["miss_minus_control"][field] for c in controls) for field in FIELDS}},
               "no_model_calls": True, "no_annotation_changes": True,
               "interpretation": "Descriptive current-pixel properties. Matching controls does not isolate causes; correlated fronts and selected outcomes remain development evidence."}
    save(out / "all-reference-descriptors.json.gz", references)
    save(out / "all-prediction-descriptors.json.gz", predictions)
    save(out / "appearance-summary.json", summary)
    save(out / "matched-controls.json", controls)
    save(out / "appearance-inputs.json", {"protocol_sha256": PROTOCOL_SHA, "script_sha256": sha(__file__),
                                          "inventory_sha256": sha(args.inventory), "image_inputs": image_inputs,
                                          "dependencies": {"python": platform.python_version(), "numpy": np.__version__, "pillow": pillow_version}})
    names = protocol["outputs"]
    save(out / "appearance-validation.json", {"status": "passed", "references": len(references), "predictions": len(predictions),
                                              "misses": 8, "duplicates": 2, "other_extras": 26, "image_hashes_verified": 20,
                                              "empty_reference_pixel_regions": sum(r["region_pixels"] == 0 for r in references),
                                              "empty_prediction_pixel_regions": sum(r["region_pixels"] == 0 for r in predictions),
                                              "protocol_sha256": PROTOCOL_SHA, "script_sha256": sha(__file__),
                                              "outputs": {name: sha(out / name) for name in names if name != "appearance-validation.json"}})
    return {"status": "passed", "images": 20, "references": 658, "predictions": 678, "controls": summary["control_summary"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROTOCOL.parent)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({key: value for key, value in result.items() if key != "controls"}, indent=2))


if __name__ == "__main__":
    main()

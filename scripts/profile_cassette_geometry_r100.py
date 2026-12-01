#!/usr/bin/env python3
"""Describe historical cassette errors and geometric training support from saved labels.

No image inference, training, threshold selection or visual appearance judgement.
R73 labels and training labels are checked against the returned staging manifest.
Historical outcomes come from the unchanged R92/R97 saved-output evidence.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_json(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def quantiles(values):
    values = sorted(values)
    if not values:
        return None
    def q(f):
        i = f * (len(values) - 1)
        lo, hi = math.floor(i), math.ceil(i)
        return values[lo] + (values[hi] - values[lo]) * (i - lo)
    return {"n": len(values), "min": values[0], "q25": q(.25),
            "median": q(.5), "q75": q(.75), "max": values[-1]}


def box_iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter) if aa + ab - inter > 0 else 0.


def box_gap(a, b):
    dx = max(a[0] - b[2], b[0] - a[2], 0.)
    dy = max(a[1] - b[3], b[1] - a[3], 0.)
    return math.hypot(dx, dy)


def features(image, index, label, size):
    iw, ih = size
    row = list(map(float, label.split()))
    need(len(row) == 11 and row[0] == 0, "Unexpected pose-label layout")
    _, cx, cy, w, h, lx, ly, lv, rx, ry, rv = row
    need(w > 0 and h > 0, "Nonpositive label extent")
    x1, y1, x2, y2 = (cx - w / 2) * iw, (cy - h / 2) * ih, (cx + w / 2) * iw, (cy + h / 2) * ih
    width, height = w * iw, h * ih
    border = min(x1, y1, iw - x2, ih - y2)
    return {"image": image, "reference_index": index, "reference": f"{image}/R{index + 1:03d}",
            "bbox_xyxy": [x1, y1, x2, y2], "image_size_wh": list(size),
            "known_corners": int(lv > 0) + int(rv > 0),
            "keypoints": [[lx * iw, ly * ih, int(lv)], [rx * iw, ry * ih, int(rv)]],
            "width_px": width, "height_px": height, "short_side_px": min(width, height),
            "area_px2": width * height, "aspect_width_over_height": width / height,
            "width_normalized": w, "height_normalized": h, "area_normalized": w * h,
            "center_normalized": [cx, cy], "min_image_border_distance_px": border,
            "border_touch_1px": border <= 1. + 1e-4}


def parse_labels(image, data, size):
    return [features(image, i, line, size) for i, line in enumerate(data.decode().splitlines()) if line.strip()]


def metric_summary(rows, outcomes=False):
    d = {"fronts": len(rows), "images_with_fronts": len({r["image"] for r in rows}),
         "known_corners": dict(sorted(Counter(str(r["known_corners"]) for r in rows).items())),
         "border_touch_1px": sum(r["border_touch_1px"] for r in rows)}
    for key in ["width_px", "height_px", "short_side_px", "area_px2", "aspect_width_over_height", "min_image_border_distance_px"]:
        d[key] = quantiles([r[key] for r in rows])
    if outcomes:
        d.update(detected=sum(r["detected_historical_qfl"] for r in rows),
                 missed=sum(not r["detected_historical_qfl"] for r in rows))
        d["detection_fraction"] = d["detected"] / len(rows) if rows else None
    return d


def geometry_distance(a, b):
    return math.hypot(math.log(a["width_px"] / b["width_px"]), math.log(a["height_px"] / b["height_px"]))


def main(args):
    root, ret, output = args.root.resolve(), args.return_root.resolve(), args.output.resolve()
    sources = {}
    def read(path, logical, expected=None):
        data = path.read_bytes()
        got = digest(data)
        need(expected is None or got == expected, "Input hash differs: " + logical)
        sources[logical] = {"sha256": got, "bytes": len(data)}
        return data
    def jread(path, logical):
        data = read(path, logical)
        return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
    staging = jread(ret / "staging.json", "return/staging.json")
    manifest = jread(ret / "inputs/source-manifest.json", "return/inputs/source-manifest.json")
    extra_manifest = jread(ret / "inputs/r47-review-manifest.json", "return/inputs/r47-review-manifest.json")
    dims = {r["id"]: r["original_size"] for r in manifest["records"]}
    dims.update({r["image_id"]: r["image_size"] for r in extra_manifest["frames"]})
    image_hashes = {r["id"]: r["image_sha256"] for r in manifest["records"]}
    image_hashes.update({r["image_id"]: r["source_image_sha256"] for r in extra_manifest["frames"]})
    for entry in staging["roles"]["reference"]:
        need(image_hashes[entry["id"]] == entry["image_sha256"], "Dimension-manifest image identity differs")
    r92_path = "docs/thesis/evidence/one2one-r92/cases.json.gz"
    r92 = jread(root / r92_path, "repository/" + r92_path)["r73"]
    r92_summary_path = "docs/thesis/evidence/one2one-r92/summary.json"
    r92_summary = jread(root / r92_summary_path, "repository/" + r92_summary_path)
    r97_path = "docs/thesis/evidence/main-recipes-r97/cases.json.gz"
    r97 = jread(root / r97_path, "repository/" + r97_path)["per_front"]["r73"]
    outcomes = {(r["image"], r["reference_index"]): r for r in r97["qfl_one2one"]}
    misses = {r["reference"]: r for r in r92["misses"]}
    need(len(misses) == 21, "Historical missed-front inventory differs")
    all_dev = []
    for image, expected in sorted(r92_summary["reference_labels_sha256"]["r73"].items()):
        relative = "references/r73/labels/" + image + ".txt"
        rows = parse_labels(image, read(ret / relative, "return/" + relative, expected), dims[image])
        for row in rows:
            outcome = outcomes[(image, row["reference_index"])]
            need(outcome["complete_reference"] == (row["known_corners"] == 2), "Corner denominator differs")
            row["detected_historical_qfl"] = outcome["detected"]
            for name in ["supplied", "adapted"]:
                other = next(v for v in r97[name] if (v["image"], v["reference_index"]) == (image, row["reference_index"]))
                row["detected_" + name] = other["detected"]
            miss = misses.get(row["reference"])
            need((miss is None) == outcome["detected"], "Saved miss/outcome mismatch")
            row["miss_mechanism"] = miss["mechanism"] if miss else None
            row["max_raw_iou"] = miss["maximum_raw_iou"] if miss else None
            highest = miss["highest_score_eligible"] if miss else None
            row["best_eligible_score"] = highest["p"] if highest else None
            positive = miss["sole_assigned_positive"] if miss else None
            row["positive_target_score"] = positive["q"] if positive else None
            row["positive_score"] = positive["p"] if positive else None
            row["positive_box_iou"] = positive["owner_components"]["ordinary_iou_original"] if positive else None
            if miss:
                need(max(abs(a - b) for a, b in zip(row["bbox_xyxy"], miss["target"]["bbox_xyxy"])) < 1e-6,
                     "Reference-coordinate reconstruction differs")
            neighbours = [other for other in rows if other["reference_index"] != row["reference_index"]]
            if neighbours:
                nearest = min(neighbours, key=lambda other: (box_gap(row["bbox_xyxy"], other["bbox_xyxy"]), other["reference_index"]))
                row["nearest_reference_edge_gap_px"] = box_gap(row["bbox_xyxy"], nearest["bbox_xyxy"])
                row["nearest_reference"] = nearest["reference"]
                row["maximum_other_reference_iou"] = max(box_iou(row["bbox_xyxy"], other["bbox_xyxy"]) for other in neighbours)
                row["neighbours_within_10px_box_edge_gap"] = sum(box_gap(row["bbox_xyxy"], other["bbox_xyxy"]) <= 10. + 1e-4 for other in neighbours)
            all_dev.append(row)
    need(len(all_dev) == 658 and sum(r["detected_historical_qfl"] for r in all_dev) == 637, "Historical inventory differs")
    training = []
    entries = staging["roles"]["reference"]
    need(entries == staging["roles"]["candidate"], "Paired label membership differs")
    for entry in entries:
        if entry["split"] != "train":
            continue
        relative = "datasets/reference/" + entry["label"]
        rows = parse_labels(entry["id"], read(ret / relative, "return/" + relative, entry["label_sha256"]), dims[entry["id"]])
        training.extend(rows)
    need(len(training) == 3999 and Counter(r["known_corners"] for r in training) == {2: 3397, 1: 465, 0: 137}, "Training annotation inventory differs")
    partial = [r for r in all_dev if r["known_corners"] < 2]
    detected_partial = [r for r in partial if r["detected_historical_qfl"]]
    for row in partial:
        neighbours = [r for r in training if r["known_corners"] == row["known_corners"]
                      and r["border_touch_1px"] == row["border_touch_1px"]
                      and .5 <= r["width_px"] / row["width_px"] <= 2.
                      and .5 <= r["height_px"] / row["height_px"] <= 2.]
        row["coarse_training_geometry_support"] = {"annotations": len(neighbours), "images": len({r["image"] for r in neighbours})}
        if not row["detected_historical_qfl"]:
            same_image = [r for r in detected_partial if r["image"] == row["image"] and r["known_corners"] == row["known_corners"]]
            pool = same_image or [r for r in detected_partial if r["known_corners"] == row["known_corners"]]
            row["detected_geometry_controls"] = [{"reference": r["reference"], "same_image": r["image"] == row["image"],
                "border_touch_1px": r["border_touch_1px"], "width_px": r["width_px"], "height_px": r["height_px"],
                "distance_log_width_height": geometry_distance(row, r)}
                for r in sorted(pool, key=lambda r: (geometry_distance(row, r), r["reference"]))[:3]]
    ref_map = {r["reference"]: r for r in all_dev}
    extra_rows = []
    for extra in r92["other_extras"]:
        row = {"image": extra["image"], "anchor": extra["anchor"], "bbox_xyxy": extra["prediction"]["bbox_xyxy"],
               "score": extra["p"], "native_foreground": extra["native_foreground"], "native_q": extra["q"]}
        overlap = extra["greatest_overlap"]
        same_image = [r for r in all_dev if r["image"] == extra["image"]]
        recomputed_overlap = max((box_iou(row["bbox_xyxy"], r["bbox_xyxy"]) for r in same_image), default=0.)
        need(abs(recomputed_overlap - (overlap["ordinary_iou"] if overlap else 0.)) < 1e-9,
             "Extra-to-reference overlap replay differs")
        # An all-zero overlap tie is not a physical association with reference row 1.
        if overlap and overlap["ordinary_iou"] > 0:
            target = ref_map[overlap["reference"]]
            p, g = row["bbox_xyxy"], target["bbox_xyxy"]
            inter = max(0., min(p[2], g[2]) - max(p[0], g[0])) * max(0., min(p[3], g[3]) - max(p[1], g[1]))
            row.update(best_overlap_reference=target["reference"], best_overlap_iou=overlap["ordinary_iou"],
                       reference_known_corners=target["known_corners"], reference_detected=target["detected_historical_qfl"],
                       width_ratio_to_reference=(p[2] - p[0]) / target["width_px"], height_ratio_to_reference=(p[3] - p[1]) / target["height_px"],
                       prediction_area_outside_reference_fraction=1. - inter / ((p[2] - p[0]) * (p[3] - p[1])),
                       outward_extent_px={"left": max(0., g[0] - p[0]), "right": max(0., p[2] - g[2]),
                                          "top": max(0., g[1] - p[1]), "bottom": max(0., p[3] - g[3])})
        else:
            row.update(best_overlap_reference=None, best_overlap_iou=0.)
        extra_rows.append(row)
    groups = {"all_development": all_dev, "complete_development": [r for r in all_dev if r["known_corners"] == 2],
              "partial_development": partial, "partial_detected": detected_partial,
              "partial_missed": [r for r in partial if not r["detected_historical_qfl"]]}
    slices = []
    for name, condition in [
        ("zero_known_corners", lambda r: r["known_corners"] == 0),
        ("one_known_corner", lambda r: r["known_corners"] == 1),
        ("border_touch_1px", lambda r: r["border_touch_1px"]),
        ("interior_gt_1px", lambda r: not r["border_touch_1px"]),
        ("short_side_le_16px", lambda r: r["short_side_px"] <= 16. + 1e-4),
        ("short_side_gt_16px", lambda r: r["short_side_px"] > 16. + 1e-4),
        ("area_le_1024px2", lambda r: r["area_px2"] <= 1024. + 1e-3),
        ("area_gt_1024px2", lambda r: r["area_px2"] > 1024. + 1e-3),
        ("width_ge_32px_height_ge_16px", lambda r: r["width_px"] >= 32. - 1e-4 and r["height_px"] >= 16. - 1e-4),
    ]:
        slices.append({"name": name, "development_partial": metric_summary([r for r in partial if condition(r)], True),
                       "training_partial": metric_summary([r for r in training if r["known_corners"] < 2 and condition(r)])})
    associated = [r for r in extra_rows if r["best_overlap_reference"] is not None]
    partial_extras = [r for r in associated if r["reference_known_corners"] < 2]
    summary = {"schema": "cassette-geometry-profile-r100-v1", "scope": "Historical QFL main candidate and fixed labels; no fresh model inference or training.",
        "development_photographs": len(r92_summary["reference_labels_sha256"]["r73"]),
        "dimensions_verified_from": ["return/inputs/source-manifest.json", "return/inputs/r47-review-manifest.json"],
        "all_image_sizes_wh": sorted({tuple(dims[r["id"]]) for r in entries}),
        "development_groups": {k: metric_summary(v, True) for k, v in groups.items()},
        "training": {"photographs": sum(e["split"] == "train" for e in entries), "all": metric_summary(training),
                     "partial": metric_summary([r for r in training if r["known_corners"] < 2]),
                     "empty_photographs": sum(not (ret / "datasets/reference" / e["label"]).read_text().strip() for e in entries if e["split"] == "train")},
        "partial_descriptive_slices": slices,
        "coarse_training_support_for_misses": {r["reference"]: r["coarse_training_geometry_support"] for r in partial if not r["detected_historical_qfl"]},
        "other_extras": {"count": len(extra_rows), "positive_overlap": len(associated), "no_reference_overlap": len(extra_rows)-len(associated),
                         "best_positive_overlap_partial": len(partial_extras), "best_positive_overlap_complete": len(associated)-len(partial_extras),
                         "best_overlap_reference_missed": sum(not r["reference_detected"] for r in associated),
                         "partial_reference_missed": sum(not r["reference_detected"] for r in partial_extras),
                         "partial_width_ratio": quantiles([r["width_ratio_to_reference"] for r in partial_extras]),
                         "partial_height_ratio": quantiles([r["height_ratio_to_reference"] for r in partial_extras]),
                         "partial_width_ratio_gt_1_5": sum(r["width_ratio_to_reference"] > 1.5 for r in partial_extras)},
        "protocol": {"known_corner": "YOLO availability value >0; this is not measured occlusion severity.",
                     "border_touch": "Minimum annotation-box distance to image boundary <=1 px, tolerance0.0001 px; not a visual truncation judgement.",
                     "coarse_training_support": "Same known-corner count and border flag; width and height each within factor2. Descriptive geometry counts, not appearance coverage or information sufficiency.",
                     "controls": "Detected partial fronts with same known-corner count, same photograph when available; nearest log-width/height distance. Border flags are shown but not matched. These are visual-review comparators, not a randomized causal contrast.",
                     "slices": "Descriptive thresholds16 px short side,1024 px2 area,32x16 px extent. Chosen for readable scale summaries, not optimized for error separation.",
                     "clustering": "Objects share20 photographs; summaries are descriptive, not independent-object significance tests."},
        "limitations": ["No physical dimensions, depth, illumination, blur, colour, rack/gripper identity or true occlusion fraction inferred from box geometry.",
                        "No detection rule, target definition or minimum-size exclusion was changed.",
                        "Training counts describe original labels before augmentation, not unique capture sessions or effective gradient exposure.",
                        "Other extras are an evaluation class; positive-overlap association does not prove the depicted pixels are background.",
                        "This profile describes the historical main QFL checkpoint, not PR175's fresh reference/candidate models."],
        "inputs": sources, "script_sha256": digest(Path(__file__).read_bytes())}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_bytes(encoded(summary))
    (output / "cases.json.gz").write_bytes(gzip.compress(encoded({"schema": "cassette-geometry-cases-r100-v1", "development": all_dev, "other_extras": extra_rows}), mtime=0))
    (output / "training-geometry.json.gz").write_bytes(gzip.compress(encoded({"schema": "cassette-training-geometry-r100-v1", "fronts": training}), mtime=0))
    print(json.dumps({"development": len(all_dev), "partial": len(partial), "partial_detected": len(detected_partial), "training": len(training), "other_extras": summary["other_extras"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--return-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

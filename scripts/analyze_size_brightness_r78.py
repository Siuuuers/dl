#!/usr/bin/env python3
"""Measure original-image regions against saved R76/R77 outcomes; no inference.

The frozen protocol distinguishes reference-box features from prediction-box
features. RGB brightness is an encoded-pixel proxy, never physical illumination.
Only NumPy, Pillow, Matplotlib and the repository's pure-Python scorer are used.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import urllib.request

import numpy as np
from PIL import Image, __version__ as pillow_version

sys.dont_write_bytecode = True
from pose_scoring import score_image

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/thesis/evidence/size-brightness-r78/protocol.json"
PROTOCOL_SHA = "0601b045e0df472b0c5fb5e6f54b1ce5b37814cdbf9a4eee44826a63902bac88"
SENSITIVITY_PROTOCOL = PROTOCOL.parent / "rounding-sensitivity-protocol.json"
SENSITIVITY_SHA = "64c603a7b90db0fed52965b9774c00ada2e78092950a6541477461ddd6894d00"
BANDS = ("<8", "8-<16", "16-<32", ">=32")
FEATURES = (
    "width_px", "height_px", "area_px2", "aspect_ratio",
    "brightness_median", "brightness_p90_p10", "ring_median",
    "ring_difference_signed", "ring_difference_absolute",
    "brightness_image_centered", "height_within_image_known_rank",
    "brightness_within_image_known_rank", "range_within_image_known_rank",
    "contrast_within_image_known_rank",
)
BLOCK_FEATURES = (
    "height_px", "brightness_median", "brightness_p90_p10",
    "ring_difference_absolute", "height_within_image_known_rank",
    "brightness_within_image_known_rank", "range_within_image_known_rank",
    "contrast_within_image_known_rank",
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def distribution(values):
    values = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not values:
        return {"n": 0, "min": None, "q25": None, "median": None, "q75": None, "max": None}
    quantiles = np.quantile(values, [0, .25, .5, .75, 1], method="linear")
    return {"n": len(values), **dict(zip(("min", "q25", "median", "q75", "max"), map(float, quantiles)))}


def summaries(rows, fields=FEATURES):
    return {key: distribution(row.get(key) for row in rows) for key in fields}


def height_band(height):
    return BANDS[0 if height < 8 else 1 if height < 16 else 2 if height < 32 else 3]


def parse_labels(path, width, height):
    result = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        v = list(map(float, line.split()))
        need(len(v) == 11 and v[0] == 0 and v[7] in (0, 2) and v[10] in (0, 2), "Invalid pose row")
        need(all(math.isfinite(x) for x in v), "Nonfinite reference")
        cx, cy, w, h = v[1:5]
        result.append({"class_id": 0,
                       "bbox_xyxy": [(cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height],
                       "keypoints": [[v[5]*width, v[6]*height, int(v[7])],
                                     [v[8]*width, v[9]*height, int(v[10])]]})
    return result


def rectangle(box, width, height):
    limits = (width, height, width, height)
    return tuple(max(0, min(limit, math.ceil(float(edge)-.5))) for edge, limit in zip(box, limits))


def region_features(plane, box):
    left, top, right, bottom = map(float, box)
    width, height = right-left, bottom-top
    result = {"left_px": left, "top_px": top, "right_px": right, "bottom_px": bottom,
              "width_px": width, "height_px": height, "area_px2": max(0., width)*max(0., height),
              "aspect_ratio": width/height if width > 0 and height > 0 else None,
              "height_band": height_band(height)}
    h, w = plane.shape
    x0, y0, x1, y1 = rectangle(box, w, h)
    inside = plane[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else np.empty(0)
    rx0, ry0, rx1, ry1 = rectangle([left-5, top-5, right+5, bottom+5], w, h)
    ring_region = plane[ry0:ry1, rx0:rx1]
    mask = np.ones(ring_region.shape, dtype=bool)
    if inside.size:
        mask[y0-ry0:y1-ry0, x0-rx0:x1-rx0] = False
    ring = ring_region[mask]
    median = float(np.median(inside)) if inside.size else None
    ring_median = float(np.median(ring)) if ring.size else None
    difference = median-ring_median if median is not None and ring_median is not None else None
    spread = float(np.quantile(inside, .9)-np.quantile(inside, .1)) if inside.size else None
    result.update(region_pixels=int(inside.size), ring_pixels=int(ring.size), brightness_median=median,
                  brightness_p90_p10=spread, ring_median=ring_median,
                  ring_difference_signed=difference,
                  ring_difference_absolute=abs(difference) if difference is not None else None)
    return result


def iou(first, second):
    overlap = max(0., min(first[2], second[2])-max(first[0], second[0])) * max(0., min(first[3], second[3])-max(first[1], second[1]))
    if not overlap:
        return 0.
    areas = [(b[2]-b[0])*(b[3]-b[1]) for b in (first, second)]
    return overlap/(sum(areas)-overlap)


def midranks(rows, source, destination):
    values = [row[source] for row in rows]
    for row in rows:
        value = row[source]
        row[destination] = (sum(x < value for x in values) + .5*sum(x == value for x in values))/len(rows)


def rounding_sensitivity(rows, run_names):
    need(sha(SENSITIVITY_PROTOCOL) == SENSITIVITY_SHA, "Numerical sensitivity specification changed")
    spec = read(SENSITIVITY_PROTOCOL)
    bands, affected = {}, []
    for row in rows:
        height = row["height_px"]
        boundary = min(spec["boundaries_px"], key=lambda value: abs(value-height))
        snapped = boundary if abs(boundary-height) <= spec["tolerance_px"] else height
        bands[row["reference_id"]] = height_band(snapped)
        if height_band(snapped) != row["height_band"]:
            affected.append({"reference_id": row["reference_id"], "known_corners": row["known_corners"],
                             "stored_coordinate_height_px": height, "sensitivity_height_px": snapped,
                             "original_band": row["height_band"], "sensitivity_band": height_band(snapped),
                             **{name+"_detected": row[name+"_detected"] for name in run_names}})
    table = {}
    for name in run_names:
        table[name] = {}
        for known in (0, 1, 2):
            table[name][known] = {}
            for band in BANDS:
                group = [row for row in rows if row["known_corners"] == known and bands[row["reference_id"]] == band]
                table[name][known][band] = {"fronts": len(group), "missed": sum(not row[name+"_detected"] for row in group)}
    return {"schema": "size-brightness-r78-rounding-sensitivity-v1", "protocol_sha256": SENSITIVITY_SHA,
            "status": spec["status"], "tolerance_px": spec["tolerance_px"], "boundaries_px": spec["boundaries_px"],
            "changed_band_references": affected, "changed_band_count": len(affected),
            "changed_band_partial_fronts": sum(row["known_corners"] < 2 for row in affected),
            "sensitivity_bands_by_run_and_known_corners": table, "primary_features_modified": False,
            "annotation_values_modified": False}


def acquire_image(cache, row, commit, download):
    path = cache / (row["id"] + ".png")
    url = f"https://media.githubusercontent.com/media/Siuuuers/dl/{commit}/{row['image_source']}"
    if not path.exists():
        need(download, f"Missing original image {path}; pass --download to fetch frozen image")
        data = urllib.request.urlopen(url, timeout=45).read()
        need(hashlib.sha256(data).hexdigest() == row["image_sha256"], f"Downloaded image differs: {row['id']}")
        path.write_bytes(data)
    need(sha(path) == row["image_sha256"], f"Image hash differs: {path}")
    return path, url


def load_runs(paths, protocol):
    bundles, inputs = {}, {}
    for experiment, path in paths.items():
        files = ("plan.json", "summary.json", "cases.json.gz", "per-image.json.gz", "predictions.json.gz")
        data = {name: read(path/name) for name in files}
        need(sha(path/"plan.json") == data["summary.json"]["plan_sha256"], f"Plan hash differs: {experiment}")
        need(data["plan.json"]["r73_manifest_sha256"] == protocol["reference_manifest_sha256"], "Reference identity differs")
        bundles[experiment] = data
        inputs[experiment] = {"files": {name: sha(path/name) for name in files},
                              "model_sha256": data["summary.json"]["model_sha256"]}
    runs = {}
    canonical_images = None
    for spec in protocol["runs"]:
        name, arm = spec["name"], spec["arm"]
        data = bundles[name.split("_")[0]]
        need(data["plan.json"]["recipe_settings"]["seed"] == spec["seed"], f"Seed differs: {name}")
        images = [row for row in data["plan.json"]["roles"][arm] if row["split"] == "val"]
        images = sorted(images, key=lambda row: row["id"])
        need(canonical_images is None or images == canonical_images, "Original validation image membership differs")
        canonical_images = images
        runs[name] = {"spec": spec, "predictions": data["predictions.json.gz"][arm],
                      "cases": data["cases.json.gz"]["r73"][arm],
                      "per_image": data["per-image.json.gz"]["r73"][arm],
                      "summary": data["summary.json"]["measurement"]["references"]["r73"][arm]}
    return runs, canonical_images, inputs


def analyze(args):
    need(sha(PROTOCOL) == PROTOCOL_SHA, "Frozen measurement protocol changed")
    protocol = read(PROTOCOL)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.images.mkdir(parents=True, exist_ok=True)
    reference = ROOT / protocol["primary_reference"]
    need(sha(reference/"manifest.json") == protocol["reference_manifest_sha256"], "R73 manifest changed")
    manifest = read(reference/"manifest.json")
    runs, image_rows, inputs = load_runs({"r76": args.r76, "r77": args.r77}, protocol)
    need(len(image_rows) == 20 and set(row["id"] for row in image_rows) == set(manifest["files"]), "Image membership differs")
    input_images, reference_rows, prediction_rows, image_outcomes = [], [], [], []
    validations = {"original_two_view_detection_equality": {}, "per_image_saved_scoring_replayed": 0,
                   "case_joins_verified": 0, "reference_label_hashes_verified": 0, "image_hashes_verified": 0}
    for name, run in runs.items():
        run["case_map"] = {(row["image"], row["reference_index"]): row for row in run["cases"]["original"]}
        need(len(run["case_map"]) == 658, f"Reference-case membership differs: {name}")
        need(len(run["cases"]["original"]) == len(run["cases"]["two_view"]) == 658, "Two-view case count differs")
        for a, b in zip(run["cases"]["original"], run["cases"]["two_view"]):
            need(all(a[key] == b[key] for key in ("image", "reference_index", "detected", "prediction_index")), "Two-view detection case differs")
        validations["original_two_view_detection_equality"][name] = True
    for image_row in image_rows:
        identity = image_row["id"]
        file_meta = manifest["files"][identity]
        need(image_row["image_sha256"] == file_meta["image_sha256"], f"Manifest image hash differs: {identity}")
        image_path, image_url = acquire_image(args.images, image_row, protocol["image_source"]["commit"], args.download)
        with Image.open(image_path) as source:
            need(source.size == (1280, 720), f"Image dimensions differ: {identity}")
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint32)
        # Integer coefficients exactly express the specified four-decimal
        # weights before division, avoiding spurious near-ties in gray pixels.
        plane = (rgb @ np.array([2126, 7152, 722], dtype=np.uint32)).astype(np.float64)/10000.
        del rgb
        validations["image_hashes_verified"] += 1
        label_path = reference / file_meta["path"]
        need(sha(label_path) == file_meta["sha256"], f"Reference label hash differs: {identity}")
        gold = parse_labels(label_path, 1280, 720)
        need(len(gold) == file_meta["rows"], f"Reference count differs: {identity}")
        validations["reference_label_hashes_verified"] += 1
        input_images.append({"image": identity, "url": image_url, "sha256": image_row["image_sha256"],
                             "bytes": image_path.stat().st_size, "width": 1280, "height": 720,
                             "label_sha256": file_meta["sha256"], "fronts": len(gold)})
        image_refs = []
        for index, target in enumerate(gold):
            row = {"image": identity, "reference_index": index, "reference_id": f"{identity}/R{index+1:03d}",
                   "known_corners": sum(point[2] == 2 for point in target["keypoints"]),
                   **region_features(plane, target["bbox_xyxy"])}
            image_refs.append(row)
        if image_refs:
            image_median = float(np.median([row["brightness_median"] for row in image_refs]))
            for row in image_refs:
                row["brightness_image_centered"] = row["brightness_median"]-image_median
            for known in (0, 1, 2):
                block = [row for row in image_refs if row["known_corners"] == known]
                for row in block:
                    row["image_known_block_size"] = len(block)
                for source, destination in (("height_px", "height_within_image_known_rank"),
                                             ("brightness_median", "brightness_within_image_known_rank"),
                                             ("brightness_p90_p10", "range_within_image_known_rank"),
                                             ("ring_difference_absolute", "contrast_within_image_known_rank")):
                    midranks(block, source, destination)
        for name, run in runs.items():
            predictions = run["predictions"]["original"][identity]
            two_view = run["predictions"]["two_view"][identity]
            need(len(predictions) == len(two_view), "Two-view prediction count differs")
            need(all(all(a[key] == b[key] for key in ("bbox_xyxy", "confidence", "class_id")) for a, b in zip(predictions, two_view)), "Two-view boxes or scores differ")
            saved = run["per_image"]["original"][identity]
            scored = score_image(gold, predictions, 1280, 720, .5, .5)
            need(scored == saved, f"Saved scoring replay differs: {name}/{identity}")
            validations["per_image_saved_scoring_replayed"] += 1
            second = run["per_image"]["two_view"][identity]
            keys = ("tp", "fn", "fp", "duplicate_fp", "other_fp", "prediction_count", "gold_count",
                    "matches", "unmatched_gold_indices", "unmatched_prediction_indices", "duplicate_prediction_indices")
            need(all(saved[key] == second[key] for key in keys), "Two-view detection identities differ")
            matched = {match["prediction_index"]: match for match in saved["matches"]}
            gold_matches = {match["gold_index"]: match for match in saved["matches"]}
            duplicates = set(saved["duplicate_prediction_indices"])
            need(duplicates.issubset(set(saved["unmatched_prediction_indices"])), "Duplicates are not a subset of extras")
            for index, row in enumerate(image_refs):
                case = run["case_map"][(identity, index)]
                match = gold_matches.get(index)
                need(case["detected"] == (match is not None), "Reference detection join differs")
                need(case["prediction_index"] == (match["prediction_index"] if match else None), "Reference match join differs")
                row[name+"_detected"] = case["detected"]
                row[name+"_prediction_index"] = case["prediction_index"]
                row[name+"_match_iou"] = match["iou"] if match else None
                validations["case_joins_verified"] += 1
            for index, prediction in enumerate(predictions):
                overlaps = [iou(prediction["bbox_xyxy"], target["bbox_xyxy"]) for target in gold]
                best = int(np.argmax(overlaps)) if overlaps and max(overlaps) > 0 else None
                target_row = image_refs[best] if best is not None else None
                row = {"run": name, "seed": run["spec"]["seed"], "arm": run["spec"]["arm"],
                       "image": identity, "prediction_index": index,
                       "primary_prediction_id": prediction.get("primary_prediction_id"),
                       "category": "matched" if index in matched else "duplicate" if index in duplicates else "other_extra",
                       "confidence": prediction["confidence"],
                       "matched_reference_id": f"{identity}/R{matched[index]['gold_index']+1:03d}" if index in matched else None,
                       **region_features(plane, prediction["bbox_xyxy"]),
                       "best_overlap_reference_id": target_row["reference_id"] if target_row else None,
                       "best_overlap_known_corners": target_row["known_corners"] if target_row else None,
                       "best_overlap_iou": overlaps[best] if target_row else 0.}
                row["width_ratio_to_best_overlap_reference"] = row["width_px"]/target_row["width_px"] if target_row else None
                row["height_ratio_to_best_overlap_reference"] = row["height_px"]/target_row["height_px"] if target_row else None
                prediction_rows.append(row)
            image_count = {"run": name, "seed": run["spec"]["seed"], "arm": run["spec"]["arm"], "image": identity,
                           **{key: saved[key] for key in ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp")}}
            for known in (0, 1, 2):
                group = [row for row in image_refs if row["known_corners"] == known]
                image_count[f"known_{known}_fronts"] = len(group)
                image_count[f"known_{known}_missed"] = sum(not row[name+"_detected"] for row in group)
            image_outcomes.append(image_count)
        for row in image_refs:
            row["missed_run_count"] = sum(not row[name+"_detected"] for name in runs)
        reference_rows.extend(image_refs)
    need(len(reference_rows) == 658, "Reference total differs")
    counts = Counter(row["known_corners"] for row in reference_rows)
    need(counts == {0: 18, 1: 57, 2: 583}, "Known-corner composition differs")
    need(all(row["region_pixels"] > 0 for row in reference_rows), "Empty reference pixel region")
    block_rows = []
    summary = {"schema": "size-brightness-r78-summary-v1", "protocol_sha256": PROTOCOL_SHA,
               "development_only": True, "inference_runs_performed": 0, "training_updates_performed": 0,
               "annotation_values_modified": False, "images": 20, "nonempty_images": sum(x["fronts"] > 0 for x in input_images),
               "fronts": 658, "known_corner_counts": dict(counts), "runs": {}}
    for name, run in runs.items():
        details = {"seed": run["spec"]["seed"], "arm": run["spec"]["arm"],
                   "saved_original": run["summary"]["original"], "saved_two_view": run["summary"]["two_view"],
                   "known_corner_groups": {}, "within_image_known_comparisons": {}, "prediction_categories": {}}
        for known in (0, 1, 2):
            group = [row for row in reference_rows if row["known_corners"] == known]
            missed = [row for row in group if not row[name+"_detected"]]
            detected = [row for row in group if row[name+"_detected"]]
            details["known_corner_groups"][known] = {
                "fronts": len(group), "missed": len(missed), "detected": len(detected),
                "missed_images": len({row["image"] for row in missed}),
                "height_bands": {band: {"fronts": sum(row["height_band"] == band for row in group),
                                          "missed": sum(row["height_band"] == band for row in missed),
                                          "detected": sum(row["height_band"] == band for row in detected)} for band in BANDS},
                "missed_features": summaries(missed), "detected_features": summaries(detected)}
            this_blocks = []
            for identity in sorted({row["image"] for row in group}):
                miss = [row for row in missed if row["image"] == identity]
                hit = [row for row in detected if row["image"] == identity]
                if not miss or not hit:
                    continue
                block = {"run": name, "image": identity, "known_corners": known,
                         "missed_fronts": len(miss), "detected_fronts": len(hit)}
                for feature in BLOCK_FEATURES:
                    a = float(np.median([row[feature] for row in miss]))
                    b = float(np.median([row[feature] for row in hit]))
                    block[feature+"_missed_median"] = a
                    block[feature+"_detected_median"] = b
                    block[feature+"_difference"] = a-b
                this_blocks.append(block)
            block_rows.extend(this_blocks)
            details["within_image_known_comparisons"][known] = {
                "blocks_with_both_outcomes": len(this_blocks),
                "features": {feature: {"difference_distribution": distribution(block[feature+"_difference"] for block in this_blocks),
                                          "negative_blocks": sum(block[feature+"_difference"] < 0 for block in this_blocks),
                                          "positive_blocks": sum(block[feature+"_difference"] > 0 for block in this_blocks),
                                          "tied_blocks": sum(block[feature+"_difference"] == 0 for block in this_blocks)} for feature in BLOCK_FEATURES}}
        for category in ("matched", "duplicate", "other_extra"):
            group = [row for row in prediction_rows if row["run"] == name and row["category"] == category]
            pred_fields = FEATURES[:9] + ("confidence", "width_ratio_to_best_overlap_reference", "height_ratio_to_best_overlap_reference")
            details["prediction_categories"][category] = {
                "outputs": len(group), "images": len({row["image"] for row in group}),
                "distinct_positive_overlap_references": len({row["best_overlap_reference_id"] for row in group if row["best_overlap_reference_id"]}),
                "features": summaries(group, pred_fields),
                "best_overlap_known_corner_groups": {str(known): {
                    "outputs": len(subset := [row for row in group if row["best_overlap_known_corners"] == known]),
                    "images": len({row["image"] for row in subset}),
                    "distinct_positive_overlap_references": len({row["best_overlap_reference_id"] for row in subset if row["best_overlap_reference_id"]}),
                    "wider_than_reference": sum(row["width_ratio_to_best_overlap_reference"] > 1 for row in subset) if known is not None else None,
                    "features": summaries(subset, pred_fields)} for known in (0, 1, 2, None)}}
        detection = details["saved_original"]["detection"]
        need(sum(details["known_corner_groups"][known]["missed"] for known in (0, 1, 2)) == detection["fn"], "Miss total differs")
        need(details["prediction_categories"]["duplicate"]["outputs"] == detection["duplicate_fp"], "Duplicate total differs")
        need(details["prediction_categories"]["other_extra"]["outputs"]+detection["duplicate_fp"] == detection["fp"], "Extra total differs")
        summary["runs"][name] = details
    summary["miss_stability"] = {
        "interpretation": "Four repeated model outcomes on the same fronts; not independent images or a probability estimate.",
        "fronts_by_number_of_runs_missing": {str(k): sum(row["missed_run_count"] == k for row in reference_rows) for k in range(5)},
        "known_corner_strata": {str(known): {str(k): sum(row["known_corners"] == known and row["missed_run_count"] == k for row in reference_rows) for k in range(5)} for known in (0, 1, 2)},
        "missed_in_every_run": [row["reference_id"] for row in reference_rows if row["missed_run_count"] == 4],
        "missed_in_any_run": [row["reference_id"] for row in reference_rows if row["missed_run_count"] > 0]}
    sensitivity = rounding_sensitivity(reference_rows, runs)
    summary["numerical_boundary_sensitivity"] = sensitivity
    inputs.update(protocol_sha256=PROTOCOL_SHA, reference_manifest_sha256=protocol["reference_manifest_sha256"], images=input_images,
                  rounding_sensitivity_protocol_sha256=SENSITIVITY_SHA,
                  dependencies={"python": platform.python_version(), "numpy": np.__version__, "pillow": pillow_version},
                  script_sha256=sha(__file__), scorer_sha256=sha(ROOT/"scripts/pose_scoring.py"))
    write_csv(out/"reference-cases.csv", reference_rows)
    write_csv(out/"prediction-cases.csv", prediction_rows)
    write_csv(out/"per-image.csv", image_outcomes)
    write_csv(out/"within-image-contrasts.csv", block_rows)
    save_json(out/"summary.json", summary)
    save_json(out/"inputs.json", inputs)
    save_json(out/"rounding-sensitivity.json", sensitivity)
    make_figure(out/"partial-fronts.png", reference_rows)
    write_findings(out/"findings.md", summary)
    validations.update(status="passed", reference_rows=len(reference_rows), prediction_rows=len(prediction_rows),
                       outcome_rows=len(image_outcomes), image_known_comparison_rows=len(block_rows),
                       no_duplicate_rows_for_two_view=True, no_inference=True, no_training=True,
                       script_sha256=sha(__file__), protocol_sha256=PROTOCOL_SHA,
                       outputs={name: sha(out/name) for name in ("reference-cases.csv", "prediction-cases.csv", "per-image.csv",
                                                                  "within-image-contrasts.csv", "summary.json", "inputs.json",
                                                                  "partial-fronts.png", "findings.md", "rounding-sensitivity.json")})
    save_json(out/"validation.json", validations)
    return summary


def make_figure(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cmap = ListedColormap(["#bdc7cf", "#81b2cf", "#2c7fb8", "#8856a7", "#b2182b"])
    norm = BoundaryNorm(np.arange(-.5, 5.5), cmap.N)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharex=True, sharey=True, layout="constrained")
    for known, ax in enumerate(axes):
        group = [row for row in rows if row["known_corners"] == known]
        group.sort(key=lambda row: row["missed_run_count"])
        points = ax.scatter([row["height_px"] for row in group], [row["brightness_within_image_known_rank"] for row in group],
                            c=[row["missed_run_count"] for row in group], s=48, cmap=cmap, norm=norm,
                            edgecolors="#333333", linewidths=.4, alpha=.9)
        ax.set_title(f"{known} known corners · {len(group)} reference fronts", fontsize=11)
        ax.set_xlabel("Visible-front reference height (original pixels)")
        ax.set_ylim(-.03, 1.03)
        ax.set_xlim(0, max(row["height_px"] for row in rows if row["known_corners"] < 2)+3)
        ax.axhline(.5, color="#c5c5c5", lw=.65, zorder=0)
        for height in (8, 16, 32):
            ax.axvline(height, color="#d7d7d7", ls=":", lw=.7, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Encoded brightness rank within photo\nand known-corner group (0–1)")
    colorbar = fig.colorbar(points, ax=axes, ticks=range(5), shrink=.8, pad=.025)
    colorbar.set_label("Runs missing this same front (out of 4)")
    fig.suptitle("Partial fronts: size, relative pixel brightness and repeated detection outcomes", fontsize=12)
    fig.savefig(path, dpi=190, metadata={"Description": "R78 fixed-development-set diagnostic; repeated model outcomes are not independent samples."})
    plt.close(fig)


def write_findings(path, summary):
    lines = ["# R78: size and encoded brightness in the fixed development photographs", "",
             "This completed CPU diagnostic joins the SHA-verified original photographs to the unchanged R73 reference and all four saved seed × arm outputs. It performs no inference, training, label amendment or threshold search. The measurement protocol was frozen before these new feature/outcome associations; the overall R76/R77 results were already known. This is a retrospective analysis of the repeatedly used development set.", "",
             "## Detection outcomes and denominators", "",
             "| Run | Misses / 658 | Extras | Duplicate subset | Zero-known misses / 18 | One-known misses / 57 | Complete misses / 583 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, run in summary["runs"].items():
        det = run["saved_original"]["detection"]
        groups = run["known_corner_groups"]
        lines.append(f"| {name} | {det['fn']} | {det['fp']} | {det['duplicate_fp']} | {groups[0]['missed']} | {groups[1]['missed']} | {groups[2]['missed']} |")
    lines += ["", "Original and two-view outputs have identical boxes, scores and detection/matching identities in every run. This analysis counts one box set per run. The two-view endpoint outcomes remain in the summary. Repeated seed predictions concern the same 20 photographs and are not independent samples.", "",
              "## Height within known-corner strata", "",
              "The historical R53 bands describe height in original pixels; no band was searched or selected against these outcomes. Each entry is missed / total reference fronts.", "",
              "| Known corners | Height | R76 native | R76 constant | R77 native | R77 constant |",
              "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for known in (0, 1, 2):
        for band in BANDS:
            cells = []
            for run in summary["runs"].values():
                item = run["known_corner_groups"][known]["height_bands"][band]
                cells.append(f"{item['missed']} / {item['fronts']}")
            lines.append(f"| {known} | {band} | " + " | ".join(cells) + " |")
    sensitivity = summary["numerical_boundary_sensitivity"]
    lines += ["", "### Audit-triggered numerical boundary sensitivity", "",
              f"The literal bands above follow the frozen protocol and stored coordinates. Independent review identified normalized-label heights such as 15.99999984 pixels near a historical boundary. In a separate posthoc numerical sensitivity, heights within 0.00001 pixels of the existing 8/16/32-pixel boundaries are snapped to that boundary for band counting only. This changes {sensitivity['changed_band_count']} reference band assignments, including {sensitivity['changed_band_partial_fronts']} partial fronts. It leaves exact features, labels and the primary results unchanged. The tolerance concerns numerical storage, not physical measurement precision. A 16-pixel cut should not be treated as a precise physical separation.", "",
              "| Known corners | Height after boundary snap | R76 native | R76 constant | R77 native | R77 constant |",
              "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for known in (0, 1, 2):
        for band in BANDS:
            cells = []
            for name in summary["runs"]:
                item = sensitivity["sensitivity_bands_by_run_and_known_corners"][name][known][band]
                cells.append(f"{item['missed']} / {item['fronts']}")
            lines.append(f"| {known} | {band} | " + " | ".join(cells) + " |")
    lines += ["", "The thin one-known group remains frequently missed after the numerical sensitivity, while complete fronts in the thin band are detected. Zero-known fronts do not show a simple monotonic height pattern. Furthermore, within-photo comparisons below have positive median height differences for one-known fronts: the missed group is not consistently shorter than the detected group once photograph and corner availability are held fixed. This prevents a size-only explanation. Continuous-feature summaries and all changed band assignments are retained in the evidence.", "",
              "## Appearance comparisons with matched controls", "",
              "Brightness is the median of 0.2126 R′ + 0.7152 G′ + 0.0722 B′ on stored RGB channel values from 0 to 255. No camera calibration, colour-profile conversion or radiometric linearization is assumed. These values do not measure physical illumination or cassette reflectance. Both missed and detected targets use the same reference-box region rule.", "",
              "The following cells give missed median / detected median. Brightness rank is the mid-percentile rank within photograph × known-corner-count blocks, with block sizes retained in the case table. A singleton rank is 0.5 and carries no comparative information.", "",
              "| Run | Known corners | Missed / detected | Height (px) | Encoded brightness | Within-photo/group brightness rank | Absolute ring contrast |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, run in summary["runs"].items():
        for known in (0, 1):
            group = run["known_corner_groups"][known]
            pairs = []
            for feature in ("height_px", "brightness_median", "brightness_within_image_known_rank", "ring_difference_absolute"):
                pairs.append(f"{group['missed_features'][feature]['median']:.3f} / {group['detected_features'][feature]['median']:.3f}")
            lines.append(f"| {name} | {known} | {group['missed']} / {group['detected']} | " + " | ".join(pairs) + " |")
    lines += ["", "**Figure caption (`partial-fronts.png`).** Each point is one of the 75 partial reference fronts, split by zero/one known corner. Colour gives the number of the same four model runs missing that front; it does not count independent samples. The vertical axis ranks the reference-region encoded brightness within photograph × known-corner group. Singleton groups have rank 0.5 and provide no within-group ordering information. The dotted size guides use historical pixel heights and are not physical size thresholds.", "",
              "A separate comparison uses only photograph × known-corner blocks containing both outcomes. Each block contributes one missed-minus-detected group-median difference. These few block summaries avoid treating every cassette as an independent photographic condition; they remain observational and cannot isolate causation.", "",
              "| Run | Known corners | Comparable blocks | Median height difference (px) | Median brightness difference | Blocks with lower missed brightness |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, run in summary["runs"].items():
        for known in (0, 1):
            block = run["within_image_known_comparisons"][known]
            features = block["features"]
            n = block["blocks_with_both_outcomes"]
            h = features["height_px"]["difference_distribution"]["median"]
            b = features["brightness_median"]["difference_distribution"]["median"]
            lines.append(f"| {name} | {known} | {n} | {h:.3f} | {b:.3f} | {features['brightness_median']['negative_blocks']} / {n} |")
    lines += ["", "One-known misses have lower median encoded brightness in the pooled and within-photo summaries, across only four or five comparable photographs per run. The zero-known results do not support a common darkness explanation: the seed-46 pooled lower brightness reverses in the same-photo block summary, while seed-47 misses are brighter even in the pooled comparison. The direction of the ring-contrast association also changes after the photographic control. These measurements identify cases for a controlled experiment; they do not show that uniformly brightening or increasing contrast would improve recognition.", "",
              "The five-pixel surrounding ring excludes the target rectangle but can include neighbouring cassettes, grippers and shadows. The rectangle itself can also include occluder material. Median differences to this ring are region-contrast proxies, not pure object/background contrast. Full ranges, quartiles, within-box p90−p10 and signed ring differences are available in the summary and case tables.", "",
              "## Unmatched prediction regions", "",
              "Prediction boxes are measured separately. Their brightness cannot be substituted for the reference-region brightness: an overwide output may include different material. The greatest positive-IoU reference is a descriptive geometric association, not proof of ownership or the training assignment. Duplicates remain a subset of extras.", "",
              "| Run | Other extras | Other extras nearest a one-known reference | Distinct references | Their median width ratio | Matched-output median width ratio, same reference-corner group |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, run in summary["runs"].items():
        extra = run["prediction_categories"]["other_extra"]
        group = extra["best_overlap_known_corner_groups"]["1"]
        ratio = group["features"]["width_ratio_to_best_overlap_reference"]["median"]
        control = run["prediction_categories"]["matched"]["best_overlap_known_corner_groups"]["1"]
        control_ratio = control["features"]["width_ratio_to_best_overlap_reference"]["median"]
        lines.append(f"| {name} | {extra['outputs']} | {group['outputs']} | {group['distinct_positive_overlap_references']} | {ratio:.3f} | {control_ratio:.3f} |")
    stability = summary["miss_stability"]
    lines += ["", "The width mismatch persists in all four runs: nonduplicate extras in the one-known group are about twice the width of their greatest-overlap references at the median, while the matched outputs are close to the reference width. This reproduces the earlier partial-front extent concern across both branch-weight schedules and both seeds. Multiple extras can concern the same reference, as the distinct-reference counts show.", "",
              "## Repeated case stability and interpretation", "",
              f"Across the four predictions of the same reference set, {len(stability['missed_in_every_run'])} fronts are missed in every run and {len(stability['missed_in_any_run'])} are missed in at least one. This is a description of case stability, not an estimated miss probability or four independent validation sets.", "",
              "The small partial-front strata and overlapping appearance/geometry factors limit causal interpretation. Known-corner count is not an occlusion fraction. No p-values, optimized brightness cutoffs or automatic model promotion are produced. Existing training already uses HSV augmentation; a stronger augmentation or image-normalization claim needs a new controlled experiment with misses, extras, the duplicate subset and known-corner outcomes retained together.", "",
              "## Reproduction and evidence", "",
              "Run from the repository root with NumPy, Pillow and Matplotlib available:", "", "```bash",
              "python scripts/analyze_size_brightness_r78.py \\",
              "  --r77 docs/thesis/evidence/branch-schedule-r77-return \\",
              "  --images /path/to/original-image-cache --download", "```", "",
              "The script accepts any R77 evidence-directory path containing the verified return members. It checks plan hashes, original image hashes, the R73 manifest and all label hashes; replays all 80 original-view image scores; verifies 2632 reference outcome joins; and checks original/two-view detection equality. The validation receipt binds every numerical output and the figure.", "",
              "Files: `reference-cases.csv` (one row per reference, four outcome joins), `prediction-cases.csv` (one row per saved original-view prediction), `per-image.csv`, `within-image-contrasts.csv`, `summary.json`, `inputs.json`, `validation.json`, `protocol.json`, `rounding-sensitivity-protocol.json`, `rounding-sensitivity.json`, and `partial-fronts.png`. No image pixels or annotations are changed."]
    Path(path).write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r76", type=Path, default=ROOT/"docs/thesis/evidence/branch-schedule-r76-return")
    parser.add_argument("--r77", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROTOCOL.parent)
    parser.add_argument("--download", action="store_true")
    summary = analyze(parser.parse_args())
    print(json.dumps({"status": "passed", "images": summary["images"], "fronts": summary["fronts"],
                      "runs": {name: {key: run["saved_original"]["detection"][key] for key in ("fn", "fp", "duplicate_fp")}
                               for name, run in summary["runs"].items()}, "miss_stability": summary["miss_stability"]["fronts_by_number_of_runs_missing"]}, indent=2))


if __name__ == "__main__":
    main()

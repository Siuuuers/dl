#!/usr/bin/env python3
"""Fixed source panel, rotation geometry and endpoint metrics for R146.

Import uses the standard library only. Rendering imports NumPy/OpenCV lazily;
no function imports or executes a detector. Rotated box enclosures are proxy
targets. Complete-pair coverage uses ordered endpoints without box association.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_WIDTH, SOURCE_HEIGHT = 1280, 720
CANVAS_SIZE, PADDING_VALUE = 1472, 114
ANGLES, PAIR_RADII = (-20, -10, 0, 10, 20), (5, 10)
RANK_PREFIX = "r146-orientation-panel-v1\0"
CAPSULE_SHA256 = "2eaa60c5cab5b1718381fc95e7fd59eaac08545c55fc73a9a0ddb3c6f3ef3693"
ROLES_SHA256 = "6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385"
PARSER_SHA256 = "3f80bd09efbe97327b705ffe6ad3e662111f3e2bc71b69b51a9d38d7baa90ce0"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def panel_records(roles):
    """Source metadata only: return (private selected records, stratum counts)."""
    fit = [r for r in roles["records"] if r["role"] == "detector_fit"]
    need(len(fit) == 113 and {r["id"] for r in fit} == set(roles["split"]["detector_fit"]),
         "F source role membership differs")
    rank = lambda row: (sha((RANK_PREFIX + row["id"]).encode()), row["id"])
    selected, strata = [], {}
    for family in ("new", "old", "frame"):
        eligible = [r for r in fit if r["id"].split("_")[0] == family
                    and not r["empty"] and r["corner_counts"]["2"] >= 10]
        chosen = sorted(eligible, key=rank)[:2]
        need(len(chosen) == 2, "Insufficient occupied source stratum")
        key = "occupied_" + family
        selected.extend({**deepcopy(r), "panel_stratum": key} for r in chosen)
        strata[key] = {"eligible_photographs": len(eligible), "selected_photographs": 2}
    eligible = [r for r in fit if r["empty"] and r["id"].startswith("new_")]
    chosen = sorted(eligible, key=rank)[:2]
    need(len(chosen) == 2, "Insufficient empty source stratum")
    selected.extend({**deepcopy(r), "panel_stratum": "empty_new"} for r in chosen)
    strata["empty_new"] = {"eligible_photographs": len(eligible), "selected_photographs": 2}
    selected.sort(key=lambda r: r["id"])
    need(len({r["id"] for r in selected}) == 8, "Panel repeats a source photograph")
    for index, record in enumerate(selected, 1):
        record["panel_label"] = f"P{index:02d}"
        record["r146_rank_sha256"] = rank(record)[0]
    return selected, strata


def select_panel(capsule_path, roles_path):
    """Return (aggregate manifest, private records, private gold_by_id).

    Authenticate original role/capsule bytes and selected labels. The separate
    panel_records function lets inference select the same panel without reading
    reference coordinates. Neither selection path consumes predictions.
    """
    capsule_path, roles_path = Path(capsule_path), Path(roles_path)
    need(sha(capsule_path.read_bytes()) == CAPSULE_SHA256, "Original source capsule differs")
    need(sha(roles_path.read_bytes()) == ROLES_SHA256, "Original F113/C30 roles differ")
    need(sha((ROOT / "scripts/evaluate_pose.py").read_bytes()) == PARSER_SHA256,
         "Original source-label parser differs")
    from evaluate_pose import parse_pose_labels
    roles = json.loads(roles_path.read_text())
    selected, strata = panel_records(roles)
    gold_by_id = {}
    with zipfile.ZipFile(capsule_path) as archive:
        need(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate capsule member")
        for record in selected:
            need((record["width"], record["height"]) == (SOURCE_WIDTH, SOURCE_HEIGHT),
                 "Original panel dimensions differ")
            raw = archive.read(record["label_relative_path"])
            need(sha(raw) == record["label_sha256"] and len(raw) == record["label_bytes"],
                 "Original panel label bytes differ")
            gold = parse_pose_labels(raw.decode(), SOURCE_WIDTH, SOURCE_HEIGHT, record["id"])
            counts = Counter(sum(p[2] == 2 for p in g["keypoints"]) for g in gold)
            need(len(gold) == record["front_count"]
                 and all(counts[k] == record["corner_counts"][str(k)] for k in (0, 1, 2)),
                 "Panel label inventory differs")
            gold_by_id[record["id"]] = gold
    signature = [{k: r[k] for k in ("id", "panel_stratum", "image_sha256", "label_sha256")}
                 for r in selected]
    aggregate = {
        "schema": "r146-source-only-panel-v1", "capsule_sha256": CAPSULE_SHA256,
        "roles_sha256": ROLES_SHA256, "label_parser_sha256": PARSER_SHA256,
        "rank_rule": "SHA256 UTF-8 r146-orientation-panel-v1 + NUL + source ID; ascending digest then ID",
        "occupied_eligibility": "F-only; at least ten fronts with both corners known",
        "strata": strata, "panel_identity_sha256": sha(canonical(signature)),
        "totals": {"photographs": len(selected), "occupied_photographs": 6, "empty_photographs": 2,
                   "fronts": sum(r["front_count"] for r in selected),
                   "known_endpoints": sum(r["known_corners"] for r in selected),
                   "corner_counts": {str(k): sum(r["corner_counts"][str(k)] for r in selected)
                                     for k in (0, 1, 2)}},
        "scope": "Source-family-balanced sensitivity panel; not representative recognition evaluation or independent recordings",
        "selection_used_predictions": False,
    }
    return aggregate, selected, gold_by_id


def transform_point(point, matrix):
    x, y = point[:2]
    need(math.isfinite(x) and math.isfinite(y), "Cannot transform nonfinite point")
    return [matrix[0][0] * x + matrix[0][1] * y + matrix[0][2],
            matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]]


def inverse_affine(matrix):
    a, b, tx = matrix[0]
    c, d, ty = matrix[1]
    det = a * d - b * c
    need(all(math.isfinite(v) for row in matrix for v in row) and abs(det) > 1e-15,
         "Affine matrix is nonfinite or singular")
    return [[d / det, -b / det, (b * ty - d * tx) / det],
            [-c / det, a / det, (c * tx - a * ty) / det]]


def geometry_checks(matrix):
    boundary = [[0, 0], [SOURCE_WIDTH, 0], [SOURCE_WIDTH, SOURCE_HEIGHT], [0, SOURCE_HEIGHT]]
    transformed = [transform_point(p, matrix) for p in boundary]
    need(all(0 <= v <= CANVAS_SIZE for p in transformed for v in p),
         "Common canvas would crop the original source boundary")
    inverse = inverse_affine(matrix)
    error = max(abs(v - original) for point in boundary
                for v, original in zip(transform_point(transform_point(point, matrix), inverse), point))
    need(error < 1e-9, "Affine inverse does not preserve source coordinates")
    a, b, _ = matrix[0]
    c, d, _ = matrix[1]
    need(abs(a * a + c * c - 1) < 1e-12 and abs(b * b + d * d - 1) < 1e-12
         and abs(a * b + c * d) < 1e-12 and abs(a * d - b * c - 1) < 1e-12,
         "Transform must preserve pixel scale and orientation")
    return {"source_boundary_preserved": True, "pixel_scale": 1,
            "inverse_max_absolute_error_px": error, "transformed_source_boundary": transformed}


def affine_for(angle_deg):
    """Original pixels -> canvas; positive angles are clockwise in image y."""
    need(math.isfinite(angle_deg), "Rotation must be finite")
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    sx, sy, target = SOURCE_WIDTH / 2, SOURCE_HEIGHT / 2, CANVAS_SIZE / 2
    matrix = [[c, -s, target - c * sx + s * sy], [s, c, target - s * sx - c * sy]]
    geometry_checks(matrix)
    return matrix


def render_view(rgb_image, angle_deg):
    """Return (RGB uint8 canvas, forward affine); no resize or source crop."""
    import numpy as np
    need(rgb_image.shape == (SOURCE_HEIGHT, SOURCE_WIDTH, 3) and rgb_image.dtype == np.uint8,
         "Renderer needs original 720x1280 RGB uint8 pixels")
    need(angle_deg in ANGLES, "Rotation is outside the fixed R146 view set")
    matrix = affine_for(angle_deg)
    if angle_deg == 0:
        output = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), PADDING_VALUE, dtype=np.uint8)
        left, top = (CANVAS_SIZE - SOURCE_WIDTH) // 2, (CANVAS_SIZE - SOURCE_HEIGHT) // 2
        output[top:top + SOURCE_HEIGHT, left:left + SOURCE_WIDTH] = rgb_image
        need(np.array_equal(output[top:top + SOURCE_HEIGHT, left:left + SOURCE_WIDTH], rgb_image),
             "Zero-canvas control changed source pixels")
    else:
        import cv2
        output = cv2.warpAffine(rgb_image, np.asarray(matrix, dtype=np.float64),
                                (CANVAS_SIZE, CANVAS_SIZE), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(PADDING_VALUE,) * 3)
    need(output.shape == (CANVAS_SIZE, CANVAS_SIZE, 3) and output.dtype == np.uint8,
         "Rendered view format differs")
    return output, matrix


def _box_corners(box):
    x0, y0, x1, y1 = box
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _enclosure(points):
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


def transform_gold(gold, matrix):
    """Known endpoints are exact transforms; box envelopes are diagnostic proxies."""
    result = []
    for item in gold:
        row = deepcopy(item)
        row["bbox_xyxy"] = _enclosure([transform_point(p, matrix) for p in _box_corners(item["bbox_xyxy"])])
        row["keypoints"] = [transform_point(p, matrix) + [2] if p[2] == 2 else [0.0, 0.0, 0]
                            for p in item["keypoints"]]
        row["box_target_semantics"] = "enclosure_of_rotated_source_annotation_rectangle_proxy"
        result.append(row)
    return result


def inverse_predictions(predictions, matrix):
    """Map original-frame points without clamping; inverse box enclosure is a proxy."""
    inverse, result = inverse_affine(matrix), []
    for item in predictions:
        row, points = deepcopy(item), []
        for point in item["keypoints"]:
            finite = all(isinstance(v, (int, float)) and math.isfinite(v) for v in point[:2])
            points.append((transform_point(point, inverse) if finite else [None, None]) + [point[2]])
        row["keypoints"] = points
        if "bbox_xyxy" in item:
            polygon = [transform_point(p, inverse) for p in _box_corners(item["bbox_xyxy"])]
            row["bbox_xyxy"] = _enclosure(polygon)
            row["inverse_box_polygon_xy"] = polygon
            row["box_target_semantics"] = "inverse_enclosure_of_canvas_box_proxy"
        result.append(row)
    return result


def _eligible_pair(prediction, width, height):
    if prediction.get("class_id") != 0 or not prediction.get("confidence", 0) > .25:
        return False
    points = prediction.get("keypoints", [])
    if len(points) != 2:
        return False
    for point in points:
        if len(point) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in point):
            return False
        if point[2] < .5 or not (0 <= point[0] < width and 0 <= point[1] < height):
            return False
    return True


def score_ordered_pairs(gold, predictions_original, radius, width=SOURCE_WIDTH, height=SOURCE_HEIGHT):
    """Maximum-cardinality complete-pair coverage at a fixed original-pixel radius.

    Final outputs use unchanged object/point confidence gates. Both ordered
    endpoint errors must be <= radius. Prediction priority is descending object
    confidence, then original list index; adjacency priority is maximum endpoint
    error, summed error, then reference index. Augmenting paths produce a stable
    maximum-cardinality matching. This uses no box-overlap association. Detailed
    matches retain original list indices and belong in the private ledger.
    """
    need(radius in PAIR_RADII, "Pair radius is outside the fixed R146 metrics")
    complete = [i for i, item in enumerate(gold)
                if item["class_id"] == 0 and all(p[2] == 2 for p in item["keypoints"])]
    eligible = [i for i, item in enumerate(predictions_original) if _eligible_pair(item, width, height)]
    eligible.sort(key=lambda i: (-predictions_original[i]["confidence"], i))
    edges, distances = {}, {}
    for pi in eligible:
        adjacent = []
        for gi in complete:
            errors = [math.hypot(p[0] - g[0], p[1] - g[1])
                      for p, g in zip(predictions_original[pi]["keypoints"], gold[gi]["keypoints"])]
            if max(errors) <= radius:
                adjacent.append(gi)
                distances[pi, gi] = errors
        edges[pi] = sorted(adjacent, key=lambda gi: (max(distances[pi, gi]), sum(distances[pi, gi]), gi))
    owners = {}

    def augment(pi, visited):
        for gi in edges[pi]:
            if gi in visited:
                continue
            visited.add(gi)
            if gi not in owners or augment(owners[gi], visited):
                owners[gi] = pi
                return True
        return False

    for pi in eligible:
        augment(pi, set())
    matches = [{"gold_index": gi, "prediction_index": pi,
                "prediction_id": predictions_original[pi].get("prediction_id"),
                "endpoint_errors_px": distances[pi, gi],
                "maximum_endpoint_error_px": max(distances[pi, gi])}
               for gi, pi in sorted(owners.items())]
    degree = Counter(gi for values in edges.values() for gi in values)
    return {
        "metric": "ordered_complete_pair_maximum_cardinality_coverage",
        "radius_px": radius, "complete_reference_pairs": len(complete),
        "matched_complete_pairs": len(matches), "missing_complete_pairs": len(complete) - len(matches),
        "coverage": len(matches) / len(complete) if complete else None,
        "final_outputs": len(predictions_original), "eligible_output_pairs": len(eligible),
        "unassociated_output_pairs_not_false_positives": len(eligible) - len(matches),
        "ineligible_output_pairs": len(predictions_original) - len(eligible),
        "graph_edges": sum(len(v) for v in edges.values()),
        "predictions_with_multiple_reference_edges": sum(len(v) > 1 for v in edges.values()),
        "references_with_multiple_prediction_edges": sum(v > 1 for v in degree.values()),
        "matches": matches, "missing_gold_indices": [i for i in complete if i not in owners],
        "interpretation": "Two-known-pair localization coverage; not historical box FN/FP or physical false-positive classification.",
    }


def score_proxy_boxes(gold_canvas, predictions_canvas, width=CANVAS_SIZE, height=CANVAS_SIZE):
    """Existing greedy box scorer with explicitly approximate rotated envelopes."""
    from pose_scoring import score_image
    return {"metric": "transformed_source_rectangle_enclosure_proxy",
            "interpretation": "Angle-dependent box-label proxy, not reviewed physical visible-front extents or a recognition-improvement claim.",
            "score": score_image(gold_canvas, predictions_canvas, width, height,
                                 matching_iou=.5, endpoint_conf=.5)}

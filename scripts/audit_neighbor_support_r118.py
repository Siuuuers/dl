#!/usr/bin/env python3
"""Bounded, image-only neighboring DEV evidence audit; no detector or policy run."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import math
import platform
import shutil
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import PIL


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/thesis/evidence/temporal-support-r118/neighbor"
REFERENCE = ROOT / "data/reviews/fronts-2026-12-03-r116"
STAGES = ROOT / "docs/thesis/evidence/training-label-return-r114/all-reference-stages.json.gz"
REPLAY = ROOT / "docs/thesis/evidence/annotation-assignment-r116/reference/replay"
EXPECTED = {
    "reference_manifest": "db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d",
    "stages": "8a48f7b77825dede9a755ef21228739328ba7f95f8c24107674e0ef6381aa4d4",
    "native_predictions": "0dac4f48d03801f655b09306d8d13f61f68d54ac53e7e3182ca126ded7c6457f",
    "amended_details": "bc0c099dca57ec25b7e8c5a4fd35e5c8e1ffc54fbab892e040d0a393ba5583d6",
}
METHOD = {
    "image": "original-resolution grayscale, cv2.COLOR_RGB2GRAY; no enhancement, crop, or mask for registration",
    "features": {"method": "ORB", "nfeatures": 4000, "scaleFactor": 1.2,
                 "nlevels": 8, "edgeThreshold": 15, "firstLevel": 0, "WTA_K": 2,
                 "scoreType": "HARRIS_SCORE", "patchSize": 31, "fastThreshold": 20},
    "matching": "Hamming k=2, strict nearest/second-nearest ratio<0.75 in each direction, mutual nearest pair",
    "ratio": 0.75,
    "affine": {"method": "estimateAffine2D full affine RANSAC", "ransacReprojThreshold": 3.0,
               "maxIters": 5000, "confidence": 0.995, "refineIters": 10},
    "random_seed_each_fit": 0,
    "opencv_threads": 1,
    "opencl": False,
    "neighbors": "only numeric +/-1 filenames present in the verified 20-image DEV set; reset at every gap",
    "directions": "fit both directed transforms independently for every available adjacent pair, including empty frames",
    "local_context_margin_px": 40,
    "global_grid": [4, 4],
    "correspondence": "project current reference rectangle; clip polygon to neighbor image; rank positive polygon IoU against neighbor R116 rows and fixed .25 final predictions",
    "retain_top": 3,
    "geometric_overlap_descriptor_iou": 0.5,
    "quality": "descriptive only; global fit, local coverage, and polygon overlap never establish physical identity or tracking suitability",
    "unseen_area": "retain raw and clipped polygon, area fraction, requested crop and bounded crop; outside-frame area is unknown",
    "panels": "native pixel crops, clean and annotated versions; 2x nearest-neighbor display; all intersecting references, target/projected region highlighted; no image warping",
}
LIMITS = [
    "Exploratory follow-up on repeatedly inspected development images; this is not independent validation.",
    "No detector invocation, training, association policy, threshold change, or detection improvement is evaluated.",
    "Numeric filename adjacency is a bounded availability rule; it does not verify timestamps, frame interval, or recording identity.",
    "Only the 20 verified DEV images are available here; no TRAIN neighbors or gap-crossing pairs are used.",
    "An affine transform approximates image motion; parallax, occlusion, repeated texture, and object movement can invalidate local correspondence.",
    "Small global inlier residuals do not demonstrate local alignment at a missed front; sparse local support remains unresolved.",
    "Overlapping projected boxes, row labels, and detector anchor IDs do not establish the same physical cassette across frames.",
    "A neighbor's within-frame detected state comes from the fixed R116 one-to-one evaluation; it is not a temporal detection or identity label.",
    "Pixels outside either image are unobserved. A partially clipped projection cannot be counted as evidence that a cassette is absent.",
    "All automatic correspondences require visual identity review; no physical identities are confirmed by this script.",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path = Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def verify(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch: {path}: {actual} != {expected}")
    return actual


def rectangle(box):
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)


def area(poly):
    return float(abs(cv2.contourArea(np.asarray(poly, np.float32)))) if len(poly) >= 3 else 0.0


def intersection(a, b):
    if len(a) < 3 or len(b) < 3:
        return np.empty((0, 2), float)
    _, result = cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))
    return np.empty((0, 2), float) if result is None else result.reshape(-1, 2).astype(float)


def poly_iou(a, b):
    inter = area(intersection(a, b))
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def transform(points, matrix):
    points = np.asarray(points, float)
    return points @ np.asarray(matrix)[:, :2].T + np.asarray(matrix)[:, 2]


def envelope(points):
    p = np.asarray(points)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def stats(values):
    values = np.asarray(values, float)
    return {"n": int(len(values)), "minimum": float(values.min()) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "p95": float(np.percentile(values, 95)) if len(values) else None,
            "maximum": float(values.max()) if len(values) else None}


def coverage(points, size):
    points = np.asarray(points, float).reshape(-1, 2)
    w, h = size
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2) if len(points) >= 3 else np.empty((0, 2))
    cells = sorted({(min(3, max(0, int(x * 4 / w))), min(3, max(0, int(y * 4 / h)))) for x, y in points})
    return {"convex_hull_xy": hull.tolist(), "hull_image_area_fraction": area(hull) / (w * h),
            "occupied_grid_cells_xy": [list(c) for c in cells], "occupied_cells_of_16": len(cells),
            "point_envelope_xyxy": envelope(points) if len(points) else None}


def labels(path, image, size):
    w, h = size
    rows = []
    for i, line in enumerate(Path(path).read_text().splitlines()):
        a = list(map(float, line.split()))
        if len(a) != 11:
            raise ValueError(f"Expected two-corner label: {path}:{i + 1}")
        _, x, y, bw, bh, *kp = a
        rows.append({"reference_id": f"{image}/R{i + 1:03d}", "row": i + 1,
                     "bbox_xyxy": [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h],
                     "keypoints": [[kp[j]*w, kp[j+1]*h, int(kp[j+2])] for j in [0, 3]],
                     "row_sha256": hashlib.sha256(line.encode()).hexdigest()})
    return rows


def load_inputs(args):
    raw = args.raw.resolve()
    images = args.images.resolve()
    paths = {"reference_manifest": REFERENCE / "manifest.json", "stages": STAGES,
             "native_predictions": raw / "evaluation/native-predictions.json.gz",
             "amended_details": REPLAY / "amended-details.json.gz"}
    input_hashes = {k: verify(p, EXPECTED[k]) for k, p in paths.items()}
    manifest, stages, native, details = [read_json(paths[k]) for k in paths]
    inventory = read_json(raw / "inventory.json")
    verify(paths["native_predictions"], inventory["evaluation/native-predictions.json.gz"]["sha256"])
    delivery = read_json(REPLAY / "delivery-manifest.json")
    verify(paths["amended_details"], delivery["files"]["amended-details.json.gz"]["sha256"])
    carry = read_json(REPLAY / "unchanged-missed-stages.json")
    verify(STAGES, carry["source_stage_ledger_sha256"])
    if not carry["passed"] or carry["amended_manifest_sha256"] != input_hashes["reference_manifest"]:
        raise ValueError("R116 carryforward does not match reference")
    if details["native_predictions"] != native["predictions"]:
        raise ValueError("R116 native predictions differ from recovered archive")
    images_data, references, file_hashes = {}, {}, {}
    for name, meta in sorted(manifest["files"].items()):
        image = images / (name + ".png")
        label = REFERENCE / meta["path"]
        image_hash, label_hash = verify(image, meta["image_sha256"]), verify(label, meta["sha256"])
        im = Image.open(image).convert("RGB")
        images_data[name] = im
        references[name] = labels(label, name, im.size)
        if len(references[name]) != meta["rows"]:
            raise ValueError("Reference row count mismatch")
        file_hashes[name] = {"image_sha256": image_hash, "label_sha256": label_hash, "size_wh": list(im.size)}
    predictions = details["predictions"]["candidate"]["one2one"]
    anchors = details["final_anchor_ids"]["candidate"]["one2one"]
    eval_cases = details["references"]["r116"]["candidate"]["one2one"]["cases"]
    status = {r["reference_id"]: r for r in eval_cases}
    misses = sorted([r for r in stages["candidate"] if not r["detected"]], key=lambda r: r["reference_id"])
    if len(images_data) != 20 or len(misses) != 10 or len(eval_cases) != 666:
        raise ValueError("Unexpected frozen cohort count")
    if {r["reference_id"] for r in misses} != {r["reference_id"] for r in eval_cases if not r["detected"]}:
        raise ValueError("R116 miss identities changed")
    for r in misses:
        ref = references[r["image"]][int(r["reference_id"].split("R")[-1]) - 1]
        if not np.allclose(ref["bbox_xyxy"], r["reference_box"], atol=1e-5, rtol=0):
            raise ValueError("Miss reference coordinates changed")
    for name in images_data:
        if len(predictions[name]) != len(anchors[name]):
            raise ValueError("Anchor count mismatch")
        for p in predictions[name]:
            if not p["confidence"] > 0.25:
                raise ValueError("Saved final predictions do not pass frozen .25 threshold")
    all_pred_count = sum(map(len, predictions.values()))
    if all_pred_count != 671 or sum(r["detected"] for r in eval_cases) != 656:
        raise ValueError("Unexpected baseline detection count")
    names = sorted(images_data)
    pairs = [(a, b) for a in names for b in names if abs(int(a[-6:])-int(b[-6:])) == 1]
    inputs = {"sha256": input_hashes, "files": file_hashes,
              "archive_inventory_sha256": sha(raw / "inventory.json"),
              "r116_delivery_manifest_sha256": sha(REPLAY / "delivery-manifest.json"),
              "r116_carryforward_sha256": sha(REPLAY / "unchanged-missed-stages.json"),
              "baseline": {"reference": "r116", "role": "candidate", "branch": "one2one",
                           "score_strictly_greater_than": 0.25, "images": 20, "fronts": 666,
                           "detected": 656, "misses": 10, "final_predictions": 671},
              "misses": [{"reference_id": r["reference_id"], "box": r["reference_box"],
                          "known_corners": r["known_corners"]} for r in misses],
              "directed_pairs": [list(p) for p in pairs]}
    return inputs, images_data, references, predictions, anchors, status, misses, pairs


def make_protocol(inputs):
    return {"schema": "neighbor-evidence-r118-v1", "method": METHOD, "inputs": inputs,
            "script_sha256": sha(__file__), "runtime": {"python": platform.python_version(),
                 "opencv": cv2.__version__, "numpy": np.__version__, "pillow": PIL.__version__},
            "freeze_scope": "source and protocol saved before first image registration outcome; prior project outcomes were already known",
            "limits": LIMITS}


def extract_features(im):
    orb = cv2.ORB_create(nfeatures=4000, scaleFactor=1.2, nlevels=8, edgeThreshold=15,
                        firstLevel=0, WTA_K=2, scoreType=cv2.ORB_HARRIS_SCORE, patchSize=31, fastThreshold=20)
    kp, desc = orb.detectAndCompute(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY), None)
    return np.array([p.pt for p in kp], dtype=float).reshape(-1, 2), desc


def register(source, target, features, images):
    a, da = features[source]
    b, db = features[target]
    result = {"source": source, "target": target, "source_features": len(a), "target_features": len(b),
              "status": "insufficient_mutual_matches", "matrix_source_to_target": None, "matches": []}
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return result
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    def keep(x, y):
        kept = {}
        for pair in bf.knnMatch(x, y, k=2):
            if len(pair) == 2:
                m, n = pair
                if n.distance > 0 and m.distance < METHOD["ratio"] * n.distance:
                    kept[(m.queryIdx, m.trainIdx)] = (float(m.distance), float(m.distance/n.distance))
        return kept
    fwd, rev = keep(da, db), keep(db, da)
    matches = [(i, j) for i, j in sorted(fwd) if (j, i) in rev]
    result.update({"ratio_forward_count": len(fwd), "ratio_reverse_count": len(rev), "mutual_count": len(matches)})
    for i, j in matches:
        result["matches"].append({"source_index": i, "target_index": j,
            "source_xy": a[i].tolist(), "target_xy": b[j].tolist(),
            "hamming_distance": fwd[(i, j)][0], "forward_ratio": fwd[(i, j)][1],
            "reverse_ratio": rev[(j, i)][1], "ransac_inlier": False, "residual_px": None})
    if len(matches) < 3:
        return result
    p = np.asarray([a[i] for i, j in matches], float)
    q = np.asarray([b[j] for i, j in matches], float)
    cv2.setRNGSeed(0)
    matrix, mask = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=3,
                                       maxIters=5000, confidence=.995, refineIters=10)
    if matrix is None or not np.isfinite(matrix).all():
        result["status"] = "affine_estimation_failed"
        return result
    inliers = mask.reshape(-1).astype(bool)
    residuals = np.linalg.norm(transform(p, matrix) - q, axis=1)
    for row, flag, residual in zip(result["matches"], inliers, residuals):
        row["ransac_inlier"], row["residual_px"] = bool(flag), float(residual)
    result.update({"status": "affine_fitted_not_identity_verified", "matrix_source_to_target": matrix.tolist(),
                   "inlier_count": int(inliers.sum()), "inlier_fraction": float(inliers.mean()),
                   "inlier_residual_px": stats(residuals[inliers]), "all_match_residual_px": stats(residuals),
                   "linear_determinant": float(np.linalg.det(matrix[:, :2])),
                   "linear_singular_values": np.linalg.svd(matrix[:, :2], compute_uv=False).tolist(),
                   "source_inlier_coverage": coverage(p[inliers], images[source].size),
                   "target_inlier_coverage": coverage(q[inliers], images[target].size)})
    return result


def local_diagnostics(reg, box):
    margin = METHOD["local_context_margin_px"]
    x1, y1, x2, y2 = box
    expanded = [x1-margin, y1-margin, x2+margin, y2+margin]
    rows = [r for r in reg["matches"] if r["ransac_inlier"]]
    points = np.asarray([r["source_xy"] for r in rows], float).reshape(-1, 2)
    local = [r for r in rows if expanded[0] <= r["source_xy"][0] <= expanded[2]
             and expanded[1] <= r["source_xy"][1] <= expanded[3]]
    inside = [r for r in local if x1 <= r["source_xy"][0] <= x2 and y1 <= r["source_xy"][1] <= y2]
    center = np.array([(x1+x2)/2, (y1+y2)/2])
    if len(points) >= 3:
        hull = cv2.convexHull(points.astype(np.float32))
        in_hull = cv2.pointPolygonTest(hull, tuple(center), False) >= 0
    else:
        in_hull = False
    return {"source_target_box_xyxy": box, "expanded_local_context_xyxy": expanded,
            "inliers_inside_box": len(inside), "inliers_in_expanded_context": len(local),
            "local_inlier_source_xy": [r["source_xy"] for r in local],
            "local_inlier_target_xy": [r["target_xy"] for r in local],
            "local_inlier_residual_px": stats([r["residual_px"] for r in local]),
            "nearest_inlier_to_center_px": float(np.linalg.norm(points-center, axis=1).min()) if len(points) else None,
            "nearest_inlier_to_each_corner_px": [float(np.linalg.norm(points-c, axis=1).min()) for c in rectangle(box)] if len(points) else [None]*4,
            "center_inside_global_inlier_hull": bool(in_hull),
            "interpretation": "descriptive spatial support only; physical identity and local correctness remain unverified"}


def neighbor_evidence(miss, direction, name, registrations, references, predictions, anchors, status, images):
    current = miss["image"]
    if name not in images:
        return {"direction": direction, "neighbor": None, "expected_filename": name,
                "status": "numeric_adjacent_frame_unavailable_in_DEV", "physical_identity": "unresolved"}
    reg = registrations[(current, name)]
    result = {"direction": direction, "neighbor": name, "status": reg["status"],
              "registration_file": f"registration/{current}--{name}.json", "physical_identity": "unresolved"}
    if reg["matrix_source_to_target"] is None:
        return result
    raw_poly = transform(rectangle(miss["reference_box"]), reg["matrix_source_to_target"])
    w, h = images[name].size
    clipped = intersection(raw_poly, rectangle([0, 0, w, h]))
    raw_area, clipped_area = area(raw_poly), area(clipped)
    result.update({"raw_projected_polygon_xy": raw_poly.tolist(), "raw_projected_envelope_xyxy": envelope(raw_poly),
                   "image_clipped_projected_polygon_xy": clipped.tolist(), "raw_projected_area_px2": raw_area,
                   "image_clipped_projected_area_px2": clipped_area,
                   "in_frame_area_fraction": clipped_area/raw_area if raw_area > 0 else 0,
                   "outside_frame_interpretation": "unobserved, never evidence of absence",
                   "source_local_support": local_diagnostics(reg, miss["reference_box"]),
                   "global_inlier_count": reg["inlier_count"], "global_inlier_residual_px": reg["inlier_residual_px"]})
    reverse = registrations[(name, current)]
    if reverse["matrix_source_to_target"] is not None:
        result["bidirectional_roundtrip_corners_px"] = stats(np.linalg.norm(
            transform(raw_poly, reverse["matrix_source_to_target"]) - rectangle(miss["reference_box"]), axis=1))
        result["neighbor_local_support"] = local_diagnostics(reverse, envelope(raw_poly))
    else:
        result["bidirectional_roundtrip_corners_px"] = None
        result["neighbor_local_support"] = None
    ref_candidates = []
    for r in references[name]:
        box_poly = rectangle(r["bbox_xyxy"])
        overlap = poly_iou(clipped, box_poly)
        if overlap > 0:
            state = status[r["reference_id"]]
            ref_candidates.append({"reference_id": r["reference_id"], "bbox_xyxy": r["bbox_xyxy"],
                "iou_with_visible_projected_polygon": overlap, "iou_with_raw_projected_polygon": poly_iou(raw_poly, box_poly),
                "fixed_current_frame_detected": state["detected"], "matched_anchor": state["anchor"],
                "matched_prediction_index": state["prediction_index"],
                "known_corners": sum(k[2] > 0 for k in r["keypoints"]),
                "meaning": "geometric candidate only; row identity is frame-local"})
    pred_candidates = []
    for i, (p, anchor) in enumerate(zip(predictions[name], anchors[name])):
        box_poly = rectangle(p["bbox_xyxy"])
        overlap = poly_iou(clipped, box_poly)
        if overlap > 0:
            pred_candidates.append({"prediction_index": i, "anchor": anchor, "bbox_xyxy": p["bbox_xyxy"],
                "confidence": p["confidence"], "iou_with_visible_projected_polygon": overlap,
                "iou_with_raw_projected_polygon": poly_iou(raw_poly, box_poly),
                "meaning": "saved final .25 prediction; anchor identity is frame-local"})
    ref_candidates.sort(key=lambda r: (-r["iou_with_visible_projected_polygon"], r["reference_id"]))
    pred_candidates.sort(key=lambda r: (-r["iou_with_visible_projected_polygon"], r["prediction_index"]))
    result.update({"intersecting_reference_count": len(ref_candidates), "intersecting_prediction_count": len(pred_candidates),
                   "top_reference_candidates": ref_candidates[:3], "top_prediction_candidates": pred_candidates[:3],
                   "geometric_reference_at_iou_050": any(r["iou_with_visible_projected_polygon"] >= .5 for r in ref_candidates),
                   "geometric_prediction_at_iou_050": any(r["iou_with_visible_projected_polygon"] >= .5 for r in pred_candidates),
                   "interpretation": "Neither IoU nor local inliers confirm physical identity. Review original pixels before considering temporal support."})
    return result


def font(size):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"]:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def crop_spec(box, size, cw, ch):
    center = [(box[0]+box[2])/2, (box[1]+box[3])/2]
    x, y = math.floor(center[0]-cw/2), math.floor(center[1]-ch/2)
    requested = [x, y, x+cw, y+ch]
    w, h = size
    bounded = [max(0, min(w, x)), max(0, min(h, y)), max(0, min(w, x+cw)), max(0, min(h, y+ch))]
    return {"requested_crop_xyxy": requested, "bounded_crop_xyxy": bounded,
            "missing_pixel_fill": "gray; outside image, unobserved", "display_scale_nearest": 2}


def crop_panel(im, spec, refs, polygon, target_id=None):
    x, y, right, bottom = spec["requested_crop_xyxy"]
    b = spec["bounded_crop_xyxy"]
    clean = Image.new("RGB", (right-x, bottom-y), (80, 85, 94))
    if b[2] > b[0] and b[3] > b[1]:
        clean.paste(im.crop(b), (b[0]-x, b[1]-y))
    scale = 2
    clean = clean.resize((clean.width*scale, clean.height*scale), Image.Resampling.NEAREST)
    ann = clean.copy()
    d = ImageDraw.Draw(ann)
    def xy(px, py):
        return ((px-x)*scale, (py-y)*scale)
    intersecting = []
    for r in refs:
        rb = r["bbox_xyxy"]
        if min(rb[2], right) <= max(rb[0], x) or min(rb[3], bottom) <= max(rb[1], y):
            continue
        intersecting.append(r["reference_id"])
        color = "#ff5a67" if r["reference_id"] == target_id else "#79d4ff"
        d.rectangle([xy(rb[0], rb[1]), xy(rb[2], rb[3])], outline=color, width=3 if r["reference_id"] == target_id else 1)
        label = r["reference_id"].split("/")[-1]
        lx, ly = xy(rb[0], rb[1])
        lx, ly = max(1, min(ann.width-48, lx)), max(1, min(ann.height-17, ly-17))
        d.text((lx, ly), label, fill=color, font=font(13), stroke_width=1, stroke_fill="#10151e")
        for kx, ky, vis in r["keypoints"]:
            if vis:
                px, py = xy(kx, ky)
                d.ellipse((px-3, py-3, px+3, py+3), fill=color)
    if polygon is not None:
        p = [xy(px, py) for px, py in polygon]
        d.line(p+[p[0]], fill="#ffdf62", width=3)
    spec["all_intersecting_reference_ids"] = intersecting
    return clean, ann


def render_case(case, images, references):
    miss = case["current"]
    box = miss["reference_box"]
    cw = max(320, int(math.ceil(box[2]-box[0]+120)))
    ch = max(240, int(math.ceil(box[3]-box[1]+120)))
    pw, ph = cw*2, ch*2
    padding, header, gap, footer = 20, 165, 45, 185
    canvas = Image.new("RGB", (3*pw+4*padding, header+2*ph+gap+footer), "#10151e")
    d = ImageDraw.Draw(canvas)
    title = f"{miss['reference_id']}  |  missed at fixed p > 0.25  |  {miss['known_corners']} known corners"
    d.text((padding, 12), title, fill="white", font=font(25))
    d.text((padding, 48), "Exploratory geometric candidates only; physical identity unresolved. Gray = outside image / unavailable.", fill="#d7dce5", font=font(18))
    d.text((padding, 76), "Top: all intersecting R116 references (blue), current target (red), mapped region (yellow). Bottom: clean original pixels, 2x nearest.", fill="#d7dce5", font=font(16))
    panels = [("PREVIOUS", case["previous"]), ("CURRENT", None), ("FUTURE", case["future"])]
    for j, (heading, ev) in enumerate(panels):
        xx = padding+j*(pw+padding)
        name = miss["image"] if ev is None else ev["neighbor"]
        d.text((xx, 112), f"{heading}: {name or ev['expected_filename']}", fill="white", font=font(20))
        if ev is not None and (name is None or "raw_projected_polygon_xy" not in ev):
            for yy in [header, header+ph+gap]:
                d.rectangle([xx, yy, xx+pw, yy+ph], fill="#242c37")
                lines = textwrap.wrap(ev["status"].replace("_", " "), 35)
                d.multiline_text((xx+30, yy+35), "\n".join(lines)+"\nNo temporal absence conclusion.", fill="#d7dce5", font=font(23), spacing=10)
            continue
        pbox = box if ev is None else ev["raw_projected_envelope_xyxy"]
        poly = None if ev is None else ev["raw_projected_polygon_xy"]
        spec = crop_spec(pbox, images[name].size, cw, ch)
        clean, ann = crop_panel(images[name], spec, references[name], poly, miss["reference_id"] if ev is None else None)
        canvas.paste(ann, (xx, header))
        canvas.paste(clean, (xx, header+ph+gap))
        d.text((xx, header+ph+12), "Clean image crop", fill="#aebdd0", font=font(18))
        if ev is None:
            case["current"]["panel_crop"] = spec
            notes = [f"Frozen failure: {miss['earliest_failure']}", "No extra or inferred corners are drawn."]
        else:
            ev["panel_crop"] = spec
            refs = ev["top_reference_candidates"]
            top = refs[0] if refs else None
            notes = [f"Projected area inside image: {ev['in_frame_area_fraction']:.1%}",
                     f"Inliers global/local(+40px): {ev['global_inlier_count']}/{ev['source_local_support']['inliers_in_expanded_context']}",
                     "Best ref: " + (f"{top['reference_id'].split('/')[-1]}, IoU {top['iou_with_visible_projected_polygon']:.3f}, detected={top['fixed_current_frame_detected']}" if top else "none intersects"),
                     "Physical identity: UNRESOLVED"]
        labels_text = ", ".join(r.split("/")[-1] for r in spec["all_intersecting_reference_ids"])
        notes.extend(textwrap.wrap("All visible IDs: "+labels_text, max(35, int(pw/9))))
        d.multiline_text((xx, header+2*ph+gap+15), "\n".join(notes), fill="#d7dce5", font=font(16), spacing=7)
    filename = miss["reference_id"].replace("/", "-")+".png"
    path = OUT / "panels" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)
    case["panel"] = "panels/"+filename


def write_reports(cases, registrations, protocol):
    rows = []
    for case in cases:
        for direction in ["previous", "future"]:
            ev = case[direction]
            top = ev.get("top_reference_candidates", [])
            pred = ev.get("top_prediction_candidates", [])
            rows.append({"current_reference": case["current"]["reference_id"], "direction": direction,
                "neighbor": ev["neighbor"] or "unavailable", "status": ev["status"],
                "in_frame_area_fraction": ev.get("in_frame_area_fraction"),
                "global_inliers": ev.get("global_inlier_count"),
                "local_inliers_plus40px": ev.get("source_local_support", {}).get("inliers_in_expanded_context"),
                "local_inliers_in_target": ev.get("source_local_support", {}).get("inliers_inside_box"),
                "best_reference": top[0]["reference_id"] if top else None,
                "reference_iou": top[0]["iou_with_visible_projected_polygon"] if top else None,
                "neighbor_reference_detected_at025": top[0]["fixed_current_frame_detected"] if top else None,
                "best_prediction_anchor": pred[0]["anchor"] if pred else None,
                "prediction_iou": pred[0]["iou_with_visible_projected_polygon"] if pred else None,
                "prediction_score": pred[0]["confidence"] if pred else None,
                "physical_identity": "unresolved", "panel": case["panel"]})
    with (OUT / "case-directions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    available = [r for r in rows if r["neighbor"] != "unavailable"]
    summary = {"cases": len(cases), "case_directions": len(rows), "available_case_directions": len(available),
               "unavailable_case_directions": len(rows)-len(available), "directed_registrations": len(registrations),
               "fitted_directed_registrations": sum(r["matrix_source_to_target"] is not None for r in registrations.values()),
               "case_directions_with_reference_iou_at_least_050": sum(r["reference_iou"] is not None and r["reference_iou"] >= .5 for r in rows),
               "case_directions_with_saved_prediction_iou_at_least_050": sum(r["prediction_iou"] is not None and r["prediction_iou"] >= .5 for r in rows),
               "physical_identities_confirmed_by_algorithm": 0, "new_detector_calls": 0, "new_training_runs": 0,
               "interpretation": "geometric candidate counts, not recovered detections; every physical identity remains unresolved until visual review"}
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "cases.json", {"schema": "neighbor-evidence-cases-r118-v1", "cases": cases, "limits": LIMITS})
    md = ["# Neighboring-frame geometric evidence", "", "This bounded exploratory audit asks whether an adjacent available DEV image offers a geometric candidate for each of the ten frozen misses. It does not run a detector, modify predictions, establish object identity, or measure an improvement.", "", "## Frozen method and source", "", "`protocol.json` and `source/audit_neighbor_support_r118.py` were saved before the first registration run. The prior development outcomes were already known. Input hashes bind the 20 original images, R116 reference labels, R114 miss ledger, recovered predictions, and R116 independent replay. The supplied script reproduces the audit with `--run` after input verification.", "", "The 32 directed fits cover every numeric-adjacent available DEV pair. Filename gaps reset the analysis. ORB mutual ratio matches and one fixed full-affine RANSAC configuration are used, with no sweep. `registration/*.json` retains the matched point arrays, inlier masks, transforms, residuals and global spatial coverage. No feature is chosen using reference boxes.", "", "## Per-case directions", "", "IoU is measured against the **image-clipped projected polygon**, with raw-polygon IoU also retained in `cases.json`. A large overlap is a geometric candidate only. Local counts refer to inlier source points within the current target box expanded by 40 pixels. Empty image area is unobserved.", "", "| Current miss | Direction | Neighbor | In-frame area | Local inliers | Best reference / IoU | Reference detected at .25 | Best saved prediction IoU |", "| --- | --- | --- | ---: | ---: | --- | --- | ---: |"]
    def fmt(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"
    for r in rows:
        md.append(f"| [{r['current_reference']}]({r['panel']}) | {r['direction']} | {r['neighbor']} | {fmt(r['in_frame_area_fraction'])} | {r['local_inliers_plus40px'] if r['local_inliers_plus40px'] is not None else '—'} | {r['best_reference'] or '—'} / {fmt(r['reference_iou'])} | {r['neighbor_reference_detected_at025'] if r['neighbor_reference_detected_at025'] is not None else '—'} | {fmt(r['prediction_iou'])} |")
    md += ["", "## Interpretation limits", ""] + ["- "+s for s in LIMITS]
    md += ["", "## Review artifacts", "", "Open `review.html` for all ten PNG panels. Each has annotated and clean original-pixel crops, with no image warping. All intersecting reference rows are shown; mapped regions are yellow, current missed targets red, and other references blue. The JSON retains the requested crop separately from its bounded in-image extent. Each reference/prediction correspondence is frame-local and unresolved across time.", "", "`case-directions.csv` contains every case and both directions, including unavailable frames. `summary.json` counts geometric candidates only. `receipt.json` binds the frozen source/protocol to the outputs.", ""]
    (OUT / "README.md").write_text("\n".join(md))
    cards = []
    for case in cases:
        rid = html.escape(case["current"]["reference_id"])
        cards.append(f'<section id="{rid.replace("/", "-")}"><h2>{rid}</h2><a href="{case["panel"]}"><img src="{case["panel"]}" alt="Current miss and previous/future original pixel review for {rid}"></a></section>')
    (OUT / "review.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Neighbor evidence review</title><style>body{margin:24px auto;max-width:1700px;padding:0 20px;background:#10151e;color:#e3e9f0;font:17px/1.6 system-ui}a{color:#79d4ff}img{max-width:100%;height:auto}section{margin:40px 0;border-top:1px solid #3b4758}h1,h2{line-height:1.2}</style><h1>Ten misses: neighboring original pixels</h1><p>Exploratory geometric candidates only. No physical identity is automatically confirmed, and no detections are added. Click an image for full resolution. Yellow mapped regions and blue neighbor labels may belong to different cassettes. Gray areas are unobserved.</p><p><a href="README.md">Method and table</a> · <a href="case-directions.csv">All directions CSV</a> · <a href="cases.json">Complete diagnostics JSON</a></p>'+"".join(cards)+'</html>')
    outputs = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name not in {"receipt.json"}:
            outputs[str(p.relative_to(OUT))] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    write_json(OUT / "receipt.json", {"schema": "neighbor-evidence-receipt-r118-v1",
        "script_sha256": protocol["script_sha256"], "protocol_sha256": sha(OUT / "protocol.json"),
        "input_verification": "all expected source, label and original-image hashes matched before execution",
        "outputs": outputs, "summary": summary, "limits": LIMITS})
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Recovered R113 archive root")
    parser.add_argument("--images", type=Path, required=True, help="Verified original DEV PNG directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(0)
    inputs, images, references, predictions, anchors, status, misses, pairs = load_inputs(args)
    protocol = make_protocol(inputs)
    if args.freeze:
        if (OUT / "protocol.json").exists():
            raise FileExistsError("Frozen protocol already exists; do not overwrite an outcome-bound freeze")
        write_json(OUT / "protocol.json", protocol)
        (OUT / "source").mkdir(exist_ok=True)
        shutil.copyfile(__file__, OUT / "source" / Path(__file__).name)
        print(json.dumps({"status": "frozen_before_registration", "source_sha256": sha(__file__),
                          "protocol_sha256": sha(OUT / "protocol.json"), "images": len(images),
                          "misses": len(misses), "directed_pairs": len(pairs)}, indent=2))
        return
    if protocol != read_json(OUT / "protocol.json"):
        raise ValueError("Source/runtime/inputs/protocol differ from the frozen plan")
    verify(OUT / "source" / Path(__file__).name, protocol["script_sha256"])
    if (OUT / "receipt.json").exists():
        raise FileExistsError("Completed output exists; preserve the existing evidence")
    features = {name: extract_features(im) for name, im in images.items()}
    registrations = {}
    for source, target in pairs:
        reg = register(source, target, features, images)
        registrations[(source, target)] = reg
        write_json(OUT / "registration" / f"{source}--{target}.json", reg)
    cases = []
    for miss in misses:
        number = int(miss["image"][-6:])
        case = {"current": dict(miss), "physical_identity_review": "not_performed_by_algorithm"}
        for direction, offset in [("previous", -1), ("future", 1)]:
            case[direction] = neighbor_evidence(miss, direction, f"new_{number+offset:06d}",
                registrations, references, predictions, anchors, status, images)
        render_case(case, images, references)
        cases.append(case)
    write_reports(cases, registrations, protocol)


if __name__ == "__main__":
    main()

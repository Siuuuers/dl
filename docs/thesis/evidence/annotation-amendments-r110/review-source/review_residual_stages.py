#!/usr/bin/env python3
"""Read six frozen R110 references against saved primary R104 one-to-one arrays."""
import argparse
import ast
from collections import Counter
import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

PROTOCOL_SHA256 = "38b0febb091379bd6e59ad675a01a7a146f00b535a54823dfa3577de218f2b6b"
DENSE_SHA256 = "c4c260a06f042aab9e6eaefe8ce92055d96437397c0c3a972e6c37e2ae6a5270"


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def pure_function(path, name, namespace):
    """Execute only the pinned function definition, not its training-module imports."""
    source = ast.parse(path.read_text())
    selected = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == name]
    need(len(selected) == 1, "Missing or duplicate pinned function: " + name)
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--returned", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    args = p.parse_args()
    repo, returned, evidence = args.repo.resolve(), args.returned.resolve(), args.evidence.resolve()
    protocol_path = evidence / "residual-stage-protocol.json"
    need(sha(protocol_path) == PROTOCOL_SHA256, "Frozen protocol differs")
    protocol = load(protocol_path)
    refs = repo / "data/reviews/fronts-2026-12-02-r110"
    for key, expected in protocol["source_sha256"].items():
        root, relative = key.split("/", 1)
        if root == "return":
            path = returned / relative
        elif root == "repo":
            path = repo / relative
        elif root == "r102":
            path = returned / "references/r102" / relative
        elif root == "r110":
            path = refs / relative if relative == "manifest.json" or relative.startswith("labels/") else evidence / relative
        else:
            raise ValueError("Unexpected source namespace: " + root)
        need(sha(path) == expected, "Bound source differs: " + key)
    need(protocol["source_sha256"]["return/evaluation/native-stage-arrays.npz"] == DENSE_SHA256,
         "Dense archive differs from the published R106 source identity")

    # These are the exact existing parser/mapping functions, extracted from their
    # hash-verified source. No model module or model checkpoint is imported.
    sys.path.insert(0, str(repo / "scripts"))
    ns = {"np": np, "math": math, "need": need}
    parse_labels = pure_function(repo / "scripts/evaluate_pose.py", "parse_pose_labels", ns)
    dense_boxes = pure_function(repo / "scripts/audit_initialization_cases_r105.py", "dense_boxes", ns)
    box_iou_many = pure_function(repo / "scripts/audit_initialization_cases_r105.py", "box_iou_many", ns)
    scalar_iou = pure_function(repo / "scripts/pose_scoring.py", "_box_iou", ns)
    mapped_records = pure_function(repo / "scripts/run_current_heads_r75.py", "mapped_records", ns)
    fixed_suppression = pure_function(repo / "scripts/run_one2one_background_r94.py", "fixed_suppression", ns)

    native = load(returned / "evaluation/native-predictions.json.gz")
    details = load(returned / "evaluation/details.json.gz")
    traces = load(returned / "evaluation/traces.json")
    replay = load(evidence / "replay-details.json.gz")
    current_cases = {r["reference_id"]: r for r in replay["references"]["r110"]["reference"]["one2one"]["cases"]}
    manifest = load(refs / "manifest.json")
    selected_ids = protocol["reference_ids"]
    need(len(selected_ids) == len(set(selected_ids)) == 6, "Fixed six-reference scope differs")
    selected_images = sorted({k.split("/")[0] for k in selected_ids})
    rows, validations = [], []

    with np.load(returned / "evaluation/native-stage-arrays.npz", allow_pickle=False) as arrays:
        for image in selected_images:
            trace_rows = [t for t in traces if t["role"] == "reference" and t["head"] == "one2one" and t["image_id"] == image]
            need(len(trace_rows) == 1, "Saved trace not unique: " + image)
            trace = trace_rows[0]
            key = trace["array_prefix"]
            decoded = arrays[key + "/decoded"]
            need(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32 and np.isfinite(decoded).all(), "Dense contract differs")
            need(hashlib.sha256(decoded.tobytes()).hexdigest() == trace["full_decoded_sha256"], "Decoded hash differs")
            scores = decoded[0, 4]
            _, boxes = dense_boxes(decoded, "one2one")
            pool = arrays[key + "/pool_anchor_ids"].tolist()
            selected = arrays[key + "/selected_anchor_ids"].tolist()
            need(len(pool) == len(set(pool)) == 300, "Native pool differs")
            need(float(scores[pool].min()) >= float(np.delete(scores, pool).max()), "Top-300 omitted a larger score")
            need([i for i in pool if scores[i] > .25] == selected, "Native strict score selection differs")
            need(selected == native["anchor_ids"]["reference"]["one2one"][image], "Native anchor IDs differ")
            native_rows = native["predictions"]["reference"]["one2one"][image]
            need(mapped_records(arrays[key + "/preclip_rows"]) == native_rows, "Mapped native records differ")
            final_rows, suppression = fixed_suppression(native_rows, "one2one")
            final = [selected[i] for i in suppression["retained_native_prediction_indices"]]
            need(final_rows == details["predictions"]["reference"]["one2one"][image], "Final records differ from saved R104 details")
            need(suppression == details["suppression"]["reference"]["one2one"][image], "Postclip suppression differs")
            need(final == details["final_anchor_ids"]["reference"]["one2one"][image], "Final anchor mapping differs")
            need(final_rows == replay["predictions"]["reference"]["one2one"][image] and
                 final == replay["final_anchor_ids"]["reference"]["one2one"][image], "R110 changed saved predictions")
            blockers = {selected[r["native_prediction_index"]]: {"stage": "postclip_050", "anchor": selected[r["suppressor_native_prediction_index"]], "box_to_box_iou": r["iou"]}
                        for r in suppression["postclip_050_suppressed"]}
            label_path = refs / manifest["files"][image]["path"]
            need(sha(label_path) == manifest["files"][image]["sha256"], "R110 label hash differs")
            targets = parse_labels(label_path.read_text(), 1280, 720, image)
            previous = parse_labels((returned / "references/r102/labels" / (image + ".txt")).read_text(), 1280, 720, image)
            pool_set, selected_set, final_set = set(pool), set(selected), set(final)
            for ref_id in [k for k in selected_ids if k.startswith(image + "/")]:
                gi = int(ref_id.rsplit("R", 1)[1]) - 1
                target, old = targets[gi], previous[gi]
                need(not current_cases[ref_id]["detected"], "Preselected reference is not a saved R110 miss: " + ref_id)
                need(target == replay["gold"]["r110"][image][gi], "Current label differs from R110 scoring input")
                ious = box_iou_many(boxes, target["bbox_xyxy"])
                eligible = np.flatnonzero(ious >= .5).tolist()
                above = [i for i in eligible if scores[i] > .25]
                in_pool = [i for i in eligible if i in pool_set]
                above_pool = [i for i in above if i in pool_set]
                native_eligible = [i for i in above if i in selected_set]
                final_eligible = [i for i in above if i in final_set]
                maximum_iou = int(np.argmax(ious))
                highest_eligible = min(eligible, key=lambda i: (-float(scores[i]), i)) if eligible else None

                def describe(i):
                    if i is None:
                        return None
                    need(abs(float(ious[i]) - scalar_iou(boxes[i].tolist(), target["bbox_xyxy"])) < 1e-12, "Scalar/vector IoU differs")
                    return {"anchor": i, "score": float(scores[i]), "reference_iou": float(ious[i]),
                            "bbox_xyxy": boxes[i].tolist(), "geometry_eligible": bool(ious[i] >= .5),
                            "above_score_gate": bool(scores[i] > .25), "in_top300_pool": i in pool_set,
                            "native_selected": i in selected_set, "postclip_final_selected": i in final_set,
                            "saved_postclip_blocker": blockers.get(i)}

                near = np.flatnonzero(np.abs(ious - .5) < 1e-5).tolist()
                need(all((float(ious[i]) >= .5) == (scalar_iou(boxes[i].tolist(), target["bbox_xyxy"]) >= .5) for i in near), "Eligibility boundary differs")
                if not eligible:
                    stage = "no_eligible_dense_geometry"
                elif not above:
                    stage = "eligible_geometry_at_or_below_score_gate"
                elif not above_pool:
                    stage = "top300_truncation"
                elif not native_eligible:
                    stage = "native_selection_unresolved"
                elif not final_eligible:
                    stage = "postclip_suppression"
                else:
                    stage = "final_matching_conflict"
                rows.append({"reference_id": ref_id, "reference": target, "previous_r102_reference": old,
                    "reference_box_exactly_unchanged_from_r102": target["bbox_xyxy"] == old["bbox_xyxy"],
                    "reference_bbox_delta_from_r102": [b-a for a,b in zip(old["bbox_xyxy"],target["bbox_xyxy"])],
                    "known_corners": sum(k[2] == 2 for k in target["keypoints"]),
                    "saved_r110_detected": False, "diagnostic_stage": stage,
                    "maximum_iou_dense": describe(maximum_iou), "highest_score_geometry_eligible": describe(highest_eligible),
                    "eligible_dense_count": len(eligible), "eligible_above_score_gate_count": len(above),
                    "eligible_in_top300_including_below_gate_count": len(in_pool), "eligible_above_gate_in_top300_count": len(above_pool),
                    "eligible_native_selected_count": len(native_eligible), "eligible_postclip_final_count": len(final_eligible),
                    "eligible_above_gate_anchors": [describe(i) for i in above]})
            validations.append({"image": image, "dense_hash_verified": True, "dense_anchor_count": len(scores),
                "pool_anchor_count": len(pool), "native_output_count": len(selected), "final_output_count": len(final),
                "native_ids_and_mapped_rows_exact": True, "postclip_outputs_and_trace_exact": True,
                "r110_final_predictions_unchanged": True})

    order = {k: i for i,k in enumerate(selected_ids)}
    rows.sort(key=lambda r: order[r["reference_id"]])
    need([r["reference_id"] for r in rows] == selected_ids, "Output cohort differs")
    result = {"schema": "r110-residual-stage-review-v1", "status": "completed",
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "protocol_sha256": PROTOCOL_SHA256, "script_sha256": sha(Path(__file__)),
        "role": "reference", "head": "one2one", "reference": "r110", "source_sha256": protocol["source_sha256"],
        "rows": rows, "source_validation": validations,
        "summary": {"references": len(rows), "stage_counts": dict(Counter(r["diagnostic_stage"] for r in rows)),
                    "exactly_unchanged_boxes_from_r102": sum(r["reference_box_exactly_unchanged_from_r102"] for r in rows),
                    "geometry_eligible_above_gate_count_total": sum(r["eligible_above_score_gate_count"] for r in rows)},
        "model_forwards": 0, "model_backwards": 0, "optimizer_updates": 0, "label_edits": 0,
        "limits": protocol["limits"]}
    destination = evidence / "residual-stage-review.json"
    with destination.open("x") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"result": str(destination), "sha256": sha(destination), "summary": result["summary"],
                      "cases": [{"reference_id": r["reference_id"], "maximum_iou": r["maximum_iou_dense"]["reference_iou"],
                                 "highest_eligible": r["highest_score_geometry_eligible"], "above_count": r["eligible_above_score_gate_count"]} for r in rows]}, indent=2))


if __name__ == "__main__":
    main()

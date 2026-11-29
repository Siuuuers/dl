#!/usr/bin/env python3
"""Audit fixed prediction-triggered crop coverage before local inference."""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import analyze_crop_context_r71 as crop
import diagnose_current_proposals_r69 as current
from analyze_corner_suppression_r69 import corner_agreement
from analyze_duplicate_audit_r66 import digest, encoded, need
from pose_scoring import _box_iou
from run_corner_average_r58 import report


PROTOCOL_PATH = "docs/thesis/evidence/targeted-crop-r72/protocol.json"
TRIGGERS = ("box_overlap", "box_and_corner_agreement")
IMPLEMENTATION_CONTRACT = {
    "baseline": "R69 fresh CPU two-view reviewed-label checkpoint outputs",
    "checkpoint_sha256": current.MODEL_SHA,
    "input_prediction_file": crop.CONTROL_DIRECTORY + "/predictions.json.gz",
    "input_prediction_sha256": crop.CONTROL_FILES["predictions.json.gz"]["sha256"],
    "image_size_wh": [1280, 720],
    "primary_reference": "r67",
    "box_overlap_trigger": "same class and box IoU strictly above 0.60",
    "narrow_trigger": "box_overlap plus two accepted corresponding corners within 5 px",
    "grouping": "connected components of triggering prediction pairs, at least two vertices",
    "group_order": "ascending smallest original prediction index",
    "crop_extent": "square side ceil(max(256,3*union_width,3*union_height)), each dimension capped at photograph size",
    "crop_position": "floor(union centre minus half crop size), translated into the photograph without reducing capped size",
    "identical_crop_windows": "retained separately with their component identities",
    "coverage": "post-hoc reference-box full containment and centre containment in any generated crop",
    "centre_interval": "half-open left/top inclusive and right/bottom exclusive",
    "trigger_uses_reference_labels": False,
    "threshold_search": False,
    "labels_changed": False,
    "training": False,
    "optimizer_updates": 0,
}


def protocol(root):
    data = (Path(root) / PROTOCOL_PATH).read_bytes()
    value = json.loads(data)
    need(value.get("coverage_contract") == IMPLEMENTATION_CONTRACT,
         "R72 fixed coverage protocol and implementation differ")
    return value, digest(data)


def crop_window(records, indices):
    boxes = [records[i]["bbox_xyxy"] for i in indices]
    union = [min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes)]
    need(0 <= union[0] < union[2] <= 1280 and 0 <= union[1] < union[3] <= 720,
         "A trigger component has an invalid clipped union box")
    side = math.ceil(max(256., 3 * (union[2] - union[0]), 3 * (union[3] - union[1])))
    width, height = min(1280, side), min(720, side)
    x0 = min(max(math.floor((union[0] + union[2] - width) / 2), 0), 1280 - width)
    y0 = min(max(math.floor((union[1] + union[3] - height) / 2), 0), 720 - height)
    window = [x0, y0, x0 + width, y0 + height]
    need(window[0] <= union[0] and window[1] <= union[1]
         and window[2] >= union[2] and window[3] >= union[3],
         "A fixed crop excludes part of its triggering prediction group")
    return union, side, window


def trigger_groups(records, trigger):
    """Generate crop regions solely from the model's final prediction records."""
    need(trigger in TRIGGERS, "Unknown trigger")
    neighbours, edges = {}, []
    for first in range(len(records)):
        for second in range(first + 1, len(records)):
            a, b = records[first], records[second]
            if a["class_id"] != b["class_id"]:
                continue
            overlap = _box_iou(a["bbox_xyxy"], b["bbox_xyxy"])
            if overlap <= .60:
                continue
            agreement = corner_agreement(a, b)
            if trigger == "box_and_corner_agreement" and not agreement["both_distances_within5"]:
                continue
            neighbours.setdefault(first, set()).add(second)
            neighbours.setdefault(second, set()).add(first)
            edges.append({"first_index": first, "second_index": second,
                          "box_iou": overlap, **agreement})
    remaining, groups = set(neighbours), []
    while remaining:
        todo, component = [min(remaining)], set()
        while todo:
            node = todo.pop()
            if node in component:
                continue
            component.add(node)
            todo.extend(sorted(neighbours[node] - component, reverse=True))
        remaining -= component
        indices = sorted(component)
        union, desired_side, window = crop_window(records, indices)
        groups.append({"group_id": f"G{len(groups) + 1:03d}", "prediction_indices": indices,
                       "prediction_ids": [f"P{i+1:03d}" for i in indices],
                       "union_bbox_xyxy": union, "desired_square_side_px": desired_side,
                       "crop_xyxy": window,
                       "edges": [e for e in edges if e["first_index"] in component]})
    return groups


def covers(box, window):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    full = window[0] <= box[0] and window[1] <= box[1] and window[2] >= box[2] and window[3] >= box[3]
    centre = window[0] <= cx < window[2] and window[1] <= cy < window[3]
    return full, centre


def coverage(root, inputs, output):
    """Freeze groups first, then use reference annotations only to measure reach."""
    root, inputs, output = Path(root), Path(inputs), Path(output)
    _, protocol_sha = protocol(root)
    control = crop.load_control(root)
    baseline = control["predictions"]["fresh_cpu"]["two_view"]
    baseline_sha = digest(encoded(baseline))
    # This is the complete inference-region decision. No reference enters it.
    groups = {trigger: {image: trigger_groups(records, trigger)
                        for image, records in sorted(baseline.items())} for trigger in TRIGGERS}
    group_sha = digest(encoded(groups))
    references, reference_text, lineage, reference_hashes, _, _ = current.reference_inputs(root, inputs)
    stable = {(r["image"], r["candidate_index"]): r["stable_id"] for r in lineage}
    measurement, scores, states = report(references["r67"], baseline)
    need(scores == control["per-image"]["fresh_cpu"]["two_view"]["r67"], "R69 saved baseline scoring differs")
    rows, totals = [], {}
    for trigger, image_groups in groups.items():
        counts = Counter()
        for state in states:
            image, gi = state["image"], state["reference_index"]
            target = references["r67"][image][gi]
            cover = [{"group_id": group["group_id"], "crop_xyxy": group["crop_xyxy"],
                      "fully_contained": covers(target["bbox_xyxy"], group["crop_xyxy"])[0],
                      "centre_contained": covers(target["bbox_xyxy"], group["crop_xyxy"])[1]}
                     for group in image_groups[image]]
            full, centre = any(x["fully_contained"] for x in cover), any(x["centre_contained"] for x in cover)
            counts.update(fronts=1, fully_contained=full, centre_contained=centre,
                          missed_fronts=not state["detected"],
                          missed_fully_contained=not state["detected"] and full,
                          missed_centre_contained=not state["detected"] and centre)
            rows.append({"trigger": trigger, "image": image, "reference_index": gi,
                         "reference_id": f"r67/{image}/R{gi+1:03d}",
                         "stable_reference_id": stable[(image, gi)], "detected": state["detected"],
                         "known_corners": sum(p[2] == 2 for p in target["keypoints"]),
                         "bbox_xyxy": target["bbox_xyxy"], "fully_contained": full,
                         "centre_contained": centre, "crop_coverage": cover})
        flat = [g for value in image_groups.values() for g in value]
        totals[trigger] = {**dict(counts), "groups": len(flat),
            "photographs_with_groups": sum(bool(v) for v in image_groups.values()),
            "triggering_edges": sum(len(g["edges"]) for g in flat),
            "group_member_predictions": sum(len(g["prediction_indices"]) for g in flat),
            "crop_area_sum_px": sum((g["crop_xyxy"][2] - g["crop_xyxy"][0])
                                     * (g["crop_xyxy"][3] - g["crop_xyxy"][1]) for g in flat),
            "missed_fully_contained_ids": [r["reference_id"] for r in rows
                if r["trigger"] == trigger and not r["detected"] and r["fully_contained"]],
            "missed_outside_centres_ids": [r["reference_id"] for r in rows
                if r["trigger"] == trigger and not r["detected"] and not r["centre_contained"]]}
    need(digest(encoded(baseline)) == baseline_sha and digest(encoded(groups)) == group_sha,
         "Coverage measurement modified its baseline or prediction-only groups")
    summary = {"schema": "cassette-targeted-crop-coverage-r72-v1", "status": "completed",
        "protocol_sha256": protocol_sha, "coverage_contract": IMPLEMENTATION_CONTRACT,
        "input_file_sha256": crop.CONTROL_FILES, "baseline_records_sha256": baseline_sha,
        "prediction_only_groups_sha256": group_sha, "analysis_source_sha256": digest(Path(__file__).read_bytes()),
        "reference_input_sha256": reference_hashes, "baseline_measurement": measurement,
        "trigger_coverage": totals, "fresh_inference": False, "training": False,
        "labels_changed": False, "threshold_search": False,
        "interpretation": "Coverage is only whether a trigger requests an area. It does not establish recovery by a crop model."}
    payload = {"coverage-summary.json": encoded(summary), "coverage-groups.json.gz": gzip.compress(encoded(groups), mtime=0),
               "coverage-targets.json.gz": gzip.compress(encoded(rows), mtime=0), "protocol.json": (root / PROTOCOL_PATH).read_bytes()}
    payload["coverage-inventory.json"] = encoded({name: {"bytes": len(data), "sha256": digest(data)} for name, data in payload.items()})
    for name, data in payload.items():
        current.frozen(output / name, data)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = coverage(root, args.inputs, args.output)
    print(json.dumps(result["trigger_coverage"], indent=2))


if __name__ == "__main__":
    main()

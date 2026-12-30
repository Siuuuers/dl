#!/usr/bin/env python3
"""Authenticate and decompose the saved R150 return without a detector runtime.

Primary outcomes remain fixed-scored misses and total extras. Dense-box support
and maximum matching are reference-aware diagnostics, never output policies.
Photograph, reference and prediction identities are written only to --private.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import platform
import stat
import sys
import zipfile

import numpy as np

from analyze_holdout_return_r145 import compare, change_summary, score_summary
from census_detector_holdout_r144 import _geometry_reason, _head, _snapshot
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/thesis/evidence/orientation-return-r151/protocol.json"
PROTOCOL_SHA = "df3d73c6da4ae6566e524794b0ba660bff81d0503c2c8b16c2a35fbaa393b081"
RECEIPT = ROOT / "docs/thesis/evidence/orientation-training-r150/colab-result-receipt.json"
ROLES = ("reference", "candidate")
HEADS = ("one2one", "one2many")
GROUPS = ("all30", "dominant", "other29")
MISS_CLASSES = ("raw_box_geometry_absent", "confidence_gate", "primary_top300",
                "native_selection", "postclip_selection", "final_assignment")
EXTRA_CLASSES = ("invalid_geometry", "duplicate", "valid_other_zero_overlap",
                 "valid_other_positive_overlap_below_match")
IDENTITY_GROUPS = ("common_matched", "newly_matched", "lost_matched", "neither_matched")
STAGE_COUNTS = ("references_with_any_support", "maximum_reference_anchor_matching",
                "support_minus_capacity", "eligible_anchors", "graph_edges",
                "anchors_supporting_multiple_references")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def relative_file(root, relative):
    name = PurePosixPath(relative)
    need(not name.is_absolute() and ".." not in name.parts and str(name) == relative,
         "Unsafe artifact name")
    path = root / relative
    need(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
         "Artifact is absent or unsafe")
    return path


def checked(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and digest(path) == expected,
         "Artifact checksum differs: " + path.name)
    return path


def immutable(path, value):
    path = Path(path)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if str(path).endswith(".gz"):
        raw = gzip.compress(raw, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.read_bytes() == raw, "Existing different output preserved: " + path.name)
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def describe(values):
    values = sorted(float(x) for x in values if x is not None)
    need(all(math.isfinite(x) for x in values), "Nonfinite summary input")
    if not values:
        return dict.fromkeys(("count", "minimum", "mean", "median", "p95", "maximum"), None) | {"count": 0}

    def percentile(q):
        position = (len(values) - 1) * q
        lower, upper = math.floor(position), math.ceil(position)
        return values[lower] + (values[upper] - values[lower]) * (position - lower)

    return {"count": len(values), "minimum": values[0], "mean": math.fsum(values) / len(values),
            "median": percentile(.5), "p95": percentile(.95), "maximum": values[-1]}


def authenticate(args):
    protocol = read(checked(PROTOCOL, PROTOCOL_SHA))
    compact = read(RECEIPT)
    need(compact["schema"] == "orientation-training-r150-colab-result-receipt-v1"
         and compact["status"] == "complete", "Unexpected compact return receipt")
    expected = protocol["archive"]
    checked(args.archive, expected["sha256"])
    need(args.archive.stat().st_size == expected["bytes"], "Archive size differs")
    folder = args.return_dir
    inventory_path = checked(folder / "inventory.json", expected["inventory_sha256"])
    inventory = read(inventory_path)
    need(len(inventory) == expected["inventory_members"], "Inventory size differs")
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        need(len(names) == len(set(names)) == expected["members"]
             and set(names) == set(inventory) | {"inventory.json"}, "Archive member inventory differs")
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            need(not name.is_absolute() and ".." not in name.parts and not entry.is_dir()
                 and not stat.S_ISLNK(entry.external_attr >> 16), "Unsafe archive member")
            with archive.open(entry) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if entry.filename == "inventory.json":
                need(actual == expected["inventory_sha256"], "Archive inventory differs")
            else:
                descriptor = inventory[entry.filename]
                path = checked(relative_file(folder, entry.filename), descriptor["sha256"])
                need(actual == descriptor["sha256"] and entry.file_size == descriptor["bytes"]
                     and path.stat().st_size == descriptor["bytes"], "Archived/extracted artifact differs")
    sources = read(folder / "source.json")
    need(sources["source_commit"] == protocol["runtime_source_commit"], "Runtime source identity differs")
    work = folder / "work"
    bindings = protocol["bindings"]
    plan = read(checked(work / "staging.json", bindings["staging_sha256"]))
    audit = read(checked(work / "inputs/audit.json", bindings["role_manifest_sha256"]))
    source_paths = ("scripts/analyze_holdout_return_r145.py", "scripts/census_detector_holdout_r144.py",
                    "scripts/evaluate_pose.py", "scripts/pose_scoring.py", "scripts/pose_checkpoint.py",
                    "scripts/export_orientation_training_r150.py", "scripts/run_current_heads_r75.py",
                    "scripts/run_one2one_background_r94.py", "scripts/export_head_selector_r142.py")
    source_hashes = {}
    for rel in source_paths:
        need(sources["files_sha256"][rel] == plan["source_files_sha256"][rel], "Source manifests disagree")
        source_hashes[rel] = digest(checked(ROOT / rel, sources["files_sha256"][rel]))
    need(plan["role_manifest_sha256"] == bindings["role_manifest_sha256"]
         and plan["protocol_sha256"] == bindings["r150_protocol_sha256"], "Staging bindings differ")
    records = plan["heldout_records"]
    need(records == [r for r in audit["records"] if r["role"] == "heldout"]
         and len(records) == 30 and len({r["id"] for r in records}) == 30
         and sum(r["front_count"] for r in records) == 910, "C30 roles or census differ")
    gold, label_bindings = {}, []
    for record in records:
        path = checked(relative_file(args.labels_root, record["label_relative_path"]), record["label_sha256"])
        need(path.stat().st_size == record["label_bytes"] and (record["width"], record["height"]) == (1280, 720),
             "Source label dimensions or byte count differ")
        parsed = parse_pose_labels(path.read_text(), 1280, 720, record["id"])
        need(len(parsed) == record["front_count"], "Source front count differs")
        gold[record["id"]] = parsed
        label_bindings.append({"id": record["id"], "sha256": record["label_sha256"]})
    groups = Counter(sum(point[2] == 2 for point in row["keypoints"]) for rows in gold.values() for row in rows)
    need([groups[i] for i in range(3)] == [23, 115, 772] and groups[1] + 2 * groups[2] == 1659,
         "Known-corner census differs")
    historical = read(checked(work / "evaluation/results.json", bindings["evaluation_results_sha256"]))
    private = read(checked(work / "evaluation/private-results.json.gz", bindings["private_results_sha256"]))
    need(private["public"] == historical and historical["controls"] == compact["evaluation"]["controls"]
         and historical["changes"] == compact["evaluation"]["changes"], "Public/private return summaries differ")
    exports, traces = {}, {}
    for role in ROLES:
        out = work / "exports" / role
        receipt = read(checked(out / "receipt.json", compact["arms"][role]["export_receipt_sha256"]))
        need(receipt["status"] == "complete" and receipt["actual_forward_calls"] == receipt["completed_images"] == 30
             and receipt["model_state_unchanged"] and receipt["both_full_numeric_decoders_saved"]
             and receipt["optimizer_updates"] == 0 and not receipt["labels_read"], "Export receipt contract differs")
        need(receipt["training_receipt_sha256"] == compact["arms"][role]["training_receipt_sha256"]
             and receipt["model_sha256"] == compact["arms"][role]["model_sha256"], "Model/export bindings differ")
        for name, sha in receipt["output_sha256"].items():
            checked(relative_file(out, name), sha)
        exports[role] = read(out / "proposals.json.gz")
        need(exports[role]["schema"] == "r150-heldout-proposals-v1" and exports[role]["role"] == role
             and not exports[role]["reference_labels_used"]
             and set(exports[role]["images"]) == set(gold), "Saved proposal membership differs")
        for key in ("role_manifest_sha256", "source_manifest_sha256", "training_receipt_sha256", "model_sha256", "model_state_sha256"):
            need(exports[role][key] == receipt[key], "Proposal receipt binding differs")
        ordered = read(out / "traces.json")
        need([r["image_id"] for r in ordered] == [r["id"] for r in records]
             and [r["forward_number"] for r in ordered] == list(range(1, 31)), "Forward trace order differs")
        traces[role] = {r["image_id"]: r for r in ordered}
    old_rows = {r["image_id"]: r for r in private["per_image"]}
    need(len(old_rows) == len(private["per_image"]) == 30 and set(old_rows) == set(gold), "Private evaluation membership differs")
    return protocol, compact, records, gold, exports, traces, old_rows, {
        "archive_sha256": expected["sha256"], "archive_bytes": expected["bytes"],
        "verified_archive_members": expected["members"], "verified_inventory_members": len(inventory),
        "inventory_sha256": expected["inventory_sha256"], "protocol_sha256": PROTOCOL_SHA,
        "compact_receipt_sha256": digest(RECEIPT), "source_files_sha256": source_hashes,
        "source_label_count": len(label_bindings),
        "source_label_bindings_sha256": hashlib.sha256(canonical(label_bindings)).hexdigest(), **bindings}


def mapped_dense(array, head):
    """Match the branch-specific native box representation and FP32 mapping."""
    values = array[0].T.copy()
    raw_boxes = values[:, :4]
    if head == "one2many":
        boxes = np.empty_like(raw_boxes)
        half = raw_boxes[:, 2:] / np.float32(2)
        boxes[:, :2] = raw_boxes[:, :2] - half
        boxes[:, 2:] = raw_boxes[:, :2] + half
    else:
        boxes = raw_boxes.copy()
    points = values[:, 5:].reshape(-1, 2, 3).copy()
    boxes[:, [1, 3]] -= np.float32(8)
    points[:, :, 1] -= np.float32(8)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 1280)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 720)
    points[:, :, 0] = np.clip(points[:, :, 0], 0, 1280)
    points[:, :, 1] = np.clip(points[:, :, 1], 0, 720)
    valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes, values[:, 4].copy(), points, valid


def verify_mapped(boxes, scores, points, branch, frame, head):
    pairs = [(branch["native_anchor_ids"], branch["native_predictions"]),
             (branch["final_anchor_ids"], branch["predictions"])]
    if head == "one2one":
        pairs.append((frame["primary_pool_anchor_ids"], frame["primary_pool_predictions"]))
    total = 0
    for anchors, records in pairs:
        need(len(anchors) == len(records) and len(anchors) == len(set(anchors)), "Mapped row/anchor inventory differs")
        for anchor, row in zip(anchors, records):
            need(type(anchor) is int and 0 <= anchor < 19320, "Anchor index out of range")
            mapped = {"class_id": 0, "bbox_xyxy": boxes[anchor].tolist(), "confidence": float(scores[anchor]),
                      "keypoints": points[anchor].tolist()}
            need(mapped == row, "Dense-to-saved FP32 coordinate/score mapping differs")
            total += 1
    return total


def overlaps(gold, boxes, valid):
    expected = np.asarray([r["bbox_xyxy"] for r in gold], dtype=np.float64).reshape(-1, 4)
    predicted = boxes.astype(np.float64)
    left = np.maximum(expected[:, None, :2], predicted[None, :, :2])
    right = np.minimum(expected[:, None, 2:], predicted[None, :, 2:])
    lengths = np.maximum(0.0, right - left)
    intersection = lengths[:, :, 0] * lengths[:, :, 1]
    reference_area = np.prod(expected[:, 2:] - expected[:, :2], axis=1)
    prediction_area = np.prod(predicted[:, 2:] - predicted[:, :2], axis=1)
    scale = np.maximum(reference_area[:, None], prediction_area[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (intersection / scale) / (reference_area[:, None] / scale + prediction_area[None, :] / scale - intersection / scale)
    result[(intersection == 0) | ~valid[None, :]] = 0.0
    need(np.isfinite(result).all(), "Nonfinite box overlap")
    return result


def maximum_matching(edges):
    owners = {}

    def augment(reference, visited):
        for anchor in edges[reference]:
            if anchor in visited:
                continue
            visited.add(anchor)
            if anchor not in owners or augment(owners[anchor], visited):
                owners[anchor] = reference
                return True
        return False

    for reference in edges:
        augment(reference, set())
    return sorted((reference, anchor) for anchor, reference in owners.items())


def support_analysis(gold, frame, head, snapshot, boxes, scores, valid, iou):
    branch = frame[head]
    gates = {"raw_valid": valid.copy(), "object_score": valid & (scores > np.float32(.25))}
    if head == "one2one":
        pool = frame["primary_pool_anchor_ids"]
        invalid = frame["primary_pool_invalid_anchor_ids"]
        need(len(pool) + len(invalid) == len(set(pool + invalid)) == 300
             and all(valid[a] for a in pool) and all(not valid[a] for a in invalid), "Primary pool inventory differs")
        mask = np.zeros(19320, dtype=bool)
        mask[pool] = True
        gates["primary_top300"] = gates["object_score"] & mask
    for name, ids in (("native", branch["native_anchor_ids"]), ("final", branch["final_anchor_ids"])):
        mask = np.zeros(19320, dtype=bool)
        mask[ids] = True
        need(all(float(scores[a]) > .25 for a in ids), "Accepted anchor confidence differs")
        gates[name] = valid & mask
    stages, matchings, reference_counts = {}, {}, {i: {} for i in range(len(gold))}
    previous_gate, previous_capacity = None, None
    base_edges = iou >= .5
    for name, gate in gates.items():
        if previous_gate is not None:
            need(not np.any(gate & ~previous_gate), "Stage anchor masks are not nested")
        edges = {i: np.flatnonzero(base_edges[i] & gate).tolist() for i in range(len(gold))}
        matching = maximum_matching(edges)
        available = sum(bool(x) for x in edges.values())
        degree = Counter(a for values in edges.values() for a in values)
        stages[name] = {"references_with_any_support": available, "maximum_reference_anchor_matching": len(matching),
                        "support_minus_capacity": available - len(matching), "eligible_anchors": int(gate.sum()),
                        "graph_edges": sum(map(len, edges.values())),
                        "anchors_supporting_multiple_references": sum(n > 1 for n in degree.values())}
        matchings[name] = [{"gold_index": gi, "anchor": a} for gi, a in matching]
        for gi, values in edges.items():
            reference_counts[gi][name] = len(values)
        if previous_capacity is not None:
            need(previous_capacity >= len(matching), "Nested diagnostic capacity increased")
        previous_gate, previous_capacity = gate, len(matching)
    need(snapshot["score"]["tp"] <= stages["final"]["maximum_reference_anchor_matching"],
         "Official greedy matches exceed maximum final capacity")
    missed = set(snapshot["score"]["unmatched_gold_indices"])
    categories = Counter({key: 0 for key in MISS_CLASSES})
    by_known = {str(k): Counter({key: 0 for key in MISS_CLASSES}) for k in range(3)}
    references = []
    stage_reason = {"raw_valid": "raw_box_geometry_absent", "object_score": "confidence_gate",
                    "primary_top300": "primary_top300", "native": "native_selection", "final": "postclip_selection"}
    for gi, reference in enumerate(gold):
        counts = reference_counts[gi]
        adequate = np.flatnonzero(base_edges[gi] & valid)
        best_score = float(scores[adequate].max()) if len(adequate) else None
        best_anchor = int(min((int(a) for a in adequate), key=lambda a: (-float(scores[a]), a))) if len(adequate) else None
        maximum_iou = float(iou[gi, valid].max()) if valid.any() else None
        known = sum(p[2] == 2 for p in reference["keypoints"])
        reason = None
        if gi in missed:
            reason = next((stage_reason[name] for name in gates if counts[name] == 0), "final_assignment")
            categories[reason] += 1
            by_known[str(known)][reason] += 1
        references.append({"gold_index": gi, "known_corners": known, "matched": gi not in missed,
                           "miss_support_bottleneck": reason, "stage_anchor_counts": counts,
                           "maximum_raw_iou": maximum_iou, "best_adequate_raw_score": best_score,
                           "best_adequate_raw_anchor": best_anchor})
    need(sum(categories.values()) == snapshot["score"]["fn"], "Miss support categories do not partition official misses")
    return {"stages": stages, "miss_support_bottlenecks": dict(categories),
            "miss_support_bottlenecks_by_known_corners": {k: dict(v) for k, v in by_known.items()},
            "references": references, "maximum_matching_witnesses": matchings,
            "final_capacity_minus_official_tp": stages["final"]["maximum_reference_anchor_matching"] - snapshot["score"]["tp"]}


def extras_analysis(gold, branch, snapshot):
    score = snapshot["score"]
    duplicates = set(score["duplicate_prediction_indices"])
    counts = Counter({key: 0 for key in EXTRA_CLASSES})
    rows = []
    for pi in score["unmatched_prediction_indices"]:
        prediction = branch["predictions"][pi]
        invalid = _geometry_reason(prediction, 1280, 720)
        best_iou, best_gold, ratio = None, None, None
        if invalid is not None:
            category = "invalid_geometry"
        else:
            pairs = [(_box_iou(prediction["bbox_xyxy"], g["bbox_xyxy"]), i) for i, g in enumerate(gold)]
            best_iou, best_gold = min(pairs, key=lambda x: (-x[0], x[1])) if pairs else (0.0, None)
            if best_iou > 0:
                p, g = prediction["bbox_xyxy"], gold[best_gold]["bbox_xyxy"]
                ratio = ((p[2] - p[0]) * (p[3] - p[1])) / ((g[2] - g[0]) * (g[3] - g[1]))
            else:
                best_gold = None
            if pi in duplicates:
                need(best_iou >= .5, "Duplicate lacks adequate overlap")
                category = "duplicate"
            else:
                need(best_iou < .5, "Nonduplicate extra has adequate final overlap")
                category = "valid_other_zero_overlap" if best_iou == 0 else "valid_other_positive_overlap_below_match"
        counts[category] += 1
        rows.append({"prediction_index": pi, "anchor": branch["final_anchor_ids"][pi], "category": category,
                     "confidence": prediction["confidence"], "maximum_reference_iou": best_iou,
                     "best_overlapping_gold_index": best_gold, "box_area_ratio_to_best_overlapping_reference": ratio,
                     "invalid_reason": invalid})
    need(sum(counts.values()) == score["fp"] and counts["duplicate"] == score["duplicate_fp"]
         and sum(v for k, v in counts.items() if k != "duplicate") == score["other_fp"], "Extra classes do not partition official extras")
    return {"counts": dict(counts), "rows": rows}


def transitions(before, after):
    old = {r["gold_index"] for r in before if r["matched"]}
    new = {r["gold_index"] for r in after if r["matched"]}
    universe = set(range(len(before)))
    return {"common_matched": sorted(old & new), "newly_matched": sorted(new - old),
            "lost_matched": sorted(old - new), "neither_matched": sorted(universe - (old | new))}


def corner_changes(before, after):
    old, new = before["endpoints"], after["endpoints"]
    need(set(old) == set(new), "Endpoint reference universe differs")
    common, gained, lost = [], [], []
    for identity in sorted(old):
        a, b = old[identity], new[identity]
        if a["available"] and b["available"]:
            common.append({"endpoint_id": identity, "before": a["error_px"], "after": b["error_px"],
                           "delta": b["error_px"] - a["error_px"]})
        elif b["available"]:
            gained.append({"endpoint_id": identity, "error_px": b["error_px"]})
        elif a["available"]:
            lost.append({"endpoint_id": identity, "error_px": a["error_px"]})
    return {"common_available": common, "newly_available": gained, "lost_available": lost}


def summarize(rows, head):
    result = {"photographs": len(rows), "fronts": sum(row["fronts"] for row in rows), "controls": {}}
    for role in ROLES:
        items = [row["arms"][role][head] for row in rows]
        snapshots = [item["snapshot"] for item in items]
        box_stages = items[0]["box_support"]["stages"]
        support = {"stages": {name: {key: sum(item["box_support"]["stages"][name][key] for item in items)
                                     for key in STAGE_COUNTS} for name in box_stages},
                   "miss_support_bottlenecks": {key: sum(item["box_support"]["miss_support_bottlenecks"][key] for item in items)
                                                for key in MISS_CLASSES},
                   "miss_support_bottlenecks_by_known_corners": {
                       str(n): {key: sum(item["box_support"]["miss_support_bottlenecks_by_known_corners"][str(n)][key] for item in items)
                                for key in MISS_CLASSES} for n in range(3)},
                   "final_capacity_minus_official_tp": sum(item["box_support"]["final_capacity_minus_official_tp"] for item in items)}
        extras = [extra for item in items for extra in item["extras"]["rows"]]
        extra_summary = {"counts": {key: sum(item["extras"]["counts"][key] for item in items) for key in EXTRA_CLASSES},
                         "continuous_by_class": {}}
        for category in ("all", *EXTRA_CLASSES):
            selected = [e for e in extras if category == "all" or e["category"] == category]
            extra_summary["continuous_by_class"][category] = {
                key: describe(e[key] for e in selected)
                for key in ("confidence", "maximum_reference_iou", "box_area_ratio_to_best_overlapping_reference")}
        result["controls"][role] = {**score_summary(snapshots), "box_support": support, "extras": extra_summary}
    changes = [row["changes"][head] for row in rows]
    merged = change_summary(changes)
    result["changes"] = {k: v for k, v in merged.items() if k not in (
        "matched_references_with_different_owner", "matched_references_with_same_owner")}
    result["identity_transitions"] = {cohort: sum(len(row["identity_transitions"][head][cohort]) for row in rows)
                                      for cohort in IDENTITY_GROUPS}
    result["identity_transitions_by_known_corners"] = {
        str(n): {cohort: sum(sum(row["arms"]["reference"][head]["box_support"]["references"][gi]["known_corners"] == n
                                for gi in row["identity_transitions"][head][cohort]) for row in rows)
                 for cohort in IDENTITY_GROUPS} for n in range(3)}
    result["reference_support_by_transition"] = {}
    for role in ROLES:
        result["reference_support_by_transition"][role] = {}
        for cohort in IDENTITY_GROUPS:
            selected = [row["arms"][role][head]["box_support"]["references"][gi]
                        for row in rows for gi in row["identity_transitions"][head][cohort]]
            stage_names = result["controls"][role]["box_support"]["stages"]
            result["reference_support_by_transition"][role][cohort] = {
                "references": len(selected), "maximum_raw_iou": describe(r["maximum_raw_iou"] for r in selected),
                "best_adequate_raw_score": describe(r["best_adequate_raw_score"] for r in selected),
                "without_adequate_raw_box": sum(r["best_adequate_raw_score"] is None for r in selected),
                "with_any_support_by_stage": {stage: sum(r["stage_anchor_counts"][stage] > 0 for r in selected) for stage in stage_names}}
    common = [e for row in rows for e in row["corner_changes"][head]["common_available"]]
    gained = [e for row in rows for e in row["corner_changes"][head]["newly_available"]]
    lost = [e for row in rows for e in row["corner_changes"][head]["lost_available"]]
    result["endpoint_cohorts"] = {"common_available": {
        "count": len(common), "improved": sum(e["delta"] < 0 for e in common),
        "unchanged": sum(e["delta"] == 0 for e in common), "worsened": sum(e["delta"] > 0 for e in common),
        "before_error_px": describe(e["before"] for e in common), "after_error_px": describe(e["after"] for e in common),
        "delta_error_px": describe(e["delta"] for e in common)},
        "newly_available_error_px": describe(e["error_px"] for e in gained),
        "lost_available_error_px": describe(e["error_px"] for e in lost)}
    statuses = Counter({name: 0 for name in ("joint_improvement", "joint_deterioration", "tradeoff", "unchanged")})
    deltas = []
    for row in rows:
        a, b = (row["arms"][role][head]["snapshot"]["score"] for role in ROLES)
        fn, fp = b["fn"] - a["fn"], b["fp"] - a["fp"]
        status = ("unchanged" if fn == fp == 0 else "joint_improvement" if fn <= 0 and fp <= 0
                  else "joint_deterioration" if fn >= 0 and fp >= 0 else "tradeoff")
        statuses[status] += 1
        deltas.append((fn, fp))
    result["photograph_count_changes"] = {"categories": dict(statuses),
        "both_counts_strictly_better": sum(a < 0 and b < 0 for a, b in deltas),
        "both_counts_strictly_worse": sum(a > 0 and b > 0 for a, b in deltas),
        "delta_misses": describe(a for a, _ in deltas), "delta_total_extras": describe(b for _, b in deltas),
        "definitions": "Joint improvement/deterioration means neither count worsens/improves and at least one changes strictly; tradeoff means opposite nonzero signs."}
    return result


def run(args):
    protocol, compact, records, gold, exports, traces, old_rows, authentication = authenticate(args)
    rows, verified_rows, arrays_checked, iou_checks = [], 0, 0, 0
    dominant_sha = protocol["evaluation"]["dominant_image_sha256"]
    for number, record in enumerate(records, 1):
        identity = record["id"]
        references = gold[identity]
        subgroup = "dominant" if record["image_sha256"] == dominant_sha else "other29"
        row = {"image_id": identity, "subgroup": subgroup, "fronts": len(references), "arms": {},
               "changes": {}, "identity_transitions": {}, "corner_changes": {}}
        need(old_rows[identity]["subgroup"] == subgroup, "Predeclared subgroup differs")
        for role in ROLES:
            frame = exports[role]["images"][identity]
            row["arms"][role] = {}
            dense_path = args.return_dir / "work/exports" / role / ("full-decoder-" + identity + ".npz")
            with np.load(dense_path, allow_pickle=False) as arrays:
                need(set(arrays.files) == set(HEADS), "Dense branch inventory differs")
                for head in HEADS:
                    array = arrays[head]
                    trace = traces[role][identity]["heads"][head]
                    need(array.shape == (1, 11, 19320) and array.dtype == np.float32 and np.isfinite(array).all()
                         and hashlib.sha256(array.tobytes()).hexdigest() == trace["decoded_sha256"], "Numeric decoder differs from original forward")
                    arrays_checked += 1
                    predictions, owners = _head(frame, head, 1280, 720)
                    snapshot = _snapshot(identity, references, predictions, [role + "/" + x for x in owners], 1280, 720)
                    # The scorer's invalid-prediction reason map uses integer
                    # indices, which JSON necessarily serializes as string keys.
                    need(canonical(snapshot) == canonical(old_rows[identity]["snapshots"][role][head]),
                         "Exact saved-score/identity/endpoint replay differs")
                    boxes, scores, points, valid = mapped_dense(array, head)
                    verified_rows += verify_mapped(boxes, scores, points, frame[head], frame, head)
                    iou = overlaps(references, boxes, valid)
                    valid_native = [a for a in frame[head]["native_anchor_ids"] if valid[a]]
                    scalar = np.asarray([[_box_iou(boxes[a].tolist(), g["bbox_xyxy"]) for a in valid_native] for g in references])
                    if scalar.size:
                        actual = iou[:, valid_native]
                        need(np.array_equal(actual >= .5, scalar >= .5) and np.max(np.abs(actual - scalar)) < 1e-14,
                             "Vector overlap differs from scorer or crosses match boundary")
                        iou_checks += int(scalar.size)
                    support = support_analysis(references, frame, head, snapshot, boxes, scores, valid, iou)
                    extras = extras_analysis(references, frame[head], snapshot)
                    row["arms"][role][head] = {"snapshot": snapshot, "box_support": support, "extras": extras}
        for head in HEADS:
            before, after = (row["arms"][role][head] for role in ROLES)
            change = compare(before["snapshot"], after["snapshot"])
            public_change = {k: v for k, v in change.items() if k not in ("reassignments", "same_owner_references")}
            need(public_change == old_rows[identity]["changes"][head], "Saved identity/error transitions differ")
            row["changes"][head] = change
            row["identity_transitions"][head] = transitions(before["box_support"]["references"], after["box_support"]["references"])
            row["corner_changes"][head] = corner_changes(before["snapshot"], after["snapshot"])
        rows.append(row)
        print(json.dumps({"completed_photographs": number, "requested_photographs": 30}), flush=True)
    need(arrays_checked == 120 and sum(r["subgroup"] == "dominant" for r in rows) == 1, "Dense or subgroup census differs")
    summaries = {group: {head: summarize([r for r in rows if group == "all30" or r["subgroup"] == group], head)
                         for head in HEADS} for group in GROUPS}
    for head in HEADS:
        all_rows = summaries["all30"][head]
        need(all_rows["changes"] == compact["evaluation"]["changes"][head], "Aggregate transitions differ")
        for role in ROLES:
            control = all_rows["controls"][role]
            need({k: control[k] for k in ("metrics", "complete_corner_pairs", "known_corner_groups")}
                 == compact["evaluation"]["controls"][role][head], "Aggregate score replay differs")
            for group in ("dominant", "other29"):
                metric = summaries[group][head]["controls"][role]["metrics"]
                expected = compact["subgroups"][group]["counts"][role][head]
                need((metric["gold_count"], metric["fn"], metric["fp"])
                     == (expected["fronts"], expected["misses"], expected["total_extras"]), "Subgroup score replay differs")
    need(not any(name in sys.modules for name in ("torch", "ultralytics", "cv2", "PIL")), "Unexpected model/image runtime import")
    public = {"schema": "orientation-return-r151-results-v1", "status": "complete", "date": protocol["date"],
        "authentication": authentication, "source_sha256": {str(Path(__file__).relative_to(ROOT)): digest(__file__)},
        "execution": {"new_detector_forwards": 0, "training_updates": 0, "checkpoint_loads": 0, "images_decoded": 0,
                      "dense_arrays_authenticated": arrays_checked, "mapped_rows_exactly_verified": verified_rows,
                      "retained_scalar_iou_cross_checks": iou_checks, "photo_arm_head_snapshots_exactly_replayed": 120,
                      "threshold_search": False, "runtime": {"python": platform.python_version(), "numpy": np.__version__}},
        "interpretation": {"primary": "Fixed-scored primary misses and total extras remain the primary outcomes.",
            "scope": protocol["scope"], "box_capacity": "Reference-aware support and maximum matching are diagnostics, not deployable or guaranteed recovery outputs.",
            "extras": protocol["extras"]["semantic_limit"], "corner_bins": protocol["corners"]["five_pixels"],
            "independence": protocol["summary_statistics"]["no_independence_claim"],
            "prediction_identity": "Only reference identities are joined across models; anchor identifiers are local to each model/head/image."},
        "groups": summaries}
    private = {"schema": "orientation-return-r151-private-v1", "protocol_sha256": PROTOCOL_SHA,
               "public": public, "per_image": rows}
    need(not args.private.resolve().is_relative_to(ROOT.resolve()), "Private identity ledger must stay outside Git")
    immutable(args.private, private)
    public["private_ledger_sha256"] = digest(args.private)
    immutable(args.public, public)
    print(json.dumps({"status": "complete", "public_sha256": digest(args.public), "private_sha256": digest(args.private)}), flush=True)
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--return-dir", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--public", type=Path, default=ROOT / "docs/thesis/evidence/orientation-return-r151/results.json")
    parser.add_argument("--private", type=Path, required=True)
    args = parser.parse_args()
    for name in ("archive", "return_dir", "labels_root", "public", "private"):
        setattr(args, name, getattr(args, name).resolve())
    run(args)


if __name__ == "__main__":
    main()

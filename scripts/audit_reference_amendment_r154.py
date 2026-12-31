#!/usr/bin/env python3
"""Independently audit the frozen R154 saved-output reference amendment.

This module imports no repository analyzer, matcher, label parser or scoring
helper. It reconstructs ownership and endpoint arithmetic from authenticated
accepted outputs, preserving their supplied order. It never runs a detector,
loads a checkpoint, decodes a photograph, fits a model or searches thresholds.
Only aggregate checks and content bindings are public. Detailed snapshots and
attempt records must remain outside the repository.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path, PurePosixPath
import platform
import stat
import sys
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ROLES = ("reference", "candidate")
HEADS = ("one2one", "one2many")
GROUPS = ("all30", "dominant", "other29")
COUNT_FIELDS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp",
                "other_fp", "visible_endpoints", "returned_endpoints", "missing_endpoints")
PAIR_FIELDS = ("available", "within5", "within10")
PROHIBITED_IMPORTS = ("torch", "ultralytics", "cv2", "PIL", "pose_scoring",
                      "evaluate_pose", "census_detector_holdout_r144",
                      "analyze_reference_amendment_r154", "analyze_orientation_return_r151")
SOURCE_BINDINGS = (
    "docs/annotation-definition.md",
    "docs/thesis/evidence/orientation-return-r151/protocol.json",
    "docs/thesis/evidence/orientation-return-r151/results.json",
    "docs/thesis/evidence/orientation-training-r150/colab-result-receipt.json",
    "scripts/analyze_orientation_return_r151.py", "scripts/analyze_holdout_return_r145.py",
    "scripts/census_detector_holdout_r144.py", "scripts/evaluate_pose.py",
    "scripts/pose_scoring.py", "scripts/pose_checkpoint.py",
)


class AuditFailure(ValueError):
    """A failed check with a deliberately non-identifying public message."""


class Checks:
    def __init__(self):
        self.counts = Counter()
        self.stage = "initialization"

    def require(self, condition, category, message):
        self.counts[category] += 1
        if not condition:
            raise AuditFailure(f"{category}: {message}")

    def equal(self, actual, expected, category, message):
        # JSON normalizes integer map keys and the ordinary tuple/list boundary.
        self.require(canonical(actual) == canonical(expected), category, message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def bytes_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def safe_relative(root, name, checks):
    relative = PurePosixPath(name)
    checks.require(isinstance(name, str) and name and not relative.is_absolute()
                   and ".." not in relative.parts and "\\" not in name
                   and str(relative) == name, "input_paths", "Unsafe relative artifact path")
    path = Path(root) / name
    checks.require(path.is_file() and not path.is_symlink()
                   and path.resolve().is_relative_to(Path(root).resolve()),
                   "input_paths", "Artifact is missing or escapes its declared root")
    return path


def checked_file(path, expected, checks, size=None):
    path = Path(path)
    checks.require(path.is_file() and not path.is_symlink(), "input_hashes", "Expected ordinary input file")
    checks.require(file_sha(path) == expected, "input_hashes", "Input SHA256 mismatch")
    if size is not None:
        checks.require(path.stat().st_size == size, "input_hashes", "Input byte length mismatch")
    return path


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def parse_reference(raw, width, height):
    """Parse the fixed eleven-column reference representation independently."""
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise AuditFailure("labels: Invalid image dimensions")
    result = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            values = tuple(float(item) for item in line.split())
        except ValueError as exc:
            raise AuditFailure("labels: Non-numeric field") from exc
        if len(values) != 11 or not all(math.isfinite(value) for value in values):
            raise AuditFailure("labels: Invalid reference field count or numeric range")
        if values[0] != 0 or values[7] not in (0, 2) or values[10] not in (0, 2):
            raise AuditFailure("labels: Invalid class or endpoint visibility")
        if any(not 0 <= values[i] <= 1 for i in (1, 2, 3, 4, 5, 6, 8, 9)):
            raise AuditFailure("labels: Normalized value outside unit interval")
        if min(values[3:5]) <= 0:
            raise AuditFailure("labels: Nonpositive box dimensions")
        for start in (5, 8):
            if values[start + 2] == 0 and values[start:start + 2] != (0, 0):
                raise AuditFailure("labels: Unknown endpoint is not exactly zero")
        if values[7] == values[10] == 2 and values[5] > values[8]:
            raise AuditFailure("labels: Known point slots violate image-X ordering")
        center = values[1:3]
        half_span = (values[3] / 2, values[4] / 2)
        box = [(center[0] - half_span[0]) * width,
               (center[1] - half_span[1]) * height,
               (center[0] + half_span[0]) * width,
               (center[1] + half_span[1]) * height]
        points = [[values[start] * width, values[start + 1] * height, int(values[start + 2])]
                  for start in (5, 8)]
        result.append({"class_id": 0, "bbox_xyxy": box, "keypoints": points})
    return result


def invalid_geometry(prediction, width, height):
    box = prediction.get("bbox_xyxy")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return "malformed_box"
    if not all(finite_number(value) for value in box):
        return "nonfinite_or_nonnumeric_box"
    if box[2] <= box[0] or box[3] <= box[1]:
        return "nonpositive_box_area"
    if not math.isfinite((box[2] - box[0]) * (box[3] - box[1])):
        return "nonfinite_box_area"
    if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
        return "outside_original_image"
    return None


def rectangle_iou(left, right):
    """Use the contract's area scaling without importing its implementation."""
    widths = [min(left[axis + 2], right[axis + 2]) - max(left[axis], right[axis])
              for axis in (0, 1)]
    if min(widths) <= 0:
        return 0.0
    intersection = widths[0] * widths[1]
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (left, right)]
    scale = max(areas)
    return (intersection / scale) / (areas[0] / scale + areas[1] / scale - intersection / scale)


def quantile(values, probability):
    if not values:
        return None
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def metric_record(fronts, predictions, true_positives, duplicates, visible, errors):
    extras = predictions - true_positives
    returned = len(errors)
    return {"gold_count": fronts, "prediction_count": predictions, "tp": true_positives,
            "fn": fronts - true_positives, "fp": extras, "duplicate_fp": duplicates,
            "other_fp": extras - duplicates, "visible_endpoints": visible,
            "returned_endpoints": returned, "missing_endpoints": visible - returned,
            "endpoint_coverage": returned / visible if visible else None,
            "conditional_median_error_px": quantile(errors, .50),
            "conditional_p95_error_px": quantile(errors, .95),
            "endpoint_errors_px": list(errors)}


def point_error(point, reference_point, width, height):
    if (point is None or point[2] < .5 or not all(finite_number(value) for value in point[:2])
            or not (0 <= point[0] < width and 0 <= point[1] < height)):
        return None
    distance = math.hypot(point[0] - reference_point[0], point[1] - reference_point[1])
    if not math.isfinite(distance):
        raise AuditFailure("endpoint_scoring: Nonfinite endpoint distance")
    return distance


def reconstruct_snapshot(image, references, predictions, identities, width, height):
    """Independent greedy assignment, invalid-extra handling, and point ledger."""
    if len(identities) != len(predictions) or len(set(identities)) != len(identities):
        raise AuditFailure("matching: Output identity inventory mismatch")
    invalid = {index: reason for index, prediction in enumerate(predictions)
               if (reason := invalid_geometry(prediction, width, height)) is not None}
    eligible = [index for index in range(len(predictions)) if index not in invalid]
    overlap = {index: [rectangle_iou(predictions[index]["bbox_xyxy"], reference["bbox_xyxy"])
                       for reference in references] for index in eligible}
    free = [True] * len(references)
    matches = []
    for index in sorted(eligible, key=lambda i: (-predictions[i]["confidence"], i)):
        ranked = sorted(((-overlap[index][j], j) for j, reference in enumerate(references)
                         if free[j] and reference["class_id"] == predictions[index]["class_id"]
                         and overlap[index][j] >= .5))
        if ranked:
            negative_iou, chosen = ranked[0]
            free[chosen] = False
            matches.append({"gold_index": chosen, "prediction_index": index, "iou": -negative_iou})
    used_predictions = {pair["prediction_index"] for pair in matches}
    matched_gold = {pair["gold_index"] for pair in matches}
    extras = [index for index in range(len(predictions)) if index not in used_predictions]
    duplicates = [index for index in eligible if index not in used_predictions and any(
        predictions[index]["class_id"] == references[j]["class_id"] and overlap[index][j] >= .5
        for j in matched_gold)]
    duplicate_set = set(duplicates)
    errors = []
    # This loop preserves the scorer's match order and then original point slot.
    for pair in matches:
        for slot, reference_point in enumerate(references[pair["gold_index"]]["keypoints"]):
            if reference_point[2] == 2:
                distance = point_error(predictions[pair["prediction_index"]]["keypoints"][slot],
                                       reference_point, width, height)
                if distance is not None:
                    errors.append(distance)
    known = sum(point[2] == 2 for reference in references for point in reference["keypoints"])
    score = metric_record(len(references), len(predictions), len(matches), len(duplicates), known, errors)
    score.update(matches=matches, unmatched_gold_indices=[i for i, available in enumerate(free) if available],
                 unmatched_prediction_indices=extras, duplicate_prediction_indices=duplicates,
                 other_fp_prediction_indices=[index for index in extras if index not in duplicate_set],
                 invalid_prediction_reasons=invalid)
    assignment = {pair["gold_index"]: pair["prediction_index"] for pair in matches}
    owners, endpoints, pairs = {}, {}, {}
    groups = {str(n): {"fronts": 0, "matched": 0, "missed": 0} for n in range(3)}
    for index, reference in enumerate(references):
        reference_id = f"{image}/R{index + 1:03}"
        owner = assignment.get(index)
        if owner is not None:
            owners[reference_id] = identities[owner]
        visible = sum(point[2] == 2 for point in reference["keypoints"])
        groups[str(visible)]["fronts"] += 1
        groups[str(visible)]["matched" if owner is not None else "missed"] += 1
        local_errors = []
        for slot, reference_point in enumerate(reference["keypoints"]):
            if reference_point[2] != 2:
                continue
            point = predictions[owner]["keypoints"][slot] if owner is not None else None
            error = point_error(point, reference_point, width, height)
            endpoints[f"{reference_id}/K{slot}"] = {"available": error is not None, "error_px": error}
            if error is not None:
                local_errors.append(error)
        if visible == 2:
            complete = len(local_errors) == 2
            pairs[reference_id] = {"available": complete,
                                   "within5": complete and max(local_errors) <= 5,
                                   "within10": complete and max(local_errors) <= 10}
    return {"score": score, "owners": owners, "endpoints": endpoints, "pairs": pairs,
            "known_corner_groups": groups}


def accepted_outputs(frame, role, head, width, height, checks):
    block = frame[head]
    predictions, anchors = block["predictions"], block["final_anchor_ids"]
    checks.require(isinstance(predictions, list) and isinstance(anchors, list)
                   and len(predictions) == len(anchors) <= 300
                   and all(type(anchor) is int and anchor >= 0 for anchor in anchors)
                   and len(set(anchors)) == len(anchors), "accepted_outputs", "Accepted output inventory differs")
    for prediction in predictions:
        points = prediction.get("keypoints")
        checks.require(type(prediction.get("class_id")) is int and prediction["class_id"] == 0
                       and finite_number(prediction.get("confidence")) and .25 < prediction["confidence"] <= 1,
                       "accepted_outputs", "Accepted class or score differs")
        checks.require(isinstance(points, list) and len(points) == 2
                       and all(isinstance(point, list) and len(point) == 3 for point in points),
                       "accepted_outputs", "Accepted endpoint inventory differs")
        checks.require(all(finite_number(point[2]) and 0 <= point[2] <= 1 for point in points)
                       and all(value is None or finite_number(value) for point in points for value in point[:2]),
                       "accepted_outputs", "Accepted endpoint numeric range differs")
    valid = [prediction for prediction in predictions if invalid_geometry(prediction, width, height) is None]
    checks.require(all(rectangle_iou(a["bbox_xyxy"], b["bbox_xyxy"]) <= .5
                       for offset, a in enumerate(valid) for b in valid[offset + 1:]),
                   "accepted_outputs", "Postclip suppression boundary differs")
    return predictions, [f"{role}/{head}/A{anchor}" for anchor in anchors]


def pooled_summary(snapshots):
    totals = Counter()
    errors = []
    for snapshot in snapshots:
        totals.update({key: snapshot["score"][key] for key in COUNT_FIELDS})
        errors.extend(snapshot["score"]["endpoint_errors_px"])
    metrics = metric_record(totals["gold_count"], totals["prediction_count"], totals["tp"],
                            totals["duplicate_fp"], totals["visible_endpoints"], errors)
    metrics.pop("endpoint_errors_px")
    metrics["image_count"] = len(snapshots)
    return {"metrics": metrics,
            "complete_corner_pairs": {"eligible": sum(len(s["pairs"]) for s in snapshots),
                **{key: sum(pair[key] for s in snapshots for pair in s["pairs"].values()) for key in PAIR_FIELDS}},
            "known_corner_groups": {str(n): {key: sum(s["known_corner_groups"][str(n)][key] for s in snapshots)
                for key in ("fronts", "matched", "missed")} for n in range(3)}}


def snapshot_changes(before, after):
    old_owners, new_owners = before["owners"], after["owners"]
    old_refs, new_refs = set(old_owners), set(new_owners)
    common_refs = old_refs & new_refs
    old_points = {key for key, value in before["endpoints"].items() if value["available"]}
    new_points = {key for key, value in after["endpoints"].items() if value["available"]}
    common = sorted(old_points & new_points)
    changed = [key for key in common if before["endpoints"][key]["error_px"] != after["endpoints"][key]["error_px"]]
    return {"newly_matched_references": len(new_refs - old_refs),
            "lost_matched_references": len(old_refs - new_refs),
            "matched_references_with_different_owner": sum(old_owners[key] != new_owners[key] for key in common_refs),
            "matched_references_with_same_owner": sum(old_owners[key] == new_owners[key] for key in common_refs),
            "available_endpoints_gained": len(new_points - old_points),
            "available_endpoints_lost": len(old_points - new_points),
            "common_endpoint_errors_changed": len(changed),
            "common_endpoint_errors_improved": sum(after["endpoints"][key]["error_px"] < before["endpoints"][key]["error_px"] for key in changed),
            "common_endpoint_errors_worsened": sum(after["endpoints"][key]["error_px"] > before["endpoints"][key]["error_px"] for key in changed),
            "pair_changes": {metric: {
                "gained": sum(not pair[metric] and after["pairs"][key][metric] for key, pair in before["pairs"].items()),
                "lost": sum(pair[metric] and not after["pairs"][key][metric] for key, pair in before["pairs"].items())}
                for metric in PAIR_FIELDS}}


def sum_changes(values, across_arms=False):
    names = ("newly_matched_references", "lost_matched_references", "matched_references_with_different_owner",
             "matched_references_with_same_owner", "available_endpoints_gained", "available_endpoints_lost",
             "common_endpoint_errors_changed", "common_endpoint_errors_improved", "common_endpoint_errors_worsened")
    result = {name: sum(value[name] for value in values) for name in names}
    if across_arms:
        del result["matched_references_with_different_owner"]
        del result["matched_references_with_same_owner"]
    result["pair_changes"] = {key: {direction: sum(value["pair_changes"][key][direction] for value in values)
        for direction in ("gained", "lost")} for key in PAIR_FIELDS}
    return result


def distribution(values):
    values = sorted(float(value) for value in values)
    if not values:
        return {"count": 0, **dict.fromkeys(("minimum", "mean", "median", "p95", "maximum"))}
    return {"count": len(values), "minimum": values[0], "mean": math.fsum(values) / len(values),
            "median": quantile(values, .5), "p95": quantile(values, .95), "maximum": values[-1]}


def endpoint_cohorts(pairs):
    common_before, common_after, gained, lost = [], [], [], []
    for before, after in pairs:
        if set(before["endpoints"]) != set(after["endpoints"]):
            raise AuditFailure("endpoint_cohorts: Reference endpoint universe changed between arms")
        for key in sorted(before["endpoints"]):
            old, new = before["endpoints"][key], after["endpoints"][key]
            if old["available"] and new["available"]:
                common_before.append(old["error_px"])
                common_after.append(new["error_px"])
            elif new["available"]:
                gained.append(new["error_px"])
            elif old["available"]:
                lost.append(old["error_px"])
    changes = [after - before for before, after in zip(common_before, common_after)]
    return {"common_available": {"count": len(changes), "improved": sum(delta < 0 for delta in changes),
            "unchanged": sum(delta == 0 for delta in changes), "worsened": sum(delta > 0 for delta in changes),
            "before_error_px": distribution(common_before), "after_error_px": distribution(common_after),
            "delta_error_px": distribution(changes)}, "newly_available_error_px": distribution(gained),
            "lost_available_error_px": distribution(lost)}


def summarize_version(rows):
    summary = {}
    for group in GROUPS:
        chosen = [row for row in rows if group == "all30" or row["subgroup"] == group]
        summary[group] = {}
        for head in HEADS:
            controls = {role: pooled_summary([row["snapshots"][role][head] for row in chosen]) for role in ROLES}
            pairs = [(row["snapshots"]["reference"][head], row["snapshots"]["candidate"][head]) for row in chosen]
            transitions = Counter()
            for row, (before, after) in zip(chosen, pairs):
                old, new = set(before["owners"]), set(after["owners"])
                transitions.update(common_matched=len(old & new), newly_matched=len(new - old),
                                   lost_matched=len(old - new), neither_matched=row["fronts"] - len(old | new))
            old, new = controls["reference"]["metrics"], controls["candidate"]["metrics"]
            misses, extras = new["fn"] - old["fn"], new["fp"] - old["fp"]
            summary[group][head] = {"photographs": len(chosen), "fronts": sum(row["fronts"] for row in chosen),
                "controls": controls, "changes": sum_changes([snapshot_changes(*pair) for pair in pairs], across_arms=True),
                "identity_transitions": dict(transitions),
                "candidate_minus_reference": {"misses": misses, "total_extras": extras},
                "joint_improvement": misses <= 0 and extras <= 0 and (misses < 0 or extras < 0),
                "endpoint_cohorts": endpoint_cohorts(pairs)}
    return summary


def summarize_amendment(old_rows, new_rows):
    details = []
    for old, new in zip(old_rows, new_rows):
        if old["image_id"] != new["image_id"]:
            raise AuditFailure("amendment_effect: Photograph order changed")
        original_refs = {f"{old['image_id']}/R{i + 1:03}" for i in range(old["fronts"])}
        entry = {"subgroup": old["subgroup"], "arms": {}}
        for role in ROLES:
            entry["arms"][role] = {}
            for head in HEADS:
                before, after = old["snapshots"][role][head], new["snapshots"][role][head]
                gained, lost = set(after["owners"]) - set(before["owners"]), set(before["owners"]) - set(after["owners"])
                if not set(before["endpoints"]) <= set(after["endpoints"]) or not set(before["pairs"]) <= set(after["pairs"]):
                    raise AuditFailure("amendment_effect: Original point or pair identity disappeared")
                entry["arms"][role][head] = {"change": snapshot_changes(before, after),
                    "delta": {key: after["score"][key] - before["score"][key] for key in COUNT_FIELDS},
                    "newly_matched_existing_references": len(gained & original_refs),
                    "lost_matched_existing_references": len(lost & original_refs),
                    "matched_appended_references": len(set(after["owners"]) - original_refs),
                    "previous_endpoint_records": len(before["endpoints"]),
                    "previous_endpoint_records_unchanged": sum(value == after["endpoints"][key] for key, value in before["endpoints"].items()),
                    "previous_pair_records": len(before["pairs"]),
                    "previous_pair_records_unchanged": sum(value == after["pairs"][key] for key, value in before["pairs"].items())}
        details.append(entry)
    output = {}
    count_names = ("newly_matched_existing_references", "lost_matched_existing_references", "matched_appended_references",
                   "previous_endpoint_records", "previous_endpoint_records_unchanged", "previous_pair_records", "previous_pair_records_unchanged")
    for group in GROUPS:
        chosen = [row for row in details if group == "all30" or row["subgroup"] == group]
        output[group] = {}
        for head in HEADS:
            output[group][head] = {}
            for role in ROLES:
                values = [row["arms"][role][head] for row in chosen]
                counts = {key: sum(value[key] for value in values) for key in count_names}
                output[group][head][role] = {"delta": {key: sum(value["delta"][key] for value in values) for key in COUNT_FIELDS},
                    "ownership_and_endpoint_changes": sum_changes([value["change"] for value in values]), **counts,
                    "all_previous_endpoint_records_unchanged": counts["previous_endpoint_records"] == counts["previous_endpoint_records_unchanged"],
                    "all_previous_pair_records_unchanged": counts["previous_pair_records"] == counts["previous_pair_records_unchanged"]}
    return output


def sensitivity_projection(summary):
    return {group: {head: {
        "controls": {role: {key: value["controls"][role]["metrics"][key] for key in COUNT_FIELDS} for role in ROLES},
        **{key: value[key] for key in ("changes", "identity_transitions", "candidate_minus_reference", "joint_improvement", "endpoint_cohorts")}}
        for head, value in heads.items()} for group, heads in summary.items()}


def validate_protocol(protocol, checks):
    checks.require(protocol["schema"] == "reference-amendment-r154-protocol-v1"
                   and protocol["status"] == "frozen-before-amended-replay",
                   "protocol", "Protocol is not the frozen R154 contract")
    evaluation = protocol["evaluation"]
    checks.require(evaluation["photographs"] == 30 and evaluation["roles"] == list(ROLES)
                   and evaluation["heads"] == list(HEADS) and evaluation["subgroups"] == list(GROUPS)
                   and evaluation["confidence_cutoff"] == .25 and evaluation["match_iou"] == .5
                   and evaluation["keypoint_confidence_cutoff"] == .5,
                   "protocol", "Fixed cohort or scoring rules differ")
    versions = protocol["reference_versions"]
    checks.require(set(versions) == {"historical", "amended"}
                   and versions["historical"]["name"] != versions["amended"]["name"]
                   and versions["historical"]["fronts"] == 910 and versions["amended"]["fronts"] == 911
                   and versions["historical"]["known_endpoints"] == versions["amended"]["known_endpoints"] == 1659,
                   "protocol", "Reference version names or denominators differ")
    amendment = protocol["amendment"]
    checks.require(amendment["operation"] == "append_one_front" and amendment["affected_photographs"] == 1
                   and amendment["affected_original_fronts"] == 8 and amendment["added_known_endpoints"] == 0
                   and amendment["existing_rows_preserved_byte_for_byte"] is True,
                   "protocol", "Frozen append scope differs")
    sensitivity = protocol["box_sensitivity"]
    checks.require(sensitivity["enabled"] is True and sensitivity["design"] == "full_cartesian_nonclipped_bounds"
                   and sensitivity["edge_offsets_px"] == [-2, 0, 2]
                   and sensitivity["clipped_bounds_fixed"] is True and sensitivity["point_slots_fixed"] is True
                   and sensitivity["all_variants_reported"] is True and sensitivity["expected_variant_count"] == 28
                   and sensitivity["additional_frozen_boxes"] == 1,
                   "protocol", "Frozen sensitivity design differs")
    checks.require(set(SOURCE_BINDINGS) <= set(protocol["inputs"]["source_files_sha256"]),
                   "protocol", "Historical source bindings are missing")
    execution = protocol["execution"]
    checks.require(all(execution[key] == 0 for key in ("new_detector_forwards", "training_updates", "checkpoint_loads", "image_decodes"))
                   and execution["threshold_search"] is False and protocol["score_frontier"]["enabled"] is False,
                   "protocol", "Reference-only execution scope differs")


def authenticate_inputs(args, protocol, checks):
    """Authenticate source material separately; execute no repository code."""
    checks.stage = "input_authentication"
    for relative, expected in protocol["inputs"]["source_files_sha256"].items():
        checked_file(safe_relative(ROOT, relative, checks), expected, checks)
    checked_file(ROOT / "scripts/analyze_reference_amendment_r154.py", protocol["inputs"]["analyzer_sha256"], checks)
    delta = read_json(checked_file(args.annotation_delta, protocol["inputs"]["annotation_delta_sha256"], checks))
    checks.require(delta["schema"] == "reference-amendment-r154-delta-v1"
                   and delta["status"] == "frozen-before-amended-scoring", "delta", "Private amendment is not frozen")
    checks.require(delta["user_adjudication_sha256"] == protocol["inputs"]["user_adjudication_sha256"],
                   "delta", "User adjudication binding differs")
    checked_file(args.annotation_delta.with_name("user-adjudication.json"), delta["user_adjudication_sha256"], checks)
    prior_protocol = read_json(ROOT / "docs/thesis/evidence/orientation-return-r151/protocol.json")
    compact = read_json(ROOT / "docs/thesis/evidence/orientation-training-r150/colab-result-receipt.json")
    checks.require(compact["schema"] == "orientation-training-r150-colab-result-receipt-v1"
                   and compact["status"] == "complete", "return_bindings", "Historical receipt is incomplete")
    archive_expected = prior_protocol["archive"]
    checks.require(archive_expected["sha256"] == protocol["inputs"]["archive_sha256"],
                   "return_bindings", "Archive differs between protocols")
    checked_file(args.archive, archive_expected["sha256"], checks, archive_expected["bytes"])
    inventory = read_json(checked_file(args.return_dir / "inventory.json", archive_expected["inventory_sha256"], checks))
    checks.require(len(inventory) == archive_expected["inventory_members"], "archive", "Inventory count differs")
    with zipfile.ZipFile(args.archive) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        checks.require(len(names) == len(set(names)) == archive_expected["members"]
                       and set(names) == set(inventory) | {"inventory.json"}, "archive", "Archive member inventory differs")
        for entry in entries:
            member = PurePosixPath(entry.filename)
            checks.require(not member.is_absolute() and ".." not in member.parts and "\\" not in entry.filename
                           and not entry.is_dir() and not stat.S_ISLNK(entry.external_attr >> 16),
                           "archive", "Unsafe archive entry")
            expected = archive_expected["inventory_sha256"] if entry.filename == "inventory.json" else inventory[entry.filename]["sha256"]
            with archive.open(entry) as stream:
                checks.require(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                               "archive", "Archived member SHA256 differs")
            extracted = safe_relative(args.return_dir, entry.filename, checks)
            checked_file(extracted, expected, checks, entry.file_size)
            if entry.filename != "inventory.json":
                checks.require(entry.file_size == inventory[entry.filename]["bytes"], "archive", "Member size binding differs")
    bindings = prior_protocol["bindings"]
    work = args.return_dir / "work"
    sources = read_json(args.return_dir / "source.json")
    plan = read_json(checked_file(work / "staging.json", bindings["staging_sha256"], checks))
    role_manifest = read_json(checked_file(work / "inputs/audit.json", bindings["role_manifest_sha256"], checks))
    checks.require(sources["source_commit"] == prior_protocol["runtime_source_commit"]
                   and sources["files_sha256"] == plan["source_files_sha256"],
                   "return_bindings", "Runtime source manifests disagree")
    checks.require(plan["role_manifest_sha256"] == bindings["role_manifest_sha256"]
                   and plan["protocol_sha256"] == bindings["r150_protocol_sha256"],
                   "return_bindings", "Historical staging bindings differ")
    for name in ("scripts/analyze_holdout_return_r145.py", "scripts/census_detector_holdout_r144.py",
                 "scripts/evaluate_pose.py", "scripts/pose_scoring.py", "scripts/pose_checkpoint.py",
                 "scripts/export_orientation_training_r150.py", "scripts/run_current_heads_r75.py",
                 "scripts/run_one2one_background_r94.py", "scripts/export_head_selector_r142.py"):
        checked_file(safe_relative(ROOT, name, checks), sources["files_sha256"][name], checks)
    records = plan["heldout_records"]
    checks.require(records == [record for record in role_manifest["records"] if record["role"] == "heldout"]
                   and len(records) == len({record["id"] for record in records}) == 30
                   and sum(record["front_count"] for record in records) == 910,
                   "historical_membership", "Historical cohort or reference census differs")
    references, label_bindings = {}, []
    for record in records:
        path = checked_file(safe_relative(args.labels_root, record["label_relative_path"], checks), record["label_sha256"], checks, record["label_bytes"])
        checks.require((record["width"], record["height"]) == (1280, 720), "historical_membership", "Original dimensions differ")
        references[record["id"]] = parse_reference(path.read_bytes(), record["width"], record["height"])
        checks.require(len(references[record["id"]]) == record["front_count"], "historical_membership", "Parsed reference count differs")
        label_bindings.append({"id": record["id"], "sha256": record["label_sha256"]})
    known_groups = Counter(sum(point[2] == 2 for point in row["keypoints"]) for rows in references.values() for row in rows)
    checks.require([known_groups[n] for n in range(3)] == [23, 115, 772]
                   and known_groups[1] + known_groups[2] * 2 == 1659,
                   "historical_membership", "Historical endpoint census differs")
    historical_public = read_json(checked_file(work / "evaluation/results.json", bindings["evaluation_results_sha256"], checks))
    historical_private = read_json(checked_file(work / "evaluation/private-results.json.gz", bindings["private_results_sha256"], checks))
    checks.require(historical_private["public"] == historical_public
                   and historical_public["controls"] == compact["evaluation"]["controls"]
                   and historical_public["changes"] == compact["evaluation"]["changes"],
                   "return_bindings", "Historical public, private, or compact results disagree")
    historical_rows = {row["image_id"]: row for row in historical_private["per_image"]}
    checks.require(len(historical_rows) == len(historical_private["per_image"]) == 30
                   and set(historical_rows) == set(references), "historical_membership", "Historical snapshot membership differs")
    exports, traces, export_hashes = {}, {}, {}
    for role in ROLES:
        directory = work / "exports" / role
        receipt = read_json(checked_file(directory / "receipt.json", compact["arms"][role]["export_receipt_sha256"], checks))
        checks.require(receipt["status"] == "complete" and receipt["actual_forward_calls"] == receipt["completed_images"] == 30
                       and receipt["model_state_unchanged"] is True and receipt["both_full_numeric_decoders_saved"] is True
                       and receipt["optimizer_updates"] == 0 and receipt["labels_read"] is False,
                       "return_bindings", "Historical export receipt contract differs")
        checks.require(receipt["training_receipt_sha256"] == compact["arms"][role]["training_receipt_sha256"]
                       and receipt["model_sha256"] == compact["arms"][role]["model_sha256"],
                       "return_bindings", "Historical model/export bindings differ")
        for name, expected in receipt["output_sha256"].items():
            checked_file(safe_relative(directory, name, checks), expected, checks)
        exports[role] = read_json(directory / "proposals.json.gz")
        checks.require(exports[role]["schema"] == "r150-heldout-proposals-v1" and exports[role]["role"] == role
                       and exports[role]["reference_labels_used"] is False and set(exports[role]["images"]) == set(references),
                       "return_bindings", "Saved accepted output membership differs")
        for key in ("role_manifest_sha256", "source_manifest_sha256", "training_receipt_sha256", "model_sha256", "model_state_sha256"):
            checks.require(exports[role][key] == receipt[key], "return_bindings", "Proposal receipt chain differs")
        trace_rows = read_json(directory / "traces.json")
        checks.require([row["image_id"] for row in trace_rows] == [record["id"] for record in records]
                       and [row["forward_number"] for row in trace_rows] == list(range(1, 31)),
                       "return_bindings", "Saved forward trace order differs")
        traces[role] = {row["image_id"]: row for row in trace_rows}
        export_hashes[role] = file_sha(directory / "proposals.json.gz")
    return {"delta": delta, "prior_protocol": prior_protocol, "compact": compact, "records": records,
            "references": references, "exports": exports, "traces": traces, "historical_rows": historical_rows,
            "bindings": {"archive_sha256": file_sha(args.archive), "archive_bytes": args.archive.stat().st_size,
                "archive_members_verified": len(inventory) + 1, "inventory_sha256": archive_expected["inventory_sha256"],
                "source_label_count": len(label_bindings), "source_label_bindings_sha256": bytes_sha(canonical(label_bindings)),
                "accepted_output_sha256": export_hashes, "historical_private_results_sha256": bindings["private_results_sha256"],
                "historical_public_results_sha256": bindings["evaluation_results_sha256"]}}


def authenticate_dense(array, frame, head, trace, checks):
    checks.require(array.shape == (1, 11, 19320) and array.dtype == np.float32 and np.isfinite(array).all()
                   and bytes_sha(array.tobytes()) == trace["decoded_sha256"],
                   "dense_arrays", "Saved numeric decoder does not match its original trace")
    values = np.transpose(array[0]).copy()
    boxes = values[:, :4].copy()
    if head == "one2many":
        spans = values[:, 2:4] / np.float32(2)
        boxes[:, :2] = values[:, :2] - spans
        boxes[:, 2:] = values[:, :2] + spans
    points = values[:, 5:].reshape(-1, 2, 3).copy()
    for index in (1, 3):
        boxes[:, index] = np.clip(boxes[:, index] - np.float32(8), 0, 720)
    for index in (0, 2):
        boxes[:, index] = np.clip(boxes[:, index], 0, 1280)
    points[:, :, 1] = np.clip(points[:, :, 1] - np.float32(8), 0, 720)
    points[:, :, 0] = np.clip(points[:, :, 0], 0, 1280)
    branch = frame[head]
    inventories = [(branch["native_anchor_ids"], branch["native_predictions"]),
                   (branch["final_anchor_ids"], branch["predictions"])]
    if head == "one2one":
        inventories.append((frame["primary_pool_anchor_ids"], frame["primary_pool_predictions"]))
    verified = 0
    for anchors, supplied in inventories:
        checks.require(len(anchors) == len(supplied) == len(set(anchors)), "dense_mapping", "Mapped output inventory differs")
        for anchor, prediction in zip(anchors, supplied):
            checks.require(type(anchor) is int and 0 <= anchor < 19320, "dense_mapping", "Anchor is outside the saved decoder")
            mapped = {"class_id": 0, "bbox_xyxy": boxes[anchor].tolist(),
                      "confidence": float(values[anchor, 4]), "keypoints": points[anchor].tolist()}
            checks.equal(mapped, prediction, "dense_mapping", "Saved FP32 coordinate mapping differs")
            verified += 1
    return verified


def prepare_reference_append(protocol, delta, records, original, labels_root, checks):
    checks.stage = "append_integrity"
    checks.require(isinstance(delta["operations"], list) and len(delta["operations"]) == 1,
                   "append_integrity", "Exactly one private append is required")
    operation = delta["operations"][0]
    checks.require(operation["operation"] == "append_front", "append_integrity", "Unexpected annotation operation")
    matches = [record for record in records if record["id"] == operation["image_id"]]
    checks.require(len(matches) == 1, "append_integrity", "Amendment target is outside the fixed cohort")
    record = matches[0]
    checks.require(operation["label_relative_path"] == record["label_relative_path"]
                   and operation["base_label_sha256"] == record["label_sha256"]
                   and operation["image_sha256"] == record["image_sha256"]
                   and operation["image_size"] == [record["width"], record["height"]]
                   and operation["expected_original_fronts"] == record["front_count"] == 8,
                   "append_integrity", "Frozen amendment source identity differs")
    source = checked_file(safe_relative(labels_root, record["label_relative_path"], checks), record["label_sha256"], checks)
    raw = source.read_bytes()
    row = operation["append_row"]
    checks.require(isinstance(row, str) and row and row == row.strip() and "\n" not in row and "\r" not in row,
                   "append_integrity", "Append must be one normalized row")
    appended = raw + (b"\n" if raw and not raw.endswith(b"\n") else b"") + row.encode("utf-8") + b"\n"
    checks.require(bytes_sha(appended) == operation["amended_label_sha256"] and appended.startswith(raw)
                   and appended.splitlines()[:-1] == raw.splitlines(), "append_integrity", "Original bytes or appended label hash differs")
    parsed = parse_reference(appended, record["width"], record["height"])
    checks.require(len(parsed) == 9 and parsed[:-1] == original[record["id"]],
                   "append_integrity", "Original parsed rows or row order changed")
    added = parsed[-1]
    declared_box, declared_points = operation["bbox_xyxy_px"], operation["keypoints_xyv_px"]
    checks.require(isinstance(declared_box, list) and len(declared_box) == 4
                   and all(finite_number(value) for value in declared_box)
                   and invalid_geometry(added, record["width"], record["height"]) is None,
                   "append_integrity", "Appended geometry is invalid")
    tolerance = protocol["amendment"].get("serialization_tolerance_px", 1e-5)
    checks.require(all(abs(a - b) <= tolerance for a, b in zip(added["bbox_xyxy"], declared_box))
                   and added["keypoints"] == declared_points == [[0, 0, 0], [0, 0, 0]],
                   "append_integrity", "Frozen geometry or unknown point slots differ")
    amended = dict(original)
    amended[record["id"]] = parsed
    for version, references in (("historical", original), ("amended", amended)):
        checks.require(sum(len(rows) for rows in references.values()) == protocol["reference_versions"][version]["fronts"]
                       and sum(point[2] == 2 for rows in references.values() for reference in rows for point in reference["keypoints"])
                       == protocol["reference_versions"][version]["known_endpoints"],
                       "append_integrity", "Named reference denominator differs")
    return amended, record, added, appended


def enumerate_sensitivity(added, declared_box, width, height, specification, additional_boxes):
    tolerance = 1e-5
    bounds = (0, 0, width, height)
    fixed = [abs(coordinate - boundary) <= tolerance for coordinate, boundary in zip(declared_box, bounds)]
    offsets = [([0] if clipped else specification["edge_offsets_px"]) for clipped in fixed]
    result = []
    for offset in itertools.product(*offsets):
        case = deepcopy(added)
        case["bbox_xyxy"] = [a + b for a, b in zip(added["bbox_xyxy"], offset)]
        if invalid_geometry(case, width, height) is not None:
            raise AuditFailure("sensitivity: Invalid Cartesian geometry; no case may be discarded")
        result.append({"variant": len(result), "family": "cartesian_offsets", "edge_offsets_px": list(offset),
                       "nominal": all(value == 0 for value in offset), "reference": case})
    if len(additional_boxes) != specification["additional_frozen_boxes"]:
        raise AuditFailure("sensitivity: Frozen peer case inventory differs")
    for box in additional_boxes:
        if not isinstance(box, list) or len(box) != 4 or not all(finite_number(value) for value in box):
            raise AuditFailure("sensitivity: Malformed frozen peer geometry")
        case = deepcopy(added)
        case["bbox_xyxy"] = list(box)
        if invalid_geometry(case, width, height) is not None:
            raise AuditFailure("sensitivity: Invalid frozen peer geometry")
        if any(clipped and abs(box[i] - declared_box[i]) > tolerance for i, clipped in enumerate(fixed)):
            raise AuditFailure("sensitivity: Frozen peer case moved a clipped bound")
        if any(all(abs(a - b) <= tolerance for a, b in zip(box, variant["reference"]["bbox_xyxy"])) for variant in result):
            raise AuditFailure("sensitivity: Peer geometry duplicates a Cartesian case")
        result.append({"variant": len(result), "family": "frozen_peer_box",
                       "edge_offsets_px": [a - b for a, b in zip(box, declared_box)], "nominal": False, "reference": case})
    if len(result) != specification["expected_variant_count"] or sum(case["nominal"] for case in result) != 1:
        raise AuditFailure("sensitivity: Frozen total case inventory differs")
    return result


def count_projection(groups):
    return {group: {head: {role: {key: result["controls"][role]["metrics"][key] for key in COUNT_FIELDS}
        for role in ROLES} for head, result in heads.items()} for group, heads in groups.items()}


def immutable_bytes(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise AuditFailure("outputs: Existing different output was preserved")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def write_json(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    immutable_bytes(path, gzip.compress(raw, mtime=0) if str(path).endswith(".gz") else raw)


def markdown_report(audit):
    lines = ["# R154 independent numerical audit", "", "**Result: PASS.**", "",
        "The independent implementation authenticated the frozen inputs and reproduced every historical, amended, and frozen sensitivity snapshot, including ownership, ordered endpoint errors, and original point slots.", "",
        "## Scope and reconstruction", "",
        "- No imports or calls to the production analyzer, historical scorer, label parser, or matching helpers.",
        "- All 120 original photo/arm/head snapshots and original aggregate counts passed before amended scoring began.",
        "- All 120 amended snapshots matched production exactly; all 116 snapshots from the 29 unaffected photographs remained unchanged.",
        "- All 28 frozen geometries were reported and checked. This auditor independently scored all 112 affected photo/arm/head snapshots, including the nominal case; production reuses nominal snapshots and scores 108 additional snapshots.",
        "- Every source label was rechecked. The complete new reference copy preserves the eight original affected rows byte for byte and appends one row with two unknown corner slots.", "",
        "## Reference denominators", "",
        "| Edition | Photographs | Fronts | Known endpoints |", "|---|---:|---:|---:|"]
    for version in ("historical", "amended"):
        values = audit["reference_versions"][version]
        lines.append(f"| {values['name']} | 30 | {values['fronts']} | {values['known_endpoints']} |")
    lines.extend(["", "## Independently reconstructed fixed-.25 counts", "",
        "| Edition | Group | Head | Arm | TP | Misses | Total extras | Duplicate extras | Returned endpoints |",
        "|---|---|---|---|---:|---:|---:|---:|---:|"])
    for version in ("historical", "amended"):
        for group in GROUPS:
            for head in HEADS:
                for role in ROLES:
                    metric = audit["counts"][version][group][head][role]
                    lines.append(f"| {version} | {group} | {head} | {role} | {metric['tp']} | {metric['fn']} | {metric['fp']} | {metric['duplicate_fp']} | {metric['returned_endpoints']} |")
    lines.extend(["", "## Nominal amendment effects", "",
        "Semantic confirmation of an omitted front does not force a true positive. The same confidence cutoff, IoU threshold, confidence ordering, tie rules, and accepted outputs determine whether any prediction owns the added reference.", "",
        "| Head | Arm | Change in TP | Change in misses | Change in extras | Added reference matched | Existing owners reassigned | Existing matches lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|"])
    for head in HEADS:
        for role in ROLES:
            effect = audit["amendment_effect"]["all30"][head][role]
            change = effect["ownership_and_endpoint_changes"]
            lines.append(f"| {head} | {role} | {effect['delta']['tp']} | {effect['delta']['fn']} | {effect['delta']['fp']} | {effect['matched_appended_references']} | {change['matched_references_with_different_owner']} | {effect['lost_matched_existing_references']} |")
    lines.extend(["", "## Frozen sensitivity range", "",
        "All cases are retained. These are discrete sampled geometry checks; their range is not annotator precision, a probability interval, or a continuous robustness guarantee.", "",
        "| Head | Arm | All30 misses, minimum–maximum | All30 extras, minimum–maximum | Added reference matches, minimum–maximum |",
        "|---|---|---:|---:|---:|"])
    for head in HEADS:
        for role in ROLES:
            cases = audit["sensitivity_cases"]
            misses = [case["counts"]["all30"][head][role]["fn"] for case in cases]
            extras = [case["counts"]["all30"][head][role]["fp"] for case in cases]
            matched = [case["amendment_effect"]["all30"][head][role]["matched_appended_references"] for case in cases]
            lines.append(f"| {head} | {role} | {min(misses)}–{max(misses)} | {min(extras)}–{max(extras)} | {min(matched)}–{max(matched)} |")
    lines.extend(["", "## Bindings", "", "| Artifact | SHA256 |", "|---|---|"])
    for name in ("protocol_sha256", "annotation_delta_sha256", "auditor_sha256", "production_public_sha256", "production_private_sha256", "independent_private_sha256"):
        lines.append(f"| {name} | `{audit['bindings'][name]}` |")
    lines.extend(["", "## Attempts and limits", "",
        f"Preserved failed numerical audit attempts before this successful run: **{audit['attempts']['earlier_failed_attempts']}**.", ""])
    for failure in audit["attempts"]["earlier_failures"]:
        lines.append(f"- {failure['attempt']}: {failure['stage']} — {failure['reason']}")
    lines.extend(["", *[f"- {limit}" for limit in audit["limits"]], ""])
    return "\n".join(lines)


def run_audit(args, checks, earlier_attempts):
    checks.stage = "protocol_binding"
    protocol = read_json(checked_file(args.protocol, args.protocol_sha256, checks))
    validate_protocol(protocol, checks)
    authenticated = authenticate_inputs(args, protocol, checks)
    records, original = authenticated["records"], authenticated["references"]
    amended, affected_record, appended_reference, appended_bytes = prepare_reference_append(
        protocol, authenticated["delta"], records, original, args.labels_root, checks)
    affected_id = affected_record["id"]
    dominant = authenticated["prior_protocol"]["evaluation"]["dominant_image_sha256"]
    checks.require(dominant == protocol["evaluation"]["dominant_image_sha256"],
                   "historical_membership", "Fixed subgroup declaration differs")
    historical_rows, cache, arrays_checked, mapped_rows = [], {}, 0, 0
    checks.stage = "historical_reconstruction"
    for record in records:
        image = record["id"]
        subgroup = "dominant" if record["image_sha256"] == dominant else "other29"
        checks.require(authenticated["historical_rows"][image]["subgroup"] == subgroup,
                       "historical_membership", "Saved subgroup differs")
        row = {"image_id": image, "subgroup": subgroup, "fronts": len(original[image]), "snapshots": {}}
        cache[image] = {}
        for role in ROLES:
            frame = authenticated["exports"][role]["images"][image]
            row["snapshots"][role], cache[image][role] = {}, {}
            dense_file = args.return_dir / "work/exports" / role / ("full-decoder-" + image + ".npz")
            with np.load(dense_file, allow_pickle=False) as arrays:
                checks.require(set(arrays.files) == set(HEADS), "dense_arrays", "Saved decoder head inventory differs")
                for head in HEADS:
                    mapped_rows += authenticate_dense(arrays[head], frame, head,
                        authenticated["traces"][role][image]["heads"][head], checks)
                    arrays_checked += 1
                    predictions, identities = accepted_outputs(frame, role, head, record["width"], record["height"], checks)
                    cache[image][role][head] = (predictions, identities)
                    reconstructed = reconstruct_snapshot(image, original[image], predictions, identities, record["width"], record["height"])
                    checks.equal(reconstructed, authenticated["historical_rows"][image]["snapshots"][role][head],
                                 "historical_snapshots", "Historical full snapshot, ownership, or endpoint order differs")
                    row["snapshots"][role][head] = reconstructed
        historical_rows.append(row)
    checks.require(arrays_checked == 120 and sum(row["subgroup"] == "dominant" for row in historical_rows) == 1,
                   "historical_membership", "Historical decoder or subgroup census differs")
    historical_summary = summarize_version(historical_rows)
    for head in HEADS:
        expected = authenticated["compact"]["evaluation"]
        checks.equal(historical_summary["all30"][head]["changes"], expected["changes"][head],
                     "historical_aggregates", "Original aggregate identity or endpoint changes differ")
        for role in ROLES:
            checks.equal(historical_summary["all30"][head]["controls"][role], expected["controls"][role][head],
                         "historical_aggregates", "Original all30/910 score aggregate differs")
            for group in ("dominant", "other29"):
                metric = historical_summary[group][head]["controls"][role]["metrics"]
                target = authenticated["compact"]["subgroups"][group]["counts"][role][head]
                checks.equal([metric["gold_count"], metric["fn"], metric["fp"]],
                             [target["fronts"], target["misses"], target["total_extras"]],
                             "historical_aggregates", "Original fixed subgroup counts differ")
    print("Independent historical gate passed: 120 complete snapshots and original aggregates", flush=True)
    checks.stage = "amended_reconstruction"
    amended_rows = []
    for record, old in zip(records, historical_rows):
        image = record["id"]
        row = {"image_id": image, "subgroup": old["subgroup"], "fronts": len(amended[image]), "snapshots": {}}
        for role in ROLES:
            row["snapshots"][role] = {}
            for head in HEADS:
                predictions, identities = cache[image][role][head]
                rebuilt = reconstruct_snapshot(image, amended[image], predictions, identities, record["width"], record["height"])
                if image != affected_id:
                    checks.equal(rebuilt, old["snapshots"][role][head], "unaffected_snapshots", "An unaffected snapshot changed")
                row["snapshots"][role][head] = rebuilt
        amended_rows.append(row)
    amended_summary = summarize_version(amended_rows)
    effects = summarize_amendment(historical_rows, amended_rows)
    affected_index = [row["image_id"] for row in amended_rows].index(affected_id)
    operation = authenticated["delta"]["operations"][0]
    variants = enumerate_sensitivity(appended_reference, operation["bbox_xyxy_px"], affected_record["width"],
        affected_record["height"], protocol["box_sensitivity"], authenticated["delta"]["additional_sensitivity_boxes_xyxy_px"])
    private_variants, summaries, variant_effects = [], [], []
    checks.stage = "sensitivity_reconstruction"
    for variant in variants:
        variant_rows = list(amended_rows)
        affected = deepcopy(amended_rows[affected_index])
        references = [*amended[affected_id][:-1], variant["reference"]]
        for role in ROLES:
            for head in HEADS:
                predictions, identities = cache[affected_id][role][head]
                affected["snapshots"][role][head] = reconstruct_snapshot(affected_id, references, predictions, identities,
                    affected_record["width"], affected_record["height"])
        variant_rows[affected_index] = affected
        if variant["nominal"]:
            checks.equal(affected, amended_rows[affected_index], "sensitivity_nominal", "Fresh nominal reconstruction differs")
        summaries.append(summarize_version(variant_rows))
        variant_effects.append(summarize_amendment(historical_rows, variant_rows))
        private_variants.append({**variant, "affected_snapshots": affected["snapshots"]})
    # Production results are opened only after independent numerical reconstruction.
    checks.stage = "production_comparison"
    production = read_json(args.production_public)
    checked_file(args.production_private, production["private_ledger_sha256"], checks)
    private = read_json(args.production_private)
    checks.require(production["schema"] == "reference-amendment-r154-results-v1" and production["status"] == "complete"
                   and production["protocol_sha256"] == args.protocol_sha256
                   and production["annotation_delta_sha256"] == protocol["inputs"]["annotation_delta_sha256"],
                   "production_bindings", "Production result protocol/delta binding differs")
    checks.equal(private["public"], {key: value for key, value in production.items() if key != "private_ledger_sha256"},
                 "production_bindings", "Production public/private aggregate copies differ")
    checks.equal(private["delta"], authenticated["delta"], "production_bindings", "Production applied another private delta")
    checks.equal(production["reference_versions"], protocol["reference_versions"], "production_bindings", "Production reference version declarations differ")
    for version, rows, summary in (("historical", historical_rows, historical_summary), ("amended", amended_rows, amended_summary)):
        checks.require(len(private["per_image"][version]) == 30, "production_snapshots", "Production photograph inventory differs")
        for expected_row, actual_row in zip(rows, private["per_image"][version]):
            checks.equal({key: expected_row[key] for key in ("image_id", "subgroup", "fronts")},
                         {key: actual_row[key] for key in ("image_id", "subgroup", "fronts")},
                         "production_membership", "Production photograph order, subgroup, or reference count differs")
            for role in ROLES:
                for head in HEADS:
                    checks.equal(expected_row["snapshots"][role][head], actual_row["snapshots"][role][head],
                                 "production_snapshots", "Production full snapshot, owner, or ordered endpoint array differs")
        checks.equal(summary, production["fixed025"][version]["groups"], "production_aggregates", "Production complete summary differs")
        checks.require(bytes_sha(canonical(rows)) == production["fixed025"][version]["snapshot_bindings_sha256"],
                       "production_bindings", "Production snapshot binding differs")
    checks.equal(effects, production["fixed025"]["amendment_effect"], "production_aggregates", "Production amendment effects differ")
    checks.require(len(private["box_sensitivity"]) == len(production["box_sensitivity"]["variants"]) == len(variants) == 28,
                   "production_sensitivity", "Production sensitivity case inventory differs")
    for reconstructed, summary, effect, supplied_private, supplied_public in zip(private_variants, summaries, variant_effects,
            private["box_sensitivity"], production["box_sensitivity"]["variants"]):
        descriptor = {key: reconstructed[key] for key in ("variant", "family", "edge_offsets_px", "nominal")}
        checks.equal(descriptor, {key: supplied_private[key] for key in descriptor}, "production_sensitivity", "Private sensitivity descriptor differs")
        checks.equal(reconstructed["reference"], supplied_private["reference"], "production_sensitivity", "Frozen sensitivity reference geometry differs")
        checks.equal(descriptor, {key: supplied_public[key] for key in descriptor}, "production_sensitivity", "Public sensitivity descriptor differs")
        for role in ROLES:
            for head in HEADS:
                checks.equal(reconstructed["affected_snapshots"][role][head], supplied_private["affected_snapshots"][role][head],
                             "production_sensitivity_snapshots", "Sensitivity full snapshot or stable owner differs")
        checks.equal(sensitivity_projection(summary), supplied_public["groups"], "production_sensitivity", "Sensitivity public summary differs")
        checks.equal(effect, supplied_public["amendment_effect"], "production_sensitivity", "Sensitivity amendment effects differ")
    checks.stage = "final_integrity"
    reference_bindings = []
    for record in records:
        source = checked_file(safe_relative(args.labels_root, record["label_relative_path"], checks), record["label_sha256"], checks)
        expected = appended_bytes if record["id"] == affected_id else source.read_bytes()
        copied = safe_relative(args.amended_labels_root, record["label_relative_path"], checks)
        checks.require(copied.read_bytes() == expected, "reference_copy", "Complete amended reference copy differs")
        reference_bindings.append({"id": record["id"], "sha256": bytes_sha(expected), "bytes": len(expected),
            "fronts": record["front_count"] + int(record["id"] == affected_id), "label_relative_path": record["label_relative_path"]})
    checks.equal(reference_bindings, private["reference_bindings"], "reference_copy", "Production reference bindings differ")
    checks.equal(reference_bindings, read_json(args.amended_labels_root / "reference-bindings.json"),
                 "reference_copy", "Amended reference directory bindings differ")
    checks.require(bytes_sha(canonical(reference_bindings)) == production["reference_amendment"]["amended_reference_bindings_sha256"],
                   "reference_copy", "Published amended reference binding differs")
    checks.require(not any(module in sys.modules for module in PROHIBITED_IMPORTS), "execution", "Unexpected model, image, or production scoring import")
    independent_private = {"schema": "reference-amendment-r154-independent-private-v1", "protocol_sha256": args.protocol_sha256,
        "annotation_delta_sha256": protocol["inputs"]["annotation_delta_sha256"],
        "per_image": {"historical": historical_rows, "amended": amended_rows}, "box_sensitivity": private_variants}
    write_json(args.private_ledger, independent_private)
    failures = [{"attempt": path.name, "stage": value["stage"], "reason": value["reason"]}
                for path, value in earlier_attempts if value.get("status") == "failed"]
    audit = {"schema": "reference-amendment-r154-independent-audit-v1", "status": "pass", "date": protocol["date"],
        "reference_versions": protocol["reference_versions"],
        "bindings": {"protocol_sha256": args.protocol_sha256, "annotation_delta_sha256": protocol["inputs"]["annotation_delta_sha256"],
            "user_adjudication_sha256": protocol["inputs"]["user_adjudication_sha256"], "auditor_sha256": file_sha(__file__),
            "production_analyzer_sha256": protocol["inputs"]["analyzer_sha256"], "production_public_sha256": file_sha(args.production_public),
            "production_private_sha256": file_sha(args.production_private), "independent_private_sha256": file_sha(args.private_ledger),
            "independent_snapshot_sha256": {version: bytes_sha(canonical(rows)) for version, rows in
                (("historical", historical_rows), ("amended", amended_rows))},
            "amended_reference_bindings_sha256": bytes_sha(canonical(reference_bindings)), **authenticated["bindings"]},
        "execution": {"historical_snapshots_reconstructed": 120, "amended_snapshots_reconstructed": 120,
            "unaffected_snapshots_unchanged": 116, "sensitivity_cases": 28, "sensitivity_snapshots_reconstructed_including_nominal": 112,
            "production_additional_sensitivity_snapshots": 108, "dense_arrays_authenticated": arrays_checked,
            "mapped_rows_verified": mapped_rows, "new_detector_forwards": 0, "training_updates": 0, "checkpoint_loads": 0,
            "image_decodes": 0, "threshold_search": False, "production_scoring_imports_or_calls": False,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__}},
        "parity": {"historical_gate_passed_before_amended_scoring": True, "complete_production_snapshots_exact": True,
            "owners_exact": True, "ordered_endpoint_errors_exact": True, "all_aggregate_summaries_exact": True,
            "all_sensitivity_snapshots_exact": True, "all_original_label_bytes_preserved": True,
            "complete_amended_reference_copy_exact": True, "semantic_omission_forced_to_tp": False},
        "checks": dict(sorted(checks.counts.items())),
        "counts": {"historical": count_projection(historical_summary), "amended": count_projection(amended_summary)},
        "amendment_effect": effects,
        "sensitivity_cases": [{"variant": case["variant"], "family": case["family"], "nominal": case["nominal"],
            "counts": count_projection(summary), "amendment_effect": effect}
            for case, summary, effect in zip(variants, summaries, variant_effects)],
        "attempts": {"earlier_failed_attempts": len(failures), "earlier_failures": failures},
        "limits": [
            "This is independent saved-output numerical reconstruction and authentication, not a GPU rerun, a second training run, or fresh detector inference.",
            "Model identities are authenticated through supplied receipts and exports; checkpoint tensor bytes were not loaded or newly hashed. Native decoder selection and suppression were not rerun.",
            "The user's material-identity decisions and frozen assistant-placed geometry are inputs. This audit does not independently certify pixel semantics, human inter-annotator agreement, or measured annotation precision.",
            "Both appended corners remain unknown. The historical 1659 known-endpoint denominator and original point slots are preserved.",
            "The same 30 reused related photographs are retained. Reference and endpoint counts do not establish independent recordings or new generalization evidence.",
            "The 28 predeclared geometries are finite sensitivity samples, not an uncertainty distribution, winner selection, or continuous robustness certificate.",
            "R153 score-frontier intervals remain historical 910-front results. No amended frontier, unreplayed R144 comparison, model adoption, or output-group adoption is inferred."]}
    raw_public = canonical(audit)
    checks.require(not any(record["id"].encode() in raw_public for record in records),
                   "publication", "Public audit contains a source photograph identity")
    audit["checks"] = dict(sorted(checks.counts.items()))
    write_json(args.output_json, audit)
    immutable_bytes(args.output_md, markdown_report(audit).encode())
    print("Independent R154 audit passed: all historical, amended, and 28 sensitivity cases agree exactly", flush=True)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "annotation-delta", "archive", "return-dir", "labels-root", "amended-labels-root",
                 "production-public", "production-private", "output-json", "output-md", "private-ledger", "attempt-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    checks = Checks()
    for name in ("annotation_delta", "production_private", "private_ledger", "attempt_dir", "amended_labels_root"):
        checks.require(not getattr(args, name).is_relative_to(ROOT), "private_scope", "Private artifact must remain outside the repository")
    for name in ("output_json", "output_md", "private_ledger", "attempt_dir"):
        checks.require(not getattr(args, name).is_relative_to(args.labels_root), "private_scope", "Audit output must not alter source labels")
    args.attempt_dir.mkdir(parents=True, exist_ok=True)
    earlier_attempts = [(path, read_json(path)) for path in sorted(args.attempt_dir.glob("attempt-*.json"))]
    attempt_number = 1 + max((int(path.stem.split("-")[-1]) for path, _ in earlier_attempts), default=0)
    attempt_path = args.attempt_dir / f"attempt-{attempt_number:03}.json"
    attempt = {"schema": "reference-amendment-r154-independent-attempt-v1", "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(), "auditor_sha256": file_sha(__file__),
        "protocol_sha256": args.protocol_sha256, "stage": checks.stage}
    with attempt_path.open("x") as stream:
        json.dump(attempt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    try:
        result = run_audit(args, checks, earlier_attempts)
    except Exception as error:
        attempt.update(status="failed", stage=checks.stage, exception_type=type(error).__name__,
                       reason=str(error) if isinstance(error, AuditFailure) else "Unexpected implementation or input error; private debugging required",
                       completed_utc=datetime.now(timezone.utc).isoformat(), checks=dict(sorted(checks.counts.items())))
        attempt_path.write_text(json.dumps(attempt, indent=2, sort_keys=True) + "\n")
        raise
    attempt.update(status="pass", stage="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
                   output_sha256=file_sha(args.output_json), checks=result["checks"])
    attempt_path.write_text(json.dumps(attempt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

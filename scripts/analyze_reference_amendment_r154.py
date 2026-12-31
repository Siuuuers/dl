#!/usr/bin/env python3
"""Replay frozen R150 outputs against one separately frozen reference append.

Historical references, saved predictions and the fixed .25 scoring policy are
immutable. A hash-bound private delta supplies exactly one appended front. This
program performs no image decoding, inference, fitting or threshold search.
Only aggregate results and hashes are public; reference identities, label rows,
geometry and per-photograph ownership remain in the private output directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import itertools
import math
from pathlib import Path
import platform
import sys

import numpy as np

from analyze_holdout_return_r145 import change_summary, compare, score_summary
from analyze_orientation_return_r151 import (
    GROUPS, HEADS, ROOT, ROLES, authenticate, canonical, checked, corner_changes,
    describe, digest, immutable, mapped_dense, need, read, relative_file,
    verify_mapped,
)
from census_detector_holdout_r144 import _geometry_reason, _head, _snapshot
from evaluate_pose import parse_pose_labels


PROTOCOL_SCHEMA = "reference-amendment-r154-protocol-v1"
DELTA_SCHEMA = "reference-amendment-r154-delta-v1"
VERSIONS = ("historical", "amended")
BOX_EDGES = ("xmin", "ymin", "xmax", "ymax")
GEOMETRY_TOLERANCE_PX = 1e-5
REQUIRED_SOURCES = (
    "docs/annotation-definition.md",
    "docs/thesis/evidence/orientation-return-r151/protocol.json",
    "docs/thesis/evidence/orientation-return-r151/results.json",
    "docs/thesis/evidence/orientation-training-r150/colab-result-receipt.json",
    "scripts/analyze_orientation_return_r151.py",
    "scripts/analyze_holdout_return_r145.py",
    "scripts/census_detector_holdout_r144.py",
    "scripts/evaluate_pose.py",
    "scripts/pose_scoring.py",
    "scripts/pose_checkpoint.py",
)
METRIC_KEYS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp",
               "other_fp", "visible_endpoints", "returned_endpoints", "missing_endpoints")


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def known_endpoints(gold):
    return sum(point[2] == 2 for rows in gold.values() for row in rows for point in row["keypoints"])


def validate_protocol(protocol):
    need(protocol["schema"] == PROTOCOL_SCHEMA
         and protocol["status"] == "frozen-before-amended-replay", "R154 protocol is not frozen")
    evaluation = protocol["evaluation"]
    need(evaluation["photographs"] == 30 and evaluation["roles"] == list(ROLES)
         and evaluation["heads"] == list(HEADS) and evaluation["subgroups"] == list(GROUPS)
         and evaluation["confidence_cutoff"] == .25 and evaluation["match_iou"] == .5
         and evaluation["keypoint_confidence_cutoff"] == .5,
         "Fixed evaluation scope or scoring policy differs")
    versions = protocol["reference_versions"]
    need(set(versions) == set(VERSIONS)
         and versions["historical"]["fronts"] == 910
         and versions["amended"]["fronts"] == 911
         and versions["historical"]["name"] != versions["amended"]["name"],
         "Historical and amended references must have distinct declared versions")
    amendment = protocol["amendment"]
    need(amendment["operation"] == "append_one_front"
         and amendment["affected_photographs"] == 1
         and amendment["affected_original_fronts"] == 8
         and amendment["existing_rows_preserved_byte_for_byte"] is True
         and amendment["added_known_endpoints"] in (0, 1, 2), "Append-only contract differs")
    need(versions["historical"]["known_endpoints"] == 1659
         and versions["amended"]["known_endpoints"] == 1659 + amendment["added_known_endpoints"],
         "Known-endpoint reference denominator differs")
    need(protocol["score_frontier"]["enabled"] is False,
         "R154 does not recompute scalar feasibility or reuse historical feasibility as amended")
    sensitivity = protocol["box_sensitivity"]
    need(type(sensitivity["enabled"]) is bool, "Sensitivity must be explicitly enabled or disabled")
    if sensitivity["enabled"]:
        need(sensitivity["design"] == "full_cartesian_nonclipped_bounds"
             and sensitivity["edge_offsets_px"] == [-2, 0, 2]
             and sensitivity["clipped_bounds_fixed"] is True
             and sensitivity["point_slots_fixed"] is True
             and sensitivity["all_variants_reported"] is True
             and type(sensitivity["additional_frozen_boxes"]) is int
             and sensitivity["additional_frozen_boxes"] >= 0
             and type(sensitivity["expected_variant_count"]) is int
             and sensitivity["expected_variant_count"] > 0,
             "Frozen discrete geometry sensitivity differs")
    need(set(REQUIRED_SOURCES) <= set(protocol["inputs"]["source_files_sha256"]),
         "Required historical source bindings are missing")
    need(protocol["execution"]["new_detector_forwards"] == 0
         and protocol["execution"]["training_updates"] == 0
         and protocol["execution"]["image_decodes"] == 0
         and protocol["execution"]["threshold_search"] is False,
         "R154 execution scope differs")


def appended_bytes(original, row):
    """Preserve every original byte, adding only a separator and one new row."""
    need(isinstance(row, str) and row == row.strip() and row
         and "\n" not in row and "\r" not in row, "Append must contain exactly one normalized row")
    separator = b"" if not original or original.endswith(b"\n") else b"\n"
    return original + separator + row.encode("utf-8") + b"\n"


def prepare_amendment(protocol, delta, records, gold, labels_root):
    """Validate the frozen delta without modifying or scoring any source label."""
    need(delta["schema"] == DELTA_SCHEMA and delta["status"] == "frozen-before-amended-scoring",
         "Private annotation delta is not frozen")
    need(delta.get("historical_reference_version", protocol["reference_versions"]["historical"]["name"])
         == protocol["reference_versions"]["historical"]["name"]
         and delta.get("amended_reference_version", protocol["reference_versions"]["amended"]["name"])
         == protocol["reference_versions"]["amended"]["name"],
         "Delta and protocol reference versions differ")
    need(isinstance(delta["operations"], list) and len(delta["operations"]) == 1,
         "Exactly one annotation append is authorized")
    operation = delta["operations"][0]
    need(operation["operation"] == "append_front", "Only a single appended front is authorized")
    matches = [record for record in records if record["id"] == operation["image_id"]]
    need(len(matches) == 1, "Append target is outside the authenticated fixed cohort")
    record = matches[0]
    image = record["id"]
    if "image_sha256" in operation:
        need(operation["image_sha256"] == record["image_sha256"], "Frozen image and source record hashes differ")
    if "image_size" in operation:
        need(operation["image_size"] == [record["width"], record["height"]], "Frozen image dimensions differ")
    need(operation["label_relative_path"] == record["label_relative_path"]
         and operation["base_label_sha256"] == record["label_sha256"]
         and operation["expected_original_fronts"] == record["front_count"]
         == protocol["amendment"]["affected_original_fronts"] == len(gold[image]),
         "Append target source identity or original row count differs")
    source = checked(relative_file(labels_root, record["label_relative_path"]), record["label_sha256"])
    original = source.read_bytes()
    amended = appended_bytes(original, operation["append_row"])
    need(sha_bytes(amended) == operation["amended_label_sha256"], "Appended label byte hash differs")
    before_lines = [line for line in original.splitlines() if line.strip()]
    after_lines = [line for line in amended.splitlines() if line.strip()]
    need(amended.startswith(original) and after_lines[:-1] == before_lines
         and len(after_lines) == len(before_lines) + 1, "Original row bytes or ordering changed")
    parsed = parse_pose_labels(amended.decode("utf-8"), record["width"], record["height"], "R154 private append")
    need(parsed[:-1] == gold[image] and len(parsed) == len(gold[image]) + 1,
         "Existing parsed front coordinates, point slots or row order changed")
    added = parsed[-1]
    declared_box = operation["bbox_xyxy_px"]
    declared_points = operation["keypoints_xyv_px"]
    need(isinstance(declared_box, list) and len(declared_box) == 4
         and all(type(value) in (int, float) and math.isfinite(value) for value in declared_box),
         "Declared original-pixel box is malformed")
    need(isinstance(declared_points, list) and len(declared_points) == 2
         and all(isinstance(point, list) and len(point) == 3
                 and all(type(value) in (int, float) and math.isfinite(value) for value in point)
                 for point in declared_points), "Declared point slots are malformed")
    need(_geometry_reason(added, record["width"], record["height"]) is None,
         "Appended box lies outside the original image or has invalid geometry")
    need(all(abs(actual - declared) <= GEOMETRY_TOLERANCE_PX
             for actual, declared in zip(added["bbox_xyxy"], declared_box)),
         "Normalized append and frozen original-pixel box differ")
    for actual, declared in zip(added["keypoints"], declared_points):
        need(actual[2] == declared[2] and declared[2] in (0, 2)
             and all(abs(a - d) <= GEOMETRY_TOLERANCE_PX for a, d in zip(actual[:2], declared[:2])),
             "Normalized append and frozen point slots differ")
        if actual[2] == 0:
            need(actual == declared == [0, 0, 0], "Unavailable slots must remain exactly zero")
        else:
            x, y = actual[:2]
            left, top, right, bottom = added["bbox_xyxy"]
            need(0 <= x < record["width"] and 0 <= y < record["height"]
                 and left - GEOMETRY_TOLERANCE_PX <= x <= right + GEOMETRY_TOLERANCE_PX
                 and top - GEOMETRY_TOLERANCE_PX <= y <= bottom + GEOMETRY_TOLERANCE_PX,
                 "Frozen known endpoint is outside its image or visible-front box")
    need(sum(point[2] == 2 for point in added["keypoints"]) == protocol["amendment"]["added_known_endpoints"],
         "An endpoint was added without explicit frozen authorization")
    amended_gold = dict(gold)
    amended_gold[image] = parsed
    for version, reference in (("historical", gold), ("amended", amended_gold)):
        expected = protocol["reference_versions"][version]
        need(sum(map(len, reference.values())) == expected["fronts"]
             and known_endpoints(reference) == expected["known_endpoints"],
             "Reference version census differs")
    return amended_gold, {"image_id": image, "record": record, "operation": operation,
                          "original_bytes": original, "amended_bytes": amended,
                          "added_reference": added}


def sensitivity_variants(added, declared_box, width, height, specification, additional_boxes=()):
    """All predeclared discrete edge offsets; this is not an uncertainty model."""
    if not specification["enabled"]:
        need(not additional_boxes, "Frozen additional geometry cases require explicit protocol authorization")
        return []
    bounds = (0, 0, width, height)
    clipped = [abs(value - limit) <= GEOMETRY_TOLERANCE_PX for value, limit in zip(declared_box, bounds)]
    choices = [[0] if fixed else specification["edge_offsets_px"] for fixed in clipped]
    variants = []
    for offsets in itertools.product(*choices):
        reference = deepcopy(added)
        reference["bbox_xyxy"] = [value + offset for value, offset in zip(added["bbox_xyxy"], offsets)]
        need(_geometry_reason(reference, width, height) is None,
             "A frozen sensitivity variant has invalid geometry; do not silently drop it")
        need(reference["keypoints"] == added["keypoints"], "Sensitivity changed a frozen point slot")
        variants.append({"family": "cartesian_offsets", "edge_offsets_px": list(offsets), "nominal": not any(offsets),
                         "reference": reference})
    need(sum(row["nominal"] for row in variants) == 1 and len(variants) == 3 ** (4 - sum(clipped)),
         "Cartesian sensitivity inventory differs")
    need(len(additional_boxes) == specification.get("additional_frozen_boxes", 0),
         "Additional private geometry cases differ from the frozen protocol count")
    for box in additional_boxes:
        need(isinstance(box, list) and len(box) == 4
             and all(type(value) in (int, float) and math.isfinite(value) for value in box),
             "Additional frozen box is malformed")
        reference = deepcopy(added)
        reference["bbox_xyxy"] = list(box)
        need(_geometry_reason(reference, width, height) is None,
             "An additional frozen geometry case has invalid geometry")
        need(all(not fixed or abs(box[index] - declared_box[index]) <= GEOMETRY_TOLERANCE_PX
                 for index, fixed in enumerate(clipped)), "An additional frozen case moved a clipped bound")
        need(not any(all(abs(a - b) <= GEOMETRY_TOLERANCE_PX
                         for a, b in zip(box, variant["reference"]["bbox_xyxy"])) for variant in variants),
             "Additional frozen geometry duplicates a declared sensitivity case")
        variants.append({"family": "frozen_peer_box", "edge_offsets_px": [a - b for a, b in zip(box, declared_box)],
                         "nominal": False, "reference": reference})
    if "expected_variant_count" in specification:
        need(len(variants) == specification["expected_variant_count"], "Frozen total sensitivity case count differs")
    return variants


def endpoint_cohorts(changes):
    common = [row for change in changes for row in change["common_available"]]
    gained = [row for change in changes for row in change["newly_available"]]
    lost = [row for change in changes for row in change["lost_available"]]
    return {"common_available": {
        "count": len(common), "improved": sum(row["delta"] < 0 for row in common),
        "unchanged": sum(row["delta"] == 0 for row in common),
        "worsened": sum(row["delta"] > 0 for row in common),
        "before_error_px": describe(row["before"] for row in common),
        "after_error_px": describe(row["after"] for row in common),
        "delta_error_px": describe(row["delta"] for row in common)},
        "newly_available_error_px": describe(row["error_px"] for row in gained),
        "lost_available_error_px": describe(row["error_px"] for row in lost)}


def matched_transition(before, after, universe):
    old, new = set(before["owners"]), set(after["owners"])
    return {"common_matched": len(old & new), "newly_matched": len(new - old),
            "lost_matched": len(old - new), "neither_matched": len(universe - (old | new))}


def version_summary(rows):
    """Aggregate one named reference version, never mixing its denominator."""
    result = {}
    for group in GROUPS:
        selected = [row for row in rows if group == "all30" or row["subgroup"] == group]
        result[group] = {}
        for head in HEADS:
            controls = {role: score_summary([row["snapshots"][role][head] for row in selected]) for role in ROLES}
            changes = [compare(row["snapshots"]["reference"][head], row["snapshots"]["candidate"][head]) for row in selected]
            aggregate_changes = change_summary(changes)
            # Anchor identities are local to a checkpoint; same-owner/different-
            # owner labels across the two arms do not identify physical outputs.
            aggregate_changes = {key: value for key, value in aggregate_changes.items()
                                 if key not in ("matched_references_with_different_owner", "matched_references_with_same_owner")}
            transitions = Counter()
            for row in selected:
                universe = {f"{row['image_id']}/R{i + 1:03}" for i in range(row["fronts"])}
                transitions.update(matched_transition(row["snapshots"]["reference"][head],
                                                      row["snapshots"]["candidate"][head], universe))
            before, after = (controls[role]["metrics"] for role in ROLES)
            fn, fp = after["fn"] - before["fn"], after["fp"] - before["fp"]
            result[group][head] = {"photographs": len(selected), "fronts": sum(row["fronts"] for row in selected),
                "controls": controls, "changes": aggregate_changes, "identity_transitions": dict(transitions),
                "candidate_minus_reference": {"misses": fn, "total_extras": fp},
                "joint_improvement": fn <= 0 and fp <= 0 and (fn < 0 or fp < 0),
                "endpoint_cohorts": endpoint_cohorts([
                    corner_changes(row["snapshots"]["reference"][head], row["snapshots"]["candidate"][head])
                    for row in selected])}
    return result


def amendment_effect(before_rows, after_rows):
    """Own-reference effects within each arm; annotation does not force a TP."""
    need([row["image_id"] for row in before_rows] == [row["image_id"] for row in after_rows],
         "Reference amendment altered the photograph order")
    output, private = {}, []
    for before, after in zip(before_rows, after_rows):
        universe = {f"{before['image_id']}/R{i + 1:03}" for i in range(before["fronts"])}
        row = {"image_id": before["image_id"], "subgroup": before["subgroup"], "arms": {}}
        for role in ROLES:
            row["arms"][role] = {}
            for head in HEADS:
                old, new = before["snapshots"][role][head], after["snapshots"][role][head]
                change = compare(old, new)
                need(set(old["endpoints"]) <= set(new["endpoints"])
                     and set(old["pairs"]) <= set(new["pairs"]), "Original reference endpoints or pairs disappeared")
                previous_endpoints_unchanged = sum(value == new["endpoints"][key] for key, value in old["endpoints"].items())
                previous_pairs_unchanged = sum(value == new["pairs"][key] for key, value in old["pairs"].items())
                row["arms"][role][head] = {
                    "changes": change,
                    "delta": {key: new["score"][key] - old["score"][key] for key in METRIC_KEYS},
                    "newly_matched_existing_references": len(set(change["gained_reference_ids"]) & universe),
                    "lost_matched_existing_references": len(set(change["lost_reference_ids"]) & universe),
                    "matched_appended_references": len(set(new["owners"]) - universe),
                    "previous_endpoint_records": len(old["endpoints"]),
                    "previous_endpoint_records_unchanged": previous_endpoints_unchanged,
                    "previous_pair_records": len(old["pairs"]),
                    "previous_pair_records_unchanged": previous_pairs_unchanged}
        private.append(row)
    for group in GROUPS:
        selected = [row for row in private if group == "all30" or row["subgroup"] == group]
        output[group] = {}
        for head in HEADS:
            output[group][head] = {}
            for role in ROLES:
                items = [row["arms"][role][head] for row in selected]
                merged = change_summary([item["changes"] for item in items])
                counts = {key: sum(item[key] for item in items) for key in (
                    "newly_matched_existing_references", "lost_matched_existing_references",
                    "matched_appended_references", "previous_endpoint_records", "previous_endpoint_records_unchanged",
                    "previous_pair_records", "previous_pair_records_unchanged")}
                output[group][head][role] = {"delta": {key: sum(item["delta"][key] for item in items) for key in METRIC_KEYS},
                    "ownership_and_endpoint_changes": merged, **counts,
                    "all_previous_endpoint_records_unchanged": counts["previous_endpoint_records"] == counts["previous_endpoint_records_unchanged"],
                    "all_previous_pair_records_unchanged": counts["previous_pair_records"] == counts["previous_pair_records_unchanged"]}
    return output, private


def public_sensitivity_counts(summary):
    return {group: {head: {
        "controls": {role: {key: value["controls"][role]["metrics"][key] for key in METRIC_KEYS} for role in ROLES},
        "changes": value["changes"], "identity_transitions": value["identity_transitions"],
        "candidate_minus_reference": value["candidate_minus_reference"], "joint_improvement": value["joint_improvement"],
        "endpoint_cohorts": value["endpoint_cohorts"]}
        for head, value in heads.items()} for group, heads in summary.items()}


def verify_historical_aggregates(summary, compact):
    for head in HEADS:
        result = summary["all30"][head]
        need(result["changes"] == compact["evaluation"]["changes"][head], "Historical aggregate identity/error replay differs")
        for role in ROLES:
            need(result["controls"][role] == compact["evaluation"]["controls"][role][head],
                 "Historical aggregate fixed-.25 replay differs")
            for group in ("dominant", "other29"):
                metric = summary[group][head]["controls"][role]["metrics"]
                expected = compact["subgroups"][group]["counts"][role][head]
                need((metric["gold_count"], metric["fn"], metric["fp"])
                     == (expected["fronts"], expected["misses"], expected["total_extras"]),
                     "Historical subgroup fixed-.25 replay differs")


def immutable_bytes(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.is_file() and not path.is_symlink() and path.read_bytes() == raw,
             "Existing different private reference artifact is preserved")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def write_reference_copy(records, labels_root, destination, amendment):
    bindings = []
    for record in records:
        source = checked(relative_file(labels_root, record["label_relative_path"]), record["label_sha256"])
        changed = record["id"] == amendment["image_id"]
        raw = amendment["amended_bytes"] if changed else source.read_bytes()
        path = destination / record["label_relative_path"]
        need(path.resolve().is_relative_to(destination.resolve()), "Private reference path escapes its destination")
        immutable_bytes(path, raw)
        bindings.append({"id": record["id"], "sha256": digest(path), "bytes": len(raw),
                         "fronts": record["front_count"] + int(changed),
                         "label_relative_path": record["label_relative_path"]})
    immutable(destination / "reference-bindings.json", bindings)
    return bindings


def run(args):
    protocol = read(checked(args.protocol, args.protocol_sha256))
    validate_protocol(protocol)
    checked(__file__, protocol["inputs"]["analyzer_sha256"])
    for relative, expected in protocol["inputs"]["source_files_sha256"].items():
        checked(relative_file(ROOT, relative), expected)
    delta = read(checked(args.annotation_delta, protocol["inputs"]["annotation_delta_sha256"]))
    need(delta["user_adjudication_sha256"] == protocol["inputs"]["user_adjudication_sha256"],
         "Private user-adjudication binding differs")
    old_protocol, compact, records, original_gold, exports, traces, old_rows, authentication = authenticate(args)
    need(authentication["archive_sha256"] == protocol["inputs"]["archive_sha256"], "R154 archive binding differs")
    gold, amendment = prepare_amendment(protocol, delta, records, original_gold, args.labels_root)
    record = amendment["record"]
    variants = sensitivity_variants(amendment["added_reference"], amendment["operation"]["bbox_xyxy_px"],
                                    record["width"], record["height"], protocol["box_sensitivity"],
                                    delta.get("additional_sensitivity_boxes_xyxy_px", []))
    dominant = old_protocol["evaluation"]["dominant_image_sha256"]
    historical_rows, output_cache = [], {}
    arrays_checked = mapped_count = 0
    for record in records:
        image = record["id"]
        subgroup = "dominant" if record["image_sha256"] == dominant else "other29"
        need(old_rows[image]["subgroup"] == subgroup, "Predeclared photograph subgroup differs")
        row = {"image_id": image, "subgroup": subgroup, "fronts": len(original_gold[image]), "snapshots": {}}
        output_cache[image] = {}
        for role in ROLES:
            row["snapshots"][role], output_cache[image][role] = {}, {}
            frame = exports[role]["images"][image]
            path = args.return_dir / "work/exports" / role / ("full-decoder-" + image + ".npz")
            with np.load(path, allow_pickle=False) as arrays:
                need(set(arrays.files) == set(HEADS), "Saved dense head inventory differs")
                for head in HEADS:
                    array = arrays[head]
                    need(array.shape == (1, 11, 19320) and array.dtype == np.float32
                         and np.isfinite(array).all()
                         and sha_bytes(array.tobytes()) == traces[role][image]["heads"][head]["decoded_sha256"],
                         "Saved dense array differs from the authenticated original forward")
                    arrays_checked += 1
                    boxes, scores, points, _ = mapped_dense(array, head)
                    mapped_count += verify_mapped(boxes, scores, points, frame[head], frame, head)
                    predictions, owners = _head(frame, head, record["width"], record["height"])
                    identities = [role + "/" + owner for owner in owners]
                    snapshot = _snapshot(image, original_gold[image], predictions, identities, record["width"], record["height"])
                    need(canonical(snapshot) == canonical(old_rows[image]["snapshots"][role][head]),
                         "Historical full snapshot, owners or ordered endpoint errors differ")
                    row["snapshots"][role][head] = snapshot
                    output_cache[image][role][head] = (predictions, identities)
        historical_rows.append(row)
    need(arrays_checked == 120 and len(historical_rows) == 30
         and sum(row["subgroup"] == "dominant" for row in historical_rows) == 1,
         "Historical snapshot or subgroup census differs")
    historical = version_summary(historical_rows)
    verify_historical_aggregates(historical, compact)
    print("Authenticated all 120 historical fixed-.25 snapshots, owners and endpoint errors", flush=True)

    # Amended scoring starts only after every historical snapshot and aggregate
    # has passed. The accepted predictions and their order are reused exactly.
    amended_rows = []
    for record, old in zip(records, historical_rows):
        image = record["id"]
        row = {"image_id": image, "subgroup": old["subgroup"], "fronts": len(gold[image]), "snapshots": {}}
        for role in ROLES:
            row["snapshots"][role] = {}
            for head in HEADS:
                predictions, identities = output_cache[image][role][head]
                snapshot = _snapshot(image, gold[image], predictions, identities, record["width"], record["height"])
                if image != amendment["image_id"]:
                    need(canonical(snapshot) == canonical(old["snapshots"][role][head]),
                         "An unaffected photograph changed under the reference append")
                row["snapshots"][role][head] = snapshot
        amended_rows.append(row)
    amended = version_summary(amended_rows)
    effects, private_effects = amendment_effect(historical_rows, amended_rows)
    affected_index = next(index for index, row in enumerate(amended_rows) if row["image_id"] == amendment["image_id"])
    record = amendment["record"]
    public_variants, private_variants = [], []
    sensitivity_scored = 0
    for number, variant in enumerate(variants):
        variant_rows = list(amended_rows)
        if not variant["nominal"]:
            reference = [*gold[amendment["image_id"]][:-1], variant["reference"]]
            affected = deepcopy(amended_rows[affected_index])
            for role in ROLES:
                for head in HEADS:
                    predictions, identities = output_cache[amendment["image_id"]][role][head]
                    affected["snapshots"][role][head] = _snapshot(amendment["image_id"], reference, predictions, identities,
                                                                 record["width"], record["height"])
                    sensitivity_scored += 1
            variant_rows[affected_index] = affected
        summary = amended if variant["nominal"] else version_summary(variant_rows)
        variant_effects, private_variant_effects = amendment_effect(historical_rows, variant_rows)
        descriptor = {"variant": number, "family": variant["family"],
                      "edge_offsets_px": variant["edge_offsets_px"], "nominal": variant["nominal"]}
        public_variants.append({**descriptor, "groups": public_sensitivity_counts(summary), "amendment_effect": variant_effects})
        private_variants.append({**descriptor, "reference": variant["reference"],
                                "affected_snapshots": variant_rows[affected_index]["snapshots"],
                                "affected_effects": private_variant_effects[affected_index]})
    # Recheck the immutable source labels after all scoring and create a complete
    # private copy of the named new reference, never overwriting the old edition.
    bindings = write_reference_copy(records, args.labels_root, args.amended_labels_root, amendment)
    need(sum(row["fronts"] for row in bindings) == protocol["reference_versions"]["amended"]["fronts"],
         "Written amended reference census differs")
    need(not any(name in sys.modules for name in ("torch", "ultralytics", "cv2", "PIL")),
         "Unexpected model or image runtime import")
    snapshot_bindings = {version: sha_bytes(canonical(rows)) for version, rows in
                         (("historical", historical_rows), ("amended", amended_rows))}
    public = {"schema": "reference-amendment-r154-results-v1", "status": "complete", "date": protocol["date"],
        "protocol_sha256": args.protocol_sha256,
        "annotation_delta_sha256": protocol["inputs"]["annotation_delta_sha256"],
        "authentication": authentication,
        "source_sha256": {str(Path(__file__).relative_to(ROOT)): digest(__file__)},
        "reference_versions": protocol["reference_versions"],
        "reference_amendment": {"affected_photographs": 1, "appended_fronts": 1,
            "original_affected_rows_preserved_byte_for_byte": record["front_count"],
            "all_original_labels_verified_unchanged_after_replay": len(records),
            "existing_reference_point_slots_unchanged": True,
            "added_known_endpoints": protocol["amendment"]["added_known_endpoints"],
            "amended_reference_bindings_sha256": sha_bytes(canonical(bindings)),
            "affected_amended_label_sha256": amendment["operation"]["amended_label_sha256"],
            "confirmed_omitted_fronts": 1,
            "semantic_limit": "One separately adjudicated visible-front omission is appended. Matching still requires the unchanged IoU and ownership rules; semantic adjudication does not force a prediction to become a true positive or certify remaining unmatched outputs as physical background."},
        "execution": {"new_detector_forwards": 0, "training_updates": 0, "checkpoint_loads": 0, "image_decodes": 0,
            "threshold_search": False, "dense_arrays_authenticated": arrays_checked,
            "mapped_rows_exactly_verified": mapped_count, "historical_full_snapshots_exactly_replayed": 120,
            "amended_fixed_output_snapshots": 120, "unchanged_photograph_snapshots_verified": 116,
            "sensitivity_variants_including_nominal": len(variants), "additional_sensitivity_snapshots": sensitivity_scored,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__}},
        "fixed025": {"historical": {"reference_version": protocol["reference_versions"]["historical"]["name"],
                                     "snapshot_bindings_sha256": snapshot_bindings["historical"], "groups": historical},
                     "amended": {"reference_version": protocol["reference_versions"]["amended"]["name"],
                                  "snapshot_bindings_sha256": snapshot_bindings["amended"], "groups": amended},
                     "amendment_effect": effects},
        "box_sensitivity": {"enabled": protocol["box_sensitivity"]["enabled"],
            "design": protocol["box_sensitivity"].get("design"), "edge_order": list(BOX_EDGES), "variants": public_variants,
            "interpretation": "All frozen Cartesian edge-offset and explicit peer cases are reported without choosing a winner. They are not annotator uncertainty, probabilities, a continuous robustness certificate or a new corner annotation."},
        "score_frontier": {"enabled": False, "amended_reference_frontier_computed": False,
            "historical_R153_fronts": 910,
            "interpretation": "Published R153 intervals remain historical 910-front results. No amended interval or unreplayed historical R144 comparison is inferred."},
        "interpretation": {"primary": "Fixed-.25 missed fronts and total extras under each named reference edition.",
            "corners": "Secondary endpoint availability and paired errors; five and ten pixels remain descriptive checkpoints.",
            "independence": "The same reused C30 related footage is retained; this is a reference amendment and saved-output replay, not independent evaluation or another training run.",
            "ownership": "Reference identities are joined across arms. Prediction owner identifiers are local to the model and head; within-arm amendment reassignments are reported separately.",
            "adoption": "No model, threshold, output group or training admission is adopted."}}
    private = {"schema": "reference-amendment-r154-private-v1", "protocol_sha256": args.protocol_sha256,
        "annotation_delta_sha256": protocol["inputs"]["annotation_delta_sha256"], "public": public,
        "delta": delta, "reference_bindings": bindings,
        "per_image": {"historical": historical_rows, "amended": amended_rows},
        "amendment_effect": private_effects, "box_sensitivity": private_variants}
    immutable(args.private, private)
    public["private_ledger_sha256"] = digest(args.private)
    immutable(args.public, public)
    print("R154 frozen append and fixed-output replay complete; no operating policy selected", flush=True)
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--annotation-delta", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--return-dir", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--amended-labels-root", type=Path, required=True,
                        help="Separate private destination for the complete new reference edition")
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    args = parser.parse_args()
    for name in ("protocol", "annotation_delta", "archive", "return_dir", "labels_root", "amended_labels_root", "public", "private"):
        setattr(args, name, getattr(args, name).resolve())
    for name in ("annotation_delta", "private", "amended_labels_root"):
        need(not getattr(args, name).is_relative_to(ROOT.resolve()), "Private amendment artifacts must stay outside the repository")
    need(not args.amended_labels_root.is_relative_to(args.labels_root)
         and not args.labels_root.is_relative_to(args.amended_labels_root),
         "Amended reference destination must be separate from original labels")
    need(not args.public.is_relative_to(args.labels_root) and not args.private.is_relative_to(args.labels_root),
         "Replay outputs must not modify the original reference directory")
    run(args)


if __name__ == "__main__":
    main()

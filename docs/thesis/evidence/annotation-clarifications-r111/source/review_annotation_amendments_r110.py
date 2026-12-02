#!/usr/bin/env python3
"""Freeze reviewed R110 labels, then replay four fixed R104 output sets.

This is an evaluation-reference correction, with no model call or training-label
change. Existing instance IDs remain stable and supported additions are appended.
Run ``freeze`` only after coordinate adjudication; ``execute`` checks the receipt
before exporting labels or calculating revised recognition outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from run_corner_average_r58 import report, clipped_prediction_indices

ROOT = Path(__file__).resolve().parents[1]
PARENT = "data/reviews/fronts-2026-12-01-r102"
REFERENCE = "data/reviews/fronts-2026-12-02-r110"
W, H = 1280, 720
ROLES, HEADS = ("reference", "candidate"), ("one2one", "one2many")
SOURCE_FILES = ("scripts/pose_scoring.py", "scripts/evaluate_pose.py",
                "scripts/pose_checkpoint.py", "scripts/run_corner_average_r58.py",
                "scripts/audit_reflection_return.py")
FIXED_RETURN = {
    "evaluation/details.json.gz": "1d07bb3aec86c9b4e39730fcbf4a3f9fb563b24a8036100a14e9a37cf5d5acac",
    "evaluation/summary.json": "94add1259a806f81939fca7ba1e29c115a9cac49073e707f38fee5e8fb3e2226",
    "references/r102/manifest.json": "d3d5c1b57cda17f6d39564c2d86daef6c8432f1bfd7e8d093c4813294a093d00",
}
COUNT_KEYS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp")
FIELDS = tuple([f"bbox.{i}" for i in range(4)] +
               [f"point.{p}.{axis}" for p in range(2) for axis in range(3)])
OFFSETS = (-2, 0, 2)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encoded(value)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def git_blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def field_value(target, field):
    parts = field.split(".")
    return target["bbox_xyxy"][int(parts[1])] if parts[0] == "bbox" else \
        target["keypoints"][int(parts[1])][int(parts[2])]


def set_field(target, field, value):
    need(field in FIELDS, "Unsupported amended field: " + field)
    need(not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value),
         "Amended coordinates must be finite numbers")
    parts = field.split(".")
    if parts[0] == "bbox":
        need(0 <= value <= (W if int(parts[1]) % 2 == 0 else H), "Amended edge outside image")
        target["bbox_xyxy"][int(parts[1])] = value
    else:
        target["keypoints"][int(parts[1])][int(parts[2])] = value


def rid(image, index):
    return f"{image}/R{index + 1:03d}"


def row_index(reference_id):
    need(isinstance(reference_id, str) and re.fullmatch(r"R\d{3}", reference_id) is not None,
         "Use the local stable R identifier, for example R007")
    index = int(reference_id[1:]) - 1
    need(index >= 0, "Reference identifiers start at R001")
    return index


def normalized_tokens(target):
    x0, y0, x1, y1 = target["bbox_xyxy"]
    need(target["class_id"] == 0, "Only class zero is supported")
    tokens = ["0", *[f"{v:.12f}" for v in
        ((x0+x1)/(2*W), (y0+y1)/(2*H), (x1-x0)/W, (y1-y0)/H)]]
    for x, y, visible in target["keypoints"]:
        need(visible in (0, 2), "Corner flag must be zero or two")
        tokens.extend([f"{x/W:.12f}", f"{y/H:.12f}", str(int(visible))])
    return tokens


def validate_target(target, image, require_inside=False):
    need(set(target) == {"class_id", "bbox_xyxy", "keypoints"}, "Unexpected target fields")
    parsed = parse_pose_labels(" ".join(normalized_tokens(target)) + "\n", W, H, image)[0]
    if require_inside:
        x0, y0, x1, y1 = target["bbox_xyxy"]
        need(0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H, "New target must lie inside the frame")
    need(max(abs(field_value(target, f)-field_value(parsed, f)) for f in FIELDS) < 2e-8,
         "Unexpected normalized-coordinate serialization error")


def parent_inputs(repo, returned):
    bound = {}
    # A sparse checkout may not contain the label blobs. Use the saved return's
    # bytes only after checking both the repository index's Git object identity
    # and the pinned manifest's SHA-256, without triggering a remote lazy fetch.
    index = {}
    listing = subprocess.check_output(["git", "ls-files", "--stage", "-z", "--", PARENT], cwd=repo)
    for row in listing.decode().split("\0"):
        if row:
            info, path = row.split("\t", 1)
            mode, oid, stage = info.split()
            need(mode == "100644" and stage == "0", "Unexpected parent Git index entry")
            index[path] = oid
    for relative, expected in FIXED_RETURN.items():
        path = returned / relative
        need(sha(path) == expected, "Bound R104 evidence differs: " + relative)
        bound["return/"+relative] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    manifest_path = PARENT + "/manifest.json"
    manifest_bytes = (returned / "references/r102/manifest.json").read_bytes()
    need(git_blob_sha(manifest_bytes) == index.get(manifest_path), "Parent manifest Git blob differs")
    if (repo / manifest_path).is_file():
        need((repo / manifest_path).read_bytes() == manifest_bytes, "Local parent manifest differs")
    need(digest(manifest_bytes) == FIXED_RETURN["references/r102/manifest.json"], "Repository parent differs")
    parent = json.loads(manifest_bytes)
    bound["repo/"+PARENT+"/manifest.json"] = {"bytes": len(manifest_bytes), "sha256": digest(manifest_bytes)}
    originals = {}
    for image, item in sorted(parent["files"].items()):
        relative = PARENT + "/" + item["path"]
        data = (returned / "references/r102" / item["path"]).read_bytes()
        need(git_blob_sha(data) == index.get(relative), "Parent label Git blob differs: " + image)
        need(digest(data) == item["sha256"], "Parent label hash differs: " + image)
        if (repo / relative).is_file():
            need((repo / relative).read_bytes() == data, "Local parent label differs")
        originals[image] = data
        bound["repo/"+relative] = {"bytes": len(data), "sha256": digest(data), "git_blob_sha": index[relative]}
    for relative in SOURCE_FILES:
        data = (repo / relative).read_bytes()
        bound["repo/"+relative] = {"bytes": len(data), "sha256": digest(data)}
    return parent, originals, bound


def prepare_reference(parent, originals, mapping):
    """Create label bytes in memory; does not export files or score predictions."""
    need(mapping.get("parent_reference", PARENT) == PARENT, "Unexpected parent reference")
    amendments, additions = mapping.get("amendments", []), mapping.get("additions", [])
    changes = {}
    for kind, rows in (("amendment", amendments), ("addition", additions)):
        for row in rows:
            image, index = row["image"], row_index(row["reference_id"])
            need(image in originals, "Unknown source image: " + image)
            if "source_image_sha256" in row:
                need(row["source_image_sha256"] == parent["files"][image]["image_sha256"], "Marked source-image hash differs")
            need((image, index) not in changes, "Duplicate reference operation")
            need(bool(row.get("source_marks")) and bool(row.get("reason")), "Each edit requires marks and rationale")
            if "status" in row:
                need(row["status"] in ("accepted", "supported", "adopted"), "Unaccepted operation in edit list")
            changes[image, index] = kind, row
    before, after, output, records, files = {}, {}, {}, [], {}
    max_error = 0.0
    for image, original in sorted(originals.items()):
        before[image] = parse_pose_labels(original.decode(), W, H, image)
        lines = original.decode().splitlines(keepends=True)
        need(len(lines) == len(before[image]), "Blank rows would break stable reference IDs")
        old_n = len(lines)
        changed = sorted(index for (name, index), (kind, _) in changes.items() if name == image and kind == "amendment")
        appended = sorted(index for (name, index), (kind, _) in changes.items() if name == image and kind == "addition")
        need(all(index < old_n for index in changed), "Amendment does not identify an existing row")
        need(appended == list(range(old_n, old_n+len(appended))), "New reference IDs must append contiguously")
        for index in changed:
            row = changes[image, index][1]
            target = deepcopy(before[image][index])
            need(bool(row["fields"]), "Empty amendment")
            for field, value in row["fields"].items():
                set_field(target, field, value)
            validate_target(target, image)
            old_tokens = lines[index].strip().split()
            new_tokens = normalized_tokens(target)
            tokens = old_tokens.copy()
            touched = set()
            if any(k in row["fields"] for k in ("bbox.0", "bbox.2")):
                touched.update((1, 3))
            if any(k in row["fields"] for k in ("bbox.1", "bbox.3")):
                touched.update((2, 4))
            for field in row["fields"]:
                if field.startswith("point."):
                    _, point, axis = field.split(".")
                    touched.add(5+3*int(point)+int(axis))
            for token in touched:
                tokens[token] = new_tokens[token]
            need(all(tokens[t] == old_tokens[t] for t in range(11) if t not in touched), "Unmarked token changed")
            lines[index] = " ".join(tokens) + "\n"
            records.append({**row, "operation": "amendment", "before": before[image][index],
                            "after_requested": target, "serialized_token_indices": sorted(touched)})
        if appended and lines:
            need(lines[-1].endswith("\n"), "Appending requires an existing final newline; do not mutate old row bytes")
        for index in appended:
            row = changes[image, index][1]
            validate_target(row["target"], image, require_inside=True)
            lines.append(" ".join(normalized_tokens(row["target"])) + "\n")
            records.append({**row, "operation": "addition", "before": None,
                            "after_requested": deepcopy(row["target"])})
        data = "".join(lines).encode() if changed or appended else original
        after[image] = parse_pose_labels(data.decode(), W, H, image)
        need(len(after[image]) == old_n+len(appended), "Reference membership changed unexpectedly")
        for index in range(old_n):
            if index not in changed:
                need(lines[index] == original.decode().splitlines(keepends=True)[index]
                     and before[image][index] == after[image][index], "Unmarked reference changed")
        for row in records:
            if row["image"] != image:
                continue
            row["after"] = after[image][row_index(row["reference_id"])]
            error = max(abs(field_value(row["after"], f)-field_value(row["after_requested"], f)) for f in FIELDS)
            need(error < 2e-8, "Serialized reference differs from reviewed coordinates")
            max_error = max(max_error, error)
        files[image] = {"path": "labels/"+image+".txt", "bytes": len(data), "rows": len(after[image]),
                       "sha256": digest(data), "parent_sha256": digest(original),
                       "image_sha256": parent["files"][image]["image_sha256"],
                       "changed_rows": [i+1 for i in changed], "added_rows": [i+1 for i in appended]}
        output[image] = data
    groups = Counter(sum(p[2] == 2 for p in g["keypoints"]) for rows in after.values() for g in rows)
    manifest = {"schema": "visible-front-reference-r110-v1", "reference": "r110", "parent": PARENT,
        "development_only": True, "evaluation_only": True, "training_labels_modified": False,
        "expected_counts": {"images": len(after), "fronts": sum(map(len, after.values())),
            "changed_images": sum(bool(v["changed_rows"] or v["added_rows"]) for v in files.values()),
            "changed_existing_fronts": len(amendments), "added_fronts": len(additions), "deleted_fronts": 0,
            "complete_pairs": groups[2], "known_corners": groups[1]+2*groups[2],
            "known_corner_groups": {str(k): groups[k] for k in (0, 1, 2)}},
        "files": files, "amendments": records, "unresolved": mapping.get("unresolved", []),
        "serialization_max_absolute_error_px": max_error,
        "limits": ["Evaluation-reference edits do not change existing model predictions or training supervision.",
                   "All existing instance IDs and unamended row bytes are preserved; additions append stable IDs.",
                   "Unmarked normalized tokens are preserved, except the coupled center/extent tokens needed for a marked box axis.",
                   "Decimal serialization precision does not establish physical boundary precision.",
                   "Unresolved objects are retained as review questions, not automatically declared background."]}
    return before, after, output, manifest


def scalar_cases(mapping):
    rows = []
    for edit in mapping.get("amendments", []):
        for field in sorted(edit["fields"]):
            if field.startswith("bbox."):
                rows.append({"image": edit["image"], "reference_id": edit["reference_id"], "field": field,
                             "operation": "amendment"})
    for edit in mapping.get("additions", []):
        rows.extend({"image": edit["image"], "reference_id": edit["reference_id"], "field": f"bbox.{axis}",
                     "operation": "addition"} for axis in range(4))
    return rows


def freeze(args):
    parent, originals, bound = parent_inputs(args.repo, args.return_root)
    mapping = read(args.mapping)
    _, _, _, manifest = prepare_reference(parent, originals, mapping)
    bound["mapping"] = {"bytes": args.mapping.stat().st_size, "sha256": sha(args.mapping)}
    if args.attachment_manifest is not None:
        attachment_sha = sha(args.attachment_manifest)
        need(mapping.get("attachment_manifest_sha256", attachment_sha) == attachment_sha, "Attachment receipt differs")
        bound["attachment_manifest"] = {"bytes": args.attachment_manifest.stat().st_size, "sha256": attachment_sha}
    source_summary = read(args.return_root / "evaluation/summary.json")
    args.output.mkdir(parents=True, exist_ok=True)
    need(not (args.output / "protocol.json").exists(), "An existing protocol is preserved; use execute")
    sources = args.output / "source"
    sources.mkdir(exist_ok=True)
    (sources / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    for relative in SOURCE_FILES:
        (sources / Path(relative).name).write_bytes((args.repo / relative).read_bytes())
    scalar_count = len(scalar_cases(mapping))
    protocol = {"schema": "r110-reviewed-reference-replay-protocol-v1",
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_revised_outcome_scoring", "mapping_sha256": sha(args.mapping),
        "runner_sha256": sha(__file__), "inputs": bound,
        "parent_reference": PARENT, "new_reference": REFERENCE,
        "new_reference_counts": manifest["expected_counts"],
        "old_measurement": source_summary["measurement"]["references"]["r102"],
        "cohort": {"images": 20, "roles": list(ROLES), "heads": list(HEADS),
                   "role_meanings": {"reference": "supplied cassette initialization", "candidate": "generic pose initialization"}},
        "matching": {"matching_iou_inclusive": .5, "endpoint_confidence_inclusive": .5,
            "order": "Descending prediction confidence, then original prediction index",
            "assignment": "Highest IoU eligible unmatched same-class reference; ties by smallest reference index",
            "invalid_outputs": "Retain clipped nonpositive-area outputs as other extras using the established R58 adapter",
            "whole_image_replay": True, "no_new_score_filter_or_suppression": True,
            "nominal_gate": "Exact equality of all 80 saved per-image scores, 2632 reference cases, owner lists, extra records and all four aggregate records before revised scoring"},
        "sensitivity": {"enabled": not args.no_sensitivity, "offsets_px": list(OFFSETS),
            "coordinates": "Each amended box scalar and each of four new-box scalars, one at a time",
            "scalar_cases": scalar_cases(mapping), "other_labels_and_corners_fixed": True,
            "clip": [0, 0, W, H], "invalid_rule": "Record and skip nonpositive-area boxes",
            "interpretation": "Declared discrete transfer sensitivity; not measured annotator variance or probabilities"},
        "budget": {"old_image_scores": 80, "new_image_scores": 80,
            "maximum_sensitivity_image_scores": scalar_count * 3 * 4 if not args.no_sensitivity else 0,
            "independent_match_checks": "Every executed image score",
            "model_loads": 0, "model_forwards": 0, "backwards": 0, "optimizer_updates": 0,
            "training_label_changes": 0, "prediction_changes": 0},
        "limits": ["Marks were prompted by model failures on reused development images; this is retrospective review.",
                   "Model agreement does not independently certify physical ownership or target boundaries.",
                   "Changed error counts measure a revised reference, not newly learned detection ability.",
                   "Both favorable and adverse existing-reference and newly added-reference outcomes are retained."]}
    save(args.output / "protocol.json", protocol)
    save(args.output / "freeze.json", {"protocol_sha256": sha(args.output / "protocol.json"),
         "mapping_sha256": sha(args.mapping), "runner_sha256": sha(__file__),
         "frozen_utc": datetime.now(timezone.utc).isoformat(), "revised_scores_before_freeze": 0})
    print(json.dumps({"status": "frozen", "protocol_sha256": sha(args.output / "protocol.json"),
                      "new_reference_counts": manifest["expected_counts"], "box_scalar_cases": scalar_count}), flush=True)


def independent_overlap(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = max(0., a[2]-a[0])*max(0., a[3]-a[1]) + max(0., b[2]-b[0])*max(0., b[3]-b[1])-intersection
    return intersection/union if union else 0.


def valid_point(point):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in point) and \
        0 <= point[0] < W and 0 <= point[1] < H and point[2] >= .5


def independent_check(gold, predictions, score, cases):
    remaining = set(range(len(gold)))
    matched, overlaps = {}, {}
    for pi in sorted(range(len(predictions)), key=lambda k: (-predictions[k]["confidence"], k)):
        choices = [(independent_overlap(predictions[pi]["bbox_xyxy"], gold[gi]["bbox_xyxy"]), gi)
                   for gi in remaining if predictions[pi]["class_id"] == gold[gi]["class_id"]]
        choices = [(ov, gi) for ov, gi in choices if ov >= .5]
        if choices:
            ov, gi = min(choices, key=lambda pair: (-pair[0], pair[1]))
            remaining.remove(gi)
            matched[gi], overlaps[gi] = pi, ov
    expected = {m["gold_index"]: m["prediction_index"] for m in score["matches"]}
    need(matched == expected, "Independent assignment disagreement")
    need(sorted(remaining) == score["unmatched_gold_indices"], "Independent missed set disagreement")
    extra = [i for i in range(len(predictions)) if i not in matched.values()]
    duplicate = [pi for pi in extra if any(predictions[pi]["class_id"] == gold[gi]["class_id"]
                 and independent_overlap(predictions[pi]["bbox_xyxy"], gold[gi]["bbox_xyxy"]) >= .5 for gi in matched)]
    need(extra == score["unmatched_prediction_indices"] and duplicate == score["duplicate_prediction_indices"],
         "Independent extra-category disagreement")
    for m in score["matches"]:
        need(abs(m["iou"]-overlaps[m["gold_index"]]) < 1e-12, "Independent overlap disagreement")
    for case in cases:
        gi = case["reference_index"]
        if not all(p[2] == 2 for p in gold[gi]["keypoints"]):
            need(not case["within5"] and not case["within10"], "Incomplete reference counted as a complete pair")
            continue
        points = predictions[matched[gi]]["keypoints"] if gi in matched else None
        usable = points is not None and all(valid_point(p) for p in points)
        error = max(math.hypot(a[0]-b[0], a[1]-b[1]) for a, b in zip(points, gold[gi]["keypoints"])) if usable else None
        need(case["maximum_corner_error_px"] == error and case["within5"] == (error is not None and error <= 5)
             and case["within10"] == (error is not None and error <= 10), "Independent corner outcome disagreement")


def evaluate(gold, predictions, anchors):
    measurement, scores, cases = report(gold, predictions)
    measurement["detection"].pop("endpoint_errors_px", None)
    measurement["invalid_outputs"] = sum(len(clipped_prediction_indices(p)) for p in predictions.values())
    measurement["empty_image_outputs"] = sum(len(predictions[i]) for i, g in gold.items() if not g)
    measurement["known_corner_groups"] = {str(n): {"fronts": 0, "matched": 0} for n in (0, 1, 2)}
    owners, extras = [], []
    for case in cases:
        image, gi, pi = case["image"], case["reference_index"], case["prediction_index"]
        case["reference_id"], case["anchor"] = rid(image, gi), anchors[image][pi] if pi is not None else None
        corners = []
        if pi is not None:
            for slot, point in enumerate(gold[image][gi]["keypoints"]):
                if point[2] != 2:
                    continue
                predicted = predictions[image][pi]["keypoints"][slot]
                valid = valid_point(predicted)
                distance = math.hypot(predicted[0]-point[0], predicted[1]-point[1]) if valid else None
                corners.append({"slot": slot, "available": valid, "error_px": distance,
                                "within5": valid and distance <= 5, "within10": valid and distance <= 10})
        case["known_corner_outcomes"] = corners
        group = str(sum(p[2] == 2 for p in gold[image][gi]["keypoints"]))
        measurement["known_corner_groups"][group]["fronts"] += 1
        measurement["known_corner_groups"][group]["matched"] += case["detected"]
    for image, score in scores.items():
        independent_check(gold[image], predictions[image], score, [c for c in cases if c["image"] == image])
        matched = {m["gold_index"]: m["prediction_index"] for m in score["matches"]}
        for pi in score["duplicate_prediction_indices"]:
            eligible = [gi for gi in matched if predictions[image][pi]["class_id"] == gold[image][gi]["class_id"]
                        and _box_iou(predictions[image][pi]["bbox_xyxy"], gold[image][gi]["bbox_xyxy"]) >= .5]
            owners.append({"image": image, "prediction_index": pi, "anchor": anchors[image][pi],
                           "matched_reference_owners": [rid(image, gi) for gi in eligible]})
        for pi in score["unmatched_prediction_indices"]:
            extras.append({"image": image, "prediction_index": pi, "anchor": anchors[image][pi],
                           "category": "duplicate" if pi in score["duplicate_prediction_indices"] else "other",
                           "prediction": predictions[image][pi]})
    return measurement, {"per_image": scores, "cases": cases, "duplicate_owners": owners, "unmatched": extras}


def prediction_states(result, predictions, anchors):
    states = {}
    owners = {(r["image"], r["prediction_index"]): r["matched_reference_owners"] for r in result["duplicate_owners"]}
    for image, rows in predictions.items():
        score = result["per_image"][image]
        matched = {r["prediction_index"]: r["gold_index"] for r in score["matches"]}
        for pi in range(len(rows)):
            category = "matched" if pi in matched else "duplicate" if pi in score["duplicate_prediction_indices"] else "other"
            states[image, pi] = {"image": image, "prediction_index": pi, "anchor": anchors[image][pi], "category": category,
                "matched_reference_id": rid(image, matched[pi]) if pi in matched else None,
                "duplicate_owner_ids": sorted(owners.get((image, pi), []))}
    return states


def compare(old, new, predictions, anchors):
    a, b = [{c["reference_id"]: c for c in result["cases"]} for result in (old, new)]
    need(set(a) <= set(b), "An existing reference was removed")
    common, added = sorted(a), sorted(set(b)-set(a))
    before_states, after_states = [prediction_states(r, predictions, anchors) for r in (old, new)]
    need(set(before_states) == set(after_states), "Prediction membership changed")
    changes = {
        "existing_detection_gains": [k for k in common if not a[k]["detected"] and b[k]["detected"]],
        "existing_detection_losses": [k for k in common if a[k]["detected"] and not b[k]["detected"]],
        "new_reference_cases": [b[k] for k in added],
        "new_reference_detected": sum(b[k]["detected"] for k in added),
        "new_reference_missed": sum(not b[k]["detected"] for k in added),
        "retained_assignment_changes": [{"reference_id": k, "before_prediction_index": a[k]["prediction_index"],
            "before_anchor": a[k]["anchor"], "after_prediction_index": b[k]["prediction_index"], "after_anchor": b[k]["anchor"]}
            for k in common if a[k]["prediction_index"] != b[k]["prediction_index"]],
        "existing_pair_changes": {str(n): {"gains": [k for k in common if not a[k][f"within{n}"] and b[k][f"within{n}"]],
            "losses": [k for k in common if a[k][f"within{n}"] and not b[k][f"within{n}"]]} for n in (5, 10)},
        "changed_existing_case_states": [{"reference_id": k, "before": a[k], "after": b[k]} for k in common if a[k] != b[k]],
        "prediction_state_changes": [{"before": before_states[k], "after": after_states[k]}
                                      for k in sorted(before_states) if before_states[k] != after_states[k]]}
    return changes


def compact_counts(measurement):
    return {**{k: measurement["detection"][k] for k in COUNT_KEYS},
            "pairs5": measurement["pairs"]["within5"], "pairs10": measurement["pairs"]["within10"],
            "complete_pairs": measurement["pairs"]["eligible"], "invalid_outputs": measurement["invalid_outputs"]}


def sensitivity(gold, mapping, predictions, anchors, nominal_measurement, nominal_details):
    records, executed = [], 0
    for scalar in scalar_cases(mapping):
        image, gi = scalar["image"], row_index(scalar["reference_id"])
        field = scalar["field"]
        axis = int(field.split(".")[1])
        nominal = field_value(gold[image][gi], field)
        for offset in OFFSETS:
            target = deepcopy(gold[image])
            requested = nominal + offset
            clipped = min(max(requested, 0.), W if axis % 2 == 0 else H)
            target[gi]["bbox_xyxy"][axis] = clipped
            x0, y0, x1, y1 = target[gi]["bbox_xyxy"]
            valid = x1 > x0 and y1 > y0
            row = {**scalar, "full_reference_id": rid(image, gi), "offset_px": offset,
                   "nominal_value": nominal, "requested_value": requested, "clipped_value": clipped,
                   "was_clipped": requested != clipped, "valid": valid, "models": {}}
            if valid:
                for role in ROLES:
                    row["models"][role] = {}
                    for head in HEADS:
                        old = nominal_details[role][head]
                        measurement, result = evaluate({image: target}, {image: predictions[role][head][image]},
                                                       {image: anchors[role][head][image]})
                        executed += 1
                        old_image = {"per_image": {image: old["per_image"][image]},
                            "cases": [c for c in old["cases"] if c["image"] == image],
                            "duplicate_owners": [c for c in old["duplicate_owners"] if c["image"] == image],
                            "unmatched": [c for c in old["unmatched"] if c["image"] == image]}
                        change = compare(old_image, result, {image: predictions[role][head][image]},
                                         {image: anchors[role][head][image]})
                        aggregate = {k: nominal_measurement[role][head]["detection"][k] - old["per_image"][image][k]
                                     + result["per_image"][image][k] for k in COUNT_KEYS}
                        row["models"][role][head] = {"cohort_detection_counts": aggregate,
                            "image_measurement": measurement, "cases": result["cases"],
                            "per_image_score": result["per_image"][image], "changes": change}
            records.append(row)
    return {"schema": "r110-single-coordinate-sensitivity-v1", "offsets_px": list(OFFSETS),
            "one_scalar_at_a_time": True, "records": records, "image_matching_replays": executed,
            "independent_match_checks": executed,
            "limits": ["Each record perturbs only one reviewed scalar in the corrected whole-image reference.",
                       "Grid counts are not probabilities; offsets are not measured annotation error.",
                       "The nominal accepted correction is not selected using these score outcomes."]}


def execute(args):
    start = time.monotonic()
    protocol, receipt = read(args.output / "protocol.json"), read(args.output / "freeze.json")
    need(sha(args.output / "protocol.json") == receipt["protocol_sha256"], "Frozen protocol differs")
    need(sha(__file__) == protocol["runner_sha256"] == receipt["runner_sha256"], "Frozen runner differs")
    need(sha(args.mapping) == protocol["mapping_sha256"] == receipt["mapping_sha256"], "Frozen mapping differs")
    parent, originals, bound = parent_inputs(args.repo, args.return_root)
    bound["mapping"] = {"bytes": args.mapping.stat().st_size, "sha256": sha(args.mapping)}
    if "attachment_manifest" in protocol["inputs"]:
        need(args.attachment_manifest is not None, "The frozen attachment manifest is required")
        bound["attachment_manifest"] = {"bytes": args.attachment_manifest.stat().st_size, "sha256": sha(args.attachment_manifest)}
    need(bound == protocol["inputs"], "Frozen inputs differ")
    need(sha(args.output / "source" / Path(__file__).name) == sha(__file__), "Saved runner source differs")
    for relative in SOURCE_FILES:
        need(sha(args.output / "source" / Path(relative).name) == sha(args.repo / relative), "Saved dependency source differs")
    need(not any((args.output / p).exists() for p in ("summary.json", "replay-details.json.gz", "sensitivity.json.gz")),
         "Existing results preserved; a rerun needs a separately reviewed output directory")
    reference_output = args.reference_output or args.repo / REFERENCE
    need(not reference_output.exists(), "Existing reference preserved; never overwrite a reviewed reference")
    mapping = read(args.mapping)
    before, after, labels, manifest = prepare_reference(parent, originals, mapping)
    need(manifest["expected_counts"] == protocol["new_reference_counts"], "Reference generation changed")
    source = read(args.return_root / "evaluation/details.json.gz")
    predictions, anchors = source["predictions"], source["final_anchor_ids"]
    measurement = {"r102": {}, "r110": {}}
    details = {"r102": {}, "r110": {}}
    verification = {"old_image_records": 0, "old_reference_cases": 0, "old_extra_records": 0,
                    "old_duplicate_owner_sets": 0, "old_aggregate_records": 0, "independent_image_checks": 0}
    for role in ROLES:
        for ref in measurement:
            measurement[ref][role], details[ref][role] = {}, {}
        for head in HEADS:
            need(set(before) == set(predictions[role][head]) == set(anchors[role][head]), "Image set changed")
            for image, rows in predictions[role][head].items():
                need(len(rows) == len(anchors[role][head][image]) and all(p["confidence"] > .25 for p in rows),
                     "Saved output membership or score gate differs")
            m, d = evaluate(before, predictions[role][head], anchors[role][head])
            need(d == source["references"]["r102"][role][head], "Exact R104 saved record replay differs: "+role+"/"+head)
            need(m == protocol["old_measurement"][role][head], "Exact R104 aggregate replay differs")
            measurement["r102"][role][head], details["r102"][role][head] = m, d
            verification["old_image_records"] += len(d["per_image"])
            verification["old_reference_cases"] += len(d["cases"])
            verification["old_extra_records"] += len(d["unmatched"])
            verification["old_duplicate_owner_sets"] += len(d["duplicate_owners"])
            verification["old_aggregate_records"] += 1
            verification["independent_image_checks"] += len(d["per_image"])
    need(verification["old_image_records"] == 80 and verification["old_reference_cases"] == 2632,
         "Nominal gate cohort differs")
    save(args.output / "nominal-verification.json", {"status": "passed_before_revised_scoring", **verification,
         "counts": {r: {h: compact_counts(measurement["r102"][r][h]) for h in HEADS} for r in ROLES}})
    print("Nominal gate passed: 80 image records, 2632 reference cases, four aggregate records", flush=True)
    changes = {}
    for role in ROLES:
        changes[role] = {}
        for head in HEADS:
            m, d = evaluate(after, predictions[role][head], anchors[role][head])
            measurement["r110"][role][head], details["r110"][role][head] = m, d
            change = compare(details["r102"][role][head], d, predictions[role][head], anchors[role][head])
            old = measurement["r102"][role][head]["detection"]
            need(m["detection"]["fn"] == old["fn"] + change["new_reference_missed"]
                 + len(change["existing_detection_losses"])-len(change["existing_detection_gains"]), "Miss decomposition does not close")
            need(m["detection"]["prediction_count"] == old["prediction_count"], "Predictions changed")
            changes[role][head] = change
            verification["independent_image_checks"] += len(d["per_image"])
    sensitivity_result = sensitivity(after, mapping, predictions, anchors, measurement["r110"], details["r110"]) \
        if protocol["sensitivity"]["enabled"] else None
    if sensitivity_result is not None:
        need(sensitivity_result["image_matching_replays"] <= protocol["budget"]["maximum_sensitivity_image_scores"],
             "Sensitivity exceeded the frozen bound")
        save(args.output / "sensitivity.json.gz", sensitivity_result)
        verification["independent_image_checks"] += sensitivity_result["independent_match_checks"]
    manifest.update(mapping_sha256=sha(args.mapping), protocol_sha256=sha(args.output / "protocol.json"))
    for image, data in labels.items():
        dest = reference_output / "labels" / (image+".txt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    save(reference_output / "manifest.json", manifest)
    packed = {"schema": "r110-reference-replay-details-v1", "gold": {"r102": before, "r110": after},
              "predictions": predictions, "final_anchor_ids": anchors, "references": details, "changes": changes}
    save(args.output / "replay-details.json.gz", packed)
    summary = {"schema": "r110-reference-replay-summary-v1", "status": "completed",
        "development_only": True, "protocol_sha256": sha(args.output / "protocol.json"),
        "mapping_sha256": sha(args.mapping), "reference_manifest_sha256": sha(reference_output / "manifest.json"),
        "measurement": {"references": measurement}, "changes": changes,
        "counts": {ref: {role: {head: compact_counts(measurement[ref][role][head]) for head in HEADS}
                         for role in ROLES} for ref in measurement},
        "verification": verification, "new_reference_counts": manifest["expected_counts"],
        "work": {"old_image_scores": 80, "new_image_scores": 80,
            "sensitivity_image_scores": sensitivity_result["image_matching_replays"] if sensitivity_result else 0,
            "model_loads": 0, "model_forwards": 0, "backwards": 0, "optimizer_updates": 0,
            "training_label_changes": 0, "prediction_changes": 0},
        "runtime": {"python": platform.python_version(), "seconds": time.monotonic()-start},
        "artifact_sha256": {name: sha(args.output / name) for name in
            ("protocol.json", "freeze.json", "nominal-verification.json", "replay-details.json.gz")},
        "limits": protocol["limits"]}
    if sensitivity_result is not None:
        summary["artifact_sha256"]["sensitivity.json.gz"] = sha(args.output / "sensitivity.json.gz")
    save(args.output / "summary.json", summary)
    print(json.dumps({"status": "completed", "counts": summary["counts"], "work": summary["work"],
                      "seconds": summary["runtime"]["seconds"]}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "execute"))
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--return-root", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--attachment-manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-output", type=Path)
    p.add_argument("--no-sensitivity", action="store_true", help="Freeze without the one-scalar sensitivity")
    args = p.parse_args()
    (freeze if args.action == "freeze" else execute)(args)


if __name__ == "__main__":
    main()

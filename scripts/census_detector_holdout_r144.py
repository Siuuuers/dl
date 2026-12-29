#!/usr/bin/env python3
"""Replay a fixed R144 detector-heldout proposal census, without fitting.

The command reads only the thirty heldout TRAIN labels, an authenticated export
and its source-role metadata. The pure ``census_frames`` entry point supports
synthetic replay fixtures. It does not authenticate training or dataset scope;
the command's I/O boundary supplies those checks from the producer receipts.

Each alternate is appended separately. These reference-aware counterfactuals
are supervision diagnostics, never an oracle admission policy. No detector,
helper classifier, threshold search or development evaluation is invoked.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou, aggregate_scores, score_image


SCHEMA = "r144-detector-heldout-census-v1"
COUNT_KEYS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp",
              "visible_endpoints", "returned_endpoints", "missing_endpoints")
BINDING_KEYS = ("role_manifest_sha256", "source_manifest_sha256", "training_receipt_sha256",
                "model_sha256", "model_state_sha256")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _geometry_reason(prediction, width, height):
    box = prediction.get("bbox_xyxy")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return "malformed_box"
    if not all(_finite(x) for x in box):
        return "nonfinite_or_nonnumeric_box"
    if box[2] <= box[0] or box[3] <= box[1]:
        return "nonpositive_box_area"
    if not math.isfinite((box[2] - box[0]) * (box[3] - box[1])):
        return "nonfinite_box_area"
    if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
        return "outside_original_image"
    return None


def _head(frame, name, width, height):
    block = frame[name]
    predictions, anchors = block["predictions"], block["final_anchor_ids"]
    need(isinstance(predictions, list) and isinstance(anchors, list)
         and len(predictions) == len(anchors) <= 300, "Accepted head inventory differs")
    need(all(type(a) is int and a >= 0 for a in anchors) and len(set(anchors)) == len(anchors),
         "Native anchor IDs must be unique nonnegative integers within a head")
    for prediction in predictions:
        need(isinstance(prediction, Mapping) and type(prediction.get("class_id")) is int
             and prediction["class_id"] == 0, "Expected the single cassette class")
        confidence = prediction.get("confidence")
        need(_finite(confidence) and .25 < confidence <= 1, "Accepted score must be strictly above .25")
        points = prediction.get("keypoints")
        need(isinstance(points, (list, tuple)) and len(points) == 2
             and all(isinstance(p, (list, tuple)) and len(p) == 3 for p in points),
             "Expected two predicted corners")
        need(all(_finite(p[2]) and 0 <= p[2] <= 1 for p in points), "Invalid corner confidence")
        need(all(x is None or _finite(x) for p in points for x in p[:2]),
             "Unavailable corner coordinates must be null, not nonfinite JSON numbers")
    # A .50 postclip-suppressed head cannot retain two valid overlapping boxes
    # above that boundary. Native ordering/suppression provenance is separately
    # authenticated by the export receipt; this does not recreate native NMS.
    valid = [i for i, p in enumerate(predictions) if _geometry_reason(p, width, height) is None]
    need(all(_box_iou(predictions[i]["bbox_xyxy"], predictions[j]["bbox_xyxy"]) <= .5
             for offset, i in enumerate(valid) for j in valid[offset + 1:]),
         "Accepted head violates the fixed postclip IoU>.50 suppression boundary")
    return predictions, [f"{name}/A{anchor}" for anchor in anchors]


def _score(gold, predictions, width, height):
    """Use the established matcher; preserve invalid primary outputs as extras."""
    invalid = {i: reason for i, p in enumerate(predictions)
               if (reason := _geometry_reason(p, width, height)) is not None}
    valid = [i for i in range(len(predictions)) if i not in invalid]
    result = score_image(gold, [predictions[i] for i in valid], width, height, .5, .5)
    for pair in result["matches"]:
        pair["prediction_index"] = valid[pair["prediction_index"]]
    for key in ("unmatched_prediction_indices", "duplicate_prediction_indices", "other_fp_prediction_indices"):
        result[key] = [valid[i] for i in result[key]]
    for key in ("unmatched_prediction_indices", "other_fp_prediction_indices"):
        result[key] = sorted(result[key] + list(invalid))
    for key in ("prediction_count", "fp", "other_fp"):
        result[key] += len(invalid)
    result["invalid_prediction_reasons"] = invalid
    return result


def _snapshot(image, gold, predictions, identities, width, height):
    result = _score(gold, predictions, width, height)
    matched = {row["gold_index"]: row["prediction_index"] for row in result["matches"]}
    owners, endpoints, pairs = {}, {}, {}
    groups = {str(n): {"fronts": 0, "matched": 0, "missed": 0} for n in (0, 1, 2)}
    for gi, reference in enumerate(gold):
        reference_id = f"{image}/R{gi + 1:03}"
        pi = matched.get(gi)
        if pi is not None:
            owners[reference_id] = identities[pi]
        known = sum(point[2] == 2 for point in reference["keypoints"])
        group = groups[str(known)]
        group["fronts"] += 1
        group["matched" if pi is not None else "missed"] += 1
        errors = []
        for slot, (gx, gy, visible) in enumerate(reference["keypoints"]):
            if visible != 2:
                continue
            point = predictions[pi]["keypoints"][slot] if pi is not None else None
            available = bool(point is not None and point[2] >= .5
                             and all(_finite(x) for x in point[:2])
                             and 0 <= point[0] < width and 0 <= point[1] < height)
            error = math.hypot(point[0] - gx, point[1] - gy) if available else None
            endpoints[f"{reference_id}/K{slot}"] = {"available": available, "error_px": error}
            if available:
                errors.append(error)
        if known == 2:
            maximum = max(errors) if len(errors) == 2 else None
            pairs[reference_id] = {"available": maximum is not None,
                "within5": maximum is not None and maximum <= 5,
                "within10": maximum is not None and maximum <= 10}
    need(sum(row["available"] for row in endpoints.values()) == result["returned_endpoints"],
         "Secondary endpoint availability differs from the fixed scorer")
    return {"score": result, "owners": owners, "endpoints": endpoints, "pairs": pairs,
            "known_corner_groups": groups}


def compare_snapshots(before, after):
    """Record identity changes without assuming greedy matching is monotone."""
    old, new = before["owners"], after["owners"]
    gained, lost = sorted(set(new) - set(old)), sorted(set(old) - set(new))
    dtp = after["score"]["tp"] - before["score"]["tp"]
    dfp = after["score"]["fp"] - before["score"]["fp"]
    need(dtp == len(gained) - len(lost) and dfp == 1 - dtp,
         "Isolated-addition count identities differ")
    old_available = {k for k, v in before["endpoints"].items() if v["available"]}
    new_available = {k for k, v in after["endpoints"].items() if v["available"]}
    return {"delta_tp": dtp, "delta_fp": dfp, "gained_reference_ids": gained,
        "lost_reference_ids": lost,
        "counterfactual_useful": bool(gained and dtp >= 1 and not lost and dfp <= 0),
        "matching_reassignments": [{"reference_id": r, "before_prediction_id": old[r],
            "after_prediction_id": new[r]} for r in sorted(set(old) & set(new)) if old[r] != new[r]],
        "corner_changes": {
            "available_gained": sorted(new_available - old_available),
            "available_lost": sorted(old_available - new_available),
            "common_error_changes": [{"endpoint_id": k,
                "before_error_px": before["endpoints"][k]["error_px"],
                "after_error_px": after["endpoints"][k]["error_px"]}
                for k in sorted(old_available & new_available)
                if before["endpoints"][k]["error_px"] != after["endpoints"][k]["error_px"]],
            "pair_changes": {str(n): {
                "gained": sorted(k for k in before["pairs"] if not before["pairs"][k][f"within{n}"]
                                 and after["pairs"][k][f"within{n}"]),
                "lost": sorted(k for k in before["pairs"] if before["pairs"][k][f"within{n}"]
                               and not after["pairs"][k][f"within{n}"])} for n in (5, 10)}}}


def support_gate(positive_proposals, positive_photos, negative_photos):
    if positive_proposals == 0:
        status = "closed_fixed_candidate_family"
    elif positive_photos == 1:
        status = "sparse_single_positive_photo_diagnostic"
    elif positive_photos >= 2 and negative_photos >= 2:
        status = "minimal_photo_support_only"
    else:
        status = "insufficient_negative_photo_support"
    return {"status": status, "positive_proposals": positive_proposals,
        "positive_photographs": positive_photos, "negative_photographs": negative_photos,
        "statistical_adequacy_established": False, "helper_fitting_authorized_by_gate": False,
        "automatic_crossfit_launch": False,
        "meaning": "Two photographs per class is only a minimum for possible photograph-separated supervision; it is not a statistical sample-size guarantee or independent-video evidence."}


def census_frames(frames, gold, dimensions):
    """Pure CPU replay on already exported frames; never load or execute a model."""
    need(isinstance(frames, Mapping) and frames and set(frames) == set(gold) == set(dimensions),
         "Frame, reference and dimension inventories must be identical and nonempty")
    rows, ledger, photos, scores = [], [], [], []
    groups = {str(n): Counter() for n in (0, 1, 2)}
    known_by_reference, baseline_pairs = {}, Counter()
    for image, frame in sorted(frames.items()):
        width, height = dimensions[image]
        need(type(width) is int and type(height) is int and min(width, height) > 0,
             "Original dimensions must be positive integers")
        primary, primary_ids = _head(frame, "one2one", width, height)
        alternate, alternate_ids = _head(frame, "one2many", width, height)
        before = _snapshot(image, gold[image], primary, primary_ids, width, height)
        scores.append(before["score"])
        for n, group in before["known_corner_groups"].items():
            groups[n].update(group)
        for gi, reference in enumerate(gold[image]):
            known_by_reference[f"{image}/R{gi + 1:03}"] = sum(p[2] == 2 for p in reference["keypoints"])
        baseline_pairs["eligible"] += len(before["pairs"])
        for key in ("available", "within5", "within10"):
            baseline_pairs[key] += sum(p[key] for p in before["pairs"].values())
        valid_primary = [i for i, p in enumerate(primary) if _geometry_reason(p, width, height) is None]
        counts = Counter()
        for index, (proposal, prediction_id) in enumerate(zip(alternate, alternate_ids)):
            entry = {"image": image, "prediction_id": prediction_id, "alternate_index": index,
                     "proposal": proposal}
            reason = _geometry_reason(proposal, width, height)
            if reason is not None:
                ledger.append({**entry, "eligibility": "invalid_geometry", "reason": reason})
                counts["invalid_alternate_proposals"] += 1
                continue
            overlaps = [(primary_ids[i], _box_iou(proposal["bbox_xyxy"], primary[i]["bbox_xyxy"]))
                        for i in valid_primary]
            maximum_primary = max((value for _, value in overlaps), default=0.)
            conflicts = [identity for identity, value in overlaps if value > .5]
            if conflicts:
                ledger.append({**entry, "eligibility": "primary_conflict",
                    "primary_maximum_iou": maximum_primary, "conflicting_primary_prediction_ids": conflicts})
                counts["primary_conflicting_proposals"] += 1
                continue
            after = _snapshot(image, gold[image], primary + [proposal], primary_ids + [prediction_id], width, height)
            delta = compare_snapshots(before, after)
            ious = [_box_iou(proposal["bbox_xyxy"], reference["bbox_xyxy"]) for reference in gold[image]]
            owners = [f"{image}/R{gi + 1:03}" for gi, value in enumerate(ious) if value >= .5]
            maximum_reference = max(ious, default=0.)
            added_reference = next((r for r, owner in after["owners"].items() if owner == prediction_id), None)
            label = int(delta["counterfactual_useful"]) if len(owners) <= 1 else None
            # A positive supervision row additionally needs exactly one owner.
            if label == 1 and len(owners) != 1:
                label = None
            category = ("matched_reference_loss" if delta["lost_reference_ids"] else
                        "incremental_recovery" if delta["counterfactual_useful"] else
                        "inadequate_localization" if maximum_reference < .5 else
                        "redundant_match_reassignment" if added_reference is not None else
                        "adequate_but_unmatched_duplicate")
            row = {**entry, "eligibility": "residual_candidate", "primary_maximum_iou": maximum_primary,
                "maximum_reference_iou": maximum_reference, "eligible_reference_ids": owners,
                "adequate_owner": "none" if not owners else "unique" if len(owners) == 1 else "multiple",
                "reference_overlap_category": "zero_intersection" if maximum_reference == 0 else
                    "positive_below_matching_threshold" if maximum_reference < .5 else "adequate_overlap",
                "before": {k: before["score"][k] for k in COUNT_KEYS},
                "after": {k: after["score"][k] for k in COUNT_KEYS},
                "matched_reference_for_added_proposal": added_reference,
                "usefulness_label": label, "category": category, **delta}
            rows.append(row)
            ledger.append({k: row[k] for k in ("image", "prediction_id", "alternate_index", "eligibility")})
            counts["eligible_isolated_additions"] += 1
            counts["positive_proposals" if label == 1 else "negative_proposals" if label == 0
                   else "ambiguous_proposals"] += 1
        photos.append({"image": image, "fronts": len(gold[image]), "empty": not gold[image],
            "baseline": {k: before["score"][k] for k in COUNT_KEYS},
            "baseline_owners": before["owners"], "baseline_endpoints": before["endpoints"],
            "known_corner_groups": before["known_corner_groups"],
            "invalid_primary_outputs": [{"prediction_id": primary_ids[i], "reason": reason}
                for i, reason in sorted(before["score"]["invalid_prediction_reasons"].items())],
            "accepted_alternate_proposals": len(alternate), **dict(counts)})
    positives = [r for r in rows if r["usefulness_label"] == 1]
    negatives = [r for r in rows if r["usefulness_label"] == 0]
    positive_photos, negative_photos = {r["image"] for r in positives}, {r["image"] for r in negatives}
    multiplicity = Counter(r for row in positives for r in row["gained_reference_ids"])
    for n, group in groups.items():
        group["distinct_recoverable_references"] = sum(known_by_reference[r] == int(n) for r in multiplicity)
        group["useful_proposal_reference_events"] = sum(value for r, value in multiplicity.items()
                                                       if known_by_reference[r] == int(n))
    summary = {"photographs": len(photos), "fronts": sum(len(v) for v in gold.values()),
        "baseline_primary": aggregate_scores(scores), "baseline_pairs": dict(baseline_pairs),
        "known_corner_subgroups": {k: dict(v) for k, v in groups.items()},
        "accepted_alternate_proposals": sum(len(f["one2many"]["predictions"]) for f in frames.values()),
        "eligibility_counts": dict(Counter(r["eligibility"] for r in ledger)),
        "isolated_addition_categories": dict(Counter(r["category"] for r in rows)),
        "positive_proposals": len(positives), "distinct_recoverable_references": len(multiplicity),
        "positive_photographs": len(positive_photos), "negative_proposals": len(negatives),
        "negative_photographs": len(negative_photos),
        "negative_overlap_categories": dict(Counter(r["reference_overlap_category"] for r in negatives)),
        "ambiguous_owner_proposals": sum(r["adequate_owner"] == "multiple" for r in rows),
        "ambiguous_owner_useful_counterfactuals": sum(r["adequate_owner"] == "multiple"
            and r["counterfactual_useful"] for r in rows),
        "candidates_with_reference_losses": sum(bool(r["lost_reference_ids"]) for r in rows),
        "lost_reference_events": sum(len(r["lost_reference_ids"]) for r in rows),
        "empty_photographs": [p["image"] for p in photos if p["empty"]],
        "empty_primary_outputs": sum(p["baseline"]["prediction_count"] for p in photos if p["empty"]),
        "empty_alternate_outputs": sum(p["accepted_alternate_proposals"] for p in photos if p["empty"]),
        "empty_residual_negatives": sum(r["image"] in {p["image"] for p in photos if p["empty"]}
                                       for r in negatives)}
    return {"schema": SCHEMA, "status": "completed", "source_scope_authenticated": False,
        "work": {"detector_forwards": 0, "helper_fits": 0, "threshold_search": False,
                 "isolated_counterfactuals": len(rows), "combined_oracle_policy_constructed": False},
        "candidate_rule": "Unchanged accepted alternate score>.25, valid original-image box and no IoU>.50 conflict with any valid protected primary box; fixed exported postclip suppression.",
        "positive_definition": "Exactly one adequate reference owner (IoU>=.50), at least one newly matched reference, no lost matched identity and no increase in total extras after one isolated addition.",
        "negative_meaning": "Unambiguous non-useful proposal, including inadequate and unnecessary boxes; not a physical-background label.",
        "summary": summary, "support_gate": support_gate(len(positives), len(positive_photos), len(negative_photos)),
        "positive_photograph_ids": sorted(positive_photos), "negative_photograph_ids": sorted(negative_photos),
        "reference_opportunity_multiplicity": [{"reference_id": r, "known_corners": known_by_reference[r],
            "useful_proposals": n} for r, n in sorted(multiplicity.items())],
        "per_photo": photos, "eligibility_ledger": ledger, "proposals": rows,
        "limits": ["Isolated useful additions do not establish that their union is useful or implementable by a classifier.",
            "Distinct photographs from the same video are not independent recordings.",
            "The census cannot identify a causal detector-exposure effect or establish a recognition improvement.",
            "A zero-positive result closes only this fixed checkpoint, pool and supervision family; it does not rule out other candidate generators.",
            "The planning gate is not an accuracy guarantee, statistical power calculation or permission to fit a helper."]}


def authenticated_census(args):
    need(not args.output.exists(), "Existing output preserved; choose a new census path")
    roles, exported = read(args.roles), read(args.export)
    receipt_path = args.receipt or args.export.with_name("receipt.json")
    receipt = read(receipt_path)
    need(roles.get("schema") == "r144-detector-holdout-data-v1", "Unexpected role-manifest schema")
    need(exported.get("schema") == "r144-heldout-proposals-v1" and exported.get("mode") == "heldout"
         and exported.get("reference_labels_used") is False, "Expected label-free R144 heldout export")
    need(receipt.get("status") == "complete" and receipt.get("mode") == "heldout"
         and receipt.get("failure", "missing") is None and receipt.get("labels_read") is False
         and receipt.get("actual_forward_calls") == receipt.get("completed_images") == 30
         and receipt.get("model_state_unchanged") is True
         and receipt.get("final_200_pass_training_validated") is True,
         "Export receipt does not authenticate a complete frozen final-200-pass heldout export")
    for key in BINDING_KEYS:
        value = exported.get(key)
        need(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
             and receipt.get(key) == value, "Export/receipt binding differs: " + key)
    need(receipt.get("output_sha256", {}).get(args.export.name) == sha(args.export), "Export checksum differs")
    need(exported["role_manifest_sha256"] == sha(args.roles)
         and exported["source_manifest_sha256"] == roles["source_manifest_sha256"], "Source role binding differs")
    manifest_path = args.train_data / "train-manifest.json"
    need(sha(manifest_path) == roles["source_manifest_sha256"], "Source TRAIN manifest checksum differs")
    manifest = read(manifest_path)
    source = {row["id"]: row for row in manifest["images"]}
    fit, heldout = roles["split"]["detector_fit"], roles["split"]["heldout"]
    records = {row["id"]: row for row in roles["records"]}
    need(len(fit) == len(set(fit)) == 113 and len(heldout) == len(set(heldout)) == 30
         and not set(fit) & set(heldout) and set(fit) | set(heldout) == set(source) == set(records)
         and len(source) == len(manifest["images"]) == len(roles["records"]) == 143,
         "R144 global TRAIN/role inventory differs")
    need(set(exported["images"]) == set(heldout), "Only all thirty heldout TRAIN frames may be replayed")
    gold, dimensions, label_hashes = {}, {}, {}
    for image in sorted(heldout):
        record, original = records[image], source[image]
        need(record["role"] == "heldout" and original["split"] == "train", "A heldout source is not TRAIN")
        need(all(record[k] == original[k] for k in ("label_file", "image_file", "label_sha256", "image_sha256")),
             "Role record no longer matches authenticated TRAIN metadata")
        relative = Path(record["label_relative_path"])
        need(relative.parts == ("labels", image + ".txt") and record["label_file"] == relative.name,
             "Heldout label path differs from its identity")
        label = (args.train_data / relative).resolve()
        need(label.is_relative_to(args.train_data.resolve()), "Heldout label escapes its source directory")
        need(sha(label) == record["label_sha256"], "Heldout label checksum differs: " + image)
        width, height = record["width"], record["height"]
        gold[image] = parse_pose_labels(label.read_text(), width, height, image)
        counts = Counter(str(sum(p[2] == 2 for p in r["keypoints"])) for r in gold[image])
        need(len(gold[image]) == record["front_count"] and (not gold[image]) == record["empty"]
             and all(counts[str(n)] == record["corner_counts"][str(n)] for n in (0, 1, 2)),
             "Heldout role label census differs: " + image)
        dimensions[image], label_hashes[image] = (width, height), sha(label)
    result = census_frames(exported["images"], gold, dimensions)
    result.update(created_at_utc=datetime.now(timezone.utc).isoformat(), source_scope_authenticated=True,
        input_sha256={"role_manifest": sha(args.roles), "export": sha(args.export),
            "export_receipt": sha(receipt_path), "source_manifest": sha(manifest_path),
            "heldout_labels": label_hashes, **{k: exported[k] for k in BINDING_KEYS[2:]}},
        source_sha256={name: sha(Path(__file__).with_name(name)) for name in
            (Path(__file__).name, "evaluate_pose.py", "pose_checkpoint.py", "pose_scoring.py")})
    result["work"].update(heldout_labels_read=30, detector_fit_labels_read=0,
                          development_images_or_labels_read=False, images_read=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = authenticated_census(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0) if str(args.output).endswith(".gz") else raw)
    print(json.dumps({"status": result["status"], "summary": result["summary"],
                      "support_gate": result["support_gate"]}, indent=2))


if __name__ == "__main__":
    main()

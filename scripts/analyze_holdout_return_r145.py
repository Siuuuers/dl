#!/usr/bin/env python3
"""Authenticate and replay the R144 return without loading a detector.

The public result contains only aggregates and content hashes. The optional
private result retains photograph and prediction identities for independent
audit; it must be written outside the repository. The three fixed controls
are descriptive and do not select or deploy an inference policy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
from statistics import median
import zipfile

from census_detector_holdout_r144 import BINDING_KEYS, _geometry_reason, _head, _snapshot, census_frames
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou, aggregate_scores


ROOT = Path(__file__).resolve().parents[1]
CAPSULE_SHA = "2eaa60c5cab5b1718381fc95e7fd59eaac08545c55fc73a9a0ddb3c6f3ef3693"
CONTROLS = ("primary", "alternate", "primary_plus_all_residuals")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_json(raw, compressed=False):
    return json.loads(gzip.decompress(raw) if compressed else raw)


def canonical(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def safe_members(archive):
    names = archive.namelist()
    need(len(names) == len(set(names)), "Duplicate ZIP member")
    need(all(not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts
             and "\\" not in n and not n.endswith("/") for n in names), "Unsafe ZIP inventory")
    return set(names)


def authenticate(native_path, capsule_path, protocol_path):
    protocol_raw = protocol_path.read_bytes()
    protocol = load_json(protocol_raw)
    need(protocol["schema"] == "r145-cached-return-analysis-protocol-v1"
         and protocol["controls_are_descriptive_not_policy_selection"] is True
         and protocol["fixed_rules"] == {"confidence_strictly_greater_than": .25,
             "matching_iou_at_least": .5, "no_additional_suppression_or_score_changes": True,
             "primary_conflict_iou_strictly_greater_than": .5}, "Declared fixed rules differ")
    raw = native_path.read_bytes()
    need(len(raw) == protocol["native_diagnostic_bytes"]
         and sha(raw) == protocol["native_diagnostic_sha256"], "Native archive differs from declaration")
    with zipfile.ZipFile(native_path) as archive:
        names = safe_members(archive)
        inventory_raw = archive.read("inventory.json")
        inventory = load_json(inventory_raw)
        need(len(inventory) == protocol["native_inventory_entries"]
             and names == set(inventory) | {"inventory.json"}, "Native inventory differs")
        for name, record in inventory.items():
            value = archive.read(name)
            need(len(value) == record["bytes"] and sha(value) == record["sha256"], "Native member checksum differs")
        selected = {name: archive.read(name) for name in (
            "work/inputs/audit.json", "work/inputs/train-manifest.json", "work/census.json.gz",
            "work/heldout-export/proposals.json.gz", "work/heldout-export/receipt.json",
            "work/heldout-export/traces.json", "work/runs/train/receipt.json", "source.json")}
    roles = load_json(selected["work/inputs/audit.json"])
    manifest = load_json(selected["work/inputs/train-manifest.json"])
    original = load_json(selected["work/census.json.gz"], True)
    exported = load_json(selected["work/heldout-export/proposals.json.gz"], True)
    receipt = load_json(selected["work/heldout-export/receipt.json"])
    source = load_json(selected["source.json"])
    need(source["source_commit"] == protocol["r144_source_commit"], "Original source commit differs")
    need(roles["schema"] == "r144-detector-holdout-data-v1"
         and exported["schema"] == "r144-heldout-proposals-v1"
         and original["schema"] == "r144-detector-heldout-census-v1", "Unexpected native schema")
    need(receipt["status"] == "complete" and receipt["mode"] == exported["mode"] == "heldout"
         and receipt["failure"] is None and receipt["labels_read"] is False
         and exported["reference_labels_used"] is False
         and receipt["actual_forward_calls"] == receipt["completed_images"] == receipt["requested_images"] == 30
         and receipt["optimizer_updates"] == 0 and receipt["model_state_unchanged"] is True
         and receipt["final_200_pass_training_validated"] is True, "Incomplete native export")
    for key in BINDING_KEYS:
        need(exported[key] == receipt[key], "Export receipt binding differs")
    need(receipt["model_state_after_sha256"] == receipt["model_state_sha256"], "Export state changed")
    expected_bindings = {
        "role_manifest": sha(selected["work/inputs/audit.json"]),
        "source_manifest": sha(selected["work/inputs/train-manifest.json"]),
        "export": sha(selected["work/heldout-export/proposals.json.gz"]),
        "export_receipt": sha(selected["work/heldout-export/receipt.json"]),
        "training_receipt_sha256": sha(selected["work/runs/train/receipt.json"]),
        "model_sha256": receipt["model_sha256"], "model_state_sha256": receipt["model_state_sha256"],
    }
    need(all(original["input_sha256"][k] == v for k, v in expected_bindings.items()), "Original census binding differs")
    need(exported["role_manifest_sha256"] == expected_bindings["role_manifest"]
         and exported["source_manifest_sha256"] == roles["source_manifest_sha256"] == expected_bindings["source_manifest"]
         and exported["training_receipt_sha256"] == expected_bindings["training_receipt_sha256"], "Source chain differs")
    for name in ("proposals.json.gz", "traces.json"):
        need(receipt["output_sha256"][name] == sha(selected["work/heldout-export/" + name]), "Export output checksum differs")
    for name, expected in original["source_sha256"].items():
        need(sha(Path(__file__).with_name(name).read_bytes()) == expected
             and source["files_sha256"]["scripts/" + name] == expected, "Fixed scoring source differs")
    fit, heldout = roles["split"]["detector_fit"], roles["split"]["heldout"]
    records = {r["id"]: r for r in roles["records"]}
    source_records = {r["id"]: r for r in manifest["images"]}
    need(len(fit) == len(set(fit)) == 113 and len(heldout) == len(set(heldout)) == 30
         and not set(fit) & set(heldout) and set(fit) | set(heldout) == set(records) == set(source_records)
         and len(records) == len(roles["records"]) == len(source_records) == len(manifest["images"]) == 143,
         "Role inventory differs")
    need(set(exported["images"]) == set(heldout), "Export is not exactly C30")
    capsule_raw = capsule_path.read_bytes()
    need(sha(capsule_raw) == CAPSULE_SHA, "Original label capsule differs")
    gold, dimensions, label_hashes = {}, {}, {}
    with zipfile.ZipFile(capsule_path) as archive:
        safe_members(archive)
        need(archive.read("train-manifest.json") == selected["work/inputs/train-manifest.json"], "Capsule manifest differs")
        for image in sorted(heldout):
            record, source_record = records[image], source_records[image]
            need(record["role"] == "heldout" and source_record["split"] == "train"
                 and all(record[k] == source_record[k] for k in ("label_file", "image_file", "label_sha256", "image_sha256")),
                 "Heldout record differs")
            need(record["label_relative_path"] == "labels/" + image + ".txt", "Unexpected heldout label path")
            label_raw = archive.read(record["label_relative_path"])
            need(sha(label_raw) == record["label_sha256"] == original["input_sha256"]["heldout_labels"][image],
                 "Heldout label checksum differs")
            width, height = record["width"], record["height"]
            need(type(width) is int and type(height) is int and min(width, height) > 0, "Invalid dimensions")
            gold[image] = parse_pose_labels(label_raw.decode(), width, height, "authenticated heldout label")
            counts = Counter(str(sum(p[2] == 2 for p in r["keypoints"])) for r in gold[image])
            need(len(gold[image]) == record["front_count"] and bool(not gold[image]) == record["empty"]
                 and all(counts[str(n)] == record["corner_counts"][str(n)] for n in (0, 1, 2)), "Label census differs")
            dimensions[image], label_hashes[image] = (width, height), sha(label_raw)
    replay = census_frames(exported["images"], gold, dimensions)
    for key, value in replay.items():
        if key == "source_scope_authenticated":
            need(original[key] is True, "Original census scope was not authenticated")
        elif key == "work":
            need(all(original[key][k] == v for k, v in value.items()), "Original census work differs")
        else:
            need(original[key] == value, "Full census replay differs: " + key)
    need(original["work"]["heldout_labels_read"] == 30 and original["work"]["detector_fit_labels_read"] == 0
         and original["work"]["development_images_or_labels_read"] is False
         and original["work"]["images_read"] == 0, "Original census I/O scope differs")
    return exported, gold, dimensions, replay, {
        "native_archive_sha256": sha(raw), "native_archive_bytes": len(raw),
        "native_inventory_sha256": sha(inventory_raw), "native_inventory_members_verified": len(inventory),
        "source_capsule_sha256": CAPSULE_SHA, "heldout_label_files_verified_and_parsed": len(label_hashes),
        "heldout_label_hash_map_sha256": sha(canonical(label_hashes)),
        "protocol_sha256": sha(protocol_raw), "bindings": expected_bindings,
        "fixed_scorer_sources_sha256": original["source_sha256"],
        "original_census_sha256": sha(selected["work/census.json.gz"]),
        "full_original_census_reproduced_exactly": True,
        "weights_independently_read_or_hashed": False,
        "model_hash_interpretation": "Receipt and export binding only; no model tensor loading or new hash of full model bytes in this replay.",
    }


def concentration(counts):
    counts = sorted((n for n in counts if n), reverse=True)
    total = sum(counts)
    return {"counts_descending": counts, "total": total, "photographs": len(counts),
            "largest_photo_share": counts[0] / total if total else None,
            "inverse_herfindahl": total * total / sum(n * n for n in counts) if total else None,
            "interpretation": "Descriptive count concentration; not effective independent sample size."}


def compare(before, after):
    old, new = before["owners"], after["owners"]
    gained, lost = sorted(set(new) - set(old)), sorted(set(old) - set(new))
    reassigned = [{"reference_id": r, "before": old[r], "after": new[r]}
                  for r in sorted(set(old) & set(new)) if old[r] != new[r]]
    old_available = {k for k, v in before["endpoints"].items() if v["available"]}
    new_available = {k for k, v in after["endpoints"].items() if v["available"]}
    common_changes = [{"endpoint_id": k, "before": before["endpoints"][k]["error_px"],
                       "after": after["endpoints"][k]["error_px"]}
                      for k in sorted(old_available & new_available)
                      if before["endpoints"][k]["error_px"] != after["endpoints"][k]["error_px"]]
    need(after["score"]["tp"] - before["score"]["tp"] == len(gained) - len(lost), "Identity/count delta differs")
    return {"gained_reference_ids": gained, "lost_reference_ids": lost, "reassignments": reassigned,
            "same_owner_references": sum(old[r] == new[r] for r in set(old) & set(new)),
            "available_endpoints_gained": sorted(new_available - old_available),
            "available_endpoints_lost": sorted(old_available - new_available),
            "common_endpoint_error_changes": common_changes,
            "pair_changes": {key: {"gained": sorted(k for k in before["pairs"] if not before["pairs"][k][key] and after["pairs"][k][key]),
                                    "lost": sorted(k for k in before["pairs"] if before["pairs"][k][key] and not after["pairs"][k][key])}
                             for key in ("available", "within5", "within10")}}


def score_summary(snapshots):
    aggregate = aggregate_scores([s["score"] for s in snapshots])
    aggregate.pop("endpoint_errors_px")
    pairs = {"eligible": sum(len(s["pairs"]) for s in snapshots)}
    pairs.update({key: sum(row[key] for s in snapshots for row in s["pairs"].values())
                  for key in ("available", "within5", "within10")})
    groups = {str(n): {key: sum(s["known_corner_groups"][str(n)][key] for s in snapshots)
                      for key in ("fronts", "matched", "missed")} for n in (0, 1, 2)}
    return {"metrics": aggregate, "complete_corner_pairs": pairs, "known_corner_groups": groups}


def change_summary(changes):
    common = [row for d in changes for row in d["common_endpoint_error_changes"]]
    return {"newly_matched_references": sum(len(d["gained_reference_ids"]) for d in changes),
            "lost_matched_references": sum(len(d["lost_reference_ids"]) for d in changes),
            "matched_references_with_different_owner": sum(len(d["reassignments"]) for d in changes),
            "matched_references_with_same_owner": sum(d["same_owner_references"] for d in changes),
            "available_endpoints_gained": sum(len(d["available_endpoints_gained"]) for d in changes),
            "available_endpoints_lost": sum(len(d["available_endpoints_lost"]) for d in changes),
            "common_endpoint_errors_changed": len(common),
            "common_endpoint_errors_improved": sum(d["after"] < d["before"] for d in common),
            "common_endpoint_errors_worsened": sum(d["after"] > d["before"] for d in common),
            "pair_changes": {key: {direction: sum(len(d["pair_changes"][key][direction]) for d in changes)
                                    for direction in ("gained", "lost")}
                             for key in ("available", "within5", "within10")}}


def candidate_support(reference, frame, residuals, width, height):
    def adequate(pool):
        return any(_geometry_reason(p, width, height) is None and _box_iou(reference["bbox_xyxy"], p["bbox_xyxy"]) >= .5 for p in pool)
    flags = {"accepted_primary": adequate(frame["one2one"]["predictions"]),
             "accepted_alternate": adequate(frame["one2many"]["predictions"]),
             "eligible_residual": adequate(residuals),
             "saved_primary_top300": adequate(frame["primary_pool_predictions"])}
    category = ("eligible_residual_adequate" if flags["eligible_residual"] else
                "only_conflicting_alternate_adequate" if flags["accepted_alternate"] else
                "accepted_primary_adequate_no_accepted_alternate" if flags["accepted_primary"] else
                "only_other_saved_primary_top300_adequate" if flags["saved_primary_top300"] else
                "no_adequate_box_in_saved_pools")
    return {"flags": flags, "category": category}


def dominant_pool_diagnostic(frame, gold, snapshot, residuals, width, height):
    """Describe the saved score bottleneck; never run a changed cutoff policy."""
    pools = {"primary_pool": frame["primary_pool_predictions"],
             "primary_accepted": frame["one2one"]["predictions"],
             "alternate_native": frame["one2many"]["native_predictions"],
             "alternate_final": frame["one2many"]["predictions"], "residual": residuals}
    pools = {name: [p for p in values if _geometry_reason(p, width, height) is None]
             for name, values in pools.items()}
    missed = snapshot["score"]["unmatched_gold_indices"]
    flags = []
    best_scores, best_ious = [], []
    for gi in missed:
        reference = gold[gi]
        adequate = {name: [p for p in values if _box_iou(reference["bbox_xyxy"], p["bbox_xyxy"]) >= .5]
                    for name, values in pools.items()}
        flags.append({"known_corners": sum(p[2] == 2 for p in reference["keypoints"]),
                      **{name + "_any_adequate": bool(values) for name, values in adequate.items()}})
        if adequate["primary_pool"]:
            best_scores.append(max(p["confidence"] for p in adequate["primary_pool"]))
        best_ious.append(max((_box_iou(reference["bbox_xyxy"], p["bbox_xyxy"]) for p in pools["primary_pool"]), default=0.))

    def distribution(values):
        return {"count": len(values), "minimum": min(values) if values else None,
                "median": median(values) if values else None, "maximum": max(values) if values else None}

    support_keys = [name + "_any_adequate" for name in pools]
    return {"scope": "Post hoc dominant positive-support photograph; reference-conditioned geometry and scores only.",
            "fronts": len(gold), "baseline": {k: snapshot["score"][k] for k in ("tp", "fn", "fp")},
            "primary_native_count": len(frame["one2one"]["native_predictions"]),
            "primary_final_count": len(frame["one2one"]["predictions"]),
            "alternate_native_count": len(frame["one2many"]["native_predictions"]),
            "alternate_final_count": len(frame["one2many"]["predictions"]),
            "primary_pool_count": len(frame["primary_pool_predictions"]),
            "primary_pool_valid_geometry_count": len(pools["primary_pool"]),
            "primary_pool_score": distribution([p["confidence"] for p in pools["primary_pool"]]),
            "missed_reference_support": {key: sum(row[key] for row in flags) for key in support_keys},
            "primary_pool_best_adequate_scores_for_misses": distribution(best_scores),
            "primary_pool_best_iou_for_misses": distribution(best_ious),
            "misses_with_adequate_primary_pool_below_or_at_acceptance": sum(value <= .25 for value in best_scores),
            "known_corner_strata": {str(n): {"misses": sum(row["known_corners"] == n for row in flags),
                                              **{key: sum(row[key] for row in flags if row["known_corners"] == n) for key in support_keys}}
                                     for n in (0, 1, 2)},
            "changed_score_threshold_evaluations": 0,
            "limits": "This is a stored top300 geometry ceiling, not a recovery claim or coverage of all decoded anchors; boxes overlap multiple references and score selection can introduce extras."}


def analyze(frames, gold, dimensions, census):
    per_photo, all_snapshots = [], {name: [] for name in CONTROLS}
    changes = {name: [] for name in CONTROLS[1:]}
    for image, frame in sorted(frames.items()):
        width, height = dimensions[image]
        primary, primary_ids = _head(frame, "one2one", width, height)
        alternate, alternate_ids = _head(frame, "one2many", width, height)
        rows = [r for r in census["proposals"] if r["image"] == image]
        residual_indices = [r["alternate_index"] for r in rows]
        residuals = [alternate[i] for i in residual_indices]
        residual_ids = [alternate_ids[i] for i in residual_indices]
        snapshots = {
            "primary": _snapshot(image, gold[image], primary, primary_ids, width, height),
            "alternate": _snapshot(image, gold[image], alternate, alternate_ids, width, height),
            "primary_plus_all_residuals": _snapshot(image, gold[image], primary + residuals,
                                                     primary_ids + residual_ids, width, height),
        }
        need(len(set(primary_ids + residual_ids)) == len(primary_ids + residual_ids), "Head identity collision")
        row_changes = {name: compare(snapshots["primary"], snapshots[name]) for name in CONTROLS[1:]}
        remaining = {}
        for name in CONTROLS:
            remaining[name] = [{"reference_id": f"{image}/R{gi + 1:03}",
                                "known_corners": sum(p[2] == 2 for p in gold[image][gi]["keypoints"]),
                                **candidate_support(gold[image][gi], frame, residuals, width, height)}
                               for gi in snapshots[name]["score"]["unmatched_gold_indices"]]
            all_snapshots[name].append(snapshots[name])
        for name in changes:
            changes[name].append(row_changes[name])
        per_photo.append({"image": image, "empty": not gold[image], "snapshots": snapshots,
                          "changes_from_primary": row_changes, "remaining_miss_support": remaining,
                          "residual_counts": {label: sum(r["usefulness_label"] == value for r in rows)
                                              for label, value in (("positive", 1), ("negative", 0), ("ambiguous", None))}})
    public_controls = {name: score_summary(all_snapshots[name]) for name in CONTROLS}
    for name in CONTROLS:
        public_controls[name]["empty_photo_outputs"] = sum(p["snapshots"][name]["score"]["prediction_count"] for p in per_photo if p["empty"])
        public_controls[name]["photos_with_misses"] = sum(p["snapshots"][name]["score"]["fn"] > 0 for p in per_photo)
        public_controls[name]["photos_with_extras"] = sum(p["snapshots"][name]["score"]["fp"] > 0 for p in per_photo)
    support = {label: concentration(p["residual_counts"][label] for p in per_photo) for label in ("positive", "negative", "ambiguous")}
    dominant = max(per_photo, key=lambda p: p["residual_counts"]["positive"])
    dominant_scene = {"selection": "Post hoc photograph with largest useful-proposal count; descriptive subgroup only.",
                      "controls": {name: score_summary([dominant["snapshots"][name]]) for name in CONTROLS},
                      "residual_counts": dominant["residual_counts"],
                      "remainder_controls": {name: score_summary([p["snapshots"][name] for p in per_photo if p is not dominant]) for name in CONTROLS}}
    dominant_image = dominant["image"]
    dominant_scene["saved_pool_diagnostic"] = dominant_pool_diagnostic(
        frames[dominant_image], gold[dominant_image], dominant["snapshots"]["primary"],
        [r["proposal"] for r in census["proposals"] if r["image"] == dominant_image], *dimensions[dominant_image])
    remaining_summary = {}
    for name in CONTROLS:
        rows = [r for p in per_photo for r in p["remaining_miss_support"][name]]
        remaining_summary[name] = {"total": len(rows), "disjoint_priority_categories": dict(Counter(r["category"] for r in rows)),
                                   "nonexclusive_support_flags": {flag: sum(r["flags"][flag] for r in rows) for flag in ("accepted_primary", "accepted_alternate", "eligible_residual", "saved_primary_top300")},
                                   "known_corner_groups": {str(n): sum(r["known_corners"] == n for r in rows) for n in (0, 1, 2)}}
    positives = [r for r in census["proposals"] if r["usefulness_label"] == 1]
    isolated_useful = {ref for r in census["proposals"] if r["counterfactual_useful"] for ref in r["gained_reference_ids"]}
    combined_new = {ref for d in changes["primary_plus_all_residuals"] for ref in d["gained_reference_ids"]}
    baseline = dict(census["summary"])
    baseline.pop("empty_photographs")
    baseline["baseline_primary"] = {k: v for k, v in baseline["baseline_primary"].items() if k != "endpoint_errors_px"}
    public = {"schema": "r145-cached-return-analysis-v1", "status": "completed",
              "work": {"new_detector_forwards": 0, "model_deserializations": 0, "optimizer_updates": 0,
                       "helper_fits": 0, "threshold_searches": 0, "DEV_scoring": 0,
                       "source_images_read": 0, "heldout_labels_parsed": 30, "detector_fit_labels_parsed": 0,
                       "combined_gold_selected_oracle_constructed": False, "model_promoted": False},
              "reproduced_r144_summary": baseline, "controls": public_controls,
              "changes_from_primary": {name: change_summary(d) for name, d in changes.items()},
              "support_concentration": support, "dominant_positive_photo": dominant_scene,
              "reference_multiplicity": dict(Counter(str(r["useful_proposals"]) for r in census["reference_opportunity_multiplicity"])),
              "isolated_vs_all_residuals": {"unambiguous_positive_proposals": len(positives),
                                           "isolated_useful_distinct_references_including_ambiguous": len(isolated_useful),
                                           "combined_newly_matched_references": len(combined_new),
                                           "isolated_useful_references_missing_from_combined_gain": len(isolated_useful - combined_new),
                                           "combined_gains_not_individually_useful": len(combined_new - isolated_useful)},
              "remaining_miss_support": remaining_summary,
              "candidate_support_interpretation": "Geometric IoU>=.50 coverage, not successful assignment or an admission policy. Categories use the listed priority; nonexclusive flags retain overlaps. Other saved primary top300 boxes may have low scores or may be suppressed; no changed-threshold control is executed.",
              "limits": ["Fixed controls are descriptive on reused C30, not adopted policy or independent confirmation.",
                         "Known-corner annotation availability is not measured occlusion severity.",
                         "Candidate absence applies only to saved primary top300 and accepted alternate/residual pools, not all decoded anchors.",
                         "Count concentration does not establish independent sample size; same-video dependence remains.",
                         "Public output deliberately omits per-photo and prediction identities, coordinates and private source URLs."]}
    return public, {"schema": "r145-private-replay-details-v1", "per_photo": per_photo,
                    "dominant_positive_photo_id": dominant["image"], "census": census}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-archive", type=Path, required=True)
    parser.add_argument("--input-capsule", type=Path, default=ROOT / "docs/thesis/evidence/detector-holdout-r144/inputs.zip")
    parser.add_argument("--protocol", type=Path, default=ROOT / "docs/thesis/evidence/holdout-return-r145/protocol.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-output", type=Path)
    args = parser.parse_args()
    need(not args.output.exists(), "Existing aggregate output preserved")
    if args.private_output:
        need(not args.private_output.exists() and not args.private_output.resolve().is_relative_to(ROOT),
             "Private output must be new and outside repository")
    exported, gold, dimensions, census, authentication = authenticate(args.native_archive, args.input_capsule, args.protocol)
    result, private = analyze(exported["images"], gold, dimensions, census)
    result["authentication"] = authentication
    result["analysis_source_sha256"] = sha(Path(__file__).read_bytes())
    if args.private_output:
        raw = gzip.compress(canonical(private), mtime=0)
        args.private_output.parent.mkdir(parents=True, exist_ok=True)
        with args.private_output.open("xb") as stream:
            stream.write(raw)
        args.private_output.chmod(0o600)
        result["private_details_sha256"] = sha(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(canonical(result))
    print(json.dumps({"status": result["status"], "full_original_census_reproduced_exactly": True,
                      "controls": {k: {m: v["metrics"][m] for m in ("tp", "fn", "fp")} for k, v in result["controls"].items()},
                      "new_detector_forwards": 0}, sort_keys=True))


if __name__ == "__main__":
    main()

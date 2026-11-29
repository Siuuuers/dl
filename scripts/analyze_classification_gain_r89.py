#!/usr/bin/env python3
"""Verify and replay the seed-47 classification-gain return without model execution.

The immutable archive contains post-native-NMS outputs above 0.25, not raw
proposals or a low-confidence cache. This audit reconstructs the frozen scoring
path and describes case changes. It does not rerun training or inference.
"""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
SOURCE = "efc690a470b234c0e6acffaa2c7f986b53408dcb"
RETURN = "873d454dc64fbfbf39119628ffe4cc453c9b27dc"
ARCHIVE_BYTES = 3811065
ARCHIVE_SHA = "c8ec3304a941269bd9503ea35e98d08647b0e592d4c06bc495c38e1905b58cd8"
ARMS = ("cls_0p5", "cls_1p0")
VIEWS = ("original", "two_view")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def identity(image, index):
    return image + "/R" + str(index + 1).zfill(3)


def known(target):
    return sum(point[2] == 2 for point in target["keypoints"])


def valid(point):
    return (all(isinstance(value, (int, float)) and math.isfinite(value) for value in point)
            and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5)


def corners(target, pred):
    errors = [math.hypot(p[0] - g[0], p[1] - g[1]) if g[2] == 2 and valid(p) else None
              for g, p in zip(target["keypoints"], pred["keypoints"])] if pred else [None, None]
    values = [value for value in errors if value is not None]
    complete = known(target) > 0 and len(values) == known(target)
    return {"known_corner_count": known(target), "returned_known_corners": len(values),
            "errors_px": errors, "maximum_known_error_px": max(values) if complete else None,
            "all_known_within5": bool(complete and max(values) <= 5) if known(target) else None,
            "all_known_within10": bool(complete and max(values) <= 10) if known(target) else None}


def snapshot(pred, index):
    return {"index": index, "ordinal": index + 1,
            "primary_prediction_id": pred.get("primary_prediction_id"),
            "confidence": pred["confidence"], "bbox_xyxy": pred["bbox_xyxy"],
            "keypoints": pred["keypoints"]} if pred else None


def stats(values):
    values = sorted(value for value in values if value is not None)
    result = {"count": len(values), "mean": math.fsum(values) / len(values) if values else None}
    for key, q in (("min", 0), ("median", .5), ("p95", .95), ("max", 1)):
        at = q * (len(values) - 1)
        lo, hi = math.floor(at), math.ceil(at)
        result[key] = values[lo] + (values[hi] - values[lo]) * (at - lo) if values else None
    return result


def verify(args):
    data = args.archive.read_bytes()
    assert len(data) == ARCHIVE_BYTES and sha(data) == ARCHIVE_SHA
    with ZipFile(args.archive) as archive:
        inventory_bytes = archive.read("inventory.json")
        inventory = json.loads(inventory_bytes)
        assert set(archive.namelist()) == set(inventory) | {"inventory.json"}
        for path, spec in inventory.items():
            archived = archive.read(path)
            assert len(archived) == spec["bytes"] and sha(archived) == spec["sha256"], path
    assert (args.pack / "inventory.json").read_bytes() == inventory_bytes
    for path, spec in inventory.items():
        data = (args.pack / path).read_bytes()
        assert len(data) == spec["bytes"] and sha(data) == spec["sha256"], path

    source, plan, result = [read(args.pack / name) for name in ("source.json", "plan.json", "summary.json")]
    tree = {}
    for line in subprocess.check_output(["git", "ls-tree", "-r", SOURCE], cwd=args.repo, text=True).splitlines():
        metadata, path = line.split("\t")
        tree[path] = metadata.split()[2]
    assert source["commit"] == SOURCE and source["training_seed"] == 47
    for path, expected in source["files_sha256"].items():
        data = (args.pack / "source" / path).read_bytes()
        assert sha(data) == expected, path
        assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == tree[path], path
    assert source["driver_sha256"] == source["files_sha256"]["scripts/run_classification_gain_r85.py"]
    assert result["source_sha256"] == sha((args.pack / "source.json").read_bytes())
    assert result["plan_sha256"] == sha((args.pack / "plan.json").read_bytes())
    assert result["status"] == "completed" and result["training_seed"] == 47
    assert result["treatment"] == {"cls_0p5": .5, "cls_1p0": 1.}
    assert result["training"] and result["fresh_inference"] and result["development_only"]
    assert result["automatic_promotion"] is False
    assert plan["roles"][ARMS[0]] == plan["roles"][ARMS[1]]
    assert plan["counts"][ARMS[0]] == plan["counts"][ARMS[1]]
    assert sha((args.pack / "inputs/training-labels-pr158.zip").read_bytes()) == plan["PR158_archive_sha256"]
    with ZipFile(args.pack / "inputs/training-labels-pr158.zip") as previous:
        assert sha(previous.read("plan.json")) == plan["PR158_plan_sha256"]
        for row in plan["roles"][ARMS[0]]:
            assert sha(previous.read("source/" + row["label_source"])) == row["label_sha256"]
    return source, plan, result, {"inventory_members_verified": len(inventory),
        "source_members_verified_against_git": len(source["files_sha256"]),
        "python_source_files_verified": sum(path.endswith(".py") for path in source["files_sha256"]),
        "training_and_validation_labels_verified_in_nested_return": len(plan["roles"][ARMS[0]])}


def verify_receipts(args, driver, plan, result):
    guard = driver.validate_guard(args.pack / "source", args.pack)
    receipts = {arm: read(args.pack / "training" / arm / "receipt.json") for arm in ARMS}
    for arm, receipt in receipts.items():
        assert receipt == read(args.pack / "training" / arm / "progress.json")
        assert receipt["role"] == arm and receipt["training_seed"] == 47 and receipt["trial"] is False
        assert receipt["status"] == "complete" and receipt["updated"]
        assert receipt["classification_gain"] == result["treatment"][arm]
        assert receipt["runtime"] == result["runtime"]
        assert receipt["plan_sha256"] == result["plan_sha256"]
        assert receipt["source_sha256"] == result["source_sha256"]
        assert receipt["epochs"] == list(range(1, 31))
        for key in ("batches", "images", "steps", "optimizer_batch_indices"):
            assert receipt[key] == plan["budget_per_arm"][key], (arm, key)
        config = receipt["consumed_loss_configuration"]
        assert len(config) == receipt["batches"]
        assert all(row["configuration"] == driver.expected(arm, row["epoch"]) for row in config)
        settings = receipt["settings"]
        driver.check_settings(settings, 47, arm, model=settings["model"], data=settings["data"], project=settings["project"])
        assert receipt["artifacts"]["fit/results.csv"] == sha((args.pack / "training" / arm / "fit/results.csv").read_bytes())
        assert receipt["artifacts"]["fit/weights/last.pt"] == result["model_sha256"][arm]
        assert len(receipt["epoch_sample_order_sha256"]) == len(receipt["epoch_consumed_tensor_sha256"]) == 30
    for key in ("initial_state_sha256", "epoch_sample_order_sha256", "epoch_consumed_tensor_sha256"):
        assert receipts[ARMS[0]][key] == receipts[ARMS[1]][key], key
    settings_changes = {key: {arm: receipts[arm]["settings"][key] for arm in ARMS}
                        for key in receipts[ARMS[0]]["settings"]
                        if receipts[ARMS[0]]["settings"][key] != receipts[ARMS[1]]["settings"][key]}
    assert set(settings_changes) == {"cls", "data", "project", "save_dir"}
    return {"equal_initial_state_sample_order_augmented_inputs": True,
        "initial_state_sha256": receipts[ARMS[0]]["initial_state_sha256"],
        "consumed_configuration_rows_verified_per_arm": receipts[ARMS[0]]["batches"],
        "per_arm_epochs": 30, "per_arm_batches": receipts[ARMS[0]]["batches"],
        "per_arm_optimizer_steps": receipts[ARMS[0]]["steps"], "per_arm_presentations": receipts[ARMS[0]]["images"],
        "only_numeric_training_setting_difference": "cls:0.5 versus1.0",
        "other_setting_differences_are_arm_specific_paths": [key for key in settings_changes if key != "cls"],
        "archived_cpu_guard_passed": guard["status"] == "passed", "cpu_guard_rerun": False,
        "checkpoint_hashes_bound_to_receipts": result["model_sha256"],
        "checkpoint_bytes_unwrapped_or_loaded": False}


def compare_seed46(args, source, plan, result, summary, misses):
    """Bind the earlier audit, then compare within-pair effects on reused images."""
    previous_dir = args.repo / "docs/thesis/evidence/classification-gain-r88"
    previous_receipt = read(previous_dir / "verification.json")
    previous_script = args.repo / "scripts/analyze_classification_gain_r88.py"
    assert previous_receipt["status"] == "passed"
    assert previous_receipt["script_sha256"] == sha(previous_script.read_bytes())
    for name, expected in previous_receipt["output_sha256"].items():
        assert sha((previous_dir / name).read_bytes()) == expected, name
    # This helper verifies archive bytes, inventory, pinned source and label inputs.
    # It does not import a model or run the prior script's main function.
    import analyze_classification_gain_r88 as earlier
    assert Path(earlier.__file__).resolve() == previous_script.resolve()
    earlier_args = argparse.Namespace(repo=args.repo, archive=args.seed46_archive,
                                      pack=args.seed46_pack)
    old_source, old_plan, old_result, old_verified = earlier.verify(earlier_args)
    old_summary = read(previous_dir / "summary.json")
    old_measurement = read(previous_dir / "all-reference-replay.json")
    assert old_measurement == old_result["measurement"]
    assert old_summary["primary_metrics"] == old_measurement["references"]["r73"]
    assert old_source["files_sha256"] == source["files_sha256"]
    assert old_plan["roles"] == plan["roles"]
    assert old_plan["counts"] == plan["counts"]
    assert old_plan["budget_per_arm"] == plan["budget_per_arm"]
    assert old_measurement["protocol"] == result["measurement"]["protocol"]
    runtime_changes = {key: {"seed46": old_result["runtime"].get(key),
                             "seed47": result["runtime"].get(key)}
                       for key in set(old_result["runtime"]) | set(result["runtime"])
                       if old_result["runtime"].get(key) != result["runtime"].get(key)}
    assert set(runtime_changes) == {"gpu"}
    assert runtime_changes["gpu"] == {"seed46": "NVIDIA L4", "seed47": "Tesla T4"}
    effects = []
    for reference in result["measurement"]["references"]:
        for view in VIEWS:
            paired = {}
            for seed, measured in ((46, old_measurement), (47, result["measurement"])):
                arms = measured["references"][reference]
                before, after = [arms[arm][view] for arm in ARMS]
                paired[str(seed)] = {
                    "control": {**{k: before["detection"][k] for k in
                                   ("fn", "fp", "duplicate_fp", "other_fp", "tp")},
                                **{"pair" + str(k): before["pairs"]["within" + str(k)] for k in (5, 10)}},
                    "candidate": {**{k: after["detection"][k] for k in
                                     ("fn", "fp", "duplicate_fp", "other_fp", "tp")},
                                  **{"pair" + str(k): after["pairs"]["within" + str(k)] for k in (5, 10)}}}
                paired[str(seed)]["candidate_minus_control"] = {
                    key: paired[str(seed)]["candidate"][key] - paired[str(seed)]["control"][key]
                    for key in paired[str(seed)]["control"]}
            effects.append({"reference": reference, "view": view, "pairs": paired})
    summaries = {"46": old_summary, "47": summary}
    change_sets = {seed: {name: set(data["detection_changes"]["original"][name])
                          for name in ("gained", "lost")} for seed, data in summaries.items()}
    owners = {seed: {arm: set(data["duplicate_owner_changes"]["duplicate_counts_per_primary_owner"][arm])
                    for arm in ARMS} for seed, data in summaries.items()}
    previous_misses = read(previous_dir / "misses-and-recoveries.json")["cases"]
    miss_ids = {seed: {arm: {row["reference"]["id"] for row in rows
                            if not row["models"][arm]["outputs"]["original"]["detected"]}
                       for arm in ARMS} for seed, rows in (("46", previous_misses), ("47", misses))}
    comparison = {
        "schema": "classification-gain-r89-cross-seed-comparison-v1",
        "source_commit": SOURCE,
        "seed46_return_commit": earlier.RETURN, "seed47_return_commit": RETURN,
        "seed46_archive_sha256": earlier.ARCHIVE_SHA, "seed47_archive_sha256": ARCHIVE_SHA,
        "same_source_members_training_roles_counts_budget_and_inference_protocol": True,
        "runtime_differences": runtime_changes,
        "within_pair_effects": effects,
        "r73_detection_changes": {seed: data["detection_changes"] for seed, data in summaries.items()},
        "r73_complete_pair_changes": {seed: data["complete_pair_changes"] for seed, data in summaries.items()},
        "r73_known_corner_totals": {seed: data["known_corner_totals"] for seed, data in summaries.items()},
        "same_detection_gains_both_pairs": sorted(change_sets["46"]["gained"] & change_sets["47"]["gained"]),
        "same_detection_losses_both_pairs": sorted(change_sets["46"]["lost"] & change_sets["47"]["lost"]),
        "r73_duplicate_owner_counts": {seed: data["duplicate_owner_changes"]["duplicate_counts_per_primary_owner"]
                                      for seed, data in summaries.items()},
        "r73_duplicate_owner_ids_present_in_all_four_models": sorted(set.intersection(
            *(owners[seed][arm] for seed in ("46", "47") for arm in ARMS))),
        "r73_miss_ids_by_model": {seed: {arm: sorted(ids) for arm, ids in values.items()}
                                 for seed, values in miss_ids.items()},
        "r73_reference_ids_missed_by_all_four_models": sorted(set.intersection(
            *(miss_ids[seed][arm] for seed in ("46", "47") for arm in ARMS))),
        "limits": [
            "Each treatment is compared with its own matched control. Seed46 ran on L4 and seed47 on T4.",
            "The seed and GPU model vary together across pairs. Their contributions cannot be separated.",
            "All four models use the same 20 development photographs, not 40 independent photographs or 1316 distinct fronts.",
            "Two pairs do not estimate a stable distribution across training seeds or independent captures.",
            "Shared reference identities can be compared. Output records are not tracked identities across separately trained models.",
            "No new training, inference, confidence threshold or model selection is performed."]}
    return comparison, {"status": "passed", "prior_archive_inventory_source_and_labels": old_verified,
        "prior_audit_script_sha256": previous_receipt["script_sha256"],
        "prior_audit_verification_sha256": sha((previous_dir / "verification.json").read_bytes()),
        "prior_output_files_verified": len(previous_receipt["output_sha256"]),
        "prior_measurement_equals_return": True,
        "identical_source_dataset_roles_counts_budget_and_protocol": True,
        "runtime_differences": runtime_changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed46-archive", type=Path, required=True)
    parser.add_argument("--seed46-pack", type=Path, required=True)
    args = parser.parse_args()
    args.pack, args.output = args.pack.resolve(), args.output.resolve()
    source, plan, result, verified = verify(args)
    sys.path.insert(0, str(args.pack / "source/scripts"))
    driver = importlib.import_module("run_classification_gain_r85")
    driver.set_seed(47)
    from pose_scoring import _box_iou
    from run_flip_inference_r56 import inverse_horizontal_predictions
    from predict_pose_folder import postclip_nms
    verified["paired_training"] = verify_receipts(args, driver, plan, result)
    refs = driver.references(args.pack / "source", args.pack)
    native = json.loads(gzip.decompress((args.pack / "native-predictions.json.gz").read_bytes()))
    measurement, details = driver.score(refs, native)
    assert measurement == result["measurement"]
    for name, value in details.items():
        assert value == json.loads(gzip.decompress((args.pack / (name + ".json.gz")).read_bytes())), name
    verified["measurement_exactly_replayed"] = True
    verified["detail_groups_exactly_replayed"] = list(details)
    verified["metric_rows_exactly_replayed"] = 16
    args.output.mkdir(parents=True, exist_ok=True)

    reference = refs["r73"]
    case = {arm: {view: {(r["image"], r["reference_index"]): r for r in details["cases"]["r73"][arm][view]}
                  for view in VIEWS} for arm in ARMS}
    reflected = {arm: {image: postclip_nms(inverse_horizontal_predictions(native[arm]["reflected"][image]))[0]
                       for image in reference} for arm in ARMS}
    iou = lambda pred, target: _box_iou(pred["bbox_xyxy"], target["bbox_xyxy"])

    def target_record(image, gi):
        return {"id": identity(image, gi), "image": image, "reference_index": gi,
                "known_corners": known(reference[image][gi]), **reference[image][gi]}

    def target_output(arm, view, image, gi):
        row = case[arm][view][image, gi]
        pi = row["prediction_index"]
        pred = details["predictions"][arm][view][image][pi] if pi is not None else None
        return {"detected": row["detected"], "prediction": snapshot(pred, pi),
                "corner_measurement": corners(reference[image][gi], pred),
                "reference_iou": iou(pred, reference[image][gi]) if pred else None}

    def support(rows, target):
        overlap = [iou(pred, target) for pred in rows]
        eligible = [index for index, value in enumerate(overlap) if value >= .5]
        best = min(range(len(rows)), key=lambda index: (-overlap[index], index)) if rows else None
        return {"eligible_indices": eligible, "eligible_count": len(eligible),
                "maximum_iou": overlap[best] if best is not None else None,
                "best_overlap_prediction": snapshot(rows[best], best) if best is not None else None}

    misses, corner_changes, complete_rows, partial_rows = [], [], [], []
    known_totals = {arm: {view: {"eligible": 1223, "returned": 0, "within5": 0, "within10": 0}
                          for view in VIEWS} for arm in ARMS}
    for image, targets in reference.items():
        for gi, target in enumerate(targets):
            states = {arm: {view: target_output(arm, view, image, gi) for view in VIEWS} for arm in ARMS}
            for arm in ARMS:
                for view in VIEWS:
                    values = states[arm][view]["corner_measurement"]["errors_px"]
                    known_totals[arm][view]["returned"] += sum(value is not None for value in values)
                    for tol in (5, 10):
                        known_totals[arm][view]["within" + str(tol)] += sum(value is not None and value <= tol for value in values)
            detected = {arm: states[arm]["original"]["detected"] for arm in ARMS}
            if not all(detected.values()):
                row = {"reference": target_record(image, gi),
                    "outcome": "recovered" if detected[ARMS[1]] else "persistent_miss" if not detected[ARMS[0]] else "lost",
                    "models": {}}
                for arm in ARMS:
                    pools = {"saved_post_native_nms": support(native[arm]["original"][image], target),
                        "fixed_original": support(details["predictions"][arm]["original"][image], target),
                        "fixed_inverse_reflected": support(reflected[arm][image], target)}
                    category = ("matched" if detected[arm] else "eligible_retained_box_assigned_elsewhere" if pools["fixed_original"]["eligible_count"]
                        else "eligible_saved_box_removed_postclip" if pools["saved_post_native_nms"]["eligible_count"]
                        else "no_eligible_box_in_above_025_cache")
                    row["models"][arm] = {"original_miss_category": category, "support": pools, "outputs": states[arm]}
                misses.append(row)
            if known(target) > 0:
                transitions = {}
                for view in VIEWS:
                    before, after = [states[arm][view]["corner_measurement"] for arm in ARMS]
                    changes = {str(tol): "gained" if after["all_known_within" + str(tol)] else "lost"
                        for tol in (5, 10) if before["all_known_within" + str(tol)] != after["all_known_within" + str(tol)]}
                    if changes:
                        transitions[view] = changes
                if transitions:
                    corner_changes.append({"reference": target_record(image, gi), "transitions": transitions, "models": states})
                row = {"reference_id": identity(image, gi), "image": image, "known_corners": known(target)}
                for arm in ARMS:
                    for view in VIEWS:
                        state = states[arm][view]
                        prefix = arm + "_" + view + "_"
                        row[prefix + "detected"] = state["detected"]
                        row[prefix + "prediction_id"] = state["prediction"]["primary_prediction_id"] if state["prediction"] else None
                        row[prefix + "left_error_px"], row[prefix + "right_error_px"] = state["corner_measurement"]["errors_px"]
                        row[prefix + "maximum_error_px"] = state["corner_measurement"]["maximum_known_error_px"]
                (complete_rows if known(target) == 2 else partial_rows).append(row)

    duplicates, others, photo_rows = [], [], []
    for arm in ARMS:
        for image, targets in reference.items():
            predictions = details["predictions"][arm]["original"][image]
            score = details["per-image"]["r73"][arm]["original"][image]
            matches = {row["prediction_index"]: row["gold_index"] for row in score["matches"]}
            owners = {gi: pi for pi, gi in matches.items()}
            duplicate_indices = set(score["duplicate_prediction_indices"])
            for pi, pred in enumerate(predictions):
                if pi in matches:
                    continue
                overlaps = [iou(pred, target) for target in targets]
                best = min(range(len(targets)), key=lambda gi: (-overlaps[gi], gi)) if targets else None
                best = best if best is not None and overlaps[best] > 0 else None
                box = pred["bbox_xyxy"]
                row = {"arm": arm, "image": image, "prediction": snapshot(pred, pi),
                    "greatest_overlap_reference": target_record(image, best) if best is not None else None,
                    "greatest_reference_iou": max(overlaps, default=0),
                    "association_is_descriptive_only": True,
                    "category": "duplicate" if pi in duplicate_indices else "other_extra"}
                if best is not None:
                    target = targets[best]
                    g = target["bbox_xyxy"]
                    row["box_width_ratio"] = (box[2] - box[0]) / (g[2] - g[0])
                    row["box_height_ratio"] = (box[3] - box[1]) / (g[3] - g[1])
                    row["known_corner_measurement"] = corners(target, pred)
                    if known(target) == 1:
                        slot = next(i for i, point in enumerate(target["keypoints"]) if point[2] == 2)
                        ks, us = (0, 2) if slot == 0 else (2, 0)
                        row["known_side_error_px"] = abs(box[ks] - g[ks])
                        row["opposite_side_error_px"] = abs(box[us] - g[us])
                if pi in duplicate_indices:
                    eligible = sorted((gi for gi in owners if overlaps[gi] >= .5), key=lambda gi: (-overlaps[gi], gi))
                    assert eligible
                    row["eligible_owners"] = [{"reference": target_record(image, gi),
                        "matched_prediction": snapshot(predictions[owners[gi]], owners[gi]),
                        "duplicate_reference_iou": overlaps[gi],
                        "duplicate_matched_output_iou": iou(pred, predictions[owners[gi]]),
                        "corresponding_corner_distances_px": [math.hypot(a[0]-b[0], a[1]-b[1]) if valid(a) and valid(b) else None
                            for a, b in zip(pred["keypoints"], predictions[owners[gi]]["keypoints"])]}
                        for gi in eligible]
                    row["primary_owner_id"] = identity(image, eligible[0])
                    duplicates.append(row)
                else:
                    assert pi in score["other_fp_prediction_indices"]
                    row["overlap_category"] = ("nonpositive_box" if box[2] <= box[0] or box[3] <= box[1]
                        else "no_positive_overlap" if best is None else "positive_overlap_below_match")
                    assert best is None or overlaps[best] < .5
                    others.append(row)
            row = {"arm": arm, "image": image, "reference_fronts": len(targets),
                **{key: score[key] for key in ("tp", "fn", "fp", "duplicate_fp", "other_fp", "prediction_count")}}
            for view in VIEWS:
                selected = [case[arm][view][image, gi] for gi, target in enumerate(targets) if known(target) == 2]
                for tol in (5, 10):
                    row[view + "_pair" + str(tol)] = sum(item["within" + str(tol)] for item in selected)
            photo_rows.append(row)

    owner_counts = {arm: Counter(row["primary_owner_id"] for row in duplicates if row["arm"] == arm) for arm in ARMS}
    owner_changes = {"common_owner_ids": sorted(owner_counts[ARMS[0]].keys() & owner_counts[ARMS[1]].keys()),
        "control_only_owner_ids": sorted(owner_counts[ARMS[0]].keys() - owner_counts[ARMS[1]].keys()),
        "candidate_only_owner_ids": sorted(owner_counts[ARMS[1]].keys() - owner_counts[ARMS[0]].keys()),
        "duplicate_counts_per_primary_owner": {arm: dict(counts) for arm, counts in owner_counts.items()},
        "identity_limit": "Reference-owner identities are comparable. Prediction indices and model outputs are not tracked across separately trained models."}
    metric_rows = []
    for ref, arms in measurement["references"].items():
        for arm, outputs in arms.items():
            for view, measured in outputs.items():
                metric_rows.append({"reference": ref, "arm": arm, "view": view,
                    **{key: measured["detection"][key] for key in ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp")},
                    "complete_pairs": measured["pairs"]["eligible"],
                    "pair5": measured["pairs"]["within5"], "pair10": measured["pairs"]["within10"]})
    photo_changes = []
    photo_lookup = {(row["arm"], row["image"]): row for row in photo_rows}
    for image in reference:
        before, after = [photo_lookup[arm, image] for arm in ARMS]
        delta = {key: after[key] - before[key] for key in before if key not in ("arm", "image", "reference_fronts")}
        if any(delta.values()):
            photo_changes.append({"image": image, "candidate_minus_control": delta})
    boundary_image, boundary_gi = "new_000090", 38
    earlier_target, current_target = [refs[name][boundary_image][boundary_gi] for name in ("r50", "r73")]
    assert earlier_target["keypoints"] == current_target["keypoints"]
    assert earlier_target["bbox_xyxy"][:2] == current_target["bbox_xyxy"][:2]
    assert earlier_target["bbox_xyxy"][3] == current_target["bbox_xyxy"][3]
    assert (earlier_target["bbox_xyxy"][2], current_target["bbox_xyxy"][2]) == (620., 615.)
    boundary_sensitivity = {}
    for ref in ("r50", "r73"):
        target = refs[ref][boundary_image][boundary_gi]
        boundary_sensitivity[ref] = {"reference": target, "arms": {}}
        for arm in ARMS:
            rows = details["predictions"][arm]["original"][boundary_image]
            state = next(row for row in details["cases"][ref][arm]["original"]
                         if (row["image"], row["reference_index"]) == (boundary_image, boundary_gi))
            pi = state["prediction_index"]
            prediction = rows[pi] if pi is not None else None
            boundary_sensitivity[ref]["arms"][arm] = {"scored_case": state,
                "retained_match": snapshot(prediction, pi),
                "retained_match_iou": iou(prediction, target) if prediction else None,
                "fixed_original_support": support(rows, target)}
    summary = {"schema": "classification-gain-r89-seed47-audit-v1", "source_commit": SOURCE,
        "return_commit": RETURN, "return_pr": 164, "archive_sha256": ARCHIVE_SHA,
        "training_seed": 47, "seed46_comparison": "Separate paired return verified and compared without pooling photographs",
        "primary_reference": "r73", "reference_fronts": 658, "reference_known_corner_groups": {str(k): sum(known(t) == k for rows in reference.values() for t in rows) for k in (0, 1, 2)},
        "known_individual_corners": 1223, "photographs": 20,
        "primary_metrics": measurement["references"]["r73"],
        "reference_group_outcomes": measurement["r73_diagnostics"],
        "known_corner_totals": known_totals,
        "detection_changes": measurement["r73_detection_changes"],
        "lost_detection_reference_boundary_sensitivity": {
            "reference_id": identity(boundary_image, boundary_gi),
            "same_known_corner_and_other_box_edges_verified": True,
            "difference": "r50 right edge620 versus r73 right edge615, not target inclusion",
            "references": boundary_sensitivity},
        "complete_pair_changes": measurement["paired_changes"]["r73"],
        "partial_corner_threshold_changes": [{"reference_id": r["reference"]["id"], "transitions": r["transitions"]}
            for r in corner_changes if r["reference"]["known_corners"] == 1],
        "miss_categories": {arm: dict(Counter(r["models"][arm]["original_miss_category"] for r in misses if not r["models"][arm]["outputs"]["original"]["detected"])) for arm in ARMS},
        "duplicate_owner_changes": owner_changes,
        "duplicate_owner_known_corner_groups": {arm: dict(sorted(Counter(str(r["eligible_owners"][0]["reference"]["known_corners"]) for r in duplicates if r["arm"] == arm).items())) for arm in ARMS},
        "duplicate_matched_output_iou": {arm: stats(r["eligible_owners"][0]["duplicate_matched_output_iou"] for r in duplicates if r["arm"] == arm) for arm in ARMS},
        "other_extra_overlap_categories": {arm: dict(Counter(r["overlap_category"] for r in others if r["arm"] == arm)) for arm in ARMS},
        "other_extra_greatest_overlap_known_groups": {arm: dict(Counter(str(r["greatest_overlap_reference"]["known_corners"]) if r["greatest_overlap_reference"] else "none" for r in others if r["arm"] == arm)) for arm in ARMS},
        "other_extras_associated_with_one_known_corner": {},
        "matched_partial_fronts_with_unreturned_known_corner": {arm: {view: [identity(image, gi)
            for image, targets in reference.items() for gi, target in enumerate(targets)
            if known(target) == 1 and case[arm][view][image, gi]["detected"]
            and target_output(arm, view, image, gi)["corner_measurement"]["returned_known_corners"] == 0]
            for view in VIEWS} for arm in ARMS},
        "matched_known_corner_rejections": [
            {"arm": arm, "view": view, "reference_id": identity(image, gi), "slot": slot,
             "prediction_point": state["prediction"]["keypoints"][slot],
             "coordinate_distance_ignoring_acceptance_px": math.dist(
                 target["keypoints"][slot][:2], state["prediction"]["keypoints"][slot][:2]),
             "counted_as_returned_or_successful": False,
             "failure": "confidence_below_0.5" if state["prediction"]["keypoints"][slot][2] < .5
                        else "coordinates_outside_image_or_nonfinite"}
            for arm in ARMS for view in VIEWS for image, targets in reference.items()
            for gi, target in enumerate(targets)
            for state in [target_output(arm, view, image, gi)] if state["detected"]
            for slot, point in enumerate(target["keypoints"])
            if point[2] == 2 and not valid(state["prediction"]["keypoints"][slot])],
        "per_photo_changes": photo_changes,
        "reflection_association_status": {arm: dict(Counter(r["status"] for rows in details["associations"][arm].values() for r in rows)) for arm in ARMS},
        "complete_pair_max_error_stats": {arm: {view: stats(case[arm][view][image, gi]["maximum_corner_error_px"] for image, targets in reference.items() for gi, target in enumerate(targets) if known(target) == 2) for view in VIEWS} for arm in ARMS},
        "inference_protocol": measurement["protocol"],
        "limits": ["Seed47 uses the same reused development photographs as seed46. The two pairs also used different GPU models, so their contrast is not a pure seed effect.",
            "The original/reflected cache is already post-native-NMS at confidence greater than0.25. No raw proposals or low-floor scores are available.",
            "No low-floor AP or confidence-threshold optimization is computed from this truncated return.",
            "Checkpoint hashes are recorded and bound to receipts. Checkpoint wrappers and complete model bytes were not downloaded or loaded by this audit.",
            "The older QFL experiment used142 training photographs. Its numbers do not form a matched causal comparison with this137-photograph experiment.",
            "Greatest-overlap associations for other extras are descriptive and do not establish physical object identity."]}
    for arm in ARMS:
        selected = [r for r in others if r["arm"] == arm and r["greatest_overlap_reference"]
                    and r["greatest_overlap_reference"]["known_corners"] == 1]
        summary["other_extras_associated_with_one_known_corner"][arm] = {
            "count": len(selected), "width_ratio": stats(r["box_width_ratio"] for r in selected),
            "wider_than_associated_reference": sum(r["box_width_ratio"] > 1 for r in selected),
            "opposite_side_error_larger": sum(r["opposite_side_error_px"] > r["known_side_error_px"] for r in selected),
            "associated_known_corner_within5": sum(r["known_corner_measurement"]["all_known_within5"] for r in selected),
            "association_limit": "Greatest-overlap descriptive association, not established physical ownership"}
    comparison, previous_verified = compare_seed46(args, source, plan, result, summary, misses)
    verified["seed46_comparison"] = previous_verified
    write(args.output / "cross-seed-comparison.json", comparison)
    write(args.output / "summary.json", summary)
    write(args.output / "all-reference-replay.json", measurement)
    write(args.output / "misses-and-recoveries.json", {"scope": "r73", "cases": misses})
    write(args.output / "duplicates.json", {"scope": "r73", "owner_changes": owner_changes, "cases": duplicates})
    write(args.output / "other-extras.json", {"scope": "r73", "association_limit": "Greatest-positive-IoU descriptions only", "cases": others})
    write(args.output / "corner-changes.json", {"scope": "r73", "known_corner_totals": known_totals, "cases": corner_changes})
    write_csv(args.output / "metrics.csv", metric_rows)
    write_csv(args.output / "per-photo.csv", photo_rows)
    write_csv(args.output / "complete-corner-errors.csv", complete_rows)
    write_csv(args.output / "partial-corner-errors.csv", partial_rows)
    verified.update(status="passed", schema="classification-gain-r89-verification-v1", source_commit=SOURCE,
        return_commit=RETURN, archive_sha256=ARCHIVE_SHA, archive_bytes=ARCHIVE_BYTES,
        script_sha256=sha(Path(__file__).read_bytes()), model_forwards=0, optimizer_updates=0,
        independently_replayed_metrics=True,
        output_sha256={path.name: sha(path.read_bytes()) for path in sorted(args.output.iterdir()) if path.is_file() and path.suffix in (".json", ".csv") and path.name != "verification.json"})
    write(args.output / "verification.json", verified)
    print(json.dumps({"status": "passed", "primary_metrics": summary["primary_metrics"],
        "known_corner_totals": known_totals, "duplicate_owner_changes": owner_changes,
        "partial_corner_threshold_changes": summary["partial_corner_threshold_changes"]}, indent=2))


if __name__ == "__main__":
    main()

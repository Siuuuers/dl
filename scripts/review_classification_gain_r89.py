#!/usr/bin/env python3
"""Independently review seed 47, fixed suppression and replication across two seeds."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile
import sys

sys.dont_write_bytecode = True
ARMS = ("cls_0p5", "cls_1p0")
VARIANTS = ("unchanged", "additional_nms_060", "corner_qualified_nms_060")
ARCHIVE_SHA = "c8ec3304a941269bd9503ea35e98d08647b0e592d4c06bc495c38e1905b58cd8"
ARCHIVE_BYTES = 3811065
PREVIOUS_ARCHIVE_SHA = "d0562da2c2b55135db5a21e72a44749d3b418f02c901ec08e5eab011325ba151"
PREVIOUS_REVIEW_SHA = "c2811a47b2ea5d3791c0c33bb7e9182f54651db82d806b7543dd9b8679f5c273"


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def verify_archive(raw, archive_path, expected_sha):
    assert digest(archive_path.read_bytes()) == expected_sha
    with ZipFile(archive_path) as archive:
        inventory_bytes = archive.read("inventory.json")
        inventory = json.loads(inventory_bytes)
        assert set(archive.namelist()) == set(inventory) | {"inventory.json"}
        assert (raw / "inventory.json").read_bytes() == inventory_bytes
        for name, record in inventory.items():
            data = (raw / name).read_bytes()
            assert len(data) == record["bytes"] and digest(data) == record["sha256"], name
            assert data == archive.read(name), name
    return len(inventory)


def valid(point):
    return (len(point) == 3 and all(math.isfinite(x) for x in point)
            and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5)


def points(target, prediction):
    output = []
    for slot, target_point in enumerate(target["keypoints"]):
        if target_point[2] != 2:
            continue
        predicted_point = prediction["keypoints"][slot] if prediction is not None else None
        available = predicted_point is not None and valid(predicted_point)
        error = math.dist(target_point[:2], predicted_point[:2]) if available else None
        output.append({"slot": slot, "available": available, "error_px": error,
                       "within5": available and error <= 5, "within10": available and error <= 10})
    return output


def selection(values, variant, iou):
    if variant == "unchanged":
        return list(range(len(values))), []
    kept, removed = [], []
    for index in sorted(range(len(values)), key=lambda i: (-values[i]["confidence"], i)):
        current = values[index]
        for winner in kept:
            other = values[winner]
            if current["class_id"] != other["class_id"]:
                continue
            overlap = iou(current["bbox_xyxy"], other["bbox_xyxy"])
            if overlap <= .6:
                continue
            accepted = all(valid(point) for point in current["keypoints"] + other["keypoints"])
            distances = [math.dist(a[:2], b[:2]) for a, b in zip(current["keypoints"], other["keypoints"])] if accepted else None
            if variant == "corner_qualified_nms_060" and not (accepted and max(distances) <= 5):
                continue
            removed.append({"original_index": index, "suppressor_original_index": winner,
                            "prediction_pair_iou": overlap, "both_pairs_accepted": accepted,
                            "corresponding_distances_px": distances})
            break
        else:
            kept.append(index)
    return sorted(kept), removed


def review_controls(raw, seed=47):
    plan, source, summary, guard = [read(raw / name) for name in ("plan.json", "source.json", "summary.json", "cpu-guard.json")]
    receipts = {arm: read(raw / "training" / arm / "receipt.json") for arm in ARMS}
    a, b = (receipts[arm] for arm in ARMS)
    assert summary["status"] == "completed" and summary["training_seed"] == seed
    assert source["commit"] == "efc690a470b234c0e6acffaa2c7f986b53408dcb"
    assert source["training_seed"] == plan["training_seed"] == seed
    for key in ("initial_state_sha256", "epoch_sample_order_sha256", "epoch_consumed_tensor_sha256", "optimizer_batch_indices", "runtime"):
        assert a[key] == b[key], key
    assert a["runtime"] == summary["runtime"]
    assert len(a["epoch_sample_order_sha256"]) == len(a["epoch_consumed_tensor_sha256"]) == 30
    assert plan["roles"][ARMS[0]] == plan["roles"][ARMS[1]]
    assert plan["counts"][ARMS[0]] == plan["counts"][ARMS[1]]
    differing = sorted(k for k in a["settings"] if a["settings"][k] != b["settings"][k])
    assert set(a["settings"]) == set(b["settings"])
    assert differing == ["cls", "data", "project", "save_dir"]
    settings = {}
    for arm, receipt in receipts.items():
        gain = .5 if arm == "cls_0p5" else 1.
        assert receipt["status"] == "complete" and receipt["updated"] is True and receipt["trial"] is False
        assert receipt["training_seed"] == seed and receipt["classification_gain"] == receipt["settings"]["cls"] == gain
        assert receipt["settings"]["seed"] == seed
        assert receipt["epochs"] == list(range(1, 31))
        assert all(receipt[k] == plan["budget_per_arm"][k] for k in ("batches", "images", "steps", "optimizer_batch_indices"))
        assert receipt["plan_sha256"] == summary["plan_sha256"] == digest((raw / "plan.json").read_bytes())
        assert receipt["source_sha256"] == summary["source_sha256"] == digest((raw / "source.json").read_bytes())
        assert receipt["artifacts"]["fit/results.csv"] == digest((raw / "training" / arm / "fit/results.csv").read_bytes())
        assert receipt["artifacts"]["fit/weights/last.pt"] == summary["model_sha256"][arm]
        assert set(receipt["artifacts"]) == {"fit/results.csv", "fit/weights/last.pt"}
        assert len(receipt["consumed_loss_configuration"]) == 1050
        for index, row in enumerate(receipt["consumed_loss_configuration"]):
            epoch, batch = divmod(index, 35)
            epoch += 1
            assert row["epoch"] == epoch and row["batch"] == batch + 1
            many = .8 if epoch == 1 else max(1 - (epoch - 1) / 29, 0) * (.8 - .1) + .1
            assert row["configuration"] == {"classification_gain": gain, "updates": epoch - 1,
                "one2many": many, "one2one": max(1 - many, 0), "final_o2m": .1}
        recipe = plan["arm_recipes"][arm]["settings"]
        assert all(receipt["settings"][k] == v for k, v in recipe.items())
        settings[arm] = {k: receipt["settings"][k] for k in ("cls", "seed", "epochs", "batch", "imgsz", "amp", "deterministic", "optimizer", "lr0", "freeze")}
    assert guard["status"] == "passed" and guard["optimizer_updates"] == 0
    assert guard["plan_sha256"] == summary["plan_sha256"] and guard["source_sha256_file"] == summary["source_sha256"]
    guard_properties = ("native_control_bitwise_equal", "classification_loss_and_logit_gradients_exactly_doubled",
                        "assignments_and_nonclassification_terms_bitwise_equal", "native_decay_identical_both_arms", "model_state_restored")
    assert all(guard[k] is True for k in guard_properties)
    return {"status": "passed", "settings": settings, "differing_setting_keys": differing,
            "only_non_path_setting_difference": "cls: 0.5 versus 1.0",
            "equal_initial_state_sha256": a["initial_state_sha256"],
            "equal_epoch_sample_order_hashes": 30, "equal_epoch_consumed_tensor_hashes": 30,
            "identical_dataset_rows": len(plan["roles"][ARMS[0]]), "cohort_counts": plan["counts"][ARMS[0]],
            "consumed_loss_configurations_verified_per_arm": 1050, "budget_per_arm": plan["budget_per_arm"],
            "runtime": summary["runtime"], "cpu_guard_properties": {k: guard[k] for k in guard_properties},
            "cpu_guard_scope": {k: guard[k] for k in ("model_forwards", "fixed_output_criterion_backwards", "full_network_backwards", "optimizer_updates")},
            "checkpoint_hashes_recorded_not_recomputed": summary["model_sha256"],
            "limits": ["Initialization and augmented input identities are retained hashes, not newly recomputed tensors.",
                       "The archive contains training receipts and CSVs. Model wrapper bytes were not unwrapped or loaded in this review.",
                       "The CPU guard checks a fixed criterion comparison, not full-network gradients or trained-model benefit.",
                       "Both arms ran on the same retained runtime. Runs on other GPUs are not an identical-run control."]}


def compare_returns(raw, previous_raw, previous_review, gold, matrix, references, report):
    previous = read(previous_review)
    assert previous["status"] == "completed" and previous["source_archive_sha256"] == PREVIOUS_ARCHIVE_SHA
    previous_controls = review_controls(previous_raw, 46)
    current_controls = review_controls(raw, 47)
    old_gold = references(previous_raw / "source", previous_raw)
    assert old_gold == gold
    plans = [read(path / "plan.json") for path in (previous_raw, raw)]
    sources = [read(path / "source.json") for path in (previous_raw, raw)]
    assert sources[0]["commit"] == sources[1]["commit"]
    assert sources[0]["files_sha256"] == sources[1]["files_sha256"]
    assert plans[0]["roles"] == plans[1]["roles"]
    assert plans[0]["counts"] == plans[1]["counts"]
    assert plans[0]["budget_per_arm"] == plans[1]["budget_per_arm"]
    old_predictions = read(previous_raw / "predictions.json.gz")
    old_result = read(previous_raw / "summary.json")
    for arm in ARMS:
        for reference, targets in gold.items():
            measure, _, _ = report(targets, old_predictions[arm]["two_view"])
            measure["detection"].pop("endpoint_errors_px")
            assert measure == old_result["measurement"]["references"][reference][arm]["two_view"]
    metrics = ("misses", "extras", "duplicates", "other_extras", "pair5", "pair10", "known5", "known10", "partial5", "partial10")
    matrices = {46: previous["matrix"], 47: matrix}
    indexes = {seed: {(r["reference"], r["arm"], r["variant"]): r for r in rows}
               for seed, rows in matrices.items()}
    deltas = []
    for reference in gold:
        for variant in VARIANTS:
            row = {"reference": reference, "variant": variant, "candidate_minus_control": {}}
            for seed in matrices:
                before = indexes[seed][reference, ARMS[0], variant]
                after = indexes[seed][reference, ARMS[1], variant]
                row["candidate_minus_control"][str(seed)] = {k: after[k] - before[k] for k in metrics}
            row["direction_agrees"] = {k: ((row["candidate_minus_control"]["46"][k] > 0) -
                                            (row["candidate_minus_control"]["46"][k] < 0)) ==
                                           ((row["candidate_minus_control"]["47"][k] > 0) -
                                            (row["candidate_minus_control"]["47"][k] < 0)) for k in metrics}
            deltas.append(row)
    filter_deltas = []
    for seed in matrices:
        for reference in gold:
            for arm in ARMS:
                baseline = indexes[seed][reference, arm, "unchanged"]
                for variant in VARIANTS[1:]:
                    filtered = indexes[seed][reference, arm, variant]
                    filter_deltas.append({"seed": seed, "reference": reference, "arm": arm,
                        "variant": variant, "filtered_minus_unchanged": {k: filtered[k] - baseline[k] for k in metrics},
                        **{k: filtered[k] for k in ("lost_match_ids", "gained_match_ids", "rematched_ids")}})
    return {"schema": "classification-gain-r89-two-return-fixed-rule-comparison-v1",
        "status": "completed", "source_archive_sha256": {"46": PREVIOUS_ARCHIVE_SHA, "47": ARCHIVE_SHA},
        "previous_review_sha256": PREVIOUS_REVIEW_SHA,
        "same_training_source_files": True, "same_training_and_validation_roles": True,
        "same_all_four_reference_objects": True, "same_training_budget": True,
        "previous_eight_baseline_groups_exactly_reproduced": 8,
        "runtimes": {"46": previous_controls["runtime"], "47": current_controls["runtime"]},
        "initial_state_sha256": {"46": previous_controls["equal_initial_state_sha256"],
                                  "47": current_controls["equal_initial_state_sha256"]},
        "runtime_differing_top_level_keys": sorted(k for k in previous_controls["runtime"]
            if previous_controls["runtime"][k] != current_controls["runtime"][k]),
        "matrices_by_seed": matrices, "gain_deltas": deltas, "filter_deltas": filter_deltas,
        "interpretation": "Each gain comparison is controlled within its return. Seed 46 used L4 and seed 47 used T4. Cross-return changes cannot be attributed to seed alone.",
        "limits": ["Both returned pairs reuse the same twenty development photographs, not forty independent photographs.",
                   "Seeds and GPU runtimes differ together between returns. No seed-only or hardware-only effect is identified.",
                   "Matched output identity comparisons are within one checkpoint before and after filtering.",
                   "No threshold search, model forwards, optimizer updates or automatic model promotion."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous-raw", type=Path, required=True)
    parser.add_argument("--previous-archive", type=Path, required=True)
    parser.add_argument("--previous-review", type=Path, required=True)
    args = parser.parse_args()
    raw, output = args.raw.resolve(), args.output.resolve()
    assert args.archive.stat().st_size == ARCHIVE_BYTES
    verified_members = verify_archive(raw, args.archive, ARCHIVE_SHA)
    previous_members = verify_archive(args.previous_raw, args.previous_archive, PREVIOUS_ARCHIVE_SHA)
    assert digest(args.previous_review.read_bytes()) == PREVIOUS_REVIEW_SHA
    protocol = read(output / "protocol.json")
    assert protocol["variants"] == list(VARIANTS) and protocol["output"] == "two_view"
    sys.path.insert(0, str(raw / "source/scripts"))
    from run_branch_schedule_r76 import references
    from run_corner_average_r58 import report
    from pose_scoring import _box_iou
    from analyze_corner_suppression_r69 import select as original_select
    gold = references(raw / "source", raw)
    predictions = read(raw / "predictions.json.gz")
    expected = read(raw / "summary.json")["measurement"]["references"]
    controls = review_controls(raw)
    matrix, changes, removals, rows_by_key = [], [], [], {}
    for arm in ARMS:
        values = predictions[arm]["two_view"]
        baseline_states, baseline_scores = {}, {}
        for reference, targets in gold.items():
            measure, baseline_scores[reference], baseline_states[reference] = report(targets, values)
            measure["detection"].pop("endpoint_errors_px")
            assert measure == expected[reference][arm]["two_view"]
        for variant in VARIANTS:
            selected, removed = {}, {}
            for image, records in values.items():
                selected[image], removed[image] = selection(records, variant, _box_iou)
                old_selected, old_removed = original_select(records, variant)
                assert selected[image] == old_selected
                assert [(r["original_index"], r["suppressor_original_index"]) for r in removed[image]] == [
                    (r["original_index"], r["suppressor_original_index"]) for r in old_removed]
            filtered = {image: [values[image][i] for i in indexes] for image, indexes in selected.items()}
            for reference, targets in gold.items():
                measure, scores, states = report(targets, filtered)
                all_points, partial_points, rematches, lost, gained = [], [], [], [], []
                for before, after in zip(baseline_states[reference], states):
                    image, gi = after["image"], after["reference_index"]
                    assert (image, gi) == (before["image"], before["reference_index"])
                    target = targets[image][gi]
                    before_index = before["prediction_index"]
                    after_index = selected[image][after["prediction_index"]] if after["prediction_index"] is not None else None
                    before_points = points(target, values[image][before_index] if before_index is not None else None)
                    after_points = points(target, values[image][after_index] if after_index is not None else None)
                    all_points += after_points
                    if len(after_points) == 1:
                        partial_points += after_points
                    identity = f"{image}/R{gi+1:03d}"
                    if before["detected"] and not after["detected"]:
                        lost.append(identity)
                    if not before["detected"] and after["detected"]:
                        gained.append(identity)
                    if before["detected"] and after["detected"] and before_index != after_index:
                        rematches.append(identity)
                    if before_index != after_index or before_points != after_points:
                        changes.append({"reference": reference, "arm": arm, "variant": variant,
                            "reference_id": identity, "known_corner_count": len(after_points),
                            "before_original_index": before_index, "after_original_index": after_index,
                            "before": before, "after": after,
                            "before_known_corners": before_points, "after_known_corners": after_points})
                detection, pairs = measure["detection"], measure["pairs"]
                row = {"reference": reference, "arm": arm, "variant": variant,
                       "fronts": detection["gold_count"], "outputs": detection["prediction_count"],
                       "misses": detection["fn"], "extras": detection["fp"],
                       "duplicates": detection["duplicate_fp"], "other_extras": detection["other_fp"],
                       "pair_denominator": pairs["eligible"], "pair5": pairs["within5"], "pair10": pairs["within10"],
                       "known_corner_count": len(all_points), "known5": sum(p["within5"] for p in all_points),
                       "known10": sum(p["within10"] for p in all_points), "partial_corner_count": len(partial_points),
                       "partial5": sum(p["within5"] for p in partial_points), "partial10": sum(p["within10"] for p in partial_points),
                       "lost_match_ids": lost, "gained_match_ids": gained, "rematched_ids": rematches}
                matrix.append(row)
                rows_by_key[reference, arm, variant] = row
                for image, records in removed.items():
                    before_score = baseline_scores[reference][image]
                    for record in records:
                        index = record["original_index"]
                        matched = next((m["gold_index"] for m in before_score["matches"] if m["prediction_index"] == index), None)
                        status = "matched" if matched is not None else "duplicate" if index in before_score["duplicate_prediction_indices"] else "other_extra"
                        removals.append({"reference": reference, "arm": arm, "variant": variant,
                                         "image": image, **record, "removed_baseline_status": status,
                                         "removed_matched_reference_id": f"{image}/R{matched+1:03d}" if matched is not None else None,
                                         "prediction": values[image][index],
                                         "suppressor": values[image][record["suppressor_original_index"]]})
    summary = {"schema": "classification-gain-r89-independent-review-v1", "status": "completed",
               "return_commit": "873d454dc64fbfbf39119628ffe4cc453c9b27dc",
               "source_archive_sha256": ARCHIVE_SHA, "script_sha256": digest(Path(__file__).read_bytes()),
               "protocol_sha256": digest((output / "protocol.json").read_bytes()), "paired_controls": controls,
               "existing_rule_source_sha256": digest((Path(__file__).parent / "analyze_corner_suppression_r69.py").read_bytes()),
               "independently_implemented_selections_equal_existing_rule": 120,
               "baseline_metric_groups_exactly_reproduced": 8, "matrix": matrix,
               "fresh_inference": False, "training": False, "threshold_search": False,
               "training_seed": 47, "archive_members_verified": verified_members,
               "previous_archive_members_verified": previous_members,
               "interpretation": "A separate fixed output-rule analysis. Do not attribute its changes to the classification gain alone.",
               "limitations": ["Same twenty development images and two paired training seeds, reported separately.",
                               "No uncertainty calculation treats fronts or corners within one photograph as independent samples.",
                               "Only archived outputs above the original confidence threshold are available.",
                               "The already-specified two-corner rule and its box-only control are evaluated once on both arms.",
                               "Prediction agreement is not proof of true physical identity or accurate corners."]}
    comparison = compare_returns(raw, args.previous_raw, args.previous_review, gold, matrix, references, report)
    files = {"summary.json": encoded(summary), "target-changes.json": encoded(changes),
             "two-return-comparison.json": encoded(comparison),
             "removed-outputs.json": encoded(removals)}
    stream = io.StringIO(newline="")
    fields = [k for k in matrix[0] if not k.endswith("_ids")]
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: row[k] for k in fields} for row in matrix)
    files["matrix.csv"] = stream.getvalue().encode()
    for name, data in files.items():
        (output / name).write_bytes(data)
    (output / "inventory.json").write_bytes(encoded({"files": {name: {"bytes": len(data), "sha256": digest(data)} for name, data in files.items()}}))
    print(json.dumps({"status": "completed", "r73": [r for r in matrix if r["reference"] == "r73"],
                      "target_changes": len(changes), "removed_output_rows": len(removals)}, indent=2))


if __name__ == "__main__":
    main()

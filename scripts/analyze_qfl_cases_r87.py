#!/usr/bin/env python3
"""Audit the completed QFL return using saved predictions only.

This standard-library program verifies the immutable archive, reconstructs the
frozen output pipeline, and adds case-level descriptions on its r50 reference.
It never loads weights, runs inference, changes thresholds, or trains a model.
"""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True

SOURCE = "acaf5d4b4043583fdd81f5ea848b3a6a68ada728"
RETURN = "f971e880e8aff2859ce4d8ae2923efea826eddb4"
ARCHIVE_BYTES = 7528011
ARCHIVE_SHA = "cf7b7b71349b9412bd5272001f5071afcf8d3b356423deb6c233cb1e6c326c4a"
ROLES = {"native": "reference", "qfl": "candidate"}
VIEWS = ("original", "two_view")
R73_LABEL_COMMIT = "efc690a470b234c0e6acffaa2c7f986b53408dcb"
R73_LABEL_PREFIX = "data/reviews/fronts-2026-11-29-r73/labels/"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def stats(values):
    values = sorted(v for v in values if v is not None)
    result = {"count": len(values), "mean": math.fsum(values) / len(values) if values else None}
    for name, q in (("min", 0), ("p10", .1), ("median", .5), ("p90", .9), ("max", 1)):
        at = q * (len(values) - 1)
        low, high = math.floor(at), math.ceil(at)
        result[name] = values[low] + (values[high] - values[low]) * (at - low) if values else None
    return result


def known(target):
    return sum(point[2] == 2 for point in target["keypoints"])


def ref_id(image, index):
    return f"{image}/R{index + 1:03d}"


def valid_point(point):
    return (all(isinstance(x, (int, float)) and math.isfinite(x) for x in point)
            and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5)


def point_errors(target, pred):
    errors = [math.hypot(p[0] - g[0], p[1] - g[1]) if g[2] == 2 and valid_point(p) else None
              for g, p in zip(target["keypoints"], pred["keypoints"])]
    available = [e for e in errors if e is not None]
    all_known_returned = known(target) > 0 and len(available) == known(target)
    return {"known_corner_errors_px": errors,
            "known_corners_returned": len(available),
            "all_known_corners_returned": all_known_returned,
            "all_known_within5": max(available) <= 5 if all_known_returned else None,
            "all_known_within10": max(available) <= 10 if all_known_returned else None,
            "maximum_known_corner_error_px": max(available) if all_known_returned else None}


def snapshot(pred, index=None):
    if pred is None:
        return None
    return {"prediction_index": index, "primary_prediction_id": pred.get("primary_prediction_id"),
            "bbox_xyxy": pred["bbox_xyxy"], "confidence": pred["confidence"],
            "keypoints": pred["keypoints"],
            "accepted_corner_count": sum(valid_point(p) for p in pred["keypoints"])}


def box_relation(pred, target):
    p, g = pred["bbox_xyxy"], target["bbox_xyxy"]
    pw, ph, gw, gh = p[2] - p[0], p[3] - p[1], g[2] - g[0], g[3] - g[1]
    sides = [p[i] - g[i] for i in range(4)]
    result = {"width_ratio": pw / gw, "height_ratio": ph / gh,
              "area_ratio": pw * ph / (gw * gh), "signed_side_error_px": sides,
              "centre_offset_px": [(p[0] + p[2] - g[0] - g[2]) / 2,
                                     (p[1] + p[3] - g[1] - g[3]) / 2],
              "prediction_contains_reference": p[0] <= g[0] and p[1] <= g[1] and p[2] >= g[2] and p[3] >= g[3],
              "reference_contains_prediction": g[0] <= p[0] and g[1] <= p[1] and g[2] >= p[2] and g[3] >= p[3],
              "extends_left": p[0] < g[0], "extends_right": p[2] > g[2],
              "extends_top": p[1] < g[1], "extends_bottom": p[3] > g[3]}
    if known(target) == 1:
        slot = next(i for i, point in enumerate(target["keypoints"]) if point[2] == 2)
        k, opposite = (0, 2) if slot == 0 else (2, 0)
        result.update(known_corner_slot=slot,
                      known_side_horizontal_error_px=abs(sides[k]),
                      opposite_side_horizontal_error_px=abs(sides[opposite]),
                      opposite_horizontal_error_larger=abs(sides[opposite]) > abs(sides[k]))
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_inputs(args):
    archive = args.archive.read_bytes()
    assert len(archive) == ARCHIVE_BYTES and digest(archive) == ARCHIVE_SHA
    with ZipFile(args.archive) as zipped:
        inventory_bytes = zipped.read("inventory.json")
        inventory = json.loads(inventory_bytes)
        assert set(zipped.namelist()) == set(inventory) | {"inventory.json"}
    assert (args.pack / "inventory.json").read_bytes() == inventory_bytes
    for name, expected in inventory.items():
        data = (args.pack / name).read_bytes()
        assert len(data) == expected["bytes"] and digest(data) == expected["sha256"], name
    tree = {}
    for line in subprocess.check_output(["git", "ls-tree", "-r", SOURCE], cwd=args.repo, text=True).splitlines():
        metadata, name = line.split("\t")
        tree[name] = metadata.split()[2]
    source_files = sorted((args.pack / "source/scripts").glob("*.py"))
    for path in source_files:
        data = path.read_bytes()
        git_sha = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        assert git_sha == tree["scripts/" + path.name], path.name
    plan = read(args.pack / "staging.json")
    for image, spec in plan["references"]["r50"]["labels"].items():
        data = (args.pack / "references/r50/labels" / (image + ".txt")).read_bytes()
        assert digest(data) == spec["sha256"]
        assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == tree[spec["path"]]
    return {"inventory_members_verified": len(inventory),
            "source_files_verified_against_git": len(source_files),
            "r50_label_files_verified_against_git": len(plan["references"]["r50"]["labels"])}


def current_reference_replay(args, refs, details, parse_labels, report):
    """Change reference labels alone, retaining every saved output and threshold."""
    updated, label_hashes, added, edited = {}, {}, [], []
    for image, old_targets in refs.items():
        path = R73_LABEL_PREFIX + image + ".txt"
        data = subprocess.check_output(["git", "show", R73_LABEL_COMMIT + ":" + path], cwd=args.repo)
        old_lines = (args.pack / "references/r50/labels" / (image + ".txt")).read_text().splitlines()
        new_lines = data.decode().splitlines()
        updated[image] = parse_labels(data.decode(), 1280, 720, image)
        assert len(new_lines) >= len(old_lines)
        label_hashes[image] = {"git_path": path, "sha256": digest(data),
                              "git_blob_sha1": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()}
        for gi, line in enumerate(old_lines):
            if line != new_lines[gi]:
                edited.append({"id": ref_id(image, gi), "image": image, "reference_index": gi,
                               "r50": old_targets[gi], "r73": updated[image][gi]})
        for gi in range(len(old_targets), len(updated[image])):
            added.append({"id": ref_id(image, gi), "image": image, "reference_index": gi,
                          "r73": updated[image][gi]})
    assert sum(map(len, updated.values())) == 658
    assert sum(known(t) == 2 for targets in updated.values() for t in targets) == 583
    assert {r["id"] for r in added} == {"new_000009/R055", "new_000009/R056", "new_000010/R034", "new_000053/R022"}
    assert [r["id"] for r in edited] == ["new_000090/R039"]
    assert edited[0]["r50"]["keypoints"] == edited[0]["r73"]["keypoints"]
    result = {"schema": "qfl-r73-reference-only-replay-r87-v1", "reference_fronts": 658,
              "complete_pairs": 583, "photographs": 20, "label_commit": R73_LABEL_COMMIT,
              "label_hashes": label_hashes, "added_references": added, "edited_references": edited,
              "identity_mapping": "All 654 pre-existing reference row IDs are unchanged. Four rows are appended, and only new_000090/R039 has an edited pre-existing label line.",
              "unchanged_predictions_and_thresholds": True, "model_execution": False, "models": {}}
    new_cases = {}
    for role, arm in ROLES.items():
        result["models"][role] = {"metrics": {}, "existing_reference_detection_changes": {},
                                  "existing_reference_prediction_rematches": {}, "output_attribution_changes": {}}
        new_cases[role] = {}
        for view in VIEWS:
            metrics, scores, rows = report(updated, details["predictions"][arm][view])
            metrics["detection"].pop("endpoint_errors_px", None)
            result["models"][role]["metrics"][view] = metrics
            old = {(r["image"], r["reference_index"]): r for r in details["cases"]["r50"][arm][view]}
            new = {(r["image"], r["reference_index"]): r for r in rows}
            new_cases[role][view] = new
            changes, rematches, output_changes = [], [], []
            for key, prior in old.items():
                after = new[key]
                if prior["detected"] != after["detected"]:
                    changes.append({"id": ref_id(*key), "r50": prior, "r73": after})
                elif prior["detected"] and prior["prediction_index"] != after["prediction_index"]:
                    rematches.append({"id": ref_id(*key), "r50": prior, "r73": after})
            for image in refs:
                a = details["per-image"]["r50"][arm][view][image]
                b = scores[image]
                def assignment(score, pi):
                    match = next((m for m in score["matches"] if m["prediction_index"] == pi), None)
                    return {"kind": "matched", "reference_id": ref_id(image, match["gold_index"])} if match else {
                        "kind": "duplicate" if pi in score["duplicate_prediction_indices"] else "other_extra",
                        "reference_id": None}
                for pi, pred in enumerate(details["predictions"][arm][view][image]):
                    before, after = assignment(a, pi), assignment(b, pi)
                    if before != after:
                        output_changes.append({"image": image, "prediction": snapshot(pred, pi),
                                               "r50": before, "r73": after})
            result["models"][role]["existing_reference_detection_changes"][view] = changes
            result["models"][role]["existing_reference_prediction_rematches"][view] = rematches
            result["models"][role]["output_attribution_changes"][view] = output_changes
        result["models"][role]["missed_ids"] = [ref_id(*key) for key, row in new_cases[role]["original"].items() if not row["detected"]]
        for item in added + edited:
            image, gi = item["image"], item["reference_index"]
            item.setdefault("fixed_outputs", {})[role] = {
                view: {"case": new_cases[role][view][image, gi],
                       "prediction": snapshot(details["predictions"][arm][view][image][new_cases[role][view][image, gi]["prediction_index"]],
                                              new_cases[role][view][image, gi]["prediction_index"])
                       if new_cases[role][view][image, gi]["detected"] else None}
                for view in VIEWS}
    result["paired_detection_gained_ids"] = [ref_id(*key) for key, row in new_cases["qfl"]["original"].items()
                                             if row["detected"] and not new_cases["native"]["original"][key]["detected"]]
    result["paired_detection_lost_ids"] = [ref_id(*key) for key, row in new_cases["native"]["original"].items()
                                           if row["detected"] and not new_cases["qfl"]["original"][key]["detected"]]
    result["limits"] = "This is rescoring of the older paired QFL/native checkpoints on the current reference, not retraining on the newer 137-photograph training set, a new QFL experiment or an independent capture-session result."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.pack, args.output = args.pack.resolve(), args.output.resolve()
    verified = verify_inputs(args)

    # Only the hash-verified standard-library scoring/geometry functions are called.
    # The imported module also defines training functions, but none is invoked.
    sys.path.insert(0, str(args.pack / "source/scripts"))
    from evaluate_pose import parse_pose_labels
    from pose_scoring import _box_iou
    from predict_pose_folder import postclip_nms
    from run_flip_inference_r56 import inverse_horizontal_predictions
    from run_training_label_comparison_r61 import score_native
    from run_corner_average_r58 import report

    details = json.loads(gzip.decompress((args.pack / "evaluation/details.json.gz").read_bytes()))
    archived_summary = read(args.pack / "evaluation/summary.json")
    refs = {p.stem: parse_pose_labels(p.read_text(), 1280, 720, p.stem)
            for p in sorted((args.pack / "references/r50/labels").glob("*.txt"))}
    assert len(refs) == 20 and sum(map(len, refs.values())) == 654
    assert sum(known(t) == 2 for rows in refs.values() for t in rows) == 583
    native = {arm: details["native-predictions"][arm] for arm in ROLES.values()}
    measurement, replayed = score_native({"r50": refs}, native, baseline="reference")
    for field in details:
        expected = ({"r50": {arm: details[field]["r50"][arm] for arm in ROLES.values()}}
                    if field in ("cases", "per-image")
                    else {arm: details[field][arm] for arm in ROLES.values()})
        assert replayed[field] == expected, field
    assert measurement["references"]["r50"] == {
        arm: archived_summary["measurement"]["references"]["r50"][arm] for arm in ROLES.values()}
    assert measurement["paired_changes"]["r50"]["candidate"] == archived_summary["measurement"]["paired_changes"]["r50"]["candidate"]

    iou = lambda p, g: _box_iou(p["bbox_xyxy"], g["bbox_xyxy"])
    cases = {role: {view: {(r["image"], r["reference_index"]): r
                           for r in details["cases"]["r50"][arm][view]}
                    for view in VIEWS} for role, arm in ROLES.items()}
    reflected = {role: {image: postclip_nms([p for p in inverse_horizontal_predictions(native[arm]["reflected"][image])
                                            if p["confidence"] > .25])[0]
                       for image in refs} for role, arm in ROLES.items()}

    def target_record(image, gi):
        return {"id": ref_id(image, gi), "reference_index": gi, "known_corners": known(refs[image][gi]),
                **refs[image][gi]}

    def output_for_target(role, image, gi):
        arm = ROLES[role]
        result = {}
        for view in VIEWS:
            state = cases[role][view][image, gi]
            pi = state["prediction_index"]
            pred = details["predictions"][arm][view][image][pi] if pi is not None else None
            result[view] = {"case": state, "prediction": snapshot(pred, pi),
                            "known_corners": point_errors(refs[image][gi], pred) if pred else None}
        pi = cases[role]["original"][image, gi]["prediction_index"]
        if pi is not None:
            link = details["associations"][arm][image][pi]
            result["association"] = link
            ri = link["reflected_index"]
            pred = reflected[role][image][ri] if ri is not None else None
            result["reflected_partner"] = snapshot(pred, ri)
            result["reflected_partner_known_corners"] = point_errors(refs[image][gi], pred) if pred else None
        return result

    def support(rows, target, index_kind):
        overlaps = [iou(p, target) for p in rows]
        eligible = [i for i, value in enumerate(overlaps) if value >= .5]
        best = min(range(len(rows)), key=lambda i: (-overlaps[i], i)) if rows else None
        top = min(eligible, key=lambda i: (-rows[i]["confidence"], i)) if eligible else None
        def item(i):
            return {index_kind: i, "iou": overlaps[i], **snapshot(rows[i], i)} if i is not None else None
        return {"saved_output_count": len(rows), "eligible_box_count": len(eligible),
                "maximum_iou": overlaps[best] if best is not None else None,
                "best_overlap_output": item(best), "highest_scored_eligible_output": item(top),
                "eligible_output_indices": eligible}

    misses = []
    for image, targets in refs.items():
        for gi, target in enumerate(targets):
            detected = {role: cases[role]["original"][image, gi]["detected"] for role in ROLES}
            if all(detected.values()):
                continue
            row = {"reference": target_record(image, gi),
                   "outcome": "recovered" if detected["qfl"] else "persistent_miss" if not detected["native"] else "lost",
                   "models": {}}
            for role, arm in ROLES.items():
                low = native[arm]["original"][image]
                preclip = [p for p in low if p["confidence"] > .25]
                fixed = details["predictions"][arm]["original"][image]
                pools = {"saved_low_floor_native_outputs": support(low, target, "native_record_index"),
                         "fixed_cutoff_before_postclip_nms": support(preclip, target, "filtered_record_index"),
                         "fixed_retained_outputs": support(fixed, target, "retained_record_index")}
                if detected[role]:
                    label = "matched_at_fixed_operating_settings"
                elif pools["fixed_retained_outputs"]["eligible_box_count"]:
                    label = "retained_eligible_box_owned_by_another_reference"
                elif pools["fixed_cutoff_before_postclip_nms"]["eligible_box_count"]:
                    label = "eligible_saved_box_removed_by_postclip_nms"
                elif pools["saved_low_floor_native_outputs"]["eligible_box_count"]:
                    label = "eligible_saved_box_only_below_operating_cutoff"
                else:
                    label = "no_eligible_box_in_saved_low_floor_native_outputs"
                row["models"][role] = {"saved_support_category": label, "pools": pools,
                                       "fixed_output": output_for_target(role, image, gi)}
            misses.append(row)

    duplicates, others, descriptive, per_photo, complete_rows = [], [], [], [], []
    for role, arm in ROLES.items():
        for image, targets in refs.items():
            predictions = details["predictions"][arm]["original"][image]
            averaged = details["predictions"][arm]["two_view"][image]
            scored = details["per-image"]["r50"][arm]["original"][image]
            averaged_score = details["per-image"]["r50"][arm]["two_view"][image]
            match = {m["prediction_index"]: m["gold_index"] for m in scored["matches"]}
            owner = {m["gold_index"]: m["prediction_index"] for m in scored["matches"]}
            dup = set(scored["duplicate_prediction_indices"])
            for key in ("tp", "fn", "fp", "duplicate_fp", "other_fp", "matches", "unmatched_gold_indices"):
                assert scored[key] == averaged_score[key], (role, image, key)
            for pi, pred in enumerate(predictions):
                box = pred["bbox_xyxy"]
                invalid = box[2] <= box[0] or box[3] <= box[1]
                overlaps = [iou(pred, target) for target in targets]
                best = min(range(len(targets)), key=lambda gi: (-overlaps[gi], gi)) if targets else None
                best = best if best is not None and overlaps[best] > 0 else None
                category = ("matched_complete" if known(targets[match[pi]]) == 2 else "matched_incomplete") if pi in match else "duplicate" if pi in dup else "other_extra"
                associated = match.get(pi, best)
                row = {"role": role, "image": image, "category": category,
                       "prediction": snapshot(pred, pi), "two_view_prediction": snapshot(averaged[pi], pi),
                       "nonpositive_box_preserved": invalid,
                       "image_boundary_contacts": [axis for axis, yes in zip(("left", "top", "right", "bottom"),
                                                     (box[0] == 0, box[1] == 0, box[2] == 1280, box[3] == 720)) if yes],
                       "positive_overlap_reference_count": sum(x > 0 for x in overlaps),
                       "eligible_reference_count": sum(x >= .5 for x in overlaps),
                       "greatest_overlap_reference_id": ref_id(image, best) if best is not None else None,
                       "greatest_reference_iou": max(overlaps, default=0),
                       "associated_reference": target_record(image, associated) if associated is not None else None,
                       "associated_reference_is_matched": associated in owner if associated is not None else None,
                       "reference_association_basis": "scorer_match" if pi in match else "greatest_positive_box_iou_descriptive_only" if best is not None else "none"}
                if associated is not None:
                    row.update(box_relation=box_relation(pred, targets[associated]),
                               original_known_corners=point_errors(targets[associated], pred),
                               two_view_known_corners=point_errors(targets[associated], averaged[pi]))
                row["overlap_category"] = ("nonpositive_box" if invalid else "no_positive_reference_overlap" if best is None
                                           else "eligible_reference_overlap" if overlaps[best] >= .5 else "positive_overlap_below_matching_requirement")
                if category == "duplicate":
                    eligible_owners = sorted((gi for gi in owner if overlaps[gi] >= .5), key=lambda gi: (-overlaps[gi], gi))
                    assert eligible_owners and not invalid
                    row["eligible_owners"] = []
                    for gi in eligible_owners:
                        op = owner[gi]
                        row["eligible_owners"].append({"reference": target_record(image, gi),
                            "duplicate_reference_iou": overlaps[gi],
                            "matched_output": snapshot(predictions[op], op),
                            "duplicate_matched_output_iou": iou(pred, predictions[op]),
                            "corresponding_corner_distance_px": [math.hypot(a[0] - b[0], a[1] - b[1])
                                if valid_point(a) and valid_point(b) else None
                                for a, b in zip(pred["keypoints"], predictions[op]["keypoints"])],
                            "duplicate_known_corners": point_errors(targets[gi], pred)})
                    row["primary_owner_reference_id"] = ref_id(image, eligible_owners[0])
                    row["primary_owner_known_corners"] = known(targets[eligible_owners[0]])
                    duplicates.append(row)
                elif category == "other_extra":
                    assert pi in scored["other_fp_prediction_indices"]
                    others.append(row)
                descriptive.append(row)
            photo = {"role": role, "image": image, "reference_fronts": len(targets),
                     **{f"reference_known_{k}": sum(known(t) == k for t in targets) for k in (0, 1, 2)},
                     **{key: scored[key] for key in ("tp", "fn", "fp", "duplicate_fp", "other_fp", "prediction_count")},
                     "nonpositive_outputs": sum(p["bbox_xyxy"][2] <= p["bbox_xyxy"][0] or p["bbox_xyxy"][3] <= p["bbox_xyxy"][1] for p in predictions)}
            for view in VIEWS:
                selected = [cases[role][view][image, gi] for gi in range(len(targets)) if known(targets[gi]) == 2]
                for tol in (5, 10):
                    photo[f"{view}_within{tol}"] = sum(r[f"within{tol}"] for r in selected)
            per_photo.append(photo)

    def grouped_description(rows):
        groups = {}
        for group in ("matched_complete", "matched_incomplete", "duplicate", "other_extra"):
            chosen = [r for r in rows if r["category"] == group]
            by_known = {}
            for k in (0, 1, 2):
                sub = [r for r in chosen if r["associated_reference"] and r["associated_reference"]["known_corners"] == k]
                by_known[str(k)] = {"count": len(sub),
                    "width_ratio": stats(r["box_relation"]["width_ratio"] for r in sub),
                    "height_ratio": stats(r["box_relation"]["height_ratio"] for r in sub),
                    "original_known_corners_within5": sum(r["original_known_corners"]["all_known_within5"] is True for r in sub),
                    "two_view_known_corners_within5": sum(r["two_view_known_corners"]["all_known_within5"] is True for r in sub),
                    "width_exceeds_reference": sum(r["box_relation"]["width_ratio"] > 1 for r in sub),
                    "extends_both_horizontal_sides": sum(r["box_relation"]["extends_left"] and r["box_relation"]["extends_right"] for r in sub),
                    "opposite_horizontal_error_larger": sum(r["box_relation"].get("opposite_horizontal_error_larger", False) for r in sub)}
            groups[group] = {"count": len(chosen), "confidence": stats(r["prediction"]["confidence"] for r in chosen),
                "accepted_original_corner_counts": dict(sorted(Counter(r["prediction"]["accepted_corner_count"] for r in chosen).items())),
                "overlap_categories": dict(sorted(Counter(r["overlap_category"] for r in chosen).items())),
                "greatest_reference_iou": stats(r["greatest_reference_iou"] for r in chosen),
                "associated_reference_groups": by_known,
                "no_associated_reference": sum(r["associated_reference"] is None for r in chosen),
                "nonpositive_box_preserved": sum(r["nonpositive_box_preserved"] for r in chosen)}
        return groups

    corner_summary, changed_ids = {}, set()
    comparisons = [(f"qfl_vs_native_{v}", ("native", v), ("qfl", v)) for v in VIEWS]
    comparisons += [(f"two_view_vs_original_{r}", (r, "original"), (r, "two_view")) for r in ROLES]
    for name, old, new in comparisons:
        changes = {}
        for tol in (5, 10):
            gained, lost = [], []
            for image, targets in refs.items():
                for gi, target in enumerate(targets):
                    if known(target) != 2:
                        continue
                    a, b = cases[old[0]][old[1]][image, gi], cases[new[0]][new[1]][image, gi]
                    if a[f"within{tol}"] != b[f"within{tol}"]:
                        changed_ids.add((image, gi))
                        (gained if b[f"within{tol}"] else lost).append(ref_id(image, gi))
            changes[str(tol)] = {"gained": gained, "lost": lost}
        corner_summary[name] = changes
    for image, targets in refs.items():
        for gi, target in enumerate(targets):
            if known(target) == 2:
                complete_rows.append({"reference_id": ref_id(image, gi), **{
                    f"{role}_{view}_max_error_px": cases[role][view][image, gi]["maximum_corner_error_px"]
                    for role in ROLES for view in VIEWS}})
    corner_cases = [{"reference": target_record(image, gi),
                     "models": {role: output_for_target(role, image, gi) for role in ROLES}}
                    for image, gi in sorted(changed_ids)]

    photo_index = {(r["role"], r["image"]): r for r in per_photo}
    photo_deltas = [{"image": image, **{name: photo_index["qfl", image][name] - photo_index["native", image][name]
                      for name in ("tp", "fn", "fp", "duplicate_fp", "other_fp", "prediction_count")}}
                    for image in refs]
    summary = {"schema": "qfl-cached-case-audit-r87-v1", "reference": "r50",
        "reference_fronts": 654, "complete_pairs": 583, "photographs": 20,
        "reference_known_corner_counts": dict(sorted(Counter(known(t) for rows in refs.values() for t in rows).items())),
        "models": {}, "recovered_ids": [r["reference"]["id"] for r in misses if r["outcome"] == "recovered"],
        "lost_ids": [r["reference"]["id"] for r in misses if r["outcome"] == "lost"],
        "per_photo_deltas_qfl_minus_native": photo_deltas,
        "corner_changes": corner_summary,
        "interpretation_limits": [
            "One paired seed on the same development photographs. This audit adds no independent capture session.",
            "Duplicates are a subset of extras. Counts cannot be added to the full extra count.",
            "A delta in output counts does not identify individual outputs as persisting, newly created or removed across independently trained models.",
            "Greatest positive reference overlap is a descriptive association for other extras, not proof of their physical identity or of annotation correctness.",
            "Saved native records have already passed native NMS at the 0.001 floor and max_det=300. They are not raw pre-NMS proposals.",
            "Low-floor support cannot reconstruct a missed candidate before native suppression, historical assignment, target scores, gradients or training causes.",
            "Unavailable reference corners cannot establish accuracy of corresponding emitted coordinates.",
            "No operating threshold, suppression setting or output identity is changed by this audit."]}
    for role, arm in ROLES.items():
        model_misses = [r for r in misses if not r["models"][role]["fixed_output"]["original"]["case"]["detected"]]
        role_duplicates = [r for r in duplicates if r["role"] == role]
        summary["models"][role] = {"archived_role": arm, "metrics": measurement["references"]["r50"][arm],
            "missed_ids": [r["reference"]["id"] for r in model_misses],
            "missed_known_corner_counts": dict(sorted(Counter(r["reference"]["known_corners"] for r in model_misses).items())),
            "miss_saved_support_categories": dict(sorted(Counter(r["models"][role]["saved_support_category"] for r in model_misses).items())),
            "output_descriptions": grouped_description([r for r in descriptive if r["role"] == role]),
            "duplicate_owner_counts": dict(sorted(Counter(r["primary_owner_reference_id"] for r in role_duplicates).items())),
            "duplicate_owner_known_corner_counts": dict(sorted(Counter(r["primary_owner_known_corners"] for r in role_duplicates).items())),
            "duplicates_with_multiple_eligible_owners": sum(len(r["eligible_owners"]) > 1 for r in role_duplicates),
            "complete_corner_error_px": {view: stats(cases[role][view][image, gi]["maximum_corner_error_px"]
                for image, targets in refs.items() for gi, target in enumerate(targets) if known(target) == 2) for view in VIEWS}}
    assert len(summary["recovered_ids"]) == 6 and not summary["lost_ids"]
    assert len(duplicates) == 21 and len(others) == 111
    invalid = [r for r in others if r["nonpositive_box_preserved"]]
    assert len(invalid) == 1 and invalid[0]["role"] == "qfl" and invalid[0]["image"] == "new_000057"
    assert invalid[0]["prediction"]["primary_prediction_id"] == 22
    assert "torch" not in sys.modules

    r73 = current_reference_replay(args, refs, details, parse_pose_labels, report)
    assert r73["paired_detection_gained_ids"] == summary["recovered_ids"]
    assert not r73["paired_detection_lost_ids"]

    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "summary.json", summary)
    write(args.output / "misses-and-recoveries.json", {"reference": "r50", "cases": misses})
    write(args.output / "duplicates.json", {"owner_rule": "All already matched references at IoU >= 0.50 are recorded. Primary owner has greatest IoU, then lower reference index.", "cases": duplicates})
    write(args.output / "other-extras.json", {"association_rule": "Greatest positive reference IoU, then lower reference index. No physical identity is inferred. Nonpositive and zero-overlap boxes have no associated reference.", "cases": others})
    write(args.output / "corner-changes.json", {"comparisons": corner_summary, "changed_cases": corner_cases})
    write(args.output / "r73-reference-only-replay.json", r73)
    write_csv(args.output / "per-photo.csv", per_photo)
    write_csv(args.output / "complete-corner-errors.csv", complete_rows)
    verification = {"schema": "qfl-cached-case-audit-verification-r87-v1", "status": "passed",
        "source_commit": SOURCE, "return_commit": RETURN, "archive_bytes": ARCHIVE_BYTES,
        "archive_sha256": ARCHIVE_SHA, **verified,
        "fixed_r50_metric_groups_exact": 4, "reconstructed_native_fixed_outputs_exact": True,
        "reconstructed_associations_suppression_per_image_cases_exact": True,
        "r73_reference_only_replay_groups": 4, "r73_label_commit": R73_LABEL_COMMIT,
        "source_script_sha256": digest(Path(__file__).read_bytes()),
        "input_hashes": {name: digest((args.pack / name).read_bytes()) for name in
                         ("inventory.json", "staging.json", "evaluation/summary.json", "evaluation/details.json.gz")},
        "model_execution": False, "weight_loading": False, "torch_imported": False,
        "threshold_search": False, "nonpositive_extra_preserved": True,
        "output_hashes": {name: digest((args.output / name).read_bytes()) for name in (
            "summary.json", "misses-and-recoveries.json", "duplicates.json", "other-extras.json",
            "corner-changes.json", "r73-reference-only-replay.json", "per-photo.csv", "complete-corner-errors.csv")}}
    write(args.output / "verification.json", verification)
    print(json.dumps({"status": "passed", "recovered": summary["recovered_ids"],
                      "native_misses": len(summary["models"]["native"]["missed_ids"]),
                      "qfl_misses": len(summary["models"]["qfl"]["missed_ids"]),
                      "duplicate_records": len(duplicates), "other_extra_records": len(others),
                      "corner_change_cases": len(corner_cases)}))


if __name__ == "__main__":
    main()

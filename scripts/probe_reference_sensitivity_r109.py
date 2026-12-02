#!/usr/bin/env python3
"""Replay fixed R104 outputs over a discrete one-reference box perturbation grid.

This is retrospective measurement sensitivity, not a detector intervention or an
estimate of annotation uncertainty. Freeze the protocol before executing it.
Only the standard-library parser and the established pure scorer are imported.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import sys
import time

from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou, aggregate_scores, score_image


WIDTH, HEIGHT = 1280, 720
ROLE, HEAD = "reference", "one2one"
GRID = list(itertools.product((-1, 0, 1), repeat=4))
COUNT_KEYS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp")
EXPECTED = {"gold_count": 658, "prediction_count": 678, "tp": 650, "fn": 8,
            "fp": 28, "duplicate_fp": 2, "other_fp": 26}
FIXED_INPUTS = {
    "return/evaluation/details.json.gz": "1d07bb3aec86c9b4e39730fcbf4a3f9fb563b24a8036100a14e9a37cf5d5acac",
    "return/evaluation/summary.json": "94add1259a806f81939fca7ba1e29c115a9cac49073e707f38fee5e8fb3e2226",
    "return/references/r102/manifest.json": "d3d5c1b57cda17f6d39564c2d86daef6c8432f1bfd7e8d093c4813294a093d00",
    "repo/scripts/pose_scoring.py": "04e5cdbef26df978707d0b6e4b82f05471b6012845f7986b9c05c71644ec0018",
    "repo/scripts/evaluate_pose.py": "3f80bd09efbe97327b705ffe6ad3e662111f3e2bc71b69b51a9d38d7baa90ce0",
    "repo/scripts/pose_checkpoint.py": "c1311307fd49b37e60f2939c9b084bc36690c1d13b6b31b9e4c51ea9353562d4",
}
ZERO_WORK = dict.fromkeys(("model_loads", "model_forwards", "model_backwards", "optimizer_updates",
                          "prediction_changes", "persisted_reference_changes", "suppression_runs"), 0)


def need(value, message):
    if not value:
        raise ValueError(message)


def encoded(value, compact=False):
    options = {"sort_keys": True, "allow_nan": False}
    options.update({"separators": (",", ":")} if compact else {"indent": 2})
    return (json.dumps(value, **options) + "\n").encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def save(path, value):
    Path(path).write_bytes(encoded(value))


def ref_id(image, index):
    return f"{image}/R{index + 1:03d}"


def inputs(repo, returned):
    paths = {}
    for logical, expected in FIXED_INPUTS.items():
        origin, relative = logical.split("/", 1)
        path = (repo if origin == "repo" else returned) / relative
        need(sha(path) == expected, "Bound source differs: " + logical)
        paths[logical] = path
    manifest = read(returned / "references/r102/manifest.json")
    need(len(manifest["files"]) == 20, "Expected twenty reference images")
    for image, item in sorted(manifest["files"].items()):
        logical = "return/references/r102/" + item["path"]
        path = returned / "references/r102" / item["path"]
        need(sha(path) == item["sha256"], "Reference source differs: " + image)
        paths[logical] = path
    return {k: {"bytes": p.stat().st_size, "sha256": sha(p)} for k, p in sorted(paths.items())}


def freeze(repo, returned, output):
    bound = inputs(repo, returned)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "sensitivity-protocol.json"
    need(not path.exists(), "Existing protocol preserved; execute it instead")
    protocol = {
        "schema": "r109-discrete-reference-sensitivity-protocol-v1",
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "status": "fixed_before_new_grid_execution",
        "retrospective_disclosure": (
            "R108 already reported duplicate/reference IoUs about 0.50748 and 0.51092. "
            "The two cases motivated this hypothesis; this is not preregistration or independent validation. "
            "Before freezing, nine nominal boxes were observed to extend outside the frame by at most "
            "0.0000057600002 px because of label serialization. No grid matches have been calculated."),
        "question": "Are current reference coverage, matched representatives and extra categories stable on a fixed one-pixel coordinate grid?",
        "cohort": {"role": ROLE, "initializer": "supplied cassette", "head": HEAD,
                   "reference": "r102", "images": 20, "references": 658, "partial_references": 75,
                   "complete_references": 583, "retained_predictions": 678, "nominal_counts": EXPECTED},
        "hypothesis": "At least one current near-threshold duplicate category changes on this grid; the full cohort prevents selecting only those examples.",
        "grid": {"coordinate_order": ["x0", "y0", "x1", "y1"], "offsets_px": [-1, 0, 1],
                 "cartesian_points_per_reference": 81, "one_reference_at_a_time": True,
                 "clip_bounds": [0, 0, WIDTH, HEIGHT],
                 "invalid_rule": "Skip a grid point if clipped x1 <= x0 or y1 <= y0; retain its mapping and reason.",
                 "deduplication": "Deduplicate identical clipped float-coordinate tuples within a reference; retain all 81 point-to-variant mappings.",
                 "zero_offset": "Compare clipped zero-offset state with the exact unmodified nominal separately; do not silently snap nominal boxes."},
        "held_fixed": ["all other reference boxes", "all reference class IDs and known corners",
                       "all prediction boxes, scores, classes, corners, indices and anchors",
                       "existing score, selection and suppression outcomes", "matching IoU 0.50",
                       "endpoint confidence 0.50 and existing endpoint validity rules"],
        "matching": {
            "implementation": "pose_scoring.score_image",
            "order": "Descending prediction confidence, then original prediction index.",
            "assignment": "Eligible unmatched same-class reference with largest IoU >= 0.50, then smallest reference index.",
            "duplicates": "Unmatched output overlapping at least one matched same-class reference at IoU >= 0.50.",
            "nominal_gate": "All 20 image score records, all 658 reference identities and matched indices/anchors, and all 28 extra categories/indices/anchors must agree with the saved return before any perturbation scoring.",
        },
        "outputs": ["exact nominal replay verification", "all 658 reference summaries",
                    "all 81 mappings and every unique valid image-match result in gzip JSON lines",
                    "all 28 original extras' category stability", "both original duplicate-owner summaries"],
        "interpretation_limits": [
            "Discrete evaluated grid extrema are not continuous bounds.",
            "The one-pixel choice is a sensitivity scale, not measured annotator uncertainty.",
            "Gridpoint counts are not probabilities; clipped duplicates are separately reported.",
            "No actual labels, predictions, score thresholds or suppression rules are changed.",
            "A changed category is measurement sensitivity, not detection improvement or physical ownership evidence.",
            "Known corners stay fixed even when a hypothetical box boundary crosses them.",
            "These reused development photographs provide no independent generalization estimate."],
        "budget": {"nominal_image_matching_replays": 20,
                   "maximum_grid_image_matching_replays": 658 * 81,
                   "maximum_total_image_matching_replays": 658 * 81 + 20, **ZERO_WORK},
        "inputs": bound, "runner_sha256": sha(__file__),
    }
    save(path, protocol)
    save(output / "sensitivity-freeze.json", {"protocol_sha256": sha(path),
         "runner_sha256": sha(__file__), "frozen_utc": datetime.now(timezone.utc).isoformat(),
         "grid_image_matching_replays_before_freeze": 0})
    print(json.dumps({"status": "frozen", "protocol_sha256": sha(path), "runner_sha256": sha(__file__)}), flush=True)


def state(score, gold, predictions):
    matched = {p["gold_index"]: p["prediction_index"] for p in score["matches"]}
    matched_outputs = set(matched.values())
    duplicate = set(score["duplicate_prediction_indices"])
    categories = ["matched" if i in matched_outputs else "duplicate" if i in duplicate else "other"
                  for i in range(len(predictions))]
    owners = {i: sorted(gi for gi in matched
                       if predictions[i]["class_id"] == gold[gi]["class_id"]
                       and _box_iou(predictions[i]["bbox_xyxy"], gold[gi]["bbox_xyxy"]) >= .5)
              for i in score["duplicate_prediction_indices"]}
    return {"matches": sorted(matched.items()), "categories": categories,
            "duplicate_owners": owners, "unmatched_gold_indices": score["unmatched_gold_indices"]}


def nominal_replay(gold, predictions, anchors, saved, summary):
    scores, states = {}, {}
    expected_cases = {c["reference_id"]: c for c in saved["cases"]}
    expected_extras = {(c["image"], c["prediction_index"]): c for c in saved["unmatched"]}
    expected_owners = {(c["image"], c["prediction_index"]): sorted(c["matched_reference_owners"])
                       for c in saved["duplicate_owners"]}
    verified_cases = verified_extras = verified_owners = 0
    for image in sorted(gold):
        need(all(p["confidence"] > .25 for p in predictions[image]), "Saved confidence cutoff differs")
        need(len(predictions[image]) == len(anchors[image]), "Prediction-anchor mapping differs")
        score = score_image(gold[image], predictions[image], WIDTH, HEIGHT, .5, .5)
        need(score == saved["per_image"][image], "Exact saved score replay differs: " + image)
        image_state = state(score, gold[image], predictions[image])
        matched = dict(image_state["matches"])
        for gi in range(len(gold[image])):
            identity = ref_id(image, gi)
            expected = expected_cases[identity]
            pi = matched.get(gi)
            need(expected["image"] == image and expected["reference_index"] == gi
                 and expected["detected"] == (pi is not None) and expected["prediction_index"] == pi
                 and expected["anchor"] == (anchors[image][pi] if pi is not None else None),
                 "Nominal reference identity differs: " + identity)
            verified_cases += 1
        for pi in score["unmatched_prediction_indices"]:
            expected = expected_extras[(image, pi)]
            need(expected["category"] == image_state["categories"][pi]
                 and expected["anchor"] == anchors[image][pi]
                 and expected["prediction"] == predictions[image][pi], "Nominal extra identity differs")
            verified_extras += 1
        for pi, owners in image_state["duplicate_owners"].items():
            need(expected_owners[(image, pi)] == sorted(ref_id(image, gi) for gi in owners),
                 "Nominal duplicate owner identity differs")
            verified_owners += 1
        scores[image], states[image] = score, image_state
    aggregate = aggregate_scores(list(scores.values()))
    need({k: aggregate[k] for k in COUNT_KEYS} == EXPECTED, "Nominal cohort counts differ")
    reference_aggregate = summary["measurement"]["references"]["r102"][ROLE][HEAD]["detection"]
    need({k: v for k, v in aggregate.items() if k != "endpoint_errors_px"} == reference_aggregate,
         "Nominal aggregate differs from saved summary")
    need((verified_cases, verified_extras, verified_owners) == (658, 28, 2), "Nominal identity cohort differs")
    return scores, states, {"status": "passed", "exact_saved_per_image_score_equality": 20,
        "verified_reference_cases": verified_cases, "verified_extra_identities": verified_extras,
        "verified_duplicate_owner_sets": verified_owners,
        "aggregate": {k: v for k, v in aggregate.items() if k != "endpoint_errors_px"},
        "per_image": {image: {"counts": {k: scores[image][k] for k in COUNT_KEYS},
                              **states[image]} for image in sorted(gold)}}


def variants_for(box):
    mappings, variants, index = [], [], {}
    for grid_index, delta in enumerate(GRID):
        raw = [value + change for value, change in zip(box, delta)]
        clipped = [min(max(value, 0.), WIDTH if axis % 2 == 0 else HEIGHT)
                   for axis, value in enumerate(raw)]
        valid = clipped[2] > clipped[0] and clipped[3] > clipped[1]
        key = tuple(clipped)
        if valid and key not in index:
            index[key] = len(variants)
            variants.append({"variant_index": len(variants), "bbox_xyxy": clipped, "grid_indices": []})
        vi = index[key] if valid else None
        if valid:
            variants[vi]["grid_indices"].append(grid_index)
        mappings.append({"grid_index": grid_index, "offsets_px": list(delta),
            "bbox_xyxy": clipped, "was_clipped": clipped != raw, "valid": valid,
            "variant_index": vi, "invalid_reason": None if valid else "nonpositive_area"})
    return mappings, variants


def execute(repo, returned, output):
    start = time.monotonic()
    protocol_path = output / "sensitivity-protocol.json"
    protocol = read(protocol_path)
    need(protocol["runner_sha256"] == sha(__file__), "Runner differs from frozen protocol")
    need(inputs(repo, returned) == protocol["inputs"], "Inputs differ from frozen protocol")
    need(read(output / "sensitivity-freeze.json")["protocol_sha256"] == sha(protocol_path), "Protocol freeze differs")
    need(not any((output / name).exists() for name in ("sensitivity-all-cases.jsonl.gz", "sensitivity-summary.json")),
         "Existing result preserved; use a fresh reviewed output directory for any rerun")
    details = read(returned / "evaluation/details.json.gz")
    summary = read(returned / "evaluation/summary.json")
    manifest = read(returned / "references/r102/manifest.json")
    gold = {image: parse_pose_labels((returned / "references/r102" / item["path"]).read_text(),
                                    WIDTH, HEIGHT, image) for image, item in sorted(manifest["files"].items())}
    predictions = details["predictions"][ROLE][HEAD]
    anchors = details["final_anchor_ids"][ROLE][HEAD]
    saved = details["references"]["r102"][ROLE][HEAD]
    need(set(gold) == set(predictions) == set(anchors), "Image population differs")
    need(sum(map(len, gold.values())) == 658, "Reference population differs")
    need(sum(sum(p[2] == 2 for p in r["keypoints"]) < 2 for rows in gold.values() for r in rows) == 75,
         "Partial reference population differs")
    state_input_hash = hashlib.sha256(encoded({"gold": gold, "predictions": predictions, "anchors": anchors})).hexdigest()
    scores, nominal_states, nominal = nominal_replay(gold, predictions, anchors, saved, summary)
    save(output / "sensitivity-nominal.json", nominal)
    print("Nominal gate passed: 20 exact image records, 658 reference cases, 28 extras, 2 owner sets", flush=True)
    extras = {(c["image"], c["prediction_index"]): {
                  "image": c["image"], "prediction_index": c["prediction_index"], "anchor": c["anchor"],
                  "nominal_category": c["category"], "category_grid_counts": Counter(),
                  "category_unique_variant_counts": Counter(), "changed_by_reference_ids": set(),
                  "nominal_duplicate_owners": [ref_id(c["image"], gi) for gi in nominal_states[c["image"]]["duplicate_owners"].get(c["prediction_index"], [])]}
              for c in saved["unmatched"]}
    per_reference, all_changed_references = [], set()
    replays = total_valid = total_invalid = clipped_gridpoints = 0
    self_detect_changes, self_rep_changes, same_detect_rep_changes = [], [], []
    any_image_detection_changes, any_image_rep_changes, any_extra_changes = [], [], []
    global_ranges = {k: [EXPECTED[k], EXPECTED[k]] for k in COUNT_KEYS}
    with (output / "sensitivity-all-cases.jsonl.gz").open("wb") as raw_output:
        with gzip.GzipFile(fileobj=raw_output, mode="wb", mtime=0) as archive:
            for image in sorted(gold):
                rows, preds, image_anchors = gold[image], predictions[image], anchors[image]
                nominal_state = nominal_states[image]
                nominal_matched = dict(nominal_state["matches"])
                for gi, original in enumerate(rows):
                    identity = ref_id(image, gi)
                    mappings, variants = variants_for(original["bbox_xyxy"])
                    valid_points = sum(m["valid"] for m in mappings)
                    total_valid += valid_points
                    total_invalid += 81 - valid_points
                    clipped_gridpoints += sum(m["was_clipped"] for m in mappings)
                    hist, unique_hist = Counter(), Counter()
                    changed_refs, changed_outputs = set(), set()
                    self_detection_changed = self_representative_changed = False
                    same_detect_representative_changed = False
                    image_detection_changed = image_representative_changed = image_extra_changed = False
                    category_hist = [Counter() for _ in preds]
                    overlap_ranges = [[1., 0.] for _ in preds]
                    overlap_pass_counts = [0 for _ in preds]
                    counter_ranges = {k: [EXPECTED[k], EXPECTED[k]] for k in COUNT_KEYS}
                    zero_same = None
                    for variant in variants:
                        varied = dict(original, bbox_xyxy=variant["bbox_xyxy"])
                        varied_gold = rows[:gi] + [varied] + rows[gi + 1:]
                        score = score_image(varied_gold, preds, WIDTH, HEIGHT, .5, .5)
                        replays += 1
                        image_state = state(score, varied_gold, preds)
                        matched = dict(image_state["matches"])
                        selected_pi = matched.get(gi)
                        n = len(variant["grid_indices"])
                        key = "missed" if selected_pi is None else f"A{image_anchors[selected_pi]}:P{selected_pi}"
                        hist[key] += n
                        unique_hist[key] += 1
                        self_detection_changed |= (selected_pi is None) != (nominal_matched.get(gi) is None)
                        self_representative_changed |= selected_pi != nominal_matched.get(gi)
                        same_detect_representative_changed |= (selected_pi is not None and gi in nominal_matched
                                                               and selected_pi != nominal_matched[gi])
                        altered_refs = [j for j in range(len(rows)) if matched.get(j) != nominal_matched.get(j)]
                        changed_refs.update(altered_refs)
                        image_representative_changed |= bool(altered_refs)
                        image_detection_changed |= any((j in matched) != (j in nominal_matched) for j in altered_refs)
                        altered_outputs = [pi for pi, cat in enumerate(image_state["categories"])
                                           if cat != nominal_state["categories"][pi]]
                        changed_outputs.update(altered_outputs)
                        image_extra_changed |= bool(altered_outputs)
                        for pi, category in enumerate(image_state["categories"]):
                            category_hist[pi][category] += n
                            value = _box_iou(preds[pi]["bbox_xyxy"], variant["bbox_xyxy"])
                            overlap_ranges[pi][0] = min(overlap_ranges[pi][0], value)
                            overlap_ranges[pi][1] = max(overlap_ranges[pi][1], value)
                            overlap_pass_counts[pi] += n * (value >= .5 and preds[pi]["class_id"] == original["class_id"])
                            extra = extras.get((image, pi))
                            if extra is not None:
                                extra["category_grid_counts"][category] += n
                                extra["category_unique_variant_counts"][category] += 1
                                if category != extra["nominal_category"]:
                                    extra["changed_by_reference_ids"].add(identity)
                        counts = {k: EXPECTED[k] - scores[image][k] + score[k] for k in COUNT_KEYS}
                        for k, value in counts.items():
                            for ranges in (global_ranges, counter_ranges):
                                ranges[k][0], ranges[k][1] = min(ranges[k][0], value), max(ranges[k][1], value)
                        if 40 in variant["grid_indices"]:
                            zero_same = image_state == nominal_state
                        variant.update(selected_reference_prediction_index=selected_pi,
                            selected_reference_anchor=image_anchors[selected_pi] if selected_pi is not None else None,
                            image_counts={k: score[k] for k in COUNT_KEYS}, whole_cohort_counts=counts,
                            matching=image_state,
                            match_ious=[m["iou"] for m in score["matches"]],
                            match_iou_prediction_order=[m["prediction_index"] for m in score["matches"]],
                            selected_reference_prediction_ious=[_box_iou(p["bbox_xyxy"], variant["bbox_xyxy"]) for p in preds],
                            changed_reference_indices=altered_refs, changed_output_category_indices=altered_outputs)
                    need(zero_same is not None, "Zero-offset grid point was invalid")
                    nominal_pi = nominal_matched.get(gi)
                    result = {"reference_id": identity, "image": image, "reference_index": gi,
                        "known_corners": sum(p[2] == 2 for p in original["keypoints"]),
                        "nominal_bbox_xyxy": original["bbox_xyxy"],
                        "nominal_detected": nominal_pi is not None,
                        "nominal_prediction_index": nominal_pi,
                        "nominal_anchor": image_anchors[nominal_pi] if nominal_pi is not None else None,
                        "nominal_box_outside_image": mappings[40]["bbox_xyxy"] != original["bbox_xyxy"],
                        "clipped_zero_offset_matching_equals_nominal": zero_same,
                        "valid_gridpoints": valid_points, "invalid_gridpoints": 81 - valid_points,
                        "unique_valid_variants": len(variants),
                        "clipped_gridpoints": sum(m["was_clipped"] for m in mappings),
                        "selected_reference_state_grid_counts": dict(hist),
                        "selected_reference_state_unique_counts": dict(unique_hist),
                        "selected_detection_stable": not self_detection_changed,
                        "selected_representative_stable_including_missing": not self_representative_changed,
                        "selected_matched_to_matched_representative_switch": same_detect_representative_changed,
                        "any_image_reference_detection_changed": image_detection_changed,
                        "any_image_reference_representative_changed": image_representative_changed,
                        "any_image_output_category_changed": image_extra_changed,
                        "affected_reference_ids": [ref_id(image, j) for j in sorted(changed_refs)],
                        "affected_output_category_indices": sorted(changed_outputs),
                        "whole_cohort_count_ranges_including_nominal": counter_ranges,
                        "all_image_prediction_overlap_and_category_summaries": [
                            {"prediction_index": pi, "anchor": image_anchors[pi],
                             "nominal_category": nominal_state["categories"][pi],
                             "category_grid_counts": dict(category_hist[pi]),
                             "nominal_reference_iou": _box_iou(p["bbox_xyxy"], original["bbox_xyxy"]),
                             "grid_reference_iou_range": overlap_ranges[pi],
                             "eligible_gridpoints": overlap_pass_counts[pi]}
                            for pi, p in enumerate(preds)]}
                    per_reference.append(result)
                    all_changed_references.update(result["affected_reference_ids"])
                    for condition, collection in ((self_detection_changed, self_detect_changes),
                            (self_representative_changed, self_rep_changes),
                            (same_detect_representative_changed, same_detect_rep_changes),
                            (image_detection_changed, any_image_detection_changes),
                            (image_representative_changed, any_image_rep_changes),
                            (image_extra_changed, any_extra_changes)):
                        if condition:
                            collection.append(identity)
                    archive.write(encoded({"reference_id": identity, "image": image, "reference_index": gi,
                        "nominal_bbox_xyxy": original["bbox_xyxy"], "grid_mappings": mappings,
                        "unique_valid_variants": variants}, compact=True))
                print(f"Completed {image}: {len(rows)} references; cumulative {replays} unique grid replays", flush=True)
    need(total_valid + total_invalid == 658 * 81 and replays <= 658 * 81, "Execution budget exceeded")
    need(hashlib.sha256(encoded({"gold": gold, "predictions": predictions, "anchors": anchors})).hexdigest()
         == state_input_hash, "Original labels or predictions changed in memory")
    need(inputs(repo, returned) == protocol["inputs"], "Input files changed during execution")
    extra_rows = []
    for _, row in sorted(extras.items()):
        row["category_grid_counts"] = dict(row["category_grid_counts"])
        row["category_unique_variant_counts"] = dict(row["category_unique_variant_counts"])
        row["changed_by_reference_ids"] = sorted(row["changed_by_reference_ids"])
        row["category_stable_under_any_one_reference_grid"] = not row["changed_by_reference_ids"]
        row["gridpoint_denominator"] = sum(row["category_grid_counts"].values())
        row["denominator_scope"] = "All valid one-reference grid points in this output's photograph; not a probability."
        extra_rows.append(row)
    by_ref = {r["reference_id"]: r for r in per_reference}
    duplicate_focus = []
    for item in saved["duplicate_owners"]:
        image, pi = item["image"], item["prediction_index"]
        for owner in item["matched_reference_owners"]:
            row = by_ref[owner]
            duplicate = next(x for x in row["all_image_prediction_overlap_and_category_summaries"] if x["prediction_index"] == pi)
            representative = next(x for x in row["all_image_prediction_overlap_and_category_summaries"]
                                  if x["prediction_index"] == row["nominal_prediction_index"])
            duplicate_focus.append({"reference_id": owner,
                "nominal_duplicate_anchor": item["anchor"], "nominal_matched_anchor": row["nominal_anchor"],
                "duplicate": duplicate, "nominal_representative": representative,
                "unchanged_mutual_prediction_iou": _box_iou(predictions[image][pi]["bbox_xyxy"],
                    predictions[image][row["nominal_prediction_index"]]["bbox_xyxy"]),
                "reference_detected_every_valid_gridpoint": row["selected_detection_stable"] and row["nominal_detected"],
                "matched_representative_stable": row["selected_representative_stable_including_missing"],
                "valid_gridpoints": row["valid_gridpoints"], "unique_valid_variants": row["unique_valid_variants"]})
    findings = {"schema": "r109-discrete-reference-sensitivity-results-v1", "status": "completed",
        "protocol_sha256": sha(protocol_path), "runner_sha256": sha(__file__),
        "scope": "Supplied R104 one2one retained outputs against R102 development references; one reference perturbed at a time.",
        "nominal_counts": EXPECTED,
        "image_count": 20, "reference_count": 658,
        "nominal_image_matching_replays": 20, "grid_image_matching_replays": replays,
        "total_image_matching_replays": replays + 20,
        "all_cartesian_gridpoints": 658 * 81, "valid_gridpoints": total_valid,
        "invalid_gridpoints": total_invalid, "clipped_gridpoints": clipped_gridpoints,
        "deduplicated_gridpoint_replays_avoided": total_valid - replays,
        "nominal_boxes_outside_image_due_to_serialization": sum(r["nominal_box_outside_image"] for r in per_reference),
        "clipped_zero_offset_matching_changes": [r["reference_id"] for r in per_reference if not r["clipped_zero_offset_matching_equals_nominal"]],
        "selected_reference_detection_changes": self_detect_changes,
        "selected_reference_representative_changes_including_missing": self_rep_changes,
        "selected_matched_to_matched_representative_switches": same_detect_rep_changes,
        "perturbation_reference_ids_causing_any_image_detection_change": any_image_detection_changes,
        "perturbation_reference_ids_causing_any_image_representative_change": any_image_rep_changes,
        "perturbation_reference_ids_causing_any_output_category_change": any_extra_changes,
        "affected_reference_ids_including_other_references": sorted(all_changed_references),
        "whole_cohort_counts_ranges_across_separate_one_reference_scenarios": global_ranges,
        "by_known_corner_count": {str(n): {
            "references": sum(r["known_corners"] == n for r in per_reference),
            "nominal_detected": sum(r["known_corners"] == n and r["nominal_detected"] for r in per_reference),
            "selected_detection_changes": sum(r["known_corners"] == n and not r["selected_detection_stable"] for r in per_reference),
            "selected_representative_changes_including_missing": sum(r["known_corners"] == n and not r["selected_representative_stable_including_missing"] for r in per_reference),
            "causes_any_output_category_change": sum(r["known_corners"] == n and r["any_image_output_category_changed"] for r in per_reference)
        } for n in (0, 1, 2)},
        "all_nominal_misses": [{k: r[k] for k in ("reference_id", "known_corners", "valid_gridpoints",
            "unique_valid_variants", "selected_detection_stable", "selected_reference_state_grid_counts")}
            for r in per_reference if not r["nominal_detected"]],
        "all_28_original_extras": extra_rows, "original_duplicate_owner_focus": duplicate_focus,
        "limits": protocol["interpretation_limits"], **ZERO_WORK}
    save(output / "sensitivity-reference-summary.json", {"protocol_sha256": sha(protocol_path), "references": per_reference})
    save(output / "sensitivity-summary.json", findings)
    elapsed = time.monotonic() - start
    save(output / "sensitivity-execution.json", {
        "status": "completed", "protocol_sha256": sha(protocol_path), "runner_sha256": sha(__file__),
        "elapsed_seconds": elapsed, "python": platform.python_version(),
        "inputs_unchanged": True, "in_memory_reference_prediction_anchor_bytes_unchanged": True,
        "nominal_identity_gate": "passed_before_grid", "total_image_matching_replays": replays + 20,
        "grid_image_matching_replays": replays, "original_image_pixels_used": False,
        "outputs": {name: {"sha256": sha(output / name), "bytes": (output / name).stat().st_size}
                    for name in ("sensitivity-nominal.json", "sensitivity-all-cases.jsonl.gz",
                                 "sensitivity-reference-summary.json", "sensitivity-summary.json")}, **ZERO_WORK})
    print(json.dumps({"status": "completed", "seconds": elapsed, "grid_replays": replays,
        "selected_detection_changes": self_detect_changes,
        "selected_representative_changes": self_rep_changes,
        "output_category_changes_caused_by": any_extra_changes,
        "original_duplicate_owner_focus": duplicate_focus}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run"))
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--return-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    need((args.repo / "scripts/probe_reference_sensitivity_r109.py").resolve() == Path(__file__).resolve(),
         "Execute the script in the declared repository")
    (freeze if args.mode == "freeze" else execute)(args.repo.resolve(), args.return_root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()

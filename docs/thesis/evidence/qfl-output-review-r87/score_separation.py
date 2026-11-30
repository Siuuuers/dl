#!/usr/bin/env python3
"""Derive one protected-score boundary from completed QFL outputs; no sweep."""

import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from run_corner_average_r58 import report

EVIDENCE = ROOT / "docs/thesis/evidence"
METHOD = "pr157_qfl"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def identity(image, index, prediction):
    return {"image": image, "completed_output_index_zero_based": index,
            "completed_output_ordinal_one_based": index + 1,
            "completed_source_id_r68": f"{METHOD}/{image}/O{index + 1:03d}",
            "completed_ordinal_id_r66": f"{METHOD}/{image}/P{index + 1:03d}",
            "archived_primary_prediction_id": prediction.get("primary_prediction_id")}


def ref_id(image, index):
    return f"r50/{image}/R{index + 1:03d}"


def main():
    input_paths = [EVIDENCE / "partial-detection-r68/predictions.json.gz",
                   EVIDENCE / "partial-detection-r68/reference-labels.json.gz",
                   EVIDENCE / "quality-focal-return/paired-cases.json"]
    predictions = read(input_paths[0])[METHOD]["unchanged"]
    labels = read(input_paths[1])["r50"]
    gold = {image: parse_pose_labels(text, 1280, 720, image) for image, text in labels.items()}
    recoveries = sorted("r50/" + x["id"] for x in read(input_paths[2])["r50"]["detection_gains"])
    assert len(recoveries) == 6
    assert all(p["confidence"] > .25 for values in predictions.values() for p in values)
    baseline, image_scores, states = report(gold, predictions)
    baseline_matches = {}
    matched_by_output = {}
    for image, score in image_scores.items():
        for match in score["matches"]:
            index, gi = match["prediction_index"], match["gold_index"]
            baseline_matches[ref_id(image, gi)] = (image, gi, index)
            matched_by_output[image, index] = ref_id(image, gi)
    assert len(baseline_matches) == 642
    assert set(recoveries) <= baseline_matches.keys()

    support = {}
    for reference_id, (image, gi, matched_index) in baseline_matches.items():
        target = gold[image][gi]
        eligible = []
        for index, prediction in enumerate(predictions[image]):
            overlap = _box_iou(prediction["bbox_xyxy"], target["bbox_xyxy"])
            if prediction["class_id"] == target["class_id"] and overlap >= .5:
                eligible.append({**identity(image, index, prediction),
                                 "confidence": prediction["confidence"], "reference_iou": overlap,
                                 "baseline_matched_reference_id": matched_by_output.get((image, index)),
                                 "is_baseline_match_for_this_target": index == matched_index})
        assert eligible
        prediction = predictions[image][matched_index]
        support[reference_id] = {
            "reference_id": reference_id,
            "known_reference_corners": sum(p[2] == 2 for p in target["keypoints"]),
            "baseline_match": {**identity(image, matched_index, prediction), "confidence": prediction["confidence"]},
            "maximum_eligible_confidence": max(p["confidence"] for p in eligible),
            "eligible_output_count": len(eligible),
            "eligible_outputs": sorted(eligible, key=lambda p: (-p["confidence"], p["completed_output_index_zero_based"])),
        }

    protected_sets = {}
    for name, protected in (("all_baseline_matched_references", sorted(baseline_matches)),
                            ("six_original_qfl_recoveries", recoveries)):
        assigned_minimum = min(support[r]["baseline_match"]["confidence"] for r in protected)
        support_minimum = min(support[r]["maximum_eligible_confidence"] for r in protected)
        # A support upper bound alone could be loose under greedy matching.
        # Here it coincides with the baseline-match boundary and has a unique-output bottleneck.
        assert assigned_minimum == support_minimum
        first = [r for r in protected if support[r]["maximum_eligible_confidence"] == support_minimum]
        assert all(support[r]["eligible_output_count"] == 1 for r in first)
        boundary = assigned_minimum
        float64_below = math.nextafter(boundary, -math.inf)
        bits = struct.unpack(">I", struct.pack(">f", boundary))[0]
        assert struct.unpack(">f", struct.pack(">I", bits))[0] == boundary
        float32_below = struct.unpack(">f", struct.pack(">I", bits - 1))[0]
        protected_sets[name] = {
            "protected_reference_count": len(protected), "protected_reference_ids": protected,
            "minimum_baseline_assigned_confidence": assigned_minimum,
            "minimum_over_targets_of_maximum_eligible_cached_confidence": support_minimum,
            "admissible_real_threshold_interval": {"lower_inclusive": .25, "upper_exclusive": boundary},
            "strict_threshold_supremum_not_attained": boundary,
            "largest_admissible_float64_threshold": float64_below,
            "largest_admissible_float32_threshold": float32_below,
            "first_protected_loss_at_threshold_equal_to_supremum": first,
            "first_loss_cases": [support[r] for r in first],
        }
    thresholds = sorted({.25, *(x["largest_admissible_float64_threshold"] for x in protected_sets.values())})
    assert len(thresholds) == 2, "The two protection sets are expected to share one boundary"
    evaluated = []
    for threshold in thresholds:
        selected = {image: [i for i, p in enumerate(values) if p["confidence"] > threshold]
                    for image, values in predictions.items()}
        filtered = {image: [predictions[image][i] for i in indices] for image, indices in selected.items()}
        measurement, scores, after_states = report(gold, filtered)
        retained_matches = {
            ref_id(image, m["gold_index"]): selected[image][m["prediction_index"]]
            for image, score in scores.items() for m in score["matches"]}
        same_matches = (set(retained_matches) == set(baseline_matches)
                        and all(retained_matches[r] == baseline_matches[r][2] for r in baseline_matches))
        assert same_matches
        for before, after in zip(states, after_states):
            assert all(before[k] == after[k] for k in
                       ("image", "reference_index", "detected", "complete_reference",
                        "maximum_corner_error_px", "within5", "within10"))
        removed = []
        for image, values in predictions.items():
            for index, prediction in enumerate(values):
                if index in selected[image]:
                    continue
                status = ("matched" if (image, index) in matched_by_output else
                          "duplicate" if index in image_scores[image]["duplicate_prediction_indices"] else "other_extra")
                removed.append({**identity(image, index, prediction), "confidence": prediction["confidence"],
                                "baseline_status": status, "prediction": prediction})
        assert all(r["baseline_status"] != "matched" for r in removed)
        measurement["detection"].pop("endpoint_errors_px", None)
        evaluated.append({"threshold": threshold, "comparison": "confidence > threshold",
                          "measurement": measurement,
                          "all_baseline_matches_and_original_match_identities_preserved": same_matches,
                          "all_matched_prediction_records_unchanged": True,
                          "known_corner_outcomes_unchanged": True,
                          "six_recoveries_preserved": set(recoveries) <= retained_matches.keys(),
                          "removed_outputs": removed,
                          "removed_extras": len(removed),
                          "removed_duplicates": sum(r["baseline_status"] == "duplicate" for r in removed),
                          "removed_other_extras": sum(r["baseline_status"] == "other_extra" for r in removed)})

    result = {
        "schema": "qfl-score-separation-r87-v1", "status": "passed",
        "method": METHOD, "reference": "r50", "fronts": 654,
        "purpose": "Necessary score-separation limit on fixed completed outputs; not a recommended deployment threshold.",
        "inputs": {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p.read_bytes())} for p in input_paths},
        "source_sha256": {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in
                          (Path(__file__), ROOT / "scripts/pose_scoring.py", ROOT / "scripts/run_corner_average_r58.py",
                           ROOT / "scripts/evaluate_pose.py")},
        "protected_sets": protected_sets,
        "evaluated_threshold_count": len(thresholds), "evaluated_conditions": evaluated,
        "protected_target_support": support,
        "exact_greedy_matching_argument":
            "Strict score filtering retains a prefix of the scorer's descending-confidence order, preserving index tie order. "
            "Every surviving prediction encounters the same previous matched references and therefore retains its assignment. "
            "Alternative eligible outputs were enumerated for every protected target. The limiting target has only one eligible "
            "cached output, so at or above its confidence no assignment algorithm can recover it from the retained cache. "
            "Replaying the float64 predecessor preserves all original matches, establishing that this necessary bound is tight.",
        "numeric_semantics":
            "There is no largest admissible real threshold because acceptance is strictly greater. The supremum is excluded. "
            "The largest float64 predecessor is used in the two evaluated conditions. A float32 implementation must use the "
            "float32 predecessor; rounding the float64 predecessor back to float32 reproduces the excluded boundary.",
        "first_loss_at_exact_boundary_is_derived_from_exhaustive_cached_support_not_an_extra_threshold_run": True,
        "limitations": [
            "These are completed outputs after existing native/postclip NMS; filtering cannot recover suppressed or previously filtered hypotheses.",
            "The bound uses r50 reference outcomes and is a retrospective diagnostic on reused development images.",
            "Only the named baseline threshold and the single necessary safe boundary are evaluated; no broad threshold sweep is performed.",
            "R66 P identifiers label completed-list ordinals. They are distinct from archived primary_prediction_id, recorded separately.",
        ],
        "new_inference": False, "new_training": False, "new_deployment_setting": False,
    }
    output = Path(__file__).with_name("score-separation.json")
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": "passed", "evaluated_thresholds": thresholds,
                      "boundary": protected_sets["all_baseline_matched_references"]["strict_threshold_supremum_not_attained"],
                      "first_loss": protected_sets["all_baseline_matched_references"]["first_protected_loss_at_threshold_equal_to_supremum"],
                      "removed_extras": evaluated[-1]["removed_extras"], "removed_duplicates": evaluated[-1]["removed_duplicates"]}))


if __name__ == "__main__":
    main()

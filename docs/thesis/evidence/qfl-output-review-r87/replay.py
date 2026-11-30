#!/usr/bin/env python3
"""Audit already completed QFL/native output rules; no new rule or inference."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_corner_suppression_r69 import known_corners, matrix_row
from evaluate_pose import parse_pose_labels
from run_corner_average_r58 import report

METHODS = ("pr157_native", "pr157_qfl")
VARIANTS = ("unchanged", "mutual_view_support", "additional_nms_060",
            "additional_nms_050", "corner_qualified_nms_060", "unpaired_reflection_union")
RUNS = ("duplicate-audit-r66", "corner-suppression-r69", "partial-detection-r68")
EVIDENCE = ROOT / "docs/thesis/evidence"
INPUTS = {}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(relative):
    path = EVIDENCE / relative
    data = path.read_bytes()
    INPUTS[str(path.relative_to(ROOT))] = {"bytes": len(data), "sha256": sha(data)}
    if relative.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(data.decode())))
    return json.loads(gzip.decompress(data) if relative.endswith(".gz") else data)


def source_id(method, image, index):
    return f"{method}/{image}/O{index + 1:03d}"


def target_id(reference, row):
    return f"{reference}/{row['image']}/R{row['reference_index'] + 1:03d}"


def enriched(reference, gold, output, identities, states):
    result = {}
    for row in states:
        image, gi, pi = row["image"], row["reference_index"], row["prediction_index"]
        prediction = output[image][pi] if pi is not None else None
        result[target_id(reference, row)] = {
            **row, "source_id": identities[image][pi] if pi is not None else None,
            "known_corners": sum(p[2] == 2 for p in gold[image][gi]["keypoints"]),
            "known_corner_outcomes": known_corners(gold[image][gi], prediction),
        }
    return result


def changes(before, after, compare_sources):
    gains, losses, pair5_gains, pair5_losses, pair10_gains, pair10_losses = [], [], [], [], [], []
    detail, thresholds = [], []
    for identity, a in before.items():
        b = after[identity]
        if b["detected"] and not a["detected"]:
            gains.append(identity)
        if a["detected"] and not b["detected"]:
            losses.append(identity)
        for tolerance, positive, negative in ((5, pair5_gains, pair5_losses), (10, pair10_gains, pair10_losses)):
            if a["within" + str(tolerance)] != b["within" + str(tolerance)]:
                (positive if b["within" + str(tolerance)] else negative).append(identity)
        rematched = (a["detected"] and b["detected"] and a["source_id"] != b["source_id"])
        corner_threshold_change = any(
            any(x[k] != y[k] for k in ("available", "within5", "within10"))
            for x, y in zip(a["known_corner_outcomes"], b["known_corner_outcomes"]))
        if corner_threshold_change:
            thresholds.append(identity)
        if (a["detected"] != b["detected"] or corner_threshold_change or (compare_sources and rematched)):
            detail.append({"reference_id": identity, "known_corners": a["known_corners"],
                           "rematched_within_one_model": compare_sources and rematched,
                           "before": a, "after": b})
    return {"detection_gain_ids": gains, "detection_loss_ids": losses,
            "complete_pair5_gain_ids": pair5_gains, "complete_pair5_loss_ids": pair5_losses,
            "complete_pair10_gain_ids": pair10_gains, "complete_pair10_loss_ids": pair10_losses,
            "known_corner_threshold_change_ids": thresholds, "details": detail}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qfl-raw", type=Path, required=True,
                        help="Previously extracted and verified PR157 archive; no acquisition performed")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    archive = args.qfl_raw.parent / "baomai-quality-focal-r61-results.zip"
    archive_bytes = archive.read_bytes()
    archive_sha = "cf7b7b71349b9412bd5272001f5071afcf8d3b356423deb6c233cb1e6c326c4a"
    assert len(archive_bytes) == 7528011 and sha(archive_bytes) == archive_sha
    raw_input_hashes = {}
    raw_members = ("evaluation/details.json.gz", "evaluation/summary.json", "loss-guard.json",
                   "reference/receipt.json", "candidate/receipt.json",
                   "source/scripts/quality_focal_r61.py", "source/scripts/check_quality_focal_r61.py")
    with ZipFile(io.BytesIO(archive_bytes)) as zipped:
        for member in raw_members:
            data = (args.qfl_raw / member).read_bytes()
            assert data == zipped.read(member), member
            raw_input_hashes[member] = {"bytes": len(data), "sha256": sha(data)}
    raw_details = json.loads(gzip.decompress((args.qfl_raw / "evaluation/details.json.gz").read_bytes()))
    raw_summary = json.loads((args.qfl_raw / "evaluation/summary.json").read_bytes())
    expected = {}
    archived_rows = 0
    for run in RUNS:
        for row in load(run + "/matrix.csv"):
            if row["method"] not in METHODS:
                continue
            archived_rows += 1
            key = (row["reference"], row["method"], row["variant"])
            entry = expected.setdefault(key, {"rows": [], "runs": []})
            entry["rows"].append(row)
            entry["runs"].append(run)
    labels = load("partial-detection-r68/reference-labels.json.gz")
    gold = {reference: {image: parse_pose_labels(text, 1280, 720, reference + "/" + image)
                        for image, text in images.items()} for reference, images in labels.items()}
    r68 = load("partial-detection-r68/predictions.json.gz")
    selection68 = load("partial-detection-r68/union-selection.json.gz")
    r66 = load("duplicate-audit-r66/selected-original-indices.json.gz")
    r69 = load("corner-suppression-r69/predictions.json.gz")
    selection69 = load("corner-suppression-r69/selected-indices.json.gz")
    prior_pairs = load("quality-focal-return/paired-cases.json")
    # Retain hashes of prior changed-target/removal ledgers used to cross-check the review.
    r66_changes = load("duplicate-audit-r66/paired-changes.json.gz")
    r69_changes = load("corner-suppression-r69/target-changes.json.gz")
    r68_changes = load("partial-detection-r68/union-target-changes.json.gz")
    removals66 = load("duplicate-audit-r66/removed-outputs.json.gz")
    removals69 = load("corner-suppression-r69/removed-outputs.json.gz")
    outputs, identities = {}, {}
    for method in METHODS:
        base = r68[method]["unchanged"]
        assert base == r69[method]["unchanged"]
        role = "reference" if method == "pr157_native" else "candidate"
        assert base == raw_details["predictions"][role]["two_view"]
        for variant in VARIANTS:
            key = (method, variant)
            if variant == "unpaired_reflection_union":
                outputs[key] = r68[method][variant]
                identities[key] = {image: item["union_source_ids"] for image, item in selection68[method].items()}
            else:
                selected = (selection69[method][variant] if variant == "corner_qualified_nms_060"
                            else r66[method][variant])
                outputs[key] = {image: [base[image][i] for i in indices] for image, indices in selected.items()}
                identities[key] = {image: [source_id(method, image, i) for i in indices]
                                   for image, indices in selected.items()}
                if variant in r69[method]:
                    assert outputs[key] == r69[method][variant]

    matrix, state_maps = [], {}
    for (reference, method, variant), prior in expected.items():
        output = outputs[method, variant]
        measured, _, states = report(gold[reference], output)
        row = matrix_row(reference, method, variant, measured, states, gold[reference], output)
        for old in prior["rows"]:
            assert all(str(row[k]) == v for k, v in old.items() if k in row), (reference, method, variant)
        state_map = enriched(reference, gold[reference], output, identities[method, variant], states)
        state_maps[reference, method, variant] = state_map
        corners = [c for state in state_map.values() for c in state["known_corner_outcomes"]]
        one = [c for state in state_map.values() if state["known_corners"] == 1 for c in state["known_corner_outcomes"]]
        row.update(existing_runs=prior["runs"], known_corner_count=len(corners),
                   known_corner_returned=sum(c["available"] for c in corners),
                   known_corner_within5=sum(c["within5"] for c in corners),
                   known_corner_within10=sum(c["within10"] for c in corners),
                   one_known_corner_returned=sum(c["available"] for c in one),
                   one_known_corner_within5=sum(c["within5"] for c in one),
                   one_known_corner_within10=sum(c["within10"] for c in one))
        matrix.append(row)

    rules, paired = [], []
    recovered = sorted("r50/" + x["id"] for x in prior_pairs["r50"]["detection_gains"])
    assert len(recovered) == 6 and not prior_pairs["r50"]["detection_losses"]
    for reference, method, variant in expected:
        if variant == "unchanged":
            continue
        result = changes(state_maps[reference, method, "unchanged"], state_maps[reference, method, variant], True)
        entry = {"reference": reference, "method": method, "variant": variant, **result}
        if reference == "r50" and method == "pr157_qfl":
            entry["six_baseline_recoveries_lost"] = sorted(set(recovered) & set(result["detection_loss_ids"]))
            entry["six_baseline_recoveries_preserved"] = sorted(set(recovered) - set(result["detection_loss_ids"]))
        # Check the newly enriched replay against original target-change ledgers.
        if variant in ("mutual_view_support", "additional_nms_050", "additional_nms_060") and reference != "r67":
            prior = [x for x in r66_changes if x["reference"] == reference and x["method"] == method and x["variant"] == variant]
            assert sorted(x["id"] for x in prior) == sorted(x["reference_id"] for x in result["details"])
        elif variant in ("additional_nms_060", "corner_qualified_nms_060"):
            prior = [x for x in r69_changes if x["reference"] == reference and x["method"] == method and x["variant"] == variant]
            assert sorted(x["reference_id"] for x in prior) == sorted(x["reference_id"] for x in result["details"])
        elif variant == "unpaired_reflection_union":
            prior = [x for x in r68_changes if x["reference"] == reference and x["method"] == method]
            assert sorted(x["reference_id"] for x in prior) == sorted(x["reference_id"] for x in result["details"])
        rules.append(entry)
    for reference, method, variant in expected:
        if method != "pr157_qfl":
            continue
        paired.append({"reference": reference, "variant": variant,
                       **changes(state_maps[reference, "pr157_native", variant],
                                 state_maps[reference, "pr157_qfl", variant], False)})

    removal_summary = []
    for source, rows in (("duplicate-audit-r66", removals66), ("corner-suppression-r69", removals69)):
        for method in METHODS:
            for variant in VARIANTS:
                selected = [r for r in rows if r["reference"] == "r50" and r["method"] == method and r["variant"] == variant]
                if not selected:
                    continue
                removal_summary.append({"source": source, "method": method, "variant": variant,
                    "removed_output_count": len(selected),
                    "baseline_status_counts": dict(Counter(r.get("baseline_status", r.get("removed_baseline", {}).get("status")) for r in selected)),
                    "removed_source_ids": [source_id(method, r["image"], r["original_index"]) for r in selected]})

    raw_sources = {}
    guard = json.loads((args.qfl_raw / "loss-guard.json").read_bytes())
    assert guard["status"] == "passed" and guard["optimizer_updates"] == 0
    for name in ("quality_focal_r61.py", "check_quality_focal_r61.py"):
        local = (ROOT / "scripts" / name).read_bytes()
        assert local == (args.qfl_raw / "source/scripts" / name).read_bytes()
        assert sha(local) == guard["source_sha256"][name]
        raw_sources[name] = sha(local)
    receipt_contracts = {}
    for role in ("reference", "candidate"):
        receipt = json.loads((args.qfl_raw / role / "receipt.json").read_bytes())
        receipt_contracts[role] = {"focal_beta": receipt["focal_beta"], "classification_gain": receipt["settings"]["cls"],
                                   "seed": receipt["settings"]["seed"], "epochs": len(receipt["epochs"]),
                                   "initial_state_sha256": receipt["initial_state_sha256"]}
    assert [receipt_contracts[r]["focal_beta"] for r in ("reference", "candidate")] == [0, 2]
    assert all(receipt_contracts[r]["classification_gain"] == .5 for r in receipt_contracts)
    original_two_view = {}
    for method, role in (("pr157_native", "reference"), ("pr157_qfl", "candidate")):
        original = raw_details["predictions"][role]["original"]
        measurement, _, states = report(gold["r50"], original)
        measurement["detection"].pop("endpoint_errors_px", None)
        assert measurement == raw_summary["measurement"]["references"]["r50"][role]["original"]
        source_ids = {image: [source_id(method, image, i) for i in range(len(values))]
                      for image, values in original.items()}
        original_states = enriched("r50", gold["r50"], original, source_ids, states)
        original_two_view[method] = {
            "original_view_measurement": measurement,
            "association_status_counts": dict(Counter(link["status"] for links in raw_details["associations"][role].values() for link in links)),
            "original_to_two_view_changes": changes(original_states, state_maps["r50", method, "unchanged"], True),
        }
    summary = {
        "schema": "qfl-existing-output-review-r87-v1", "status": "passed",
        "scope": "Re-score only archived output rules; supplement existing results with paired arms and known-corner outcomes.",
        "existing_matrix_rows_reproduced": archived_rows, "distinct_existing_arm_reference_rule_rows": len(matrix),
        "new_inference": False, "new_training": False, "threshold_search": False, "annotations_changed": False,
        "six_r50_baseline_recoveries": recovered,
        "inputs": INPUTS,
        "qfl_archive_sha256": archive_sha,
        "qfl_archive_bytes": len(archive_bytes),
        "qfl_extracted_members_verified_against_archive": raw_input_hashes,
        "script_sha256": sha(Path(__file__).read_bytes()),
        "scoring_source_sha256": {name: sha((ROOT / "scripts" / name).read_bytes()) for name in
                                  ("pose_scoring.py", "run_corner_average_r58.py", "analyze_corner_suppression_r69.py", "evaluate_pose.py")},
        "qfl_archived_loss_guard_audit": {
            "guard_sha256": sha((args.qfl_raw / "loss-guard.json").read_bytes()),
            "executed_loss_sources_equal_current_sources": raw_sources,
            "scalar_guard": guard["scalar_gradient_guard"],
            "full_network_beta0_control_equivalence": guard["full_network_control_equivalence"],
            "receipt_contracts": receipt_contracts,
            "new_guard_execution": False,
            "per_logit_derivative_before_native_scaling": "(p-y)^3 + 2*(p-y)*p*(1-p)*BCEWithLogits(z,y)",
            "native_scaling": "branch_weight * actual_batch_size * hyp.cls * class_weight / max(sum(original_detached_target_scores), 1)",
            "normalizer_is_not_modulated": True,
            "floor_or_additive_bce_in_completed_qfl_source": False,
        },
        "r50_removed_outputs": removal_summary,
        "original_and_two_view": original_two_view,
        "limitations": [
            "All rules reuse the same development photographs. This is not independent validation or a new trained result.",
            "A formal duplicate is defined against a reference; an unmatched output is not automatically a physical background region.",
            "The six recovered IDs are r50 identities; equal row numbers under another reference need not identify the same target.",
            "Output source IDs use O for original completed output and F for reflected output; r66 P IDs have the same numeric original index.",
            "Prior removal probes are separate. No support/suppression/corner/union combination is newly evaluated here.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("summary.json", summary), ("rule-target-changes.json", rules),
                        ("paired-native-qfl-changes.json", paired)):
        (args.output / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (args.output / "matrix.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0]))
        writer.writeheader()
        for row in matrix:
            writer.writerow({**row, "existing_runs": ";".join(row["existing_runs"])})
    print(json.dumps({"status": "passed", "existing_rows_reproduced": archived_rows,
                      "distinct_rows": len(matrix), "rule_ledgers": len(rules), "paired_ledgers": len(paired)}))


if __name__ == "__main__":
    main()

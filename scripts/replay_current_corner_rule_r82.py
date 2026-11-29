#!/usr/bin/env python3
"""Transfer the unchanged historical corner rule to four current cached outputs.

No image decoding, model loading, inference, optimization or threshold search.
The separate current-stage trace must pass before its companion is interpreted.
"""
from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

sys.dont_write_bytecode = True
import analyze_corner_suppression_r69 as historical
import run_intensity_probe_r78 as inputs_driver
from run_corner_average_r58 import report

PROTOCOL_PATH = "docs/thesis/evidence/current-corner-rule-r82/protocol.json"
R81 = "docs/thesis/evidence/spatial-value-probe-r81-return/"
CACHED_FILES = {
    R81 + "native-predictions.json.gz": "2f1eee6f77ae9ce218844185672930f5fcf7d22ca0d2d1c238de24f07d096e68",
    R81 + "summary.json": "ab941667bced36168bd558a6bc4236da590298c902483058a8b20c9120a1e60a",
    R81 + "replay-details.json.gz": "209e934dbd11b6ed5064d117f421d1fa33a0fffb2ab0b5799d9ca846e785fab5",
}
CHECKPOINTS = ("r76_native_decay", "r76_constant_many", "r77_native_decay", "r77_constant_many")
REFERENCES = ("r73", "r50", "supplied664", "frozen666")
VARIANTS = historical.VARIANTS
RESULT_NAME = "baomai-current-corner-rule-r82-results.zip"


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def protocol():
    return {
        "schema": "current-corner-rule-r82-protocol-v1",
        "selection_time": "The entire historical R69 rule and its three variants are fixed before any current-four selection outcome is calculated.",
        "purpose": "Test whether a previously measured corner-agreement suppression tradeoff transfers to four later fixed checkpoints.",
        "source_outputs": "R81 identity, completed two_view outputs. No global/local intensity treatment is selected.",
        "cached_files_sha256": CACHED_FILES,
        "checkpoints": list(CHECKPOINTS),
        "references": {"primary": "r73", "sensitivity": list(REFERENCES[1:]),
                       "counts": {"r73": 658, "r50": 654, "supplied664": 664, "frozen666": 666}},
        "variants": list(VARIANTS),
        "selector": {"implementation": "scripts/analyze_corner_suppression_r69.py:select",
                     "same_class": True, "box_iou_strictly_above": 0.60,
                     "corner_confidence_at_least": 0.50, "all_four_predicted_corners_accepted": True,
                     "corner_bounds": "finite, 0 <= x < 1280, 0 <= y < 720",
                     "maximum_corresponding_corner_distance_at_most_px": 5.0,
                     "rank": "descending object confidence, original index to break equal scores",
                     "survivor_order": "original completed-output order",
                     "coordinates_scores_and_accepted_point_rules": "unchanged"},
        "baseline_gate": "All 16 cached identity reference/checkpoint measurements, 320 image scores and 10568 target cases must replay exactly before selection.",
        "trace_gate": "The separate R82 trace archive, inventory, source commit, four checkpoint hashes, 80 original calls, zero setup forwards and all 80 exact native-record controls must verify. Bind the archive and baseline-gate hashes before the companion comparison.",
        "fresh_matching": True,
        "metrics": ["misses", "extras", "duplicate subset", "other extras", "known-corner outcomes", "complete pairs within 5 and 10 pixels"],
        "joint_rule": "No increase in misses/extras/duplicates or decrease in either complete-pair success count, with at least one improvement, relative to the same checkpoint identity.",
        "additional_identity_requirement": "Record every recovered, lost or rematched front and every changed known corner. Aggregate success alone cannot hide an individual loss.",
        "model_forwards": 0, "optimizer_updates": 0, "annotation_changes": 0,
        "threshold_searches": 0, "automatic_promotion": False,
        "limits": ["Related checkpoints and reused development photographs do not supply independent capture evidence.",
                   "Predicted-corner agreement can be shared error and can suppress a different partial front.",
                   "Reference boxes only score the selected outputs and never choose runtime removals.",
                   "This is a transfer test of an existing rule, not a new RMPE implementation or learned pose distance."]}


def verify_trace(root, trace_summary, source_commit, expected_native):
    trace_bytes = trace_summary.read_bytes()
    trace = json.loads(trace_bytes)
    models = {name + "_" + arm: row["models"][arm]
              for name, row in inputs_driver.RETURNS.items() for arm in inputs_driver.ARMS}
    need(trace["schema"] == "current-proposals-r82-result-v1" and trace["status"] == "completed"
         and trace["interpretation_allowed"] is True and trace["primary_reference"] == "r73"
         and trace["inference_calls"] == 80 and trace["setup_forwards"] == 0
         and trace["model_sha256"] == models and trace["training"] is False
         and trace["optimizer_updates"] == 0, "The current-stage trace declarations must pass")
    path = trace_summary.parent / "baomai-current-proposals-r82-results.zip"
    archive_bytes = path.read_bytes()
    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
        inventory = json.loads(files["inventory.json"])
        need(archive.testzip() is None and len(files) == len(archive.namelist())
             and set(files) == set(inventory) | {"inventory.json"}, "Trace archive membership differs")
    need(inventory == {name: {"bytes": len(raw), "sha256": digest(raw)}
                       for name, raw in files.items() if name != "inventory.json"}, "Trace archive inventory differs")
    need(files["summary.json"] == trace_bytes, "Trace summary is not its archived summary")
    source = json.loads(files["source.json"])
    need(source["commit"] == source_commit and source["driver_sha256"] ==
         digest((root / "scripts/diagnose_current_proposals_r82.py").read_bytes()), "Trace source differs")
    for relative, identity in source["files_sha256"].items():
        need(digest((root / relative).read_bytes()) == identity, "Trace source file differs: " + relative)
    gates = json.loads(files["baseline-gates.json"])
    native = json.loads(gzip.decompress(files["native-predictions.json.gz"]))
    need(set(gates) == set(native) == set(CHECKPOINTS), "Trace gate checkpoint membership differs")
    for key in CHECKPOINTS:
        expected = expected_native[key]["identity"]["original"]
        gate = gates[key]
        need(len(expected) == len(native[key]) == 20 and set(native[key]) == set(expected)
             and encoded(native[key]) == encoded(expected), "Trace native records differ: " + key)
        need(gate["passed"] is True and gate["exact_original_records_equal"] is True
             and gate["per_image_exact"] == {image: True for image in expected}
             and gate["expected_original_sha256"] == gate["actual_original_sha256"] == digest(encoded(expected))
             and gate["unchanged_r78_decision_gate"]["passed"] is True, "Trace exact gate differs: " + key)
    need(json.loads(files["calls.json"]) == [[key, "original", image] for key in CHECKPOINTS
                                               for image in sorted(native[key])], "Trace call sequence differs")
    receipt_bytes = (trace_summary.parent / "verification.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    need(receipt["status"] == "passed" and receipt["archive_sha256"] == digest(archive_bytes)
         and receipt["interpretation_allowed"] is True and receipt["all_80_original_native_records_compared_exactly"] is True
         and receipt["stage_and_suppression_replayed"] is True, "Trace replay receipt differs")
    return {"filename": path.name, "bytes": len(archive_bytes), "sha256": digest(archive_bytes),
            "summary_sha256": digest(trace_bytes), "baseline_gates_sha256": digest(files["baseline-gates.json"]),
            "source_sha256": digest(files["source.json"]), "verification_sha256": digest(receipt_bytes),
            "all_80_original_native_records_equal": True}


def load_cached(root, prepared_work, trace_summary, source_commit):
    need(re.fullmatch(r"[0-9a-f]{40}", source_commit), "A full immutable source commit is required")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    need(head == source_commit, "Source checkout differs from the requested commit")
    need(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"],
                                    cwd=root, text=True).strip(), "Source checkout has local modifications")
    need(json.loads((root / PROTOCOL_PATH).read_bytes()) == protocol(), "Fixed protocol differs")
    data = {}
    for name, expected in CACHED_FILES.items():
        raw = (root / name).read_bytes()
        need(digest(raw) == expected, "Cached R81 bytes differ: " + name)
        data[Path(name).name] = json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)
    trace_binding = verify_trace(root, trace_summary, source_commit, data["native-predictions.json.gz"])
    payload = inputs_driver.prepared_inputs(prepared_work)
    inputs = inputs_driver.load_inputs(payload)
    refs = inputs["references"]
    need(set(refs) == set(REFERENCES), "Reference membership differs")
    details, archived = data["replay-details.json.gz"], data["summary.json"]
    predictions = {key: details[key]["predictions"]["identity"]["two_view"] for key in CHECKPOINTS}
    baseline = {}
    for key in CHECKPOINTS:
        baseline[key] = {}
        for reference in REFERENCES:
            measured, scores, cases = report(refs[reference], predictions[key])
            expected = archived["measurement"][key]["references"][reference]["identity"]["two_view"]
            # R81 stores this variable-length detail in per-image/case records,
            # while its summary keeps the scalar detection measurements only.
            need(set(measured["detection"]) == set(expected["detection"]) | {"endpoint_errors_px"},
                 "R81 compact detection schema differs: " + key + "/" + reference)
            compact_detection = {name: value for name, value in measured["detection"].items()
                                 if name != "endpoint_errors_px"}
            need(compact_detection == expected["detection"] and measured["pairs"] == expected["pairs"],
                 "R81 baseline measurement differs: " + key + "/" + reference)
            need(scores == details[key]["per-image"][reference]["identity"]["two_view"] and
                 cases == details[key]["cases"][reference]["identity"]["two_view"],
                 "R81 per-image or case identity differs: " + key + "/" + reference)
            baseline[key][reference] = (measured, scores, cases)
    bindings = {"cached_files_sha256": CACHED_FILES,
                "prepared_inputs_sha256": {name: digest(value) for name, value in sorted(payload.items())},
                "trace": trace_binding,
                "source_commit": source_commit}
    return refs, predictions, baseline, bindings


def analyze(refs, predictions, baseline):
    before_digest = digest(encoded(predictions))
    matrix, changes, removals, decisions = [], [], [], []
    selections, kept_outputs, per_image, cases_all, measurements = {}, {}, {}, {}, {}
    for key in CHECKPOINTS:
        original = predictions[key]
        selections[key], kept_outputs[key] = {}, {}
        for variant in VARIANTS:
            selections[key][variant], kept_outputs[key][variant] = {}, {}
            for image, records in original.items():
                kept, removed = historical.select(records, variant)
                selections[key][variant][image] = {"kept_original_indices": kept, "removed": removed}
                kept_outputs[key][variant][image] = [records[index] for index in kept]
        for reference in REFERENCES:
            targets = refs[reference]
            baseline_measurement, baseline_scores, baseline_cases = baseline[key][reference]
            for mapping in (per_image, cases_all, measurements):
                mapping.setdefault(key, {})[reference] = {}
            for variant in VARIANTS:
                output = kept_outputs[key][variant]
                measured, scores, cases = report(targets, output)
                measurements[key][reference][variant] = measured
                per_image[key][reference][variant] = scores
                cases_all[key][reference][variant] = cases
                row = historical.matrix_row(reference, key, variant, measured, cases, targets, output)
                matrix.append(row)
                if variant == "unchanged":
                    need(measured == baseline_measurement and scores == baseline_scores and cases == baseline_cases,
                         "Identity selection altered the baseline")
                    continue
                for before, after in zip(baseline_cases, cases):
                    image, gi = before["image"], before["reference_index"]
                    need((image, gi) == (after["image"], after["reference_index"]), "Case order differs")
                    keep = selections[key][variant][image]["kept_original_indices"]
                    bi = before["prediction_index"]
                    ai = keep[after["prediction_index"]] if after["prediction_index"] is not None else None
                    prior_point = original[image][bi] if bi is not None else None
                    current_point = original[image][ai] if ai is not None else None
                    bknown = historical.known_corners(targets[image][gi], prior_point)
                    aknown = historical.known_corners(targets[image][gi], current_point)
                    unchanged = bi == ai and bknown == aknown and all(before[k] == after[k] for k in
                                ("detected", "within5", "within10", "maximum_corner_error_px"))
                    if unchanged:
                        continue
                    changes.append({"reference": reference, "checkpoint": key, "variant": variant,
                        "image": image, "reference_index": gi, "reference_id": f"{image}/R{gi+1:03d}",
                        "known_corners": sum(p[2] == 2 for p in targets[image][gi]["keypoints"]),
                        "detection_gain": not before["detected"] and after["detected"],
                        "detection_loss": before["detected"] and not after["detected"],
                        "rematched": before["detected"] and after["detected"] and bi != ai,
                        "before": {**before, "original_prediction_index": bi, "known_corner_outcomes": bknown},
                        "after": {**after, "original_prediction_index": ai, "known_corner_outcomes": aknown}})
                for image, selection in selections[key][variant].items():
                    for removed in selection["removed"]:
                        pi, si = removed["original_index"], removed["suppressor_original_index"]
                        removals.append({"reference": reference, "checkpoint": key, "variant": variant,
                            "image": image, **removed,
                            "removed_baseline": historical.output_status(baseline_scores[image], pi),
                            "suppressor_baseline": historical.output_status(baseline_scores[image], si),
                            "prediction": original[image][pi], "suppressor": original[image][si]})
        original_row = next(r for r in matrix if r["method"] == key and r["reference"] == "r73" and r["variant"] == "unchanged")
        for variant in VARIANTS[1:]:
            candidate = next(r for r in matrix if r["method"] == key and r["reference"] == "r73" and r["variant"] == variant)
            lower, higher = ("missed", "extras", "duplicates"), ("within5", "within10")
            no_worse = all(candidate[k] <= original_row[k] for k in lower) and all(candidate[k] >= original_row[k] for k in higher)
            improves = any(candidate[k] < original_row[k] for k in lower) or any(candidate[k] > original_row[k] for k in higher)
            selected_changes = [r for r in changes if r["reference"] == "r73" and r["checkpoint"] == key and r["variant"] == variant]
            decisions.append({"checkpoint": key, "variant": variant, "joint_aggregate_rule_passed": no_worse and improves,
                              "individual_detected_fronts_lost": [r["reference_id"] for r in selected_changes if r["detection_loss"]],
                              "individual_detected_fronts_gained": [r["reference_id"] for r in selected_changes if r["detection_gain"]],
                              "target_change_count": len(selected_changes), "automatic_promotion": False})
    need(digest(encoded(predictions)) == before_digest, "Cached source records were modified")
    summary = {"schema": "current-corner-rule-r82-result-v1", "status": "completed",
        "primary_reference": "r73", "output": "two_view", "checkpoints": list(CHECKPOINTS),
        "protocol": protocol(), "matrix": matrix, "decisions": decisions,
        "baseline_gate": {"passed": True, "measurement_rows": 16, "image_scores": 320, "target_cases": 10568,
                          "exact_measurements_image_scores_and_case_states": True},
        "record_counts": {"matrix_rows": len(matrix), "image_scores": sum(len(v) for a in per_image.values() for b in a.values() for v in b.values()),
                          "target_cases": sum(len(v) for a in cases_all.values() for b in a.values() for v in b.values()),
                          "target_changes": len(changes), "removed_output_reference_records": len(removals)},
        "preserved_source_prediction_sha256": before_digest,
        "model_forwards": 0, "optimizer_updates": 0, "annotation_changes": 0,
        "threshold_searches": 0, "automatic_promotion": False}
    outputs = {"summary.json": summary, "measurements.json": measurements, "selections.json": selections,
               "per-image.json.gz": per_image, "cases.json.gz": cases_all, "predictions.json.gz": kept_outputs,
               "target-changes.json.gz": changes, "removed-outputs.json.gz": removals}
    return summary, outputs


def write_outputs(root, output, summary, objects, bindings, source_commit):
    sources = inputs_driver.source_files(root)
    pending, seen = {Path(__file__).name, *historical.SOURCES}, set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / "scripts" / name
        need(path.is_file(), "Missing companion source: " + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            pending.update(module.split(".")[0] + ".py" for module in modules
                           if (root / "scripts" / (module.split(".")[0] + ".py")).is_file())
    for name in (*("scripts/" + name for name in seen), PROTOCOL_PATH):
        sources[name] = digest((root / name).read_bytes())
    objects.update({"inputs.json": bindings, "source.json": {"commit": source_commit, "files_sha256": sources}, "protocol.json": protocol()})
    payload = {name: gzip.compress(encoded(value), mtime=0) if name.endswith(".gz") else encoded(value)
               for name, value in objects.items()}
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(summary["matrix"][0]))
    writer.writeheader()
    writer.writerows(summary["matrix"])
    payload["matrix.csv"] = stream.getvalue().encode()
    payload["inventory.json"] = encoded({name: {"bytes": len(data), "sha256": digest(data)} for name, data in sorted(payload.items())})
    output.mkdir(parents=True, exist_ok=True)
    for name, data in payload.items():
        path = output / name
        need(not path.exists() or path.read_bytes() == data, "Different existing evidence preserved: " + name)
        path.write_bytes(data)
    stream_bytes = io.BytesIO()
    with ZipFile(stream_bytes, "w") as archive:
        for name, data in sorted(payload.items()):
            info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    raw = stream_bytes.getvalue()
    path = output / RESULT_NAME
    need(not path.exists() or path.read_bytes() == raw, "Different existing archive preserved")
    path.write_bytes(raw)
    return {"filename": RESULT_NAME, "bytes": len(raw), "sha256": digest(raw)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepared-work", type=Path, required=True)
    parser.add_argument("--trace-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    refs, predictions, baseline, bindings = load_cached(args.root, args.prepared_work, args.trace_summary, args.source_commit)
    summary, objects = analyze(refs, predictions, baseline)
    archive = write_outputs(args.root, args.output, summary, objects, bindings, args.source_commit)
    print(json.dumps({"status": "completed", "model_forwards": 0, "matrix_rows": len(summary["matrix"]), "archive": archive}, indent=2))


if __name__ == "__main__":
    main()

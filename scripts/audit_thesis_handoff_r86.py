#!/usr/bin/env python3
"""Reconcile published counts and selectors without model calls or rescoring.

This checks arithmetic and case continuity in existing evidence. It does not
reconstruct the missing decoded-proposal or classification-gradient archives.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
R81 = "docs/thesis/evidence/spatial-value-probe-r81-return/"
SELECTORS = "docs/thesis/evidence/classification-gradients-r84/selectors.json"
MODELS = ("r76_native_decay", "r76_constant_many", "r77_native_decay", "r77_constant_many")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load(root, relative):
    raw = (root / relative).read_bytes()
    data = gzip.decompress(raw) if relative.endswith(".gz") else raw
    return json.loads(data), hashlib.sha256(raw).hexdigest()


def audit(root):
    summary, summary_sha = load(root, R81 + "summary.json")
    details, details_sha = load(root, R81 + "replay-details.json.gz")
    selectors, selectors_sha = load(root, SELECTORS)
    protocol, _ = load(root, "docs/thesis/evidence/current-proposals-r82/protocol.json")
    need(protocol["baseline_files_sha256"][R81 + "summary.json"] == summary_sha,
         "Published baseline summary changed")
    need(protocol["baseline_files_sha256"][R81 + "replay-details.json.gz"] == details_sha,
         "Published baseline case records changed")
    selected = selectors["selections"] + selectors["unavailable_roles"]
    rows = []
    unique_misses = set()
    for model in MODELS:
        reference = summary["measurement"][model]["references"]["r73"]["identity"]
        ordinary = reference["original"]
        final = reference["two_view"]
        detection = final["detection"]
        groups = final["known_corner_groups"]
        need(detection["gold_count"] == 658 and detection["image_count"] == 20,
             "Current reference scope differs")
        need(detection["tp"] + detection["fn"] == detection["gold_count"], "TP/FN identity differs")
        need(detection["tp"] + detection["fp"] == detection["prediction_count"], "TP/FP identity differs")
        need(detection["fp"] == detection["duplicate_fp"] + detection["other_fp"], "Extra partition differs")
        for key in ("tp", "fn", "fp", "duplicate_fp", "other_fp"):
            need(ordinary["detection"][key] == detection[key], "View detection counts differ")
        for view in ("original", "two_view"):
            cases = details[model]["cases"]["r73"]["identity"][view]
            per_image = details[model]["per-image"]["r73"]["identity"][view]
            measured = reference[view]
            need(len(cases) == 658 and len(per_image) == 20, "Case/image scope differs")
            need(sum(not c["detected"] for c in cases) == measured["detection"]["fn"], "Case misses differ")
            for name in ("tp", "fn", "fp", "duplicate_fp", "other_fp", "prediction_count"):
                need(sum(p[name] for p in per_image.values()) == measured["detection"][name],
                     "Per-image count differs: " + name)
            for field in ("within5", "within10"):
                need(sum(c["complete_reference"] and c[field] for c in cases) == measured["pairs"][field],
                     "Complete-pair count differs")
            need(sum(c["complete_reference"] for c in cases) == measured["pairs"]["eligible"] == 583,
                 "Complete-pair denominator differs")
        missing = {f"r73/{c['image']}/R{c['reference_index']+1:03d}"
                   for c in details[model]["cases"]["r73"]["identity"]["original"] if not c["detected"]}
        stages = {}
        unmatched = []
        for record in selected:
            if record["checkpoint"] != model:
                continue
            if record["case_kind"] == "miss":
                case_id, stage = record["case_id"], record["saved_status"]
                need(case_id not in stages or stages[case_id] == stage, "Repeated role has inconsistent stage")
                stages[case_id] = stage
            else:
                need(record["case_kind"] == "unmatched", "Unexpected selector kind")
                unmatched.append(record)
        need(set(stages) == missing, "Frozen miss selectors disagree with original-view cases")
        need(len(unmatched) == len({r['case_id'] for r in unmatched}) == detection["fp"],
             "Unmatched selectors are incomplete or repeated")
        extra_types = Counter(r["saved_status"] for r in unmatched)
        need(extra_types == {"duplicate": detection["duplicate_fp"], "other_extra": detection["other_fp"]},
             "Selector extra categories differ")
        stage_counts = Counter(stages.values())
        need(set(stage_counts) <= {"confidence_gate", "no_iou_eligible_decoded_box", "native_nms"},
             "Unexpected reported stage")
        need(sum(stage_counts.values()) == detection["fn"], "Stage counts do not reconcile")
        need(sum(v["fronts"] for v in groups.values()) == 658 and groups["2"]["fronts"] == 583,
             "Corner-availability strata differ")
        unique_misses.update(missing)
        rows.append({"checkpoint": model, "seed": 46 if model.startswith("r76") else 47,
                     "schedule": model.split("_", 1)[1], "misses": detection["fn"],
                     "extras": detection["fp"], "duplicates_in_extras": detection["duplicate_fp"],
                     "other_extras": detection["other_fp"], "pairs_within5": final["pairs"]["within5"],
                     "pairs_within10": final["pairs"]["within10"], "pair_denominator": 583,
                     "corner_availability_groups": groups,
                     "reported_stage_counts_from_selectors": {s: stage_counts[s] for s in
                         ("confidence_gate", "no_iou_eligible_decoded_box", "native_nms")}})
    missing_paths = [p for p in (
        "docs/thesis/evidence/current-proposals-r82-return",
        "docs/thesis/evidence/current-corner-rule-r82-return",
        "docs/thesis/evidence/classification-gradients-r83",
        "docs/thesis/evidence/classification-gradients-r84-return",
    ) if not (root / p).exists()]
    return {
        "schema": "thesis-handoff-r86-evidence-reconciliation-v1", "status": "passed",
        "source_sha256": {R81 + "summary.json": summary_sha, R81 + "replay-details.json.gz": details_sha,
                          SELECTORS: selectors_sha},
        "reference": "r73", "photographs": 20, "fronts": 658, "complete_corner_pairs": 583,
        "rows": rows,
        "totals_repeated_checkpoint_observations": {
            "misses": sum(r["misses"] for r in rows), "extras": sum(r["extras"] for r in rows),
            "duplicates_in_extras": sum(r["duplicates_in_extras"] for r in rows),
            "other_extras": sum(r["other_extras"] for r in rows),
            "distinct_missed_reference_ids": len(unique_misses),
            "reported_stage_counts_from_selectors": {s: sum(r["reported_stage_counts_from_selectors"][s] for r in rows)
                for s in ("confidence_gate", "no_iou_eligible_decoded_box", "native_nms")}},
        "absent_return_directories": missing_paths,
        "model_calls": 0, "optimizer_updates": 0, "new_predictions": False,
        "scope": "Arithmetic, per-image/case count continuity, and reconstruction of frozen selector categories only.",
        "limits": ["No raw decoded-proposal stages or classification gradients are independently replayed here.",
                   "The latest recovered Word manuscript records later completed work whose return archives are absent.",
                   "Repeated checkpoints on the same photographs are not independent test captures."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "rows": len(result["rows"]),
                      "totals": result["totals_repeated_checkpoint_observations"], "output": str(args.output)}))


if __name__ == "__main__":
    main()

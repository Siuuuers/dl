#!/usr/bin/env python3
"""Reference-informed suppression-order sensitivity on the fixed PR168 pool.

This is a hindsight diagnostic requiring evaluation annotations, not an inference
recipe or an optimal-performance bound. It changes suppression ordering only.
Original confidence values, native >0.25 pool, boxes, keypoints and IoU rule stay
fixed. No model is loaded and no training is performed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from run_corner_average_r58 import report
from run_one2one_background_r94 import fixed_suppression

ROOT = Path(__file__).resolve().parents[1]
RETURN_COMMIT = "42a109b87e1d0f1c45855a00b17a714227ea35f2"
SOURCE_COMMIT = "e480f316ce85b950a07a073444db7b5cbf93d01d"
ARCHIVE_SHA = "7d8307692c465b147f3eede30e8ff501dffbbe7a36d7b852e4c8c618e7f52f22"
INVENTORY_SHA = "b2076c48cdb9d97cf99c2ad510b4a279e3ae0d07798778305394be45d6d1a513"
CORE_HASHES = {
    "staging.json": "b283b915f5951ec4fe155eb5018dde2be48f8fc507e09080f61d17e38831118c",
    "evaluation/summary.json": "57a7adb2dfc4b95f52cd8530a0ae9be122dcae71bfeadb031dd6b88ffde27f9d",
    "evaluation/native-predictions.json.gz": "7824d6edd383837d1a322c15416d7b3222e32b4bdeab0b7d69ef27d26dd80024",
    "evaluation/details.json.gz": "6e42db39be2f78d41c6e21fba6ac11333ac1c20635a2caedede6b5490ea1f5e5",
}
ROLES = ("reference", "candidate")
REFS = ("r73", "r50")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def save(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def reference_id(image, gi):
    return f"{image}/R{gi + 1:03d}"


def reference_informed_suppression(rows, gold):
    """Keep native scores for matching, use label-conditioned IoU only for order."""
    qualities = [max((_box_iou(r["bbox_xyxy"], g["bbox_xyxy"]) for g in gold), default=0.) for r in rows]
    ordered = sorted(range(len(rows)), key=lambda i: (-qualities[i], -rows[i]["confidence"], i))
    kept, suppressed = [], []
    for index in ordered:
        other = next((j for j in kept if _box_iou(rows[index]["bbox_xyxy"], rows[j]["bbox_xyxy"]) > .50), None)
        if other is None:
            kept.append(index)
        else:
            suppressed.append({"native_index": index, "suppressor_native_index": other,
                               "mutual_iou": _box_iou(rows[index]["bbox_xyxy"], rows[other]["bbox_xyxy"])})
    # Restore the original score/native-index ordering before official matching.
    # This keeps score-tie handling independent of the hindsight suppression order.
    kept.sort(key=lambda i: (-rows[i]["confidence"], i))
    return kept, suppressed, qualities


def output_roles(image, gold, native, anchors, kept, measured, qualities):
    matches = {m["prediction_index"]: m["gold_index"] for m in measured["matches"]}
    duplicates = set(measured["duplicate_prediction_indices"])
    owners = {m["gold_index"]: m["prediction_index"] for m in measured["matches"]}
    result = []
    for pi, ni in enumerate(kept):
        row = native[ni]
        duplicate_owners = [{"reference": reference_id(image, gi),
            "matched_anchor": anchors[kept[owners[gi]]],
            "iou": _box_iou(row["bbox_xyxy"], gold[gi]["bbox_xyxy"])}
            for gi in owners if pi in duplicates and _box_iou(row["bbox_xyxy"], gold[gi]["bbox_xyxy"]) >= .50]
        result.append({"image": image, "native_index": ni, "anchor": anchors[ni],
            "category": "match" if pi in matches else "duplicate" if pi in duplicates else "other",
            "matched_reference": reference_id(image, matches[pi]) if pi in matches else None,
            "duplicate_owners": duplicate_owners, "hindsight_quality": qualities[ni],
            "prediction": row})
    return result


def run(work, output):
    require(sha(work / "inventory.json") == INVENTORY_SHA, "PR168 inventory changed")
    inventory = read(work / "inventory.json")
    checked = {"inventory.json": INVENTORY_SHA}

    def checked_read(relative):
        spec = inventory[relative]
        path = work / relative
        require(path.is_file() and path.stat().st_size == spec["bytes"] and sha(path) == spec["sha256"], "Bound file changed: " + relative)
        checked[relative] = spec["sha256"]
        return read(path)

    for path, expected in CORE_HASHES.items():
        require(inventory[path]["sha256"] == expected, "Core input hash differs")
    plan = checked_read("staging.json")
    published = checked_read("evaluation/summary.json")
    details = checked_read("evaluation/details.json.gz")
    saved = checked_read("evaluation/native-predictions.json.gz")
    require(plan["source"] == published["source"] == SOURCE_COMMIT, "Experiment source differs")
    for relative, expected in plan["source_files_sha256"].items():
        path = "source/" + relative
        require(inventory[path]["sha256"] == expected and sha(work / path) == expected, "Archived source changed")
        checked[path] = expected
        # The later PR167 Drive-mount generator is not imported by this probe.
        if relative != "scripts/build_one2one_background_r94_notebook.py":
            require(sha(ROOT / relative) == expected, "Official replay helper changed: " + relative)
    gold = {}
    for ref in REFS:
        gold[ref] = {}
        for image, spec in plan["references"][ref]["labels"].items():
            relative = f"references/{ref}/labels/{image}.txt"
            data = (work / relative).read_bytes()
            require(hashlib.sha256(data).hexdigest() == spec["sha256"] == inventory[relative]["sha256"], "Reference label changed")
            checked[relative] = spec["sha256"]
            gold[ref][image] = parse_pose_labels(data.decode(), 1280, 720, image)
    require(all(len(v) == 20 for v in gold.values()), "Image inventory differs")
    expected_gold = {"r73": 658, "r50": 654}
    require(all(sum(map(len, gold[ref].values())) == expected_gold[ref] for ref in REFS), "Reference front count differs")

    result, case_details, replays = {}, {}, 0
    for ref in REFS:
        result[ref], case_details[ref] = {}, {}
        for role in ROLES:
            baseline, probe, selections = {}, {}, {}
            for image in sorted(gold[ref]):
                rows = saved["predictions"][role]["one2one"][image]
                anchors = saved["anchor_ids"][role]["one2one"][image]
                require(len(rows) == len(anchors) <= 300 and len(anchors) == len(set(anchors)), "Native pool differs")
                require(all(r["confidence"] > .25 for r in rows), "Strict native score pool differs")
                base_rows, base_trace = fixed_suppression(rows, "one2one")
                require(base_rows == details["predictions"][role]["one2one"][image], "Baseline selected records differ")
                require(base_trace == details["suppression"][role]["one2one"][image], "Baseline suppression differs")
                base_kept = base_trace["retained_native_prediction_indices"]
                require([anchors[i] for i in base_kept] == details["final_anchor_ids"][role]["one2one"][image], "Baseline anchors differ")
                kept, removed, qualities = reference_informed_suppression(rows, gold[ref][image])
                baseline[image], probe[image] = base_rows, [rows[i] for i in kept]
                selections[image] = {"baseline_kept": base_kept, "probe_kept": kept,
                    "baseline_suppression": base_trace["postclip_050_suppressed"],
                    "added_native_indices": sorted(set(kept) - set(base_kept)),
                    "removed_native_indices": sorted(set(base_kept) - set(kept)),
                    "suppression": removed, "qualities": qualities}
            base_summary, base_images, base_cases = report(gold[ref], baseline)
            base_summary["detection"].pop("endpoint_errors_px")
            old = published["measurement"]["references"][ref][role]["one2one"]
            require(base_summary["detection"] == old["detection"] and base_summary["pairs"] == old["pairs"], "Baseline metrics differ")
            require(base_images == details["references"][ref][role]["one2one"]["per_image"], "Baseline official matching differs")
            replays += len(base_images)
            new_summary, new_images, new_cases = report(gold[ref], probe)
            new_summary["detection"].pop("endpoint_errors_px")
            before = {reference_id(c["image"], c["reference_index"]): c for c in base_cases}
            after = {reference_id(c["image"], c["reference_index"]): c for c in new_cases}
            images, all_duplicates = {}, {"baseline": [], "probe": []}
            for image, selection in selections.items():
                rows = saved["predictions"][role]["one2one"][image]
                anchors = saved["anchor_ids"][role]["one2one"][image]
                recorded = {}
                for name, measured in (("baseline", base_images[image]), ("probe", new_images[image])):
                    recorded[name] = output_roles(image, gold[ref][image], rows, anchors, selection[name + "_kept"], measured, selection["qualities"])
                    all_duplicates[name].extend(r for r in recorded[name] if r["category"] == "duplicate")
                for removal in selection["suppression"]:
                    removal["anchor"] = anchors[removal["native_index"]]
                    removal["suppressor_anchor"] = anchors[removal["suppressor_native_index"]]
                images[image] = {**selection, "outputs": recorded,
                    "baseline_measurement": base_images[image], "probe_measurement": new_images[image]}
            old_dups = {(r["image"], r["anchor"]) for r in all_duplicates["baseline"]}
            new_dups = {(r["image"], r["anchor"]) for r in all_duplicates["probe"]}
            result[ref][role] = {"baseline": base_summary, "reference_informed_order": new_summary,
                "gained_reference_ids": sorted(k for k in before if not before[k]["detected"] and after[k]["detected"]),
                "lost_reference_ids": sorted(k for k in before if before[k]["detected"] and not after[k]["detected"]),
                "complete_pair_changes": {str(n): {
                    "gained": sorted(k for k in before if not before[k]["within" + str(n)] and after[k]["within" + str(n)]),
                    "lost": sorted(k for k in before if before[k]["within" + str(n)] and not after[k]["within" + str(n)])} for n in (5, 10)},
                "added_duplicate_rows": [r for r in all_duplicates["probe"] if (r["image"], r["anchor"]) not in old_dups],
                "removed_duplicate_rows": [r for r in all_duplicates["baseline"] if (r["image"], r["anchor"]) not in new_dups],
                "selected_rows_added": sum(len(r["added_native_indices"]) for r in selections.values()),
                "selected_rows_removed": sum(len(r["removed_native_indices"]) for r in selections.values())}
            case_details[ref][role] = images
    summary = {"schema": "quality-ranking-r95-v1", "development_only": True,
        "diagnostic_requires_reference_labels": True, "runtime_proposal": False,
        "optimal_performance_bound": False, "automatic_promotion": False,
        "model_forwards": 0, "optimizer_updates": 0, "return_commit": RETURN_COMMIT,
        "experiment_source_commit": SOURCE_COMMIT, "original_archive_sha256": ARCHIVE_SHA,
        "probe_source_sha256": sha(Path(__file__)),
        "verification": {"whole_archive_reconstructed_this_run": False,
            "pinned_inventory_sha256": INVENTORY_SHA, "verified_input_files": checked,
            "official_baseline_per_image_replays": replays,
            "native_top300_and_score_stage_replayed": False,
            "selection_scope": "Starts at hash-bound saved one2one native top300 rows after strict score >0.25; native collection itself is audited in PR169.",
            "local_packaging_only_exclusion": "scripts/build_one2one_background_r94_notebook.py"},
        "protocol": {"quality": "maximum ordinary box IoU with any same-image reference; zero on empty images",
            "suppression_order": "quality descending, original confidence descending, original native index ascending",
            "suppression_iou_strict_gt": .50,
            "matcher_input_order": "original confidence descending, original native index ascending",
            "preserved": ["native above-.25 pool", "original confidence values", "box geometry", "keypoints", "class", "official matching rule"],
            "interpretation": "Label-conditioned hindsight sensitivity. Not a learned IoU predictor, no claim of realizable runtime gain or a greedy-order upper bound."},
        "results": result}
    output.mkdir(parents=True, exist_ok=True)
    save(output / "summary.json", summary)
    save(output / "cases.json.gz", case_details)
    print(json.dumps({"verified_input_files": len(checked), "baseline_per_image_replays": replays,
        "results": {ref: {role: {name: [r[name]["detection"][k] for k in ("fn", "duplicate_fp", "other_fp")]
            for name in ("baseline", "reference_informed_order")} for role, r in arms.items()} for ref, arms in result.items()}}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returned-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.returned_evidence, args.output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Replay one retrospective NMS change on fixed historical QFL predictions.

Only the existing threshold 0.50 and one retrospective alternative, 0.44, are compared.
No model is loaded and no confidence, coordinate or annotation is changed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from run_corner_average_r58 import report

ROOT = Path(__file__).resolve().parents[1]
PIN = "c8046572228878e283380a2a0467898769ea1cf9"
MAIN = "docs/thesis/evidence/main-recipes-r97"
AUDIT = "docs/thesis/evidence/one2one-r92"
OUTPUT = "docs/thesis/evidence/suppression-probe-r99"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def load(relative):
    raw = (ROOT / relative).read_bytes()
    return json.loads(gzip.decompress(raw) if relative.endswith(".gz") else raw)


def suppress(rows, order, threshold):
    keep, removed = [], []
    for anchor in order:
        owner = next((prior for prior in keep if _box_iou(
            rows[anchor]["bbox_xyxy"], rows[prior]["bbox_xyxy"]) > threshold), None)
        if owner is None:
            keep.append(anchor)
        else:
            removed.append({"anchor": anchor, "suppressor": owner,
                "mutual_iou": _box_iou(rows[anchor]["bbox_xyxy"], rows[owner]["bbox_xyxy"])})
    return keep, removed


def identities(cases, key):
    return {row["image"] + "/R" + str(row["reference_index"] + 1).zfill(3)
            for row in cases if row[key]}


def role(score, anchors, anchor):
    if anchor not in anchors:
        return {"category": "absent"}
    index = anchors.index(anchor)
    matched = next((m for m in score["matches"] if m["prediction_index"] == index), None)
    if matched:
        return {"category": "matched", "reference_index": matched["gold_index"],
                "reference_iou": matched["iou"]}
    return {"category": "duplicate" if index in score["duplicate_prediction_indices"] else "other_extra"}


def compute(reference_root):
    selected = load(MAIN + "/qfl-selected-predictions.json.gz")
    main_cases = load(MAIN + "/cases.json.gz")
    main_summary = load(MAIN + "/summary.json")
    audit = load(AUDIT + "/cases.json.gz")
    audit_summary = load(AUDIT + "/summary.json")
    sources = {name: sha((ROOT / name).read_bytes()) for name in (
        MAIN + "/qfl-selected-predictions.json.gz", MAIN + "/cases.json.gz", MAIN + "/summary.json",
        AUDIT + "/cases.json.gz", AUDIT + "/summary.json")}
    code_hashes = {}
    for name in ("scripts/evaluate_pose.py", "scripts/pose_scoring.py", "scripts/run_corner_average_r58.py"):
        data = (ROOT / name).read_bytes()
        assert data == subprocess.check_output(["git", "show", PIN + ":" + name], cwd=ROOT)
        code_hashes[name] = sha(data)
    raw, order = {}, {}
    for image, row in selected["images"].items():
        raw[image] = dict(zip(row["anchors"], row["predictions"], strict=True))
    for row in audit["r73"]["suppressed"]:
        assert row["anchor"] not in raw[row["image"]]
        raw[row["image"]][row["anchor"]] = row["candidate"]["prediction"]
    for row in audit["r50"]["suppressed"]:
        assert raw[row["image"]][row["anchor"]] == row["candidate"]["prediction"]
    for row in audit["r73"]["images"]:
        image, anchors = row["image"], row["anchors_before"]
        assert set(anchors) == set(raw[image])
        assert anchors == sorted(anchors, key=lambda a: (-raw[image][a]["confidence"], a))
        assert len(anchors) < 300
        assert len({raw[image][a]["confidence"] for a in anchors}) == len(anchors)
        assert all(raw[image][a]["confidence"] > .25 for a in anchors)
        order[image] = anchors
    assert sum(map(len, order.values())) == 721
    pools, traces = {}, {}
    for name, cutoff in (("baseline", .50), ("probe", .44)):
        pools[name], traces[name] = {}, {}
        for image in sorted(raw):
            kept, removed = suppress(raw[image], order[image], cutoff)
            if name == "baseline":
                assert kept == selected["images"][image]["anchors"]
            pools[name][image], traces[name][image] = kept, removed
    measurements, changes, per_image, per_front = {}, {}, {}, {}
    reference_hashes, changed_outputs, tracked_duplicate_front = {}, {}, {}
    for ref in ("r73", "r50"):
        targets, reference_hashes[ref] = {}, {}
        folder = "data/reviews/fronts-2026-11-29-r73/labels" if ref == "r73" else "data/reviews/fronts-2026-11-27-r50/labels"
        for image in sorted(raw):
            relative = folder + "/" + image + ".txt"
            path = reference_root / relative
            if not path.is_file():
                raise FileNotFoundError("Reference labels are required; use --reference-root with a full checkout: " + str(path))
            data = path.read_bytes()
            assert sha(data) == audit_summary["reference_labels_sha256"][ref][image]
            reference_hashes[ref][image] = sha(data)
            targets[image] = parse_pose_labels(data.decode(), 1280, 720, image)
        measurements[ref], per_image[ref], per_front[ref] = {}, {}, {}
        for name in ("baseline", "probe"):
            predictions = {im: [raw[im][a] for a in anchors] for im, anchors in pools[name].items()}
            measure, scores, rows = report(targets, predictions)
            # R97 keeps the full error arrays in each image record, not its summary.
            measure["detection"].pop("endpoint_errors_px", None)
            if name == "baseline":
                assert measure == main_summary["measurements"][ref]["qfl_one2one"]
                assert scores == main_cases["per_image"][ref]["qfl_one2one"]
                assert rows == main_cases["per_front"][ref]["qfl_one2one"]
            measurements[ref][name], per_image[ref][name], per_front[ref][name] = measure, scores, rows
        changes[ref] = {}
        for metric in ("detected", "within5", "within10"):
            before = identities(per_front[ref]["baseline"], metric)
            after = identities(per_front[ref]["probe"], metric)
            changes[ref][metric] = {"gained": sorted(after - before), "lost": sorted(before - after)}
        changed_outputs[ref] = []
        for image in sorted(raw):
            before, after = pools["baseline"][image], pools["probe"][image]
            removal = {r["anchor"]: r for r in traces["probe"][image]}
            for anchor in sorted(set(before) ^ set(after)):
                suppression = removal.get(anchor)
                if suppression is not None:
                    suppressor = suppression["suppressor"]
                    overlap, ref_index = max((_box_iou(raw[image][suppressor]["bbox_xyxy"], target["bbox_xyxy"]), i)
                                             for i, target in enumerate(targets[image]))
                    suppression = {**suppression, "suppressor_prediction": raw[image][suppressor],
                        "suppressor_before": role(per_image[ref]["baseline"][image], before, suppressor),
                        "suppressor_after": role(per_image[ref]["probe"][image], after, suppressor),
                        "suppressor_greatest_reference_overlap": {"reference_index": ref_index,
                            "iou": overlap, "known_corners": sum(k[2] == 2 for k in targets[image][ref_index]["keypoints"])}}
                changed_outputs[ref].append({"image": image, "anchor": anchor,
                    "prediction": raw[image][anchor],
                    "before": role(per_image[ref]["baseline"][image], before, anchor),
                    "after": role(per_image[ref]["probe"][image], after, anchor),
                    "probe_suppression": suppression})
        tracked_duplicate_front[ref] = {"image": "new_000010", "reference_index": 32,
            "known_corners": sum(k[2] == 2 for k in targets["new_000010"][32]["keypoints"])}
        for name in ("baseline", "probe"):
            match = next(m for m in per_image[ref][name]["new_000010"]["matches"] if m["gold_index"] == 32)
            anchor = pools[name]["new_000010"][match["prediction_index"]]
            tracked_duplicate_front[ref][name] = {"matched_anchor": anchor, "reference_iou": match["iou"]}
    summary = {"schema": "suppression-probe-r99-v1", "status": "completed",
        "source_commit": PIN, "input_hashes": sources, "input_code_hashes": code_hashes,
        "reference_label_hashes": reference_hashes,
        "script_sha256": sha(Path(__file__).read_bytes()), "photographs": 20,
        "fixed_above_gate_candidates": 721, "primary_reference": "r73",
        "thresholds": {"baseline": .50, "probe": .44},
        "unchanged": {"confidence_strictly_greater_than": .25, "native_topk": 300,
            "matching_iou_at_least": .50, "corner_confidence_at_least": .50,
            "coordinates_scores_corners_and_original_view": True},
        "baseline_full_per_image_and_per_front_replayed": True,
        "new_model_forwards": 0, "new_optimizer_updates": 0, "automatic_promotion": False,
        "retrospective": True,
        "threshold_choice": "0.44 chosen after observing the sole duplicate pair's mutual IoU of about 0.44161. One candidate threshold only, no sweep.",
        "scope": "Reconstruct all 721 above-gate native top-300 candidates from exact R97 kept predictions and R92 suppressed predictions. Reapply each NMS threshold to that same original pool, then freshly match. This is not another suppression pass on the already-filtered output.",
        "limits": ["Repeated development photographs, not independent validation.",
            "Reference-conditioned foreground/background assignments are diagnostic and unavailable as runtime filters.",
            "No model, score threshold, annotation or application default changes."],
        "measurements": measurements, "changes": changes, "changed_outputs": changed_outputs,
        "tracked_duplicate_front": tracked_duplicate_front}
    cases = {"selected_anchors": pools, "suppression_traces": traces,
             "per_image": per_image, "per_front": per_front}
    return summary, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args()
    summary, cases = compute(args.reference_root)
    outputs = {"summary.json": encoded(summary), "cases.json.gz": gzip.compress(encoded(cases), mtime=0)}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        path = args.output / name
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError("Different existing evidence preserved: " + str(path))
        path.write_bytes(data)
    for ref, arms in summary["measurements"].items():
        print(ref, {name: {"misses": m["detection"]["fn"], "duplicates": m["detection"]["duplicate_fp"],
            "other_extras": m["detection"]["other_fp"], "pairs": m["pairs"]} for name, m in arms.items()})
        print("Changes", summary["changes"][ref])


if __name__ == "__main__":
    main()

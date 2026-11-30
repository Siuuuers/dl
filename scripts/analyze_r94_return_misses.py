#!/usr/bin/env python3
"""Replay PR168 and diagnose one-to-one misses without a model or GPU.

The confidence curve is retrospective development analysis, not a replacement
inference policy. Training-time assignment is NOT inferred from an output box.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.dont_write_bytecode = True
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from run_corner_average_r58 import report
from run_current_heads_r75 import mapped_records
from run_one2one_background_r94 import fixed_suppression

ROOT = Path(__file__).resolve().parents[1]
RETURN_COMMIT = "42a109b87e1d0f1c45855a00b17a714227ea35f2"
SOURCE_COMMIT = "e480f316ce85b950a07a073444db7b5cbf93d01d"
ARCHIVE_SHA = "7d8307692c465b147f3eede30e8ff501dffbbe7a36d7b852e4c8c618e7f52f22"
MANIFEST_SHA = "014a3a88d9091bacb8783ff67fb7cf15ae75f5dd18a545d95b914f2951f57e2f"
ROLES = ("reference", "candidate")
REFS = ("r73", "r50")
COUNT_KEYS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp")


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def unpack(folder, work):
    """Bind this audit to immutable PR168 evidence, including all inner files."""
    manifest_bytes = (folder / "return-manifest.json").read_bytes()
    require(sha(manifest_bytes) == MANIFEST_SHA, "Return manifest changed")
    spec = json.loads(manifest_bytes)["evidence"]
    pieces = []
    for index, part in enumerate(spec["parts"], 1):
        require(part["index"] == index, "Part order changed")
        wrapped = (folder / part["file"]).read_bytes()
        require(len(wrapped) == part["bytes"] and sha(wrapped) == part["sha256"], "Wrapper mismatch")
        with ZipFile(io.BytesIO(wrapped)) as archive:
            require(archive.namelist() == [part["member"]], "Unexpected part member")
            data = archive.read(part["member"])
        require(len(data) == part["member_bytes"] and sha(data) == part["member_sha256"], "Part mismatch")
        pieces.append(data)
    data = b"".join(pieces)
    require(len(data) == spec["bytes"] and sha(data) == spec["sha256"] == ARCHIVE_SHA, "Archive mismatch")
    work.mkdir(parents=True, exist_ok=True)
    with ZipFile(io.BytesIO(data)) as archive:
        require(all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in archive.namelist()), "Unsafe archive path")
        inventory = json.loads(archive.read("inventory.json"))
        require(set(archive.namelist()) == set(inventory) | {"inventory.json"}, "Inventory differs")
        for name, spec in inventory.items():
            payload = archive.read(name)
            require(len(payload) == spec["bytes"] and sha(payload) == spec["sha256"], "Inventory hash mismatch: " + name)
        archive.extractall(work)
    return {"manifest_sha256": MANIFEST_SHA, "archive_sha256": ARCHIVE_SHA,
            "verified_wrappers": len(pieces), "verified_inner_files": len(inventory)}


def overlaps(boxes, targets):
    """Float64 scaled IoU, same arithmetic as the official scalar scorer."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 4)
    start = np.maximum(boxes[:, None, :2], targets[None, :, :2])
    end = np.minimum(boxes[:, None, 2:], targets[None, :, 2:])
    inter = np.maximum(end - start, 0).prod(axis=2)
    areas = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)[:, None]
    gold_areas = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(axis=1)[None, :]
    scale = np.maximum(areas, gold_areas)
    shared = np.divide(inter, scale, out=np.zeros_like(inter), where=scale > 0)
    # Compute the separate divisions used by the official scorer, not a fused sum.
    total = np.divide(areas, scale, out=np.zeros_like(inter), where=scale > 0) + np.divide(gold_areas, scale, out=np.zeros_like(inter), where=scale > 0)
    return np.divide(shared, total - shared, out=np.zeros_like(inter), where=(inter > 0) & (total > shared))


def compact(summary):
    return {**{k: summary["detection"][k] for k in COUNT_KEYS},
            **{"pairs_" + k: v for k, v in summary["pairs"].items()}}


def anchor_description(anchor, records, ov, gi, pool, selected, final):
    if anchor is None:
        return None
    return {"anchor": int(anchor), "confidence": records[anchor]["confidence"],
            "iou": float(ov[anchor, gi]), "in_top300": anchor in pool,
            "above_cutoff": records[anchor]["confidence"] > .25,
            "in_native_selected": anchor in selected, "in_final": anchor in final,
            "prediction": records[anchor]}


def verify_receipts(work):
    receipts = {role: read(work / role / "receipt.json") for role in ROLES}
    a, b = (receipts[role] for role in ROLES)
    for role, r in receipts.items():
        require(r["status"] == "complete" and r["source"] == SOURCE_COMMIT, "Incomplete or different source")
        require((r["batches"], r["steps"], r["images"]) == (1080, 80, 4260), "Training budget differs")
        require(r["epochs"] == list(range(1, 31)), "Incomplete epochs")
    require(a["initial_state_sha256"] == b["initial_state_sha256"] and a["runtime"] == b["runtime"], "Pair initialization/runtime differs")
    paired_batches = 0
    require(all(len(r["one2one_background_controller"]["epochs"]) == 30 for r in receipts.values()), "Controller epoch inventory differs")
    for ea, eb in zip(a["one2one_background_controller"]["epochs"], b["one2one_background_controller"]["epochs"]):
        require(ea["epoch"] == eb["epoch"] and ea["observed_image_ids"] == eb["observed_image_ids"], "Epoch order differs")
        require(len(ea["batches"]) == len(eb["batches"]) == 36, "Batch inventory differs")
        for ba, bb in zip(ea["batches"], eb["batches"]):
            for field in ("batch", "image_ids", "consumed_tensor_sha256", "native_branch_schedule"):
                require(ba[field] == bb[field], "Consumed batch differs: " + field)
            paired_batches += 1
    require(paired_batches == 1080, "Paired batch inventory differs")
    return {"paired_batches_checked": paired_batches, "per_arm_optimizer_updates": 80,
            "per_arm_image_presentations": 4260, "initial_state_sha256": a["initial_state_sha256"],
            "checkpoint_bytes_reverified": False,
            "note": "Evidence receipts and hashes verified; model binaries were unnecessary and not loaded."}


def curve(gold, pool_records, role, ref):
    """Exact attainable score events in the saved top300, with official matching.

    Sorted greedy suppression is prefix-consistent: adding lower-score rows
    cannot suppress earlier rows. Every event uses a fresh official match.
    """
    events = defaultdict(Counter)
    for image, records in pool_records.items():
        kept, _ = fixed_suppression(records, "one2one")
        groups = defaultdict(list)
        for row in kept:
            groups[row["confidence"]].append(row)
        accepted = []
        previous = compact(report({image: gold[image]}, {image: []})[0])
        for score in sorted(groups, reverse=True):
            accepted.extend(groups[score])
            current = compact(report({image: gold[image]}, {image: accepted})[0])
            for key in current:
                events[score][key] += current[key] - previous[key]
            previous = current
    total = compact(report(gold, {i: [] for i in gold})[0])
    rows = [{"role": role, "reference": ref, "threshold_strict_gt": 1., **total}]
    for score in sorted(events, reverse=True):
        total = {k: total[k] + events[score][k] for k in total}
        rows.append({"role": role, "reference": ref,
                     "threshold_strict_gt": float(np.nextafter(np.float32(score), np.float32(-np.inf))), **total})
    return rows


def run(work, out, verified):
    summary = read(work / "evaluation/summary.json")
    saved = read(work / "evaluation/details.json.gz")
    native = read(work / "evaluation/native-predictions.json.gz")
    traces = read(work / "evaluation/traces.json")
    plan = read(work / "staging.json")
    protected = read(work / "protection-identities.json")["references"]
    require(summary["source"] == plan["source"] == SOURCE_COMMIT, "Source provenance differs")
    for relative, expected in plan["source_files_sha256"].items():
        require(sha((work / "source" / relative).read_bytes()) == expected, "Archived replay source differs")
        # PR167 subsequently added Drive mounting to this notebook generator.
        # It is packaging-only and is never imported by this offline audit.
        if relative != "scripts/build_one2one_background_r94_notebook.py":
            require(sha((ROOT / relative).read_bytes()) == expected, "Local replay source differs: " + relative)
    refs = {}
    for ref in REFS:
        refs[ref] = {}
        for image, spec in plan["references"][ref]["labels"].items():
            data = (work / "references" / ref / "labels" / (image + ".txt")).read_bytes()
            require(sha(data) == spec["sha256"], "Reference changed")
            refs[ref][image] = parse_pose_labels(data.decode(), 1280, 720, image)
    validation = {**verified, **verify_receipts(work), "source_files_checked": len(plan["source_files_sha256"]),
                  "local_packaging_only_exclusion": "scripts/build_one2one_background_r94_notebook.py",
                  "official_per_image_replays": 0, "one2one_native_selection_replays": 0,
                  "one2many_native_nms_replayed": False,
                  "native_nms_note": "One2many starts from hash-verified saved native rows; postclip suppression, matching and all metrics replayed. No torch/torchvision operator replay claimed."}
    for role in ROLES:
        for head in ("one2one", "one2many"):
            replayed = {}
            for image, records in native["predictions"][role][head].items():
                rows, suppression = fixed_suppression(records, head)
                require(rows == saved["predictions"][role][head][image], "Final predictions differ")
                require(suppression == saved["suppression"][role][head][image], "Suppression differs")
                replayed[image] = rows
            for ref, gold in refs.items():
                metrics, images, cases = report(gold, replayed)
                metrics["detection"].pop("endpoint_errors_px")
                require(metrics["detection"] == summary["measurement"]["references"][ref][role][head]["detection"], "Detection replay differs")
                require(metrics["pairs"] == summary["measurement"]["references"][ref][role][head]["pairs"], "Pair replay differs")
                require(images == saved["references"][ref][role][head]["per_image"], "Per-image match/duplicate ownership differs")
                validation["official_per_image_replays"] += len(images)
    raw = np.load(work / "evaluation/native-stage-arrays.npz", allow_pickle=False)
    require(len(raw.files) == 400 and len(traces) == 80, "Raw inventory differs")
    for trace in traces:
        decoded = raw[trace["array_prefix"] + "/decoded"]
        require(decoded.shape == (1, 11, 19320) and np.isfinite(decoded).all(), "Raw tensor differs")
        require(sha(decoded.tobytes()) == trace["full_decoded_sha256"], "Decoded tensor hash differs")
    cases, pools = {ref: {role: [] for role in ROLES} for ref in REFS}, {}
    for role in ROLES:
        pools[role] = {}
        for image in sorted(refs["r73"]):
            key = role + "/one2one/" + image
            decoded, pool, stage = raw[key + "/decoded"], raw[key + "/pool_anchor_ids"], raw[key + "/stage_input"]
            require(len(pool) == len(set(pool.tolist())) == 300, "Top300 inventory differs")
            all_rows = np.concatenate([decoded[0, :5, :].T, np.zeros((19320, 1), np.float32), decoded[0, 5:, :].T], axis=1)
            require(np.array_equal(all_rows[pool], stage[0]), "Top300 mapping differs")
            require(decoded[0, 4, pool].min() >= np.delete(decoded[0, 4], pool).max(), "Top300 excludes a larger score")
            mask = stage[0, :, 4] > np.float32(.25)
            selected = pool[mask].tolist()
            require(np.array_equal(stage[0, mask], raw[key + "/preclip_rows"]), "Native confidence selection differs")
            require(selected == raw[key + "/selected_anchor_ids"].tolist() == native["anchor_ids"][role]["one2one"][image], "Selected anchors differ")
            require(mapped_records(stage[0, mask]) == native["predictions"][role]["one2one"][image], "Native coordinate replay differs")
            validation["one2one_native_selection_replays"] += 1
            records = mapped_records(all_rows)
            pools[role][image] = [records[int(a)] for a in pool]
            pool_set, selected_set = set(pool.tolist()), set(selected)
            final_set = set(saved["final_anchor_ids"][role]["one2one"][image])
            for ref, gold in refs.items():
                targets = gold[image]
                if not targets:
                    continue
                ov = overlaps([r["bbox_xyxy"] for r in records], [g["bbox_xyxy"] for g in targets])
                official = saved["references"][ref][role]["one2one"]
                by_gt = {c["reference_index"]: c for c in official["cases"] if c["image"] == image}
                final_owners = {saved["final_anchor_ids"][role]["one2one"][image][m["prediction_index"]]: m["gold_index"]
                                for m in official["per_image"][image]["matches"]}
                for gi, target in enumerate(targets):
                    current = by_gt[gi]
                    if current["detected"]:
                        continue
                    eligible = np.flatnonzero(ov[:, gi] >= .5).tolist()
                    eligible_pool = [a for a in eligible if a in pool_set]
                    eligible_selected = [a for a in eligible_pool if a in selected_set]
                    eligible_final = [a for a in eligible_selected if a in final_set]
                    category = ("no_eligible_raw_geometry" if not eligible else "top300_exclusion" if not eligible_pool else
                                "confidence_below_cutoff" if not eligible_selected else "postclip_suppression" if not eligible_final else "matching_competition")
                    highest = max(eligible, key=lambda a: (records[a]["confidence"], -a)) if eligible else None
                    best_iou = int(np.argmax(ov[:, gi]))
                    # Cross-check the two reported witness IoUs with the exact scalar scorer.
                    for a in {best_iou, highest} - {None}:
                        require(abs(float(ov[a, gi]) - _box_iou(records[a]["bbox_xyxy"], target["bbox_xyxy"])) < 1e-12, "IoU implementation differs")
                    other_role = "reference" if role == "candidate" else "candidate"
                    other = next(c for c in saved["references"][ref][other_role]["one2one"]["cases"] if c["reference_id"] == current["reference_id"])
                    old_anchor = other["anchor"] if other["detected"] else None
                    cases[ref][role].append({"reference_id": current["reference_id"], "image": image, "reference_index": gi,
                        "target": target, "known_corners": sum(k[2] == 2 for k in target["keypoints"]),
                        "other_arm_detected": other["detected"], "category": category,
                        "eligible_raw_count": len(eligible), "eligible_top300_count": len(eligible_pool),
                        "eligible_above_cutoff_count": len(eligible_selected), "eligible_final_count": len(eligible_final),
                        "best_raw_iou": anchor_description(best_iou, records, ov, gi, pool_set, selected_set, final_set),
                        "highest_score_eligible": anchor_description(highest, records, ov, gi, pool_set, selected_set, final_set),
                        "other_arm_matched_anchor_in_this_arm": anchor_description(old_anchor, records, ov, gi, pool_set, selected_set, final_set),
                        "eligible_final_owners": [{"anchor": a, "matched_reference_index": final_owners.get(a)} for a in eligible_final],
                        "suppression_witnesses": [r for r in saved["suppression"][role]["one2one"][image]["postclip_050_suppressed"]
                            if selected[r["native_prediction_index"]] in eligible_selected]})
    raw.close()
    totals = {ref: {role: dict(Counter(c["category"] for c in rows)) for role, rows in arms.items()} for ref, arms in cases.items()}
    all_curves, budgets = [], {}
    for ref, gold in refs.items():
        budgets[ref] = {}
        for role in ROLES:
            print("Exact development confidence curve:", ref, role, flush=True)
            rows = curve(gold, pools[role], role, ref)
            all_curves.extend(rows)
            # A reference-budget comparison is diagnostic, never automatic threshold selection.
            control = summary["measurement"]["references"][ref]["reference"]["one2one"]["detection"]
            candidates = [r for r in rows if r["duplicate_fp"] <= control["duplicate_fp"] and r["other_fp"] <= control["other_fp"]]
            best = min(candidates, key=lambda r: (r["fn"], r["fp"], -r["threshold_strict_gt"]))
            matching_recall = [r for r in rows if r["fn"] <= control["fn"]]
            at_recall = min(matching_recall, key=lambda r: (r["fp"], r["fn"], -r["threshold_strict_gt"])) if matching_recall else None
            # Independently rerun selected operating points across all images.
            points = {"published_025": .25, "rounded_013_sensitivity": float(np.float32(.13)),
                      "best_at_control_extra_limits": best["threshold_strict_gt"]}
            if at_recall:
                points["fewest_extras_at_control_misses"] = at_recall["threshold_strict_gt"]
            fresh = {}
            for name, threshold in points.items():
                threshold_fp32 = float(np.float32(threshold))
                require(threshold_fp32 == threshold, "Curve cutoff must be exactly representable in native FP32")
                predictions = {i: fixed_suppression([r for r in rows_ if r["confidence"] > threshold_fp32], "one2one")[0] for i, rows_ in pools[role].items()}
                measured, _, identities = report(gold, predictions)
                missed = {f"{c['image']}/R{c['reference_index']+1:03d}" for c in identities if not c["detected"]}
                control_cases = saved["references"][ref]["reference"]["one2one"]["cases"]
                control_missed = {c["reference_id"] for c in control_cases if not c["detected"]}
                fresh[name] = {"threshold_strict_gt": threshold, **compact(measured),
                    "missed_reference_ids": sorted(missed),
                    "gained_vs_control_025": sorted(control_missed - missed),
                    "lost_vs_control_025": sorted(missed - control_missed),
                    "protected_matched_ids": {group: sorted(c["reference"] for c in protected[ref][group] if c["reference"] not in missed)
                        for group in ("useful_background_matches", "misses", "original_six_recoveries")},
                    "complete_pair_changes_vs_control_025": {str(n): {
                        "gained": sorted({f"{c['image']}/R{c['reference_index']+1:03d}" for c in identities if c['within' + str(n)]}
                            - {c['reference_id'] for c in control_cases if c['within' + str(n)]}),
                        "lost": sorted({c['reference_id'] for c in control_cases if c['within' + str(n)]}
                            - {f"{c['image']}/R{c['reference_index']+1:03d}" for c in identities if c['within' + str(n)]})}
                        for n in (5, 10)}}
                if name == "published_025":
                    require(compact(measured) == compact(summary["measurement"]["references"][ref][role]["one2one"]), "Curve .25 replay differs")
                elif name != "rounded_013_sensitivity":
                    expected = best if name == "best_at_control_extra_limits" else at_recall
                    require(compact(measured) == {k: expected[k] for k in compact(measured)}, "Exact curve and full replay differ")
            budgets[ref][role] = {"events": len(rows), "points": fresh}
    result = {"schema": "r94-return-miss-audit-v1", "return_commit": RETURN_COMMIT,
        "source_commit": SOURCE_COMMIT, "development_only": True, "model_forwards": 0, "optimizer_updates": 0,
        "automatic_promotion": False, "validation": validation,
        "published_measurement": summary["measurement"], "miss_categories": totals,
        "confidence_sensitivity": budgets,
        "limitations": ["Retrospective diagnosis on the same 20 development images; no independent test claim.",
            "No model checkpoint load, native training assigner rerun, or new parameter-gradient calculation.",
            "Known-corner counts are annotation eligibility, not a visual occlusion classifier.",
            "Full19320 geometry witnesses are diagnostic bounds; actual confidence curves keep native top300."]}
    save(out / "summary.json", result)
    save(out / "misses.json.gz", cases)
    with (out / "confidence-curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_curves[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(all_curves)
    fields = ["reference", "role", "reference_id", "other_arm_detected", "known_corners", "category", "best_raw_iou", "best_eligible_score", "eligible_anchor", "eligible_iou"]
    with (out / "misses.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n"); writer.writeheader()
        for ref, roles in cases.items():
            for role, rows in roles.items():
                for c in rows:
                    witness = c["highest_score_eligible"] or {}
                    writer.writerow({"reference": ref, "role": role, **{k: c[k] for k in fields[2:6]},
                        "best_raw_iou": c["best_raw_iou"]["iou"], "best_eligible_score": witness.get("confidence"),
                        "eligible_anchor": witness.get("anchor"), "eligible_iou": witness.get("iou")})
    print(json.dumps({"miss_categories": totals, "validation": validation, "confidence_sensitivity": budgets}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-dir", type=Path, required=True, help="Folder containing PR168 manifest and six evidence wrappers")
    parser.add_argument("--work", type=Path, required=True, help="Scratch extraction directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.work.resolve() != args.output.resolve(), "Keep scratch extraction separate from deliverables")
    args.output.mkdir(parents=True, exist_ok=True)
    validation = unpack(args.return_dir, args.work)
    run(args.work, args.output, validation)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit immutable PR172 and replay cached R95 confidence events without inference.

The original strict score > 0.25 result remains primary. All threshold curves
are retrospective development diagnostics, with fixed native top300 membership,
the published suppression rule, and fresh matching at every score event.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

sys.dont_write_bytecode = True
RETURN_COMMIT = "df1b8f5578b1ea421815753ce8c5099a19feb0a3"
RETURN_PATH = "results/l4/baomai-one2one-background-r95-l4-001"
SOURCE_COMMIT = "537426e081c0f793507c1fcfc5dbc7c1a42bfe88"
MANIFEST_SHA = "a27db1960a1bb155d2548a9d64d857ed38730663ae1bc9fe2464dfe6460174ac"
ARCHIVE_SHA = "9c2331e898c84802358616babdf76d605a4d47d2e94c4b2e4ef1658a17060973"
ARCHIVE_BYTES = 94634944
ROLES = ("reference", "candidate")
REFS = ("r73", "r50")
COUNT_KEYS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp")


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def put_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, "Existing scratch artifact differs: " + str(path))
    else:
        path.write_bytes(data)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def git_inventory(root, commit, prefix):
    found = {}
    for line in git(root, "ls-tree", "-r", commit, "--", prefix).decode().splitlines():
        meta, name = line.split("\t", 1)
        mode, kind, oid = meta.split()
        require(kind == "blob" and mode in ("100644", "100755"), "Unexpected Git entry")
        found[name] = oid
    return found


def git_blob_hash(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def acquire_return(repo, folder):
    """Read immutable Git objects without checking out or changing a branch."""
    objects = git_inventory(repo, RETURN_COMMIT, RETURN_PATH)
    require(len(objects) == 12, "Return Git member inventory differs")
    for name, oid in objects.items():
        path = folder / Path(name).name
        data = path.read_bytes() if path.exists() else git(repo, "cat-file", "blob", oid)
        require(git_blob_hash(data) == oid, "Return Git object differs: " + name)
        put_once(path, data)
    return objects


def unpack(folder, work):
    require(sha(folder / "return-manifest.json") == MANIFEST_SHA, "Return manifest changed")
    manifest = read(folder / "return-manifest.json")
    require(manifest["schema"] == "one2one-background-r95-return-v1"
            and manifest["status"] == "completed" and set(manifest["models"]) == set(ROLES),
            "Return identity differs")
    wrappers, inventory, models = [], None, {}
    for name, spec in [("evidence", manifest["evidence"]), *manifest["models"].items()]:
        is_model = name != "evidence"
        filename = spec["model_file"] if is_model else spec["file"]
        require(filename == (name + "-last.pt" if is_model else "baomai-one2one-background-r95-results.zip"),
                "Component filename differs")
        pieces = []
        for index, part in enumerate(spec["parts"]):
            suffix = ".part" + (str(index).zfill(2) if is_model else str(index + 1).zfill(6))
            require(part["member"] == filename + suffix, "Part ordering differs")
            expected_wrapper = part["member"] + ".zip" if is_model else "baomai-one2one-background-r95-results" + suffix + ".zip"
            require(part["file"] == expected_wrapper, "Wrapper name differs")
            if not is_model:
                require(part["index"] == index + 1, "Evidence index differs")
            data = (folder / part["file"]).read_bytes()
            require(len(data) == part["bytes"] <= manifest["upload_limit_bytes"]
                    and digest(data) == part["sha256"], "Wrapper hash or size differs")
            with ZipFile(io.BytesIO(data)) as archive:
                require(archive.namelist() == [part["member"]] and archive.testzip() is None,
                        "Wrapper inventory or CRC differs")
                payload = archive.read(part["member"])
            require(len(payload) == part["member_bytes"] and digest(payload) == part["member_sha256"],
                    "Wrapper payload differs")
            wrappers.append({"file": part["file"], "sha256": part["sha256"], "bytes": len(data)})
            pieces.append(payload)
        data = b"".join(pieces)
        expected_size = spec["model_bytes"] if is_model else spec["bytes"]
        expected_hash = spec["model_sha256"] if is_model else spec["sha256"]
        require(len(data) == expected_size and digest(data) == expected_hash, "Reconstructed component differs")
        if is_model:
            put_once(work / "models" / filename, data)
            models[name] = {"bytes": len(data), "sha256": expected_hash}
        else:
            require(expected_size == ARCHIVE_BYTES and expected_hash == ARCHIVE_SHA, "Wrong evidence archive")
            put_once(work / "evidence.zip", data)
            with ZipFile(io.BytesIO(data)) as archive:
                names = archive.namelist()
                require(len(names) == len(set(names)) and archive.testzip() is None, "Evidence CRC or duplicate member")
                require(all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names), "Unsafe archive path")
                inventory = json.loads(archive.read("inventory.json"))
                require(set(names) == set(inventory) | {"inventory.json"}, "Evidence inventory differs")
                for member in names:
                    value = archive.read(member)
                    if member != "inventory.json":
                        require(inventory[member] == {"bytes": len(value), "sha256": digest(value)},
                                "Evidence member differs: " + member)
                    put_once(work / "evidence" / member, value)
    require(len(wrappers) == 10 and len(inventory) == 509, "Return component inventory differs")
    return manifest, inventory, {"manifest_sha256": MANIFEST_SHA, "archive_sha256": ARCHIVE_SHA,
        "archive_bytes": ARCHIVE_BYTES, "wrappers": wrappers, "verified_inner_files": len(inventory),
        "checkpoints": models, "checkpoint_objects_loaded": 0,
        "outer_upload_zip": "Not included in PR172; all ten individually published wrappers verified."}


def verify_source(repo, source, evidence, plan):
    require(plan["source"] == SOURCE_COMMIT, "Unexpected training source")
    require(git(source, "rev-parse", "HEAD").decode().strip() == SOURCE_COMMIT, "Source checkout revision differs")
    require(not git(source, "status", "--porcelain", "--untracked-files=all").strip(), "Pinned source checkout is dirty")
    objects = git_inventory(repo, SOURCE_COMMIT, "scripts")
    for name, expected in plan["source_files_sha256"].items():
        archived, actual = (evidence / "source" / name).read_bytes(), (source / name).read_bytes()
        require(digest(archived) == digest(actual) == expected
                and git_blob_hash(actual) == objects[name], "Frozen source differs: " + name)
    sys.path.insert(0, str(source / "scripts"))
    driver = importlib.import_module("run_one2one_background_r95")
    require(driver.local_source_files(source) == plan["source_files_sha256"], "Recursive source closure differs")
    return driver


def link_verified(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        require(sha(destination) == sha(source), "Existing replay mirror differs")
    else:
        os.link(source, destination)


def verify_inputs_and_training(args, driver, plan, inventory, manifest):
    evidence = args.work / "evidence"
    require(sha(args.input_archive) == plan["input_archive"]["sha256"]
            and args.input_archive.stat().st_size == plan["input_archive"]["bytes"], "PR137 input archive differs")
    regenerated, payload, provenance = driver.label_plan(args.source_root, args.input_archive)
    require(regenerated == plan, "Regenerated R95 staging contract differs")
    require(plan["roles"]["reference"] == plan["roles"]["candidate"], "Paired training identities differ")
    require(read(evidence / "protocol.json") == driver.protocol() == plan["protocol"], "Published protocol differs")
    for name, source_relative, expected in [
        ("protocol.json", driver.PROTOCOL_PATH, plan["protocol_sha256"]),
        ("protection-identities.json", driver.PROTECTION_PATH, plan["protection_identities_sha256"]),
    ]:
        require(sha(evidence / name) == sha(args.source_root / source_relative) == expected, "Frozen protocol/protection changed")
    for name, data in provenance.items():
        require((evidence / "inputs" / name).read_bytes() == data, "Input provenance differs")
    require(sha(evidence / "inputs/source-manifest.json") == driver.r47.ORIGINAL_MANIFEST_SHA, "Original manifest differs")
    entries = plan["roles"]["reference"]
    require(len(entries) == len({r["id"] for r in entries}) == 162, "Photo membership differs")
    train = {r["id"] for r in entries if r["split"] == "train"}
    development = {r["id"] for r in entries if r["split"] == "val"}
    require(len(train) == 142 and len(development) == 20 and not train & development, "Train/development split differs")
    label_count = 0
    for entry in entries:
        photo = (args.assets / entry["image_source"]).read_bytes()
        require(digest(photo) == entry["image_sha256"] and driver.image_size(photo) == (1280, 720), "Photo bytes/size differ")
        for role in ROLES:
            data = (evidence / "datasets" / role / entry["label"]).read_bytes()
            require(data == payload[entry["id"]] and digest(data) == entry["label_sha256"], "Training label differs")
            label_count += 1
    original = read(evidence / "inputs/source-manifest.json")
    require(sha(args.assets / original["model_checkpoint"]) == plan["initializer"], "Initializer bytes differ")
    refs, ref_sources = driver.references_and_sources(args.source_root, entries)
    require(ref_sources == plan["references"], "Evaluation-reference provenance differs")
    for ref, spec in plan["references"].items():
        require(sha(evidence / "references" / ref / "manifest.json") == spec["manifest_sha256"], "Reference manifest differs")
        for identity, label in spec["labels"].items():
            require(sha(evidence / "references" / ref / "labels" / (identity + ".txt")) == label["sha256"],
                    "Archived evaluation label differs")
    mirror = args.work / "verified-work"
    for name in [*inventory, "inventory.json"]:
        link_verified(evidence / name, mirror / name)
    for role in ROLES:
        link_verified(args.work / "models" / (role + "-last.pt"), mirror / role / "fit/weights/last.pt")
    receipts = driver.verify_pair(mirror, plan)
    driver.verify_trial(mirror, plan, receipts["reference"]["runtime"])
    for role in ROLES:
        require(receipts[role]["artifacts"]["fit/weights/last.pt"] == manifest["models"][role]["model_sha256"],
                "Receipt checkpoint differs from reconstructed checkpoint")
    paired = 0
    for left, right in zip(*(receipts[r]["one2one_background_controller"]["epochs"] for r in ROLES)):
        require(left["observed_image_ids"] == right["observed_image_ids"], "Consumed image order differs")
        for a, b in zip(left["batches"], right["batches"]):
            require(all(a[k] == b[k] for k in ("batch", "image_ids", "consumed_tensor_sha256", "native_branch_schedule")),
                    "Paired consumed tensor or branch schedule differs")
            paired += 1
    require(paired == 1080, "Paired consumed-batch count differs")
    optimizer = {}
    for role, receipt in receipts.items():
        rows = receipt["optimizer_trace"]
        require(all(r["native_clip_max_norm"] == 10.0 and np.isfinite(r["gradient_norm_before_native_clip"])
                    and 0 < r["prospective_clip_factor"] <= 1 for r in rows), "Gradient clipping receipt differs")
        optimizer[role] = {"updates": len(rows), "clipped_updates": sum(r["gradient_norm_before_native_clip"] > 10 for r in rows),
            "minimum_prospective_clip_factor": min(r["prospective_clip_factor"] for r in rows),
            "maximum_gradient_norm_before_clip": max(r["gradient_norm_before_native_clip"] for r in rows)}
    return refs, receipts, {"source_files_checked": len(plan["source_files_sha256"]), "staging_contract_regenerated_exactly": True,
        "original_photo_bytes_checked": len(entries), "training_and_validation_label_files_checked": label_count,
        "initializer_bytes_checked": True, "reference_label_files_checked": sum(len(v["labels"]) for v in plan["references"].values()),
        "paired_consumed_batches_checked": paired, "per_arm_optimizer_updates": 80, "per_arm_image_presentations": 4260,
        "native_controller_validation": "All 1080 batches per arm, both branches, foreground/background routes, native schedule and loss numerators.",
        "training_tensor_limit": "Historical augmented tensor bytes are not saved; their recorded hashes and image order match between arms.",
        "resource_trial": {"batches": 4, "images": 16, "updates": 4, "separate_from_paired_training": True},
        "optimizer_receipt_summary": optimizer, "initial_state_sha256": receipts["reference"]["initial_state_sha256"]}


def overlaps(boxes, targets):
    """Float64 scaled IoU matching the official scalar arithmetic."""
    boxes, targets = np.asarray(boxes, dtype=np.float64).reshape(-1, 4), np.asarray(targets, dtype=np.float64).reshape(-1, 4)
    start, end = np.maximum(boxes[:, None, :2], targets[None, :, :2]), np.minimum(boxes[:, None, 2:], targets[None, :, 2:])
    inter = np.maximum(end - start, 0).prod(axis=2)
    areas = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)[:, None]
    target_areas = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(axis=1)[None, :]
    scale = np.maximum(areas, target_areas)
    shared = np.divide(inter, scale, out=np.zeros_like(inter), where=scale > 0)
    total = np.divide(areas, scale, out=np.zeros_like(inter), where=scale > 0) + np.divide(target_areas, scale, out=np.zeros_like(inter), where=scale > 0)
    return np.divide(shared, total - shared, out=np.zeros_like(inter), where=(inter > 0) & (total > shared))


def compact(summary):
    return {**{k: summary["detection"][k] for k in COUNT_KEYS}, **{"pairs_" + k: v for k, v in summary["pairs"].items()}}


def reference_id(case):
    return case["image"] + "/R" + str(case["reference_index"] + 1).zfill(3)


def anchor_description(anchor, records, ov, gi, pool, selected, final):
    if anchor is None:
        return None
    return {"anchor": int(anchor), "confidence": records[anchor]["confidence"], "iou": float(ov[anchor, gi]),
        "in_top300": anchor in pool, "above_cutoff": records[anchor]["confidence"] > .25,
        "in_native_selected": anchor in selected, "in_final": anchor in final, "prediction": records[anchor]}


def replay_and_diagnose(args, driver, refs, plan, receipts):
    import cv2
    from run_current_heads_r75 import mapped_records, EXTRA_NATIVE
    from audit_score_assignment_r65 import NATIVE_FILES
    from pose_scoring import _box_iou
    evidence = args.work / "evidence"
    summary, saved, native, traces = [read(evidence / "evaluation" / name) for name in
        ("summary.json", "details.json.gz", "native-predictions.json.gz", "traces.json")]
    require(summary["source"] == SOURCE_COMMIT and summary["staging_sha256"] == sha(evidence / "staging.json")
            and summary["protocol"] == driver.protocol() and summary["runtime"] == receipts["reference"]["runtime"]
            and summary["budgets"] == plan["budgets"] and summary["treatment"] == plan["treatment"]
            and summary["actual_forward_calls"] == 40 and summary["native_evaluation_sources"] == {**NATIVE_FILES, **EXTRA_NATIVE}
            and not summary["automatic_promotion"] and summary["development_only"], "Evaluation provenance differs")
    for name, expected in summary["evidence_sha256"].items():
        require(sha(evidence / "evaluation" / name) == expected, "Saved evaluation digest differs")
    for role, state in summary["states"].items():
        require(state["before_sha256"] == state["after_sha256"] and state["image_forwards"] == 20
                and state["warmup_forwards"] == state["optimizer_updates"] == state["model_backwards"] == 0
                and summary["model_sha256"][role] == receipts[role]["artifacts"]["fit/weights/last.pt"], "Frozen evaluation/model receipt differs")
    measurement, replayed_details = driver.score_outputs(args.source_root, native["predictions"], native["anchor_ids"])
    require(measurement == summary["measurement"] and replayed_details == saved,
            "Complete per-image matching, duplicate ownership, protection outcomes or aggregate replay differs")
    entries = {r["id"]: r for r in plan["roles"]["reference"] if r["split"] == "val"}
    input_hashes = {}
    for image, row in entries.items():
        raster = cv2.imread(str(args.assets / row["image_source"]))
        require(raster is not None and raster.shape == (720, 1280, 3), "Evaluation photo shape differs")
        padded = cv2.copyMakeBorder(raster, 8, 8, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)).astype(np.float32)[None] / np.float32(255)
        require(tensor.shape == (1, 3, 736, 1280), "Evaluation preprocessing shape differs")
        input_hashes[image] = digest(tensor.tobytes())
    expected_keys = {(r, h, i) for r in ROLES for h in ("one2one", "one2many") for i in entries}
    require(len(traces) == 80 and {(t["role"], t["head"], t["image_id"]) for t in traces} == expected_keys, "Trace inventory differs")
    cases, pools, pool_ids = {ref: {role: [] for role in ROLES} for ref in REFS}, {}, {}
    selection_replays = 0
    with np.load(evidence / "evaluation/native-stage-arrays.npz", allow_pickle=False) as raw:
        require(len(raw.files) == 400, "Raw array inventory differs")
        for trace in traces:
            role, head, image, key = trace["role"], trace["head"], trace["image_id"], trace["array_prefix"]
            decoded, stage, pool = raw[key + "/decoded"], raw[key + "/stage_input"], raw[key + "/pool_anchor_ids"]
            preclip, selected = raw[key + "/preclip_rows"], raw[key + "/selected_anchor_ids"]
            require(decoded.shape == (1, 11, 19320) and decoded.dtype == np.float32 and np.isfinite(decoded).all()
                    and digest(decoded.tobytes()) == trace["full_decoded_sha256"], "Decoded tensor differs")
            require(trace["image_sha256"] == entries[image]["image_sha256"] and trace["input_tensor_sha256"] == input_hashes[image],
                    "Recorded model input differs from independently rebuilt original-image tensor")
            require(selected.tolist() == native["anchor_ids"][role][head][image]
                    and mapped_records(preclip) == native["predictions"][role][head][image]
                    and len(preclip) == trace["native_outputs_above_025"], "Saved preclip-to-original mapping differs")
            if head == "one2many":
                require(np.array_equal(stage, decoded) and np.array_equal(pool, np.arange(19320)), "One2many pool differs")
            else:
                require(stage.shape == (1, 300, 12) and pool.shape == (300,) and len(set(pool.tolist())) == 300, "Top300 inventory differs")
                all_rows = np.concatenate([decoded[0, :5, :].T, np.zeros((19320, 1), np.float32), decoded[0, 5:, :].T], axis=1)
                require(np.array_equal(all_rows[pool], stage[0]), "Top300 row-to-anchor mapping differs")
                require(decoded[0, 4, pool].min() >= np.delete(decoded[0, 4], pool).max()
                        and np.all(np.diff(decoded[0, 4, pool]) <= 0), "Top300 score order/membership differs")
                mask = stage[0, :, 4] > np.float32(.25)
                require(np.array_equal(stage[0, mask], preclip) and np.array_equal(pool[mask], selected)
                        and trace["native_low_floor_outputs"] == len(selected), "Native one2one strict-score selection differs")
                selection_replays += 1
        for role in ROLES:
            pools[role], pool_ids[role] = {}, {}
            for image in sorted(entries):
                key = role + "/one2one/" + image
                decoded, pool, selected = raw[key + "/decoded"], raw[key + "/pool_anchor_ids"].tolist(), raw[key + "/selected_anchor_ids"].tolist()
                all_rows = np.concatenate([decoded[0, :5, :].T, np.zeros((19320, 1), np.float32), decoded[0, 5:, :].T], axis=1)
                records = mapped_records(all_rows)
                pools[role][image], pool_ids[role][image] = [records[a] for a in pool], pool
                pool_set, selected_set = set(pool), set(selected)
                final = saved["final_anchor_ids"][role]["one2one"][image]
                final_set = set(final)
                for ref, gold in refs.items():
                    targets = gold[image]
                    if not targets:
                        continue
                    ov = overlaps([r["bbox_xyxy"] for r in records], [g["bbox_xyxy"] for g in targets])
                    official = saved["references"][ref][role]["one2one"]
                    by_gt = {c["reference_index"]: c for c in official["cases"] if c["image"] == image}
                    owners = {final[m["prediction_index"]]: m["gold_index"] for m in official["per_image"][image]["matches"]}
                    other_role = "candidate" if role == "reference" else "reference"
                    other_cases = {c["reference_id"]: c for c in saved["references"][ref][other_role]["one2one"]["cases"]}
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
                        for anchor in {best_iou, highest} - {None}:
                            require(abs(float(ov[anchor, gi]) - _box_iou(records[anchor]["bbox_xyxy"], target["bbox_xyxy"])) < 1e-12,
                                    "Vectorized/scalar witness IoU differs")
                        other = other_cases[current["reference_id"]]
                        witnesses = []
                        for row in saved["suppression"][role]["one2one"][image]["postclip_050_suppressed"]:
                            loser = selected[row["native_prediction_index"]]
                            if loser in eligible_selected:
                                winner = selected[row["suppressor_native_prediction_index"]]
                                witnesses.append({**row, "suppressed_anchor": loser, "suppressor_anchor": winner,
                                    "suppressor_reference_iou": float(ov[winner, gi]), "suppressed_score": records[loser]["confidence"],
                                    "suppressor_score": records[winner]["confidence"]})
                        cases[ref][role].append({"reference_id": current["reference_id"], "image": image, "reference_index": gi,
                            "target": target, "known_corners": sum(k[2] == 2 for k in target["keypoints"]),
                            "other_arm_detected": other["detected"], "category": category,
                            "eligible_raw_count": len(eligible), "eligible_top300_count": len(eligible_pool),
                            "eligible_above_cutoff_count": len(eligible_selected), "eligible_final_count": len(eligible_final),
                            "best_raw_iou": anchor_description(best_iou, records, ov, gi, pool_set, selected_set, final_set),
                            "highest_score_eligible": anchor_description(highest, records, ov, gi, pool_set, selected_set, final_set),
                            "other_arm_matched_anchor_in_this_arm": anchor_description(other["anchor"], records, ov, gi, pool_set, selected_set, final_set),
                            "eligible_final_owners": [{"anchor": a, "matched_reference_index": owners.get(a)} for a in eligible_final],
                            "suppression_witnesses": witnesses})
    validation = {"official_per_image_replays": 160, "complete_saved_measurement_and_details_equal": True,
        "one2one_native_selection_replays": selection_replays, "decoded_tensors_checked": 80,
        "raw_arrays_checked": 400, "original_evaluation_input_tensors_rebuilt": 20,
        "one2many_native_nms_operator_replayed": False,
        "one2many_scope": "Starts at hash-verified native preclip rows; coordinate mapping, both postclip passes, matching, duplicate ownership and all metrics replayed.",
        "new_model_forwards": 0, "new_optimizer_updates": 0, "new_model_backwards": 0}
    return summary, saved, cases, pools, pool_ids, validation


def protection_summary(protected, measured):
    result = {}
    for ref in REFS:
        result[ref] = {}
        for head in ("one2one", "one2many"):
            result[ref][head] = {}
            for group, rows in measured["protection_outcomes"][ref][head].items():
                result[ref][head][group] = {"identities": len(rows),
                    "control_matched": sum(r["baseline"]["detected"] for r in rows),
                    "candidate_matched": sum(r["candidate"]["detected"] for r in rows),
                    "lost": sorted(r["reference"] for r in rows if r["baseline"]["detected"] and not r["candidate"]["detected"]),
                    "gained": sorted(r["reference"] for r in rows if not r["baseline"]["detected"] and r["candidate"]["detected"])}
    return result


def curve(gold, pool_records, pool_ids, role, ref, control_matched, newly_lost, fixed_suppression, report):
    """Every attainable FP32 score event; official fresh per-image matching.

    Descending greedy suppression is prefix-consistent. Lower-score additions
    cannot change which higher-score records it retains. Matching is still
    rebuilt, rather than assuming retained boxes retain their old owners.
    """
    events, tracked, scorer_calls = defaultdict(Counter), [], 0
    def counts(summary, identities):
        detected = {reference_id(c) for c in identities if c["detected"]}
        return {**compact(summary), "lost_vs_control_025": len(control_matched - detected),
            "gained_vs_control_025": len(detected - control_matched),
            "newly_lost_recovered": len(detected & newly_lost)}
    for image, records in pool_records.items():
        anchor_of = {id(record): anchor for record, anchor in zip(records, pool_ids[image])}
        kept, _ = fixed_suppression(records, "one2one")
        groups = defaultdict(list)
        for row in kept:
            groups[row["confidence"]].append(row)
        accepted = []
        previous = compact(report({image: gold[image]}, {image: []})[0])
        control_image = {x for x in control_matched if x.startswith(image + "/")}
        previous.update(lost_vs_control_025=len(control_image), gained_vs_control_025=0, newly_lost_recovered=0)
        previous_tracked = set()
        for score in sorted(groups, reverse=True):
            accepted.extend(groups[score])
            summary, _, identities = report({image: gold[image]}, {image: accepted})
            scorer_calls += 1
            detected = {reference_id(c) for c in identities if c["detected"]}
            current = {**compact(summary), "lost_vs_control_025": len(control_image - detected),
                "gained_vs_control_025": len(detected - control_image), "newly_lost_recovered": len(detected & newly_lost)}
            for key in current:
                events[score][key] += current[key] - previous[key]
            observed_tracked = detected & newly_lost
            if observed_tracked != previous_tracked:
                tracked.append({"role": role, "reference": ref, "image": image, "included_score_event": score,
                    "threshold_strict_gt": float(np.nextafter(np.float32(score), np.float32(-np.inf))),
                    "gained": sorted(observed_tracked - previous_tracked), "lost": sorted(previous_tracked - observed_tracked),
                    "matched_anchors": {reference_id(c): anchor_of[id(accepted[c["prediction_index"]])]
                        for c in identities if reference_id(c) in observed_tracked}})
            previous, previous_tracked = current, observed_tracked
    empty, _, empty_cases = report(gold, {i: [] for i in gold})
    total = counts(empty, empty_cases)
    rows = [{"role": role, "reference": ref, "included_score_event": None, "score_event_fp32_bits": None,
        "threshold_strict_gt": 1.0, **total}]
    for score in sorted(events, reverse=True):
        require(float(np.float32(score)) == score, "A cached probability is not exactly FP32")
        total = {k: total[k] + events[score][k] for k in total}
        rows.append({"role": role, "reference": ref, "included_score_event": score,
            "score_event_fp32_bits": int(np.asarray(score, dtype=np.float32).view(np.uint32)),
            "threshold_strict_gt": float(np.nextafter(np.float32(score), np.float32(-np.inf))), **total})
    return rows, tracked, scorer_calls


def sensitivity(refs, pools, pool_ids, saved, summary, protected, driver):
    from run_corner_average_r58 import report
    curves, transitions, result, calls = [], [], {}, 0
    for ref, gold in refs.items():
        result[ref] = {}
        control_cases = saved["references"][ref]["reference"]["one2one"]["cases"]
        control_matched = {c["reference_id"] for c in control_cases if c["detected"]}
        control_missed = {c["reference_id"] for c in control_cases if not c["detected"]}
        newly_lost = set(summary["measurement"]["paired_changes"][ref]["one2one"]["lost_reference_ids"])
        control = summary["measurement"]["references"][ref]["reference"]["one2one"]["detection"]
        for role in ROLES:
            print("Exact cached confidence events:", ref, role, flush=True)
            rows, tracked, current_calls = curve(gold, pools[role], pool_ids[role], role, ref, control_matched, newly_lost, driver.fixed_suppression, report)
            curves.extend(rows); transitions.extend(tracked); calls += current_calls
            feasible = [r for r in rows if r["duplicate_fp"] <= control["duplicate_fp"] and r["other_fp"] <= control["other_fp"]]
            best = min(feasible, key=lambda r: (r["fn"], r["fp"], -r["threshold_strict_gt"]))
            matched_recall = [r for r in rows if r["fn"] <= control["fn"]]
            at_recall = min(matched_recall, key=lambda r: (r["fp"], r["fn"], -r["threshold_strict_gt"])) if matched_recall else None
            recovered = [r for r in rows if r["newly_lost_recovered"] == len(newly_lost)]
            recover_all = min(recovered, key=lambda r: (r["fp"], r["fn"], -r["threshold_strict_gt"])) if recovered else None
            points = {"published_025": (.25, None), "best_at_control_separate_extra_limits": (best["threshold_strict_gt"], best)}
            if at_recall:
                points["fewest_extras_at_control_misses"] = (at_recall["threshold_strict_gt"], at_recall)
            if recover_all:
                points["fewest_extras_recovering_all_seven"] = (recover_all["threshold_strict_gt"], recover_all)
            fresh = {}
            for name, (threshold, expected) in points.items():
                require(float(np.float32(threshold)) == threshold, "Threshold does not preserve exact FP32 event")
                predictions, final_anchors = {}, {}
                for image, records in pools[role].items():
                    selected = [i for i, r in enumerate(records) if r["confidence"] > threshold]
                    kept, audit = driver.fixed_suppression([records[i] for i in selected], "one2one")
                    predictions[image] = kept
                    final_anchors[image] = [pool_ids[role][image][selected[i]] for i in audit["retained_native_prediction_indices"]]
                measured, images, identities = report(gold, predictions)
                missed = {reference_id(c) for c in identities if not c["detected"]}
                observed = compact(measured)
                if name == "published_025":
                    require(observed == compact(summary["measurement"]["references"][ref][role]["one2one"])
                            and images == saved["references"][ref][role]["one2one"]["per_image"]
                            and final_anchors == saved["final_anchor_ids"][role]["one2one"], "Primary confidence replay differs")
                else:
                    require(observed == {k: expected[k] for k in observed}, "Event-delta and full fresh replay differ")
                    require(len(missed - control_missed) == expected["lost_vs_control_025"]
                            and len(control_missed - missed) == expected["gained_vs_control_025"]
                            and len(newly_lost - missed) == expected["newly_lost_recovered"], "Curve identity accounting differs")
                fresh[name] = {"threshold_strict_gt": threshold, **observed, "missed_reference_ids": sorted(missed),
                    "gained_vs_control_025": sorted(control_missed - missed), "lost_vs_control_025": sorted(missed - control_missed),
                    "recovered_of_seven_new_losses": sorted(newly_lost - missed),
                    "protected_matched_ids": {g: sorted(r["reference"] for r in protected[ref][g] if r["reference"] not in missed)
                        for g in driver.PROTECTION_GROUPS},
                    "complete_pair_changes_vs_control_025": {str(n): {
                        "gained": sorted({reference_id(c) for c in identities if c["within" + str(n)]} - {c["reference_id"] for c in control_cases if c["within" + str(n)]}),
                        "lost": sorted({c["reference_id"] for c in control_cases if c["within" + str(n)]} - {reference_id(c) for c in identities if c["within" + str(n)]})} for n in (5, 10)}}
            result[ref][role] = {"score_event_rows": len(rows), "points": fresh,
                "no_event_satisfies_control_separate_extra_limits_and_control_misses": not any(
                    r["fn"] <= control["fn"] and r["duplicate_fp"] <= control["duplicate_fp"] and r["other_fp"] <= control["other_fp"] for r in rows)}
    return result, curves, transitions, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True, help="Clean full checkout of immutable R95 source 537426e")
    parser.add_argument("--assets", type=Path, required=True, help="Previously verified original photo/epoch173 cache")
    parser.add_argument("--input-archive", type=Path, required=True, help="Pinned PR137 supervision archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.work.resolve() != args.output.resolve(), "Keep input extraction separate from evidence output")
    args.output.mkdir(parents=True, exist_ok=True)
    objects = acquire_return(args.repo, args.work / "returned")
    manifest, inventory, validation = unpack(args.work / "returned", args.work)
    validation["return_git_objects_verified"] = len(objects)
    plan = read(args.work / "evidence/staging.json")
    driver = verify_source(args.repo, args.source_root, args.work / "evidence", plan)
    refs, receipts, train_validation = verify_inputs_and_training(args, driver, plan, inventory, manifest)
    validation.update(train_validation)
    summary, saved, cases, pools, pool_ids, eval_validation = replay_and_diagnose(args, driver, refs, plan, receipts)
    validation.update(eval_validation)
    protected = read(args.work / "evidence/protection-identities.json")["references"]
    totals = {ref: {role: dict(Counter(c["category"] for c in rows)) for role, rows in arms.items()} for ref, arms in cases.items()}
    new_losses = {ref: [c for c in cases[ref]["candidate"] if c["other_arm_detected"]] for ref in REFS}
    require(all(len(v) == 7 for v in new_losses.values()), "Unexpected new-loss inventory")
    base = {"schema": "r95-return-audit-r97-v1", "return_commit": RETURN_COMMIT, "return_path": RETURN_PATH,
        "source_commit": SOURCE_COMMIT, "development_only": True, "automatic_promotion": False,
        "new_model_forwards": 0, "new_optimizer_updates": 0, "validation": validation,
        "returned_runtime": summary["runtime"], "published_results": summary["measurement"]["references"],
        "paired_changes": summary["measurement"]["paired_changes"],
        "protection_groups": protection_summary(protected, summary["measurement"]),
        "miss_categories": totals, "new_loss_categories": {r: dict(Counter(c["category"] for c in v)) for r, v in new_losses.items()}}
    save(args.output / "baseline-audit.json", base)
    save(args.output / "misses.json.gz", cases)
    save(args.output / "new-losses.json", new_losses)
    save(args.output / "protection-outcomes.json.gz", summary["measurement"]["protection_outcomes"])
    print("Baseline audit passed:", json.dumps({"miss_categories": totals, "new_loss_categories": base["new_loss_categories"]}), flush=True)
    budgets, curves, transitions, curve_calls = sensitivity(refs, pools, pool_ids, saved, summary, protected, driver)
    base.update(confidence_sensitivity=budgets, curve_per_image_fresh_matches=curve_calls,
        limitations=["Same 20 development photographs and one paired seed; no held-out generalization or calibrated-probability claim.",
            "Cached outputs identify a decision-stage failure, not historical native assignment or causal parameter-gradient paths.",
            "Training controller receipts validate routing and equal exposure but do not retain historical augmented tensor bytes or per-anchor identities.",
            "All curves preserve native top300 membership and official suppression; 19320-anchor geometry probes are diagnostic only.",
            "Retrospectively favorable thresholds are not promoted; strict score > 0.25 remains the primary prespecified result.",
            "R94 T4 and R95 L4 control results differ; a between-return comparison does not isolate candidate strength."])
    save(args.output / "summary.json", base)
    save(args.output / "new-loss-score-transitions.json", transitions)
    with (args.output / "confidence-curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curves[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(curves)
    fields = ["reference", "role", "reference_id", "other_arm_detected", "known_corners", "category", "best_raw_iou", "eligible_anchor", "eligible_score", "eligible_iou", "in_top300"]
    with (args.output / "misses.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n"); writer.writeheader()
        for ref, arms in cases.items():
            for role, rows in arms.items():
                for row in rows:
                    witness = row["highest_score_eligible"] or {}
                    writer.writerow({"reference": ref, "role": role, **{k: row[k] for k in fields[2:6]},
                        "best_raw_iou": row["best_raw_iou"]["iou"], "eligible_anchor": witness.get("anchor"),
                        "eligible_score": witness.get("confidence"), "eligible_iou": witness.get("iou"), "in_top300": witness.get("in_top300")})
    imports = {Path(module.__file__).resolve().relative_to(args.source_root).as_posix(): sha(module.__file__)
        for module in list(sys.modules.values()) if getattr(module, "__file__", None)
        and Path(module.__file__).resolve().is_relative_to(args.source_root)}
    require(all(plan["source_files_sha256"].get(k) == v for k, v in imports.items()), "A local replay dependency is outside the verified closure")
    artifacts = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in args.output.iterdir() if p.is_file() and p.name != "validation.json"}
    save(args.output / "validation.json", {"status": "passed", "script_sha256": sha(Path(__file__)),
        "imported_frozen_source_files": imports, "artifacts": artifacts, "validation": validation,
        "curve_per_image_fresh_matches": curve_calls, "new_model_forwards": 0, "new_model_backwards": 0, "new_optimizer_updates": 0,
        "threshold_precision": "Exact FP32 event probabilities, binary32 bit patterns and predecessor thresholds; CSV decimals round-trip exactly."})
    print("Full audit and exact cached curves passed.", flush=True)


if __name__ == "__main__":
    main()

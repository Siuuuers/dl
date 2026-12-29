#!/usr/bin/env python3
"""Read-only R141 audit of the R139 return, without loading a model.

Only standard-library modules are imported. Source/receipt checks do not claim
that a recorded numerical model state was independently re-executed.
"""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import random
import struct
import zipfile

PUBLIC_SHA = "b5d50cb9cf71276a7313c23fe61803c9e224c1dbc6b2f30b6928dc4f6cc0704a"
NATIVE_SHA = "c34df53a6b33a3a917a475a1815a9218af04acf5585f471d7a2175d37ec3da13"
SOURCE = "ecac5cb40ffa6524807f665dabad4ed68c555c91"
EXPECTED_MEMBERS = {
    "README.md", "candidate-fit-results.csv", "evaluation-summary.json",
    "exact-continuation-proof.json", "reference-fit-results.csv", "verification-receipt.json",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def literal_assignments(nb):
    result = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        result[target.id] = value
    return result


def optimizer_indices():
    # Native configured warmup interpolates accumulation from 1 to 64/4.
    # Carry the update cursor across epoch boundaries, with no terminal flush.
    last = -1
    result = []
    for index in range(7200):
        accumulation = max(1, round(1 + 15 * min(index / 108, 1)))
        if index - last >= accumulation:
            result.append(index)
            last = index
    return result


class Audit:
    def __init__(self):
        self.counts = Counter()

    def check(self, condition, message, category):
        if not condition:
            raise AssertionError(message)
        self.counts[category] += 1


def audit_public(args, a):
    a.check(file_digest(args.public_zip) == PUBLIC_SHA, "Public ZIP digest", "archive")
    with zipfile.ZipFile(args.public_zip) as z:
        names = z.namelist()
        a.check(len(names) == len(set(names)) and set(names) == EXPECTED_MEMBERS,
                "Public member inventory", "archive")
        contents = {name: z.read(name) for name in names}
    summary = json.loads(contents["evaluation-summary.json"])
    receipt = json.loads(contents["verification-receipt.json"])
    proof = json.loads(contents["exact-continuation-proof.json"])
    notebook = json.loads((args.repo / "notebooks/baomai_training_real_r139_resumable.ipynb").read_bytes())
    literals = literal_assignments(notebook)
    a.check(literals["SOURCE_COMMIT"] == summary["source"] == receipt["source_commit"] == SOURCE,
            "Original source revision binding", "source")
    a.check(len(literals["SOURCE_HASHES"]) == 116, "Original dependency inventory", "source")
    for name, expected in literals["SOURCE_HASHES"].items():
        a.check(file_digest(args.repo / name) == expected, "Pinned source bytes: " + name, "source")
    a.check(literals["DRIVER_SHA256"] == receipt["driver_sha256"] ==
            file_digest(args.repo / "scripts/run_training_real_r139.py"), "Driver bytes", "source")
    a.check(set(literals["OVERLAY_FILES"]) == set(proof["overlay"]), "Overlay inventory", "source")
    for name, (expected, encoded) in literals["OVERLAY_FILES"].items():
        raw = base64.b64decode(encoded, validate=True)
        a.check(digest(raw) == expected == proof["overlay"][name] ==
                file_digest(args.repo / "scripts/r139_continuation" / name),
                "Notebook, proof and file overlay: " + name, "source")
    a.check(proof["runtime"] == summary["runtime"], "Proof/evaluation runtime equality", "proof")
    a.check(proof["roles"] == ["reference", "candidate"] and proof["exact_input_and_state"] is True,
            "Two-role proof recorded", "proof")
    for role in ("reference", "candidate"):
        r = proof["results"][role]
        a.check(r["boundaries"] == [1, 3] and r["input_mismatches"] == 0 and
                set(r["proof_receipts"]) == {"baseline", "fork1", "fork3"},
                "Recorded continuation scope: " + role, "proof")
    a.check(summary["actual_forward_calls"] == 40 and summary["development_only"] is True and
            summary["automatic_promotion"] is False, "Evaluation scope", "measurement")
    a.check(summary["frozen_evaluation"]["confidence_strictly_greater_than"] == 0.25 and
            summary["frozen_evaluation"]["matching_iou_at_least"] == 0.5 and
            summary["frozen_evaluation"]["primary_head"] == "one2one" and
            summary["frozen_evaluation"]["primary_reference"] == "r116", "Fixed scoring", "measurement")
    indices = optimizer_indices()
    a.check(len(indices) == 463 and indices[-1] == 7198, "Independent optimizer arithmetic", "budget")
    curves = {}
    for role in ("reference", "candidate"):
        budget = summary["budgets"][role]
        arm = receipt["completed_arm_receipts"][role]
        manifest = receipt["completed_arm_manifests"][role]
        a.check((budget["epochs"], budget["batches"], budget["images"], budget["steps"]) ==
                (200, 7200, 28400, 463) and budget["optimizer_batch_indices"] == indices,
                "Budget: " + role, "budget")
        a.check(arm["epochs"] == list(range(1, 201)) and
                (arm["batches"], arm["images"], arm["steps"]) == (7200, 28400, 463),
                "Completed arm budget: " + role, "budget")
        a.check(arm["source"] == SOURCE and arm["status"] == "complete" and
                arm["staging_sha256"] == summary["staging_sha256"], "Arm staging/source: " + role, "source")
        a.check(manifest["overlay"] == proof["overlay"], "Arm overlay: " + role, "source")
        a.check(arm["consumed_batches_sha256"] == manifest["files"]["consumed-batches.jsonl"],
                "Trace digest declarations: " + role, "source")
        a.check(arm["artifacts"]["fit/weights/last.pt"] == manifest["files"]["fit/weights/last.pt"] ==
                summary["model_sha256"][role], "Model digest declarations: " + role, "source")
        raw = contents[f"{role}-fit-results.csv"]
        a.check(digest(raw) == arm["artifacts"]["fit/results.csv"] == manifest["files"]["fit/results.csv"],
                "CSV bytes: " + role, "curves")
        rows = list(csv.DictReader(io.StringIO(raw.decode())))
        a.check([int(row["epoch"]) for row in rows] == list(range(1, 201)), "CSV epoch sequence: " + role, "curves")
        a.check(all(math.isfinite(float(value)) for row in rows for value in row.values()),
                "CSV finite numeric values: " + role, "curves")
        reset_epochs = [int(new["epoch"]) for old, new in zip(rows, rows[1:])
                        if float(new["time"]) < float(old["time"])]
        curves[role] = {"rows": len(rows), "time_reset_epochs": reset_epochs,
                        "final_csv_time_is_total_runtime": False,
                        "final": {k: float(v) for k, v in rows[-1].items()},
                        "first": {k: float(v) for k, v in rows[0].items()}}
    arms = receipt["completed_arm_receipts"]
    a.check(arms["reference"]["initial_state_sha256"] == arms["candidate"]["initial_state_sha256"] ==
            arms["reference"]["construction_state_sha256"] == arms["candidate"]["construction_state_sha256"],
            "Shared initializer declarations", "source")
    a.check(arms["reference"]["gates"] == arms["candidate"]["gates"], "Common pilot declarations", "proof")
    a.check(arms["reference"]["target_coverage"]["bank_presentations"] == 0 and
            arms["candidate"]["target_coverage"]["bank_presentations"] == 200 and
            all(arms[role]["target_coverage"]["empty_presentations"] == 2600 for role in arms),
            "Declared new/empty exposure", "budget")
    for role, state in summary["states"].items():
        a.check(state["before_sha256"] == state["after_sha256"] and state["image_forwards"] == 20 and
                (state["warmup_forwards"], state["model_backwards"], state["optimizer_updates"]) == (0, 0, 0),
                "Evaluation state preservation: " + role, "measurement")
    m = summary["measurement"]
    a.check(m["references"]["r116"] == m["references"]["r111"] and
            m["paired_changes"]["r116"] == m["paired_changes"]["r111"],
            "Reference rescoring aggregates and changes equal", "measurement")
    for reference, by_role in m["references"].items():
        for role, by_head in by_role.items():
            for head, cell in by_head.items():
                label = f"{reference}/{role}/{head}"
                d, p, groups = cell["detection"], cell["pairs"], cell["known_corner_groups"]
                a.check(d["gold_count"] == d["tp"] + d["fn"] == 666 and
                        d["prediction_count"] == d["tp"] + d["fp"] and
                        d["fp"] == d["duplicate_fp"] + d["other_fp"], "Detection arithmetic: " + label, "measurement")
                a.check(d["visible_endpoints"] == d["returned_endpoints"] + d["missing_endpoints"] == 1226,
                        "Endpoint arithmetic: " + label, "measurement")
                a.check(sum(g["fronts"] for g in groups.values()) == 666 and
                        sum(g["matched"] for g in groups.values()) == d["tp"] and
                        [groups[str(n)]["fronts"] for n in range(3)] == [23, 60, 583],
                        "Corner group arithmetic: " + label, "measurement")
                a.check(p["eligible"] == p["returned_pairs"] + p["matched_pair_unavailable"] + p["missed_box"] == 583 and
                        p["within5"] + p["over5"] == p["returned_pairs"] and
                        0 <= p["within5"] <= p["within10"] <= p["returned_pairs"],
                        "Pair arithmetic: " + label, "measurement")
                a.check(cell["invalid_outputs"] == cell["empty_image_outputs"] == 0,
                        "Empty/invalid outputs: " + label, "measurement")
        for head, change in m["paired_changes"][reference].items():
            old, new = by_role["reference"][head], by_role["candidate"][head]
            gains, losses = change["gained_reference_ids"], change["lost_reference_ids"]
            a.check(len(set(gains)) == len(gains) and len(set(losses)) == len(losses) and not set(gains) & set(losses),
                    "Unique disjoint gain/loss identities", "measurement")
            a.check(new["detection"]["tp"] - old["detection"]["tp"] == len(gains) - len(losses),
                    "Front transition arithmetic", "measurement")
            for threshold in ("5", "10"):
                pair = change["complete_pair_changes"][threshold]
                a.check(new["pairs"]["within" + threshold] - old["pairs"]["within" + threshold] ==
                        len(pair["gained"]) - len(pair["lost"]), "Pair transition arithmetic", "measurement")
            common = change["common_endpoint_distance_comparison"]
            a.check(common["improved"] + common["worsened"] + common["equal"] == common["usable_in_both"] and
                    common["usable_in_both"] + common["candidate_only"] == common["usable_in_candidate"] and
                    common["usable_in_both"] + common["reference_only"] == common["usable_in_reference"] and
                    common["usable_in_both"] + common["reference_only"] + common["candidate_only"] + common["neither"] == 1226,
                    "Common endpoint accounting", "measurement")
            a.check(math.isclose(common["candidate_errors_px"]["mean"] - common["reference_errors_px"]["mean"],
                                 common["mean_candidate_minus_reference_px"], abs_tol=1e-14),
                    "Common endpoint mean change", "measurement")
    delivery = receipt["native_delivery"]
    a.check(delivery["recognition_result"] is True and delivery["validation"]["errors"] == [] and
            delivery["validation"]["paired_modes"] == ["cpu-pilot", "gpu-pilot", "train"] and
            delivery["validation"]["evaluation"] is True, "Native successful full comparison declaration", "proof")
    a.check(delivery["diagnostics_sha256"] == receipt["native_diagnostics_sha256_verified"] == NATIVE_SHA,
            "Private archive digest binding", "source")
    return {"summary": summary, "receipt": receipt, "proof": proof, "curves": curves,
            "public_member_sha256": {n: digest(b) for n, b in contents.items()}}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def known_count(values):
    return sum(v > 0 for v in values)


def float32_bytes(value):
    flattened = []
    def walk(x):
        if isinstance(x, list):
            for item in x:
                walk(item)
        else:
            if not math.isfinite(x):
                raise ValueError("Nonfinite target")
            flattened.append(x)
    walk(value)
    return struct.pack("<" + "f" * len(flattened), *flattened)


def audit_native(args, a, public):
    a.check(file_digest(args.native_zip) == NATIVE_SHA, "Native ZIP digest", "archive")
    outcome = {"modes": {}, "source_files": 116,
               "raw_augmented_pixels_reconstructed": False,
               "raw_augmented_target_values_available_for_new_bank_only": True,
               "state_and_weight_payloads_loaded": False}
    with zipfile.ZipFile(args.native_zip) as z:
        names = z.namelist()
        a.check(len(names) == len(set(names)) and
                all(not n.startswith("/") and ".." not in Path(n).parts for n in names),
                "Native ZIP paths unique and relative", "archive")
        def read(name):
            return json.loads(z.read(name))
        stage_raw = z.read("staging.json")
        stage = json.loads(stage_raw)
        summary_raw = z.read("evaluation/summary.json")
        summary = json.loads(summary_raw)
        a.check(digest(summary_raw) == public["summary"]["native_summary_sha256"],
                "Native summary bytes bound by public derivative", "source")
        a.check(digest(stage_raw) == summary["staging_sha256"], "Native staging bytes", "source")
        for name, expected in summary["evidence_sha256"].items():
            with z.open("evaluation/" + name) as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            a.check(actual == expected, "Native evidence member: " + name, "source")
        for key in public["summary"]:
            if key in ("runtime", "native_summary_sha256", "frozen_evaluation"):
                continue
            a.check(public["summary"][key] == summary[key], "Public summary field: " + key, "source")
        a.check(public["summary"]["frozen_evaluation"] == summary["protocol"]["evaluation"],
                "Public scoring field", "source")
        a.check(all(summary["runtime"][k] == v for k, v in public["summary"]["runtime"].items()),
                "Public runtime is exact retained subset", "source")
        contract = read("source-contract.json")
        a.check(stage["source"] == contract["source"] == SOURCE and
                stage["source_files_sha256"] == contract["source_files_sha256"],
                "Native source contracts", "source")
        for name, expected in stage["source_files_sha256"].items():
            a.check(digest(z.read("source/" + name)) == expected == file_digest(args.repo / name),
                    "Native source member: " + name, "source")

        schedule = stage["slot_schedule"]
        unsealed = {k: v for k, v in schedule.items() if k != "sha256"}
        a.check(digest(canonical(unsealed)) == schedule["sha256"], "Slot schedule seal", "schedule")
        base, empty = schedule["base_image_ids"], schedule["empty_image_ids"]
        a.check(len(base) == len(set(base)) == 142 and len(empty) == 13 and
                set(empty) < set(base) and "frame_0127" not in base, "Base and protected empties", "schedule")
        omission = sorted(set(base) - set(empty))
        random.Random(int(digest(canonical({"domain": "r139/omission-order-v1", "seed": 47,
                                          "image_ids": omission})), 16)).shuffle(omission)
        a.check(omission == schedule["omission_order"], "Independent omission order", "schedule")
        orders = {}
        for epoch in range(1, 201):
            order = base.copy()
            random.Random(int(digest(canonical({"domain": "r139/base-order-v1", "seed": 47,
                                              "epoch": epoch, "base_image_ids": base})), 16)).shuffle(order)
            orders[epoch] = order
            recorded = schedule["per_pass"][epoch - 1]
            a.check(recorded == {"epoch": epoch, "omitted_image_id": omission[(epoch - 1) % 129],
                                  "new_image_id": "frame_0127", "base_order_sha256": digest(canonical(order))},
                    "Independent pass plan", "schedule")

        visibility = {}
        group_counts = {}
        bank_source_boxes = None
        for role in ("reference", "candidate"):
            visibility[role] = {}
            for entry in stage["roles"][role]:
                label_raw = z.read(f"datasets/{role}/{entry['label']}")
                a.check(digest(label_raw) == entry["label_sha256"], "Staged label bytes", "source")
                if entry["split"] != "train":
                    continue
                parsed = [[float(s) for s in row.split()] for row in label_raw.decode().splitlines() if row.strip()]
                a.check(all(len(row) == 11 and all(math.isfinite(x) for x in row) for row in parsed),
                        "Two-point source label shape", "source")
                visibility[role][entry["id"]] = [[row[7], row[10]] for row in parsed]
                if entry["id"] == "frame_0127":
                    bank_source_boxes = [[row[1] * 1280, row[2] * 720, row[3] * 1280, row[4] * 720]
                                         for row in parsed]
            group_counts[role] = dict(Counter(known_count(v) for ident in base for v in visibility[role][ident]))
        a.check(visibility["reference"] == visibility["candidate"], "Common staged union labels", "source")
        a.check(Counter(known_count(v) for v in visibility["candidate"]["frame_0127"]) == {1: 10, 2: 33},
                "New photo source corner coverage", "source")
        outcome["base_source_known_corner_groups"] = group_counts["reference"]

        for mode in ("cpu-pilot", "gpu-pilot", "train"):
            passes = 200 if mode == "train" else 1
            folder = {role: role if mode == "train" else mode + "-" + role for role in ("reference", "candidate")}
            receipts = {role: read(folder[role] + "/receipt.json") for role in folder}
            native_shapes = [192, 320] if mode == "cpu-pilot" else [736, 1280]
            count = {role: Counter() for role in folder}
            exposure = {role: Counter() for role in folder}
            source_groups = {role: Counter() for role in folder}
            retained_groups = {role: Counter() for role in folder}
            final_groups = {role: Counter() for role in folder}
            bank_retained, bank_dropped, bank_final_groups = Counter(), Counter(), Counter()
            bank_extent = {str(i): {"source_known_corners": known_count(v),
                                   "source_shorter_side_px": min(bank_source_boxes[i][2:]),
                                   "retained_presentations": 0, "final_known_corner_groups": Counter(),
                                   "shorter_side_at_most_12_px": 0,
                                   "shorter_side_at_most_12_by_final_known_corners": Counter(),
                                   "min_retained_shorter_side_px": None, "max_retained_shorter_side_px": None}
                           for i, v in enumerate(visibility["candidate"]["frame_0127"])}
            last_private = {role: None for role in folder}
            indices = [i for i in optimizer_indices() if i < 36 * passes]
            for role, r in receipts.items():
                a.check(r["source"] == SOURCE and r["staging_sha256"] == digest(stage_raw) and
                        r["epochs"] == list(range(1, passes + 1)) and
                        (r["batches"], r["images"], r["steps"]) == (36 * passes, 142 * passes, len(indices)) and
                        r["optimizer_batch_indices"] == indices,
                        "Native arm identity and executed schedule", "budget")
                a.check(r["model_forward_calls"] == {"ema_validation_model": 3 * passes, "train_model": 36 * passes},
                        "Native forward counts", "budget")
                with z.open(folder[role] + "/consumed-batches.jsonl") as f:
                    h = hashlib.file_digest(f, "sha256").hexdigest()
                a.check(h == r["consumed_batches_sha256"], "Native trace bytes", "source")
                a.check(digest(z.read(folder[role] + "/fit/results.csv")) == r["artifacts"]["fit/results.csv"],
                        "Native fit CSV bytes", "source")
                for gate, arms in r["gates"].items():
                    for prior_role, expected in arms.items():
                        a.check(digest(z.read(f"{gate}-{prior_role}/receipt.json")) == expected,
                                "Native pilot receipt bytes", "source")
                if mode == "train":
                    a.check(r["runtime"] == summary["runtime"] and r["backup"]["overlay"] == public["proof"]["overlay"] and
                            r["backup"]["partial_optimizer_resume_supported"] is True,
                            "Measured runtime and overlay", "proof")
                    public_receipt = public["receipt"]["completed_arm_receipts"][role]
                    a.check(all(r[k] == v for k, v in public_receipt.items()), "Public completed-arm receipt subset", "source")
                    manifest = public["receipt"]["completed_arm_manifests"][role]
                    for path, expected in manifest["files"].items():
                        if path.endswith(".pt"):
                            continue
                        with z.open(folder[role] + "/" + path) as f:
                            observed = hashlib.file_digest(f, "sha256").hexdigest()
                        a.check(observed == expected, "Completed-arm available member: " + path, "source")
            a.check(receipts["reference"]["runtime"] == receipts["candidate"]["runtime"] and
                    receipts["reference"]["initial_state_sha256"] == receipts["candidate"]["initial_state_sha256"] and
                    receipts["reference"]["recipe"] == receipts["candidate"]["recipe"] and
                    receipts["reference"]["gates"] == receipts["candidate"]["gates"],
                    "Cross-role runtime, initializer, recipe and gates", "pairing")

            paired_shared = paired_substitution = untreated_batches = 0
            with z.open(folder["reference"] + "/consumed-batches.jsonl") as rf, \
                    z.open(folder["candidate"] + "/consumed-batches.jsonl") as cf:
                for batch_index, pair in enumerate(itertools.zip_longest(rf, cf)):
                    a.check(all(line is not None and line.endswith(b"\n") for line in pair),
                            "Both committed traces have the same length", "trace")
                    rows = {role: json.loads(line) for role, line in zip(folder, pair)}
                    epoch, start = batch_index // 36 + 1, batch_index % 36 * 4
                    batch_n = min(4, 142 - start)
                    base_ids = orders[epoch][start:start + batch_n]
                    omitted = omission[(epoch - 1) % 129]
                    for role, row in rows.items():
                        expected_ids = [("frame_0127" if role == "candidate" and ident == omitted else ident)
                                        for ident in base_ids]
                        expected_slots = [{"epoch": epoch, "slot_in_epoch": start + k,
                                           "global_slot_index": (epoch - 1) * 142 + start + k,
                                           "base_image_id": base_ids[k], "actual_image_id": ident,
                                           "is_substitution": base_ids[k] != ident}
                                          for k, ident in enumerate(expected_ids)]
                        a.check(row["batch_index"] == batch_index and row["epoch"] == epoch and
                                row["image_ids"] == expected_ids and row["slot_trace"] == expected_slots,
                                "Observed slot schedule", "trace")
                        a.check(len(row["augmentation_trace"]) == len(row["target_trace"]) == batch_n and
                                set(row["images_by_image"]) == set(row["labels_by_image"]) == set(expected_ids),
                                "Per-image trace membership", "trace")
                        a.check(row["image_tensor"]["shape"] == [batch_n, 3] + native_shapes and
                                row["image_tensor"]["dtype"] == "torch.float32", "Consumed image shape", "trace")
                        for k, (aug, target) in enumerate(zip(row["augmentation_trace"], row["target_trace"])):
                            ident = expected_ids[k]
                            known = visibility[role][ident]
                            a.check(aug["image_id"] == target["image_id"] == ident and
                                    aug["image_index"] == (epoch - 1) * 142 + start + k and
                                    target["source_visibility"] == known and target["source_rows"] == len(known),
                                    "Original label row/slot binding", "trace")
                            event, = aug["albumentations"]
                            a.check(event["process_initial_seed"] == 47 and
                                    (last_private[role] is None or last_private[role] == event["before"]),
                                    "Private augmentation RNG continuity", "trace")
                            last_private[role] = event["after"]
                            rotation = [draw for draw in aug["native_draws"] if draw["owner"] == "RandomPerspective"
                                        and draw["line"] == 1155]
                            a.check(len(rotation) == 1 and rotation[0]["value"] == 0,
                                    "Observed zero added rotation", "trace")
                            keep, drop = target["retained_source_rows_zero_based"], target["dropped_source_rows_zero_based"]
                            a.check(sorted(keep + drop) == list(range(len(known))) and not set(keep) & set(drop),
                                    "Source row retention partition", "targets")
                            after = target["affine_visibility_all_source_rows"]
                            permutation = target["flip_slot_order"]
                            a.check(len(after) == len(known) and permutation in ([0, 1], [1, 0]) and
                                    all(len(v) == 2 for v in after) and
                                    all(not new or old > 0 for before, later in zip(known, after)
                                        for old, new in zip(before, later)), "Unknown corners stay unknown", "targets")
                            a.check(target["final_visibility"] == [[after[i][j] for j in permutation] for i in keep],
                                    "Final corner permutation", "targets")
                            for field, tail in (("cls", [1]), ("bboxes", [4]), ("keypoints", [2, 3])):
                                descriptor = row["labels_by_image"][ident][field]
                                a.check(descriptor["shape"] == [len(keep)] + tail and
                                        descriptor["dtype"] == "torch.float32" and
                                        descriptor["sha256"] == target["final_tensor_sha256"][field],
                                        "Consumed target hash and shape", "targets")
                                if ident == "frame_0127":
                                    a.check(digest(float32_bytes(target["final_targets"][field])) == descriptor["sha256"],
                                            "Numeric new-bank target bytes", "targets")
                            exposure[role][ident] += 1
                            source_groups[role].update(known_count(v) for v in known)
                            retained_groups[role].update(known_count(known[i]) for i in keep)
                            final_groups[role].update(known_count(v) for v in target["final_visibility"])
                            count[role].update(images=1, source_rows=len(known), retained_rows=len(keep), dropped_rows=len(drop),
                                               source_known_corners=sum(known_count(v) for v in known),
                                               final_known_corners=sum(known_count(v) for v in target["final_visibility"]))
                            if ident == "frame_0127":
                                bank_retained.update(keep)
                                bank_dropped.update(drop)
                                bank_final_groups.update(known_count(v) for v in target["final_visibility"])
                                for target_index, source_index in enumerate(keep):
                                    box = target["final_targets"]["bboxes"][target_index]
                                    a.check(len(box) == 4 and 0 < box[2] <= 1 and 0 < box[3] <= 1 and
                                            target["output_size"] == [native_shapes[1], native_shapes[0]],
                                            "Bank normalized width/height and input-pixel basis", "targets")
                                    shorter = min(box[2] * native_shapes[1], box[3] * native_shapes[0])
                                    record = bank_extent[str(source_index)]
                                    record["retained_presentations"] += 1
                                    final_known = known_count(target["final_visibility"][target_index])
                                    record["final_known_corner_groups"][final_known] += 1
                                    if shorter <= 12:
                                        record["shorter_side_at_most_12_px"] += 1
                                        record["shorter_side_at_most_12_by_final_known_corners"][final_known] += 1
                                    old_min, old_max = record["min_retained_shorter_side_px"], record["max_retained_shorter_side_px"]
                                    record["min_retained_shorter_side_px"] = shorter if old_min is None else min(old_min, shorter)
                                    record["max_retained_shorter_side_px"] = shorter if old_max is None else max(old_max, shorter)
                        count[role]["batches"] += 1
                    for k, (old, new) in enumerate(zip(rows["reference"]["augmentation_trace"], rows["candidate"]["augmentation_trace"])):
                        old_id, new_id = rows["reference"]["image_ids"][k], rows["candidate"]["image_ids"][k]
                        if old_id == new_id:
                            a.check(old == new and
                                    rows["reference"]["images_by_image"][old_id] == rows["candidate"]["images_by_image"][new_id] and
                                    rows["reference"]["labels_by_image"][old_id] == rows["candidate"]["labels_by_image"][new_id] and
                                    rows["reference"]["target_trace"][k] == rows["candidate"]["target_trace"][k],
                                    "Shared source, controls, consumed tensor descriptors and target trace", "pairing")
                            paired_shared += 1
                        else:
                            old = json.loads(canonical(old))
                            new = json.loads(canonical(new))
                            for aug in (old, new):
                                aug["image_id"] = "declared_substitution"
                                aug["source_image"]["sha256"] = "declared_substitution"
                                aug["source_labels_sha256"] = "declared_substitution"
                            a.check(old == new and old_id == omitted and new_id == "frame_0127",
                                    "Substitution stochastic controls", "pairing")
                            paired_substitution += 1
                    if "frame_0127" not in rows["candidate"]["image_ids"]:
                        a.check(rows["reference"]["image_tensor"] == rows["candidate"]["image_tensor"] and
                                rows["reference"]["consumed_tensor_sha256"] == rows["candidate"]["consumed_tensor_sha256"],
                                "Untreated entire batch tensor descriptors", "pairing")
                        untreated_batches += 1
            for role, r in receipts.items():
                expected = {ident: (passes if ident in base else 0) for ident in schedule["union_image_ids"]}
                if role == "candidate":
                    for epoch in range(1, passes + 1):
                        expected[omission[(epoch - 1) % 129]] -= 1
                        expected["frame_0127"] += 1
                a.check({k: exposure[role][k] for k in expected} == expected == r["slot_sampling"]["per_image"],
                        "Complete observed per-image exposure", "schedule")
                a.check(count[role]["images"] == 142 * passes and count[role]["batches"] == 36 * passes and
                        sum(exposure[role][ident] for ident in empty) == 13 * passes,
                        "Complete images, batches and protected empty exposures", "schedule")
            a.check(paired_shared == 141 * passes and paired_substitution == passes and
                    untreated_batches == 35 * passes, "Cross-role trace complete coverage", "pairing")
            outcome["modes"][mode] = {
                "shared_presentations_checked": paired_shared, "substitutions_checked": paired_substitution,
                "untreated_batch_descriptors_checked": untreated_batches,
                "source_known_corner_groups": {role: dict(v) for role, v in source_groups.items()},
                "retained_source_known_corner_groups": {role: dict(v) for role, v in retained_groups.items()},
                "final_known_corner_groups": {role: dict(v) for role, v in final_groups.items()},
                "counts": {role: dict(v) for role, v in count.items()},
                "new_bank_retained_row_exposures_zero_based": dict(bank_retained),
                "new_bank_dropped_row_exposures_zero_based": dict(bank_dropped),
                "new_bank_final_known_corner_groups": dict(bank_final_groups),
                "new_bank_extent_coordinate_basis": "native consumed normalized xywh multiplied by actual tensor width/height",
                "new_bank_source_coordinate_basis": "source normalized xywh multiplied by original 1280x720",
                "new_bank_per_source_row_zero_based": bank_extent,
                "old_nonempty_candidate_exposure_histogram": dict(Counter(exposure["candidate"][ident] for ident in omission)),
            }
            print(json.dumps({"mode": mode, "passed": True, "images_per_role": passes * 142}), flush=True)
    return outcome


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--public-zip", type=Path, required=True)
    p.add_argument("--native-zip", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    a = Audit()
    data = audit_public(args, a)
    result = {"schema": "r141-r139-independent-return-audit-v1", "passed": True,
              "public_zip_sha256": PUBLIC_SHA, "native_zip_checked": False,
              "source_commit": SOURCE, "audit_assertions": dict(a.counts),
              "total_assertions": sum(a.counts.values()), "curves": data["curves"],
              "public_member_sha256": data["public_member_sha256"],
              "new_model_calls": 0, "checkpoint_deserializations": 0,
              "scope": ["Public return arithmetic, source bytes, embedded overlay, and receipt binding",
                        "Recorded continuation proof at epochs 1 and 3, not independent GPU reproduction",
                        "Full checkpoints and raw predictions are outside the public artifact"]}
    if args.native_zip:
        result["native"] = audit_native(args, a, data)
        result["native_zip_checked"] = True
        result["native_zip_sha256"] = NATIVE_SHA
        result["scope"].append("Authenticated native source, labels, consumed traces, exposure and cross-role tensor descriptors")
    result["audit_assertions"] = dict(a.counts)
    result["total_assertions"] = sum(a.counts.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps({"passed": True, "assertions": result["total_assertions"], "output": str(args.output)}))


if __name__ == "__main__":
    main()

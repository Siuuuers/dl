#!/usr/bin/env python3
"""Prospective R155 paired mixture-dose screen; no implicit detector execution.

The ordinary native dataset retains 113 zero-canvas source entries. Fixed nested
six-slot schedules select the same three authenticated finite views. Both arms
share the initializer, nuisance draws and optimizer-work contract. Shared-angle
slots additionally require equal final per-image input and target tensors.
Historical R150 state and trace helpers remain unchanged.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode = True
import orientation_state_r150 as recovery
import orientation_trace_r150 as trace_helper

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/thesis/evidence/orientation-mixture-r155/protocol.json"
QUALIFICATION = "docs/thesis/evidence/rotation-visual-r149/results.json"
HISTORICAL = "docs/thesis/evidence/reference-amendment-r154/results.json"
CAPSULE = "docs/thesis/evidence/detector-holdout-r144/inputs.zip"
ROLE_SHA = "6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385"
CHECKPOINT_SHA = "0cfddbd2ea6b75388875894ca74c28163521929c0fe773ed1a94d95f41ca74df"
CHECKPOINT_BYTES = 106701518
LOADED_STATE_SHA = "208fbbe4e6f4ff5ad954efaceb4586e7de207a188b446fca4554b973acf9ab91"
SCHEMA = "orientation-mixture-r155-training-v1"
ROLES = ("reference", "candidate")
ANGLES = (-20, 0, 20)
SCHEDULES = {"reference": (-20, 0, 20, -20, 0, 20),
             "candidate": (-20, 0, 0, 0, 0, 20)}
PHASES = 6
PASSES, BATCH, NBS, CANVAS = 35, 2, 64, 1472
EVALUATION_REFERENCE = {
    "archive_filename": "cassette-evaluation-reference-r154.zip",
    "archive_sha256": "dc9fb6ee357f56778733637d9d6cb08d4e4e500be84d99665b37bc38faef93db",
    "archive_bytes": 38302,
    "manifest_sha256": "f30aa9057d9aba289b0899666a44ec35a200d00d3490cfe89f4ee2012a387a64",
    "members": 32, "version": "R154-C30-911", "photographs": 30,
    "fronts": 911, "known_endpoints": 1659, "complete_pairs": 772,
}
need, sha, encoded = recovery.need, recovery.sha, recovery.encoded


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path) == expected,
         "File identity differs: " + str(path))
    return path


def recipe():
    from run_training_rotation_r127 import recipe as previous_recipe
    value = previous_recipe("candidate")
    value.update(epochs=PASSES, batch=BATCH, nbs=NBS, imgsz=CANVAS,
                 lr0=0.0001, lrf=0.1, warmup_bias_lr=0.0001,
                 warmup_epochs=3.0, scale=0.0, translate=0.0, degrees=0.0,
                 val=False, seed=47)
    return value


def settings_for(mode, device):
    need(mode in ("cpu-pilot", "gpu-pilot", "proof", "train"), "Unknown mode")
    value = recipe()
    if device == "cpu":
        value["imgsz"] = 320
    return value


def expected_budget():
    nb, warmup = math.ceil(113 / BATCH), round(3 * math.ceil(113 / BATCH))
    last, indices = -1, []
    for ni in range(nb * PASSES):
        accumulation = max(1, round(1 + (NBS / BATCH - 1) * ni / warmup)) if ni < warmup else NBS // BATCH
        if ni - last >= accumulation:
            indices.append(ni)
            last = ni
    result = {"epochs": PASSES, "batch": BATCH, "batches_per_epoch": nb,
              "batches": nb * PASSES, "images": 113 * PASSES, "steps": len(indices),
              "optimizer_batch_indices": indices, "warmup_batches": warmup,
              "last_update_zero_based_batch": last, "pending_batches_after_final_update": nb * PASSES - 1 - last}
    need((result["images"], result["batches"], result["steps"], last) == (3955, 1995, 76, 1994),
         "Declared aligned warm-start budget differs")
    return result


def finite_phase(epoch, source_index):
    need(type(epoch) is int and 1 <= epoch <= PASSES
         and type(source_index) is int and 0 <= source_index < 113,
         "Invalid finite-view schedule coordinate")
    return (epoch - 1 + source_index % PHASES) % PHASES


def finite_angle(role, epoch, source_index):
    need(role in ROLES, "Unknown finite-view arm")
    return SCHEDULES[role][finite_phase(epoch, source_index)]


def schedule_counts(role, epochs=PASSES):
    need(role in ROLES and type(epochs) is int and 1 <= epochs <= PASSES,
         "Invalid schedule census")
    return {str(a): sum(finite_angle(role, epoch, i) == a
                       for epoch in range(1, epochs + 1) for i in range(113)) for a in ANGLES}


def arm_definitions():
    return {role: {
        "meaning": "full-dose control" if role == "reference" else "reduced-dose candidate",
        "slot_angles_clockwise": list(SCHEDULES[role]),
        "source_phase": "source_sorted_index%6",
        "rule": "angle=slots[(epoch_one_based-1 + source_sorted_index%6)%6]",
        "angle_image_presentations": schedule_counts(role),
    } for role in ROLES}


def expected_pair_exposure(epochs=PASSES):
    need(type(epochs) is int and 1 <= epochs <= PASSES, "Invalid paired exposure horizon")
    shared, changed = Counter(), Counter()
    for epoch in range(1, epochs + 1):
        for index in range(113):
            a, b = (finite_angle(role, epoch, index) for role in ROLES)
            if a == b:
                shared[str(a)] += 1
            else:
                changed[f"{a}->{b}"] += 1
    return {"shared_angle_presentations": sum(shared.values()),
            "changed_angle_presentations": sum(changed.values()),
            "shared_angles": dict(sorted(shared.items())),
            "changed_transitions": dict(sorted(changed.items()))}


def schedule_plan():
    return {"phase_count": PHASES,
            "slot_schedules": {role: list(SCHEDULES[role]) for role in ROLES},
            "angle_occurrences": {role: schedule_counts(role) for role in ROLES},
            "paired_exposure": expected_pair_exposure()}


def verify_schedule_plan(plan):
    need(all(plan.get(key) == expected for key, expected in schedule_plan().items()),
         "Staged six-slot schedules or shared exposure differ")


def protocol():
    value, qualified = read(ROOT / PROTOCOL), read(ROOT / QUALIFICATION)
    need(value.get("schema") == "orientation-mixture-r155-v1"
         and value.get("status") == "qualified-for-exploratory-training", "R155 training is not qualified")
    source_commit = value.get("source_commit")
    need(isinstance(source_commit, str) and len(source_commit) == 40
         and source_commit != "0" * 40 and all(c in "0123456789abcdef" for c in source_commit),
         "Published R154 source commit is not bound")
    need(value.get("recipe") == recipe() and value.get("budget") == expected_budget(),
         "Published R155 recipe or optimizer-work contract differs")
    need(value.get("arms") == arm_definitions()
         and value.get("paired_exposure") == expected_pair_exposure(),
         "Published six-slot schedules or shared exposure differ")
    evaluation = value.get("evaluation", {})
    need(evaluation.get("reference") == EVALUATION_REFERENCE
         and evaluation.get("confidence_cutoff") == 0.25
         and evaluation.get("point_confidence_cutoff") == 0.5
         and evaluation.get("match_iou") == 0.5
         and evaluation.get("primary_head") == "one-to-one"
         and evaluation.get("device") == "cpu" and evaluation.get("precision") == "FP32"
         and evaluation.get("forwards_per_arm") == 30 and evaluation.get("forwards_total") == 60
         and value.get("data", {}).get("evaluation_fronts") == 911
         and value["data"].get("immutable_source_C_fronts") == 910,
         "R155 evaluation reference or fixed policy differs")
    historical = evaluation.get("historical_saved_r150", {})
    need(historical.get("source_path") == HISTORICAL
         and historical.get("reference_version") == EVALUATION_REFERENCE["version"]
         and isinstance(historical.get("source_sha256"), str)
         and len(historical["source_sha256"]) == 64,
         "Missing same-reference historical R150 binding")
    checked(ROOT / HISTORICAL, historical["source_sha256"])
    need(value.get("data", {}).get("fit_photographs") == 113
         and value["data"].get("fit_fronts") == 3131
         and value["data"].get("fit_known_endpoints") == 5676
         and value["data"].get("fit_empty_photographs") == 10
         and value["data"].get("roles_sha256") == ROLE_SHA,
         "Immutable F source census or role binding differs")
    need(qualified.get("status") == "complete"
         and qualified.get("qualification", {}).get("qualified_for_exploratory_all_F") is True,
         "The completed visual audit does not qualify this exploratory all-F treatment")
    return value


def source_hashes():
    """Bind the complete local Python closure plus explicit runtime data pins."""
    from train_detector_holdout_r144 import source_hashes as historical_closure
    result = dict(historical_closure(ROOT))
    pending = {"scripts/" + Path(__file__).name,
               "scripts/orientation_state_r150.py", "scripts/orientation_trace_r150.py",
               "scripts/export_orientation_mixture_r155.py", "scripts/prepare_detector_holdout_r144.py",
               "scripts/build_orientation_mixture_r155_notebook.py"}
    seen = set()
    while pending:
        rel = pending.pop()
        if rel in seen:
            continue
        path = ROOT / rel
        need(path.is_file() and not path.is_symlink(), "Missing source dependency: " + rel)
        result[rel] = sha(path)
        seen.add(rel)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                name = module.split(".")[0] + ".py"
                for candidate in (path.parent / name, ROOT / "scripts" / name, ROOT / "scripts/r139_continuation" / name):
                    if candidate.is_file() and candidate.is_relative_to(ROOT):
                        pending.add(candidate.relative_to(ROOT).as_posix())
    for rel in (PROTOCOL, QUALIFICATION, CAPSULE, HISTORICAL, "models/cassette_lower_yolo26s_pose.yaml"):
        need((ROOT / rel).is_file(), "Missing runtime data dependency: " + rel)
        result[rel] = sha(ROOT / rel)
    return dict(sorted(result.items()))


def prepare(inputs, checkpoint, work):
    """Authenticate existing source roles and render private finite F views only."""
    import cv2
    import numpy as np
    import detector_holdout_data_r144 as data
    from evaluate_pose import parse_pose_labels
    from orientation_sensitivity_r146 import render_view, transform_gold
    protocol()
    inputs, checkpoint, work = Path(inputs), Path(checkpoint), Path(work).resolve()
    need(not work.exists() and not work.is_relative_to(ROOT), "Use a fresh private work directory outside Git")
    checked(checkpoint, CHECKPOINT_SHA)
    need(checkpoint.stat().st_size == CHECKPOINT_BYTES, "R144 initializer byte count differs")
    audit = data.audit_and_split(inputs / "train-manifest.json", inputs / "previous-split.json")
    work.mkdir(parents=True)
    data.write_audit(audit, work / "inputs")
    checked(work / "inputs/audit.json", ROLE_SHA)
    recovery.write(work / "initializer/last.pt", checkpoint.read_bytes())
    fit = sorted((r for r in audit["records"] if r["role"] == "detector_fit"), key=lambda r: r["id"])
    records, view_inventory = [], {}
    for index, source in enumerate(fit):
        raw = checked(inputs / source["image_relative_path"], source["image_sha256"]).read_bytes()
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        need(bgr is not None and bgr.shape == (720, 1280, 3), "Original image geometry differs")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        typed = b"r144-decoded-rgb-v1\0" + (1280).to_bytes(4, "big") + (720).to_bytes(4, "big") + rgb.tobytes()
        need(hashlib.sha256(typed).hexdigest() == source["decoded_rgb_sha256"], "Decoded source pixels differ")
        gold = parse_pose_labels(checked(inputs / source["label_relative_path"], source["label_sha256"]).read_text(), 1280, 720, source["id"])
        variants = {}
        for angle in ANGLES:
            raster, matrix = render_view(rgb, angle)
            transformed = transform_gold(gold, matrix)
            folder = "dataset" if angle == 0 else "variants/" + ("minus20" if angle < 0 else "plus20")
            image_rel, label_rel = f"{folder}/images/train/{source['id']}.png", f"{folder}/labels/train/{source['id']}.txt"
            rows = []
            for item in transformed:
                x1, y1, x2, y2 = item["bbox_xyxy"]
                values = [0, (x1+x2)/2/CANVAS, (y1+y2)/2/CANVAS, (x2-x1)/CANVAS, (y2-y1)/CANVAS]
                for x, y, flag in item["keypoints"]:
                    values += [x/CANVAS, y/CANVAS, flag] if flag else [0, 0, 0]
                rows.append(" ".join(format(v, ".12g") for v in values))
            text = ("\n".join(rows) + ("\n" if rows else "")).encode()
            # The canonical parser enforces visible points, order and unknown masks.
            parsed = parse_pose_labels(text.decode(), CANVAS, CANVAS, source["id"])
            need(len(parsed) == source["front_count"], "Finite target inventory differs")
            ok, png = cv2.imencode(".png", cv2.cvtColor(raster, cv2.COLOR_RGB2BGR))
            need(ok, "PNG encoder failed")
            recovery.write(work / image_rel, png.tobytes())
            recovery.write(work / label_rel, text)
            variants[str(angle)] = {"image": image_rel, "label": label_rel,
                                    "image_sha256": sha(work / image_rel), "label_sha256": sha(work / label_rel),
                                    "rgb_sha256": hashlib.sha256(raster.tobytes()).hexdigest(),
                                    "matrix_original_to_canvas": matrix}
            visible = np.array([[p[2] for p in item["keypoints"]] for item in parsed], np.float32).reshape(-1, 2)
            variants[str(angle)]["visibility_sha256"] = hashlib.sha256(visible.tobytes()).hexdigest()
            variants[str(angle)]["hflipped_visibility_sha256"] = hashlib.sha256(visible[:, ::-1].copy().tobytes()).hexdigest()
            view_inventory[source["id"] + "/" + str(angle)] = variants[str(angle)]
        records.append({**source, "source_index": index, "phase": index % PHASES, "views": variants})
    # C originals remain outside every train and structural-validation loader.
    for source in audit["records"]:
        if source["role"] == "heldout":
            for kind in ("image", "label"):
                relative = source[kind + "_relative_path"]
                recovery.write(work / "heldout" / relative, checked(inputs / relative, source[kind + "_sha256"]).read_bytes())
    configuration = {"path": str(work / "dataset"), "train": "images/train", "val": "images/train",
                     "names": ["cassette_front"], "kpt_shape": [2, 3], "flip_idx": [1, 0]}
    recovery.write(work / "dataset/data.yaml", (json.dumps(configuration, indent=2) + "\n").encode())
    plan = {"schema": "orientation-mixture-r155-stage-v1", "source_files_sha256": source_hashes(),
            "protocol_sha256": sha(ROOT / PROTOCOL), "qualification_sha256": sha(ROOT / QUALIFICATION),
            "role_manifest_sha256": ROLE_SHA, "initializer_sha256": CHECKPOINT_SHA,
            "initializer_bytes": CHECKPOINT_BYTES, "recipe": recipe(), "budget": expected_budget(),
            "source_fit_ids": [r["id"] for r in records], "records": records,
            "heldout_records": [r for r in audit["records"] if r["role"] == "heldout"],
            "configuration": configuration, **schedule_plan(),
            "evaluation_reference": deepcopy(EVALUATION_REFERENCE),
            "prepared_views": len(view_inventory), "source_roles_reauthenticated": True,
            "source_image_and_label_scope": "All 143 original source pairs reauthenticated; only F113 receives generated views; no DEV or predictions",
            "native_checkpoint_is_warm_start_only": True}
    recovery.write(work / "staging.json", encoded(plan))
    verify_stage(work)
    return plan


def verify_stage(work):
    import numpy as np
    from ultralytics.data.augment import RandomPerspective
    from ultralytics.utils.instance import Instances
    protocol()
    work = Path(work).resolve()
    plan = read(work / "staging.json")
    need(plan["schema"] == "orientation-mixture-r155-stage-v1" and plan["source_files_sha256"] == source_hashes(), "Staged sources differ")
    verify_schedule_plan(plan)
    need(plan["recipe"] == recipe() and plan["budget"] == expected_budget()
         and plan["evaluation_reference"] == EVALUATION_REFERENCE
         and plan["prepared_views"] == 339, "Staged experiment differs")
    audit = read(checked(work / "inputs/audit.json", ROLE_SHA))
    checked(work / "initializer/last.pt", CHECKPOINT_SHA)
    expected_fit = sorted((r for r in audit["records"] if r["role"] == "detector_fit"), key=lambda r: r["id"])
    need(plan["source_fit_ids"] == [r["id"] for r in expected_fit]
         and plan["heldout_records"] == [r for r in audit["records"] if r["role"] == "heldout"],
         "Staged F/C roles differ from the authenticated source assignment")
    need(len(plan["records"]) == 113 and sum(r["front_count"] for r in plan["records"]) == 3131
         and sum(r["known_corners"] for r in plan["records"]) == 5676
         and sum(r["empty"] for r in plan["records"]) == 10, "F113 census differs")
    need(len(plan["heldout_records"]) == 30
         and sum(r["front_count"] for r in plan["heldout_records"]) == 910,
         "Immutable source C30 census differs from the separate evaluation reference")
    need([r["id"] for r in plan["records"]] == sorted(plan["source_fit_ids"]), "Source-only schedule order differs")
    rp = RandomPerspective(degrees=0, scale=0, translate=0, shear=0, perspective=0, size=(CANVAS, CANVAS))
    counts = {str(a): [0, 0] for a in ANGLES}
    for index, record in enumerate(plan["records"]):
        need({k: v for k, v in record.items() if k not in ("source_index", "phase", "views")} == expected_fit[index],
             "Staged source metadata differs from the authenticated F record")
        need(record["source_index"] == index and record["phase"] == index % PHASES, "Source schedule phase differs")
        need(set(record["views"]) == {str(a) for a in ANGLES}, "Finite-view inventory differs")
        for angle in ANGLES:
            view = record["views"][str(angle)]
            folder = "dataset" if angle == 0 else "variants/" + ("minus20" if angle < 0 else "plus20")
            need(view["image"] == f"{folder}/images/train/{record['id']}.png"
                 and view["label"] == f"{folder}/labels/train/{record['id']}.txt", "Finite-view path differs")
            checked(work / view["image"], view["image_sha256"])
            raw = checked(work / view["label"], view["label_sha256"]).read_text()
            rows = np.array([[float(v) for v in line.split()] for line in raw.splitlines() if line.strip()], np.float32).reshape(-1, 11)
            visible = rows[:, [7, 10]].copy()
            need(hashlib.sha256(visible.tobytes()).hexdigest() == view["visibility_sha256"]
                 and hashlib.sha256(visible[:, ::-1].copy().tobytes()).hexdigest() == view["hflipped_visibility_sha256"],
                 "Staged visibility identity differs")
            inst = Instances(rows[:, 1:5].copy(), segments=np.zeros((0, 1000, 2), np.float32),
                             keypoints=rows[:, 5:].reshape(-1, 2, 3).copy(), bbox_format="xywh", normalized=True)
            result = rp.apply_instances({"cls": np.arange(len(rows), dtype=np.float32)[:, None], "instances": inst},
                                        {"M": np.eye(3, dtype=np.float32), "size": (CANVAS, CANVAS),
                                         "orig_shape": (CANVAS, CANVAS), "scale": 1.0})
            need(np.array_equal(result["cls"].ravel(), np.arange(len(rows))), "Native identity affine discarded a staged target")
            need(np.array_equal(result["instances"].keypoints[..., 2], rows[:, 5:].reshape(-1, 2, 3)[..., 2]), "Native identity affine changed staged visibility")
            counts[str(angle)][0] += len(rows)
            counts[str(angle)][1] += int((rows[:, [7, 10]] > 0).sum())
    need(all(value == [3131, 5676] for value in counts.values()), "Finite full-resolution target retention differs")
    for folder in ("dataset", "variants/minus20", "variants/plus20"):
        for kind, suffix in (("images", ".png"), ("labels", ".txt")):
            actual = list((work / folder / kind / "train").iterdir())
            need(all(p.is_file() and not p.is_symlink() and p.suffix == suffix for p in actual)
                 and {p.stem for p in actual} == set(plan["source_fit_ids"]), "Finite dataset membership differs")
    need(read(work / "dataset/data.yaml") == plan["configuration"], "Native dataset configuration differs")
    return plan


class FiniteView:
    """Select one precomputed source view, without RNG or native cache mutation."""
    def __init__(self, work, plan, role, epoch_reader, resolution):
        self.work, self.plan, self.role = Path(work), plan, role
        self.epoch_reader, self.resolution = epoch_reader, resolution
        self.records = {r["id"]: r for r in plan["records"]}
        self.pending = []

    def __call__(self, labels):
        import cv2
        import numpy as np
        from ultralytics.utils.instance import Instances
        source_id, epoch = Path(labels["im_file"]).stem, self.epoch_reader()
        need(source_id in self.records, "Non-F source entered finite transform")
        record = self.records[source_id]
        angle = finite_angle(self.role, epoch, record["source_index"])
        view = record["views"][str(angle)]
        raw = checked(self.work / view["image"], view["image_sha256"]).read_bytes()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        need(image is not None and image.shape == (CANVAS, CANVAS, 3), "Finite canvas pixels differ")
        rgb_sha = hashlib.sha256(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
        need(rgb_sha == view["rgb_sha256"], "Finite decoded pixels differ")
        if self.resolution != CANVAS:
            image = cv2.resize(image, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR)
        raw_labels = checked(self.work / view["label"], view["label_sha256"]).read_text()
        rows = np.array([[float(v) for v in line.split()] for line in raw_labels.splitlines() if line.strip()], np.float32).reshape(-1, 11)
        result = dict(labels)
        result.update(img=image, cls=rows[:, :1].copy(), ori_shape=(CANVAS, CANVAS),
                      resized_shape=(self.resolution, self.resolution), rect_shape=(self.resolution, self.resolution),
                      ratio_pad=(self.resolution/CANVAS, self.resolution/CANVAS),
                      instances=Instances(rows[:, 1:5].copy(), segments=np.zeros((0, 1000, 2), np.float32),
                                          keypoints=rows[:, 5:].reshape(-1, 2, 3).copy(), bbox_format="xywh", normalized=True))
        self.pending.append({"source_id": source_id, "epoch": epoch, "role": self.role,
                             "source_index": record["source_index"],
                             "phase": finite_phase(epoch, record["source_index"]), "angle_clockwise": angle,
                             "view_image_sha256": view["image_sha256"], "view_label_sha256": view["label_sha256"],
                             "decoded_rgb_sha256": rgb_sha, "input_resolution": self.resolution,
                             "fronts_before_native": len(rows), "known_endpoints_before_native": int((rows[:, [7, 10]] > 0).sum())})
        return result

    def take_batch(self, ids):
        result = self.pending
        need([r["source_id"] for r in result] == list(ids), "Finite-view trace order differs")
        self.pending = []
        return result


def get_runtime(device):
    from train_detector_holdout_r144 import get_runtime as base_runtime
    result = base_runtime(device)
    if device == "0":
        import torch
        name = torch.cuda.get_device_name(0)
        need("A100" in name or name.endswith("L4"), "Select A100 or L4; no automatic GPU or batch substitution")
        result["r155_gpu_name"] = name
    return result


def run_name(role, mode):
    return role if mode == "train" else mode + "-" + role


def verify_progress(value):
    budget = expected_budget()
    epochs = len(value["epochs"])
    batches = epochs * 57
    indices = [i for i in budget["optimizer_batch_indices"] if i < batches]
    need(value["epochs"] == list(range(1, epochs + 1))
         and (value["batches"], value["images"], value["steps"]) == (batches, epochs * 113, len(indices))
         and value["optimizer_batch_indices"] == indices
         and value["model_forward_calls"] == {"train_model": batches, "ema_validation_model": 0}
         and value["training_dual_head_forwards"] == batches
         and value["both_native_head_branches_trainable"] is True
         and value["source_empty_presentations"] == epochs * 10,
         "Consumed work or validation-forward contract differs")
    need(value["criterion_boundaries"] == [criterion_boundary(epoch) for epoch in range(1, epochs + 1)],
         "Actual head-loss criterion schedule differs")


def criterion_boundary(epoch):
    o2m = max(1 - epoch / (PASSES - 1), 0) * (0.8 - 0.1) + 0.1
    return {"updates": epoch, "o2m": o2m, "o2o": max(1.0 - o2m, 0)}


def require_warm_start_architecture(description):
    """Validate branch capability; the saved inference toggle is not the training graph."""
    need(description["model"] == "PoseModel" and description["head"] == "Pose26"
         and description["scale"] == "s" and description["classes"] == 1
         and description["keypoint_shape"] == [2, 3] and description["end2end"] is True
         and description["one2one_branches_present"] is True and description["reg_max"] == 1
         and description["input_channels"] == 3 and description["strides"] == [8, 16, 32]
         and description["state_tensors"] == 879
         and type(description["inference_one2one_enabled"]) is bool,
         "Warm-start dual-branch architecture differs")


def trace_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def consumed_trace(batch):
    """Extend the unchanged historical observer with per-image final input hashes."""
    from run_training_labels_r113 import consumed_trace as original_trace, tensor_description
    result = original_trace(batch)
    ids = [Path(path).stem for path in batch["im_file"]]
    result["image_tensors_by_image"] = {
        source_id: tensor_description(batch["img"][index])
        for index, source_id in enumerate(ids)
    }
    return result


def verify_consumed_input_descriptors(row, resolution):
    ids = row["image_ids"]
    need(len(ids) == len(set(ids))
         and set(row["image_tensors_by_image"]) == set(ids)
         and set(row["labels_by_image"]) == set(ids),
         "Per-image consumed tensor inventory differs")
    for source_id in ids:
        value = row["image_tensors_by_image"][source_id]
        need(set(value) == {"dtype", "shape", "sha256"}
             and value["dtype"] == "torch.float32"
             and value["shape"] == [3, resolution, resolution]
             and trace_helper._hash_text(value["sha256"]),
             "Invalid per-image final input tensor descriptor")
    value = row["image_tensor"]
    need(set(value) == {"dtype", "shape", "sha256"}
         and value["dtype"] == "torch.float32"
         and value["shape"] == [len(ids), 3, resolution, resolution]
         and trace_helper._hash_text(value["sha256"])
         and trace_helper._hash_text(row["consumed_tensor_sha256"]),
         "Invalid complete consumed tensor descriptor")


def verify_trace(path, plan, progress):
    fit = set(plan["source_fit_ids"])
    seen, angles, batches, images = Counter(), Counter(), 0, 0
    for row in trace_rows(path):
        epoch = batches // 57 + 1
        need(row["batch_index"] == batches and row["epoch"] == epoch, "Trace order differs")
        ids = row["image_ids"]
        need(set(ids) <= fit and len(ids) == (1 if batches % 57 == 56 else 2), "Trace source membership/batch differs")
        verify_consumed_input_descriptors(row, progress["recipe"]["imgsz"])
        need(len(row["finite_views"]) == len(ids), "Missing finite-view records")
        for source_id, finite in zip(ids, row["finite_views"], strict=True):
            index = plan["source_fit_ids"].index(source_id)
            expected = finite_angle(progress["role"], epoch, index)
            need(finite["source_id"] == source_id and finite["epoch"] == epoch
                 and finite["phase"] == finite_phase(epoch, index)
                 and finite["angle_clockwise"] == expected, "Finite source schedule differs")
            view = plan["records"][index]["views"][str(expected)]
            need(finite["view_image_sha256"] == view["image_sha256"] and finite["view_label_sha256"] == view["label_sha256"], "Consumed finite view differs")
            need(finite["role"] == progress["role"] and finite["source_index"] == index
                 and finite["input_resolution"] == progress["recipe"]["imgsz"]
                 and finite["decoded_rgb_sha256"] == view["rgb_sha256"]
                 and finite["fronts_before_native"] == plan["records"][index]["front_count"]
                 and finite["known_endpoints_before_native"] == plan["records"][index]["known_corners"],
                 "Consumed finite-view census differs")
            angles[str(expected)] += 1
        verify_consumed_targets(row, plan, full_resolution=progress["recipe"]["imgsz"] == CANVAS)
        for item in row["augmentation_trace"]:
            trace_helper._validate_row(item, 0.0)
        seen.update(ids)
        images += len(ids)
        batches += 1
        if batches % 57 == 0:
            need(seen == Counter(fit), "A pass did not present every F source once")
            seen.clear()
    need(not seen and batches == progress["batches"] and images == progress["images"], "Trace coverage differs")
    need(dict(angles) == schedule_counts(progress["role"], len(progress["epochs"])),
         "Consumed finite-angle exposure differs")
    return {"batches": batches, "images": images, "angles": dict(angles)}


def verify_consumed_targets(row, plan, *, full_resolution):
    """Authenticate final target retention, including actual horizontal slot swaps."""
    records = {r["id"]: r for r in plan["records"]}
    need(set(row["target_retention"]) == set(row["image_ids"]), "Missing consumed-target census")
    for source_id, finite, augmentation in zip(row["image_ids"], row["finite_views"], row["augmentation_trace"], strict=True):
        actual = row["target_retention"][source_id]
        need(actual["fronts"] == row["labels_by_image"][source_id]["cls"]["shape"][0], "Consumed target shape differs")
        if full_resolution:
            flips = [d for d in augmentation["native_draws"] if d["owner"] == "RandomFlip" and d["direction"] == "horizontal"]
            need(len(flips) == 1, "Horizontal flip observation missing")
            key = "hflipped_visibility_sha256" if flips[0]["value"] < 0.5 else "visibility_sha256"
            view = records[source_id]["views"][str(finite["angle_clockwise"])]
            need(actual["fronts"] == finite["fronts_before_native"]
                 and actual["known_endpoints"] == finite["known_endpoints_before_native"]
                 and actual["visibility_sha256"] == view[key],
                 "Full-resolution native transforms changed a target or known/unknown slot")


def compare_batch(reference, candidate):
    for key in ("batch_index", "epoch", "image_ids"):
        need(reference[key] == candidate[key], "Paired source schedule differs: " + key)
    trace_helper.compare_rotation_trace_batches(reference["augmentation_trace"], candidate["augmentation_trace"])
    need([r["source_id"] for r in reference["finite_views"]] == [r["source_id"] for r in candidate["finite_views"]], "Finite-view source pairing differs")
    need(len(reference["finite_views"]) == len(candidate["finite_views"]) == len(reference["image_ids"]),
         "Paired finite-view counts differ")
    shared, changed = Counter(), Counter()
    shared_fields = ("view_image_sha256", "view_label_sha256", "decoded_rgb_sha256",
                     "input_resolution", "fronts_before_native", "known_endpoints_before_native")
    for source_id, old, new in zip(reference["image_ids"], reference["finite_views"], candidate["finite_views"], strict=True):
        need(old["source_id"] == new["source_id"] == source_id
             and old["source_index"] == new["source_index"], "Paired finite source identity differs")
        for role, finite in zip(ROLES, (old, new), strict=True):
            need(finite["role"] == role and finite["epoch"] == reference["epoch"]
                 and finite["phase"] == finite_phase(reference["epoch"], finite["source_index"])
                 and finite["angle_clockwise"] == finite_angle(role, reference["epoch"], finite["source_index"]),
                 "Paired six-slot schedule differs")
        a, b = old["angle_clockwise"], new["angle_clockwise"]
        if a == b:
            need(all(old[key] == new[key] for key in shared_fields), "Shared finite view differs")
            need(reference["image_tensors_by_image"][source_id] == candidate["image_tensors_by_image"][source_id],
                 "Shared-angle final image tensor differs")
            need(reference["labels_by_image"][source_id] == candidate["labels_by_image"][source_id],
                 "Shared-angle final label tensors differ")
            shared[str(a)] += 1
        else:
            changed[f"{a}->{b}"] += 1
    if sum(shared.values()) == len(reference["image_ids"]):
        need(reference["image_tensor"] == candidate["image_tensor"]
             and reference["consumed_tensor_sha256"] == candidate["consumed_tensor_sha256"],
             "Entire shared-angle batch tensor differs")
    return {"shared_angle_presentations": sum(shared.values()),
            "changed_angle_presentations": sum(changed.values()),
            "shared_angles": dict(sorted(shared.items())),
            "changed_transitions": dict(sorted(changed.items()))}


def verify_run(work, name):
    work = Path(work)
    plan = verify_stage(work)
    out = work / "runs" / name
    value = read(out / "receipt.json")
    need(value["schema"] == SCHEMA and value["source_sha256"] == source_hashes()
         and value["staging_sha256"] == sha(work / "staging.json")
         and value["role_manifest_sha256"] == ROLE_SHA, "Training result identity differs")
    need(value["recipe"] == settings_for(value["mode"], value["runtime"]["device"]), "Executed recipe differs")
    verify_progress(value)
    verify_trace(out / "consumed-batches.jsonl", plan, value)
    for relative, expected in value["artifacts"].items():
        checked(out / relative, expected)
    need(value["status"] == ("complete" if value["mode"] == "train" else "proof-complete" if value["mode"] == "proof" else "pilot-complete"), "Run did not complete its stated mode")
    need(value["C_detector_exposure"] == value["DEV_detector_exposure"] == 0, "Non-F detector exposure occurred")
    need(len(value["epochs"]) == PASSES if value["mode"] == "train" else len(value["epochs"]) in (2, 4) if value["mode"] == "proof" else len(value["epochs"]) == 1, "Completion boundary differs")
    return value


def verify_pair(work, mode="train"):
    work = Path(work)
    values = {role: verify_run(work, run_name(role, mode)) for role in ROLES}
    need(all(values[role]["role"] == role and values[role]["mode"] == mode for role in ROLES),
         "Paired arm identities or modes differ")
    need(values["reference"]["construction_state_sha256"] == values["candidate"]["construction_state_sha256"], "Warm-start tensors differ across arms")
    need(values["reference"]["runtime"] == values["candidate"]["runtime"], "Paired runtimes differ")
    count, shared, changed = 0, Counter(), Counter()
    for a, b in zip(trace_rows(work / "runs" / run_name("reference", mode) / "consumed-batches.jsonl"),
                    trace_rows(work / "runs" / run_name("candidate", mode) / "consumed-batches.jsonl"), strict=True):
        exposure = compare_batch(a, b)
        shared.update(exposure["shared_angles"])
        changed.update(exposure["changed_transitions"])
        count += 1
    need(count == values["reference"]["batches"], "Paired trace lengths differ")
    exposure = {"shared_angle_presentations": sum(shared.values()),
                "changed_angle_presentations": sum(changed.values()),
                "shared_angles": dict(sorted(shared.items())),
                "changed_transitions": dict(sorted(changed.items()))}
    need(exposure == expected_pair_exposure(len(values["reference"]["epochs"])),
         "Paired shared/changed finite-view exposure differs")
    return {"schema": "orientation-mixture-r155-pair-v1", "status": "passed", "mode": mode,
            "batches_compared": count, "same_initial_model": True, "same_source_exposure": True,
            "same_realized_nonrotation_draws": True,
            "same_shared_angle_final_image_and_label_tensors": True,
            "paired_exposure": exposure, "receipts_sha256": {
                role: sha(work / "runs" / run_name(role, mode) / "receipt.json") for role in ROLES}}


def prior_gates(work, role, mode, runtime, plan=None):
    from export_orientation_mixture_r155 import verify_reference
    work = Path(work)
    configuration = protocol()["evaluation"]["reference"]
    verify_reference(work, plan=plan, configuration=configuration)
    result = {"evaluation-reference": configuration["manifest_sha256"]}
    if mode != "cpu-pilot":
        value = verify_run(work, run_name(role, "cpu-pilot"))
        result["cpu-pilot"] = sha(work / "runs" / run_name(role, "cpu-pilot") / "receipt.json")
        need(value["mode"] == "cpu-pilot", "CPU pilot missing")
    if mode in ("proof", "train") and runtime["device"] == "0":
        value = verify_run(work, run_name(role, "gpu-pilot"))
        need(value["runtime"] == runtime, "GPU pilot runtime differs")
        result["gpu-pilot"] = sha(work / "runs" / run_name(role, "gpu-pilot") / "receipt.json")
    if mode == "train":
        for pilot in ("cpu-pilot", "gpu-pilot"):
            verify_pair(work, pilot)
        path = work / ("proof-0-" + role) / "verified.json"
        proof = read(path)
        need(proof["status"] == "passed" and proof["runtime"] == runtime
             and proof["source_sha256"] == source_hashes() and proof["staging_sha256"] == sha(work / "staging.json"), "Same-runtime continuation proof differs")
        for relative, expected in proof["evidence_sha256"].items():
            checked(work / relative, expected)
        result["exact-resume-proof"] = sha(path)
    return result


def verify_completed(folder):
    """Authenticate an R155 final archive without relaxing historical R150 gates."""
    folder = Path(folder)
    need(folder.is_dir() and not folder.is_symlink(), "Invalid R155 completed directory")
    marker = read(folder / "ready.json")
    need(marker["schema"] == "orientation-mixture-r155-completed-v1", "Completed archive schema differs")
    expected = {"receipt.json", "consumed-batches.jsonl", "fit/results.csv", "fit/weights/last.pt", "fit/args.yaml"}
    need(set(marker["files"]) == expected, "Completed archive inventory differs")
    for name, checksum in marker["files"].items():
        checked(folder / name, checksum)
    receipt = read(folder / "receipt.json")
    need(receipt["schema"] == SCHEMA and receipt["status"] == "complete"
         and receipt["role"] in ROLES and receipt["mode"] == "train"
         and receipt["epochs"] == list(range(1, PASSES + 1)),
         "Completed archive is not the R155 measured fixed35 run")
    need(receipt["source_sha256"] == marker["source_sha256"]
         and receipt["staging_sha256"] == marker["staging_sha256"]
         and receipt["role"] == marker["role"], "Completed archive binding differs")
    need(set(receipt["artifacts"]) == expected - {"receipt.json"}, "Completed receipt inventory differs")
    for name, checksum in receipt["artifacts"].items():
        need(marker["files"][name] == checksum, "Completed receipt artifact differs")
    return marker


def persist_completed(storage, out):
    """Read back a version-isolated final archive before publishing its marker."""
    storage, out = Path(storage), Path(out)
    final = storage / "completed"
    if final.exists():
        marker = verify_completed(final)
        need(marker["files"]["receipt.json"] == sha(out / "receipt.json"), "Existing completed run differs")
        return final
    temporary = storage / ("completed.tmp-" + uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    names = ("receipt.json", "consumed-batches.jsonl", "fit/results.csv", "fit/weights/last.pt", "fit/args.yaml")
    for name in names:
        recovery.write(temporary / name, (out / name).read_bytes())
        need(sha(temporary / name) == sha(out / name), "Completed artifact readback differs")
    receipt = read(out / "receipt.json")
    marker = {"schema": "orientation-mixture-r155-completed-v1", "role": receipt["role"],
              "source_sha256": receipt["source_sha256"], "staging_sha256": receipt["staging_sha256"],
              "files": {name: sha(temporary / name) for name in names}}
    recovery.write(temporary / "ready.json", encoded(marker))
    verify_completed(temporary)
    temporary.replace(final)
    return final


def restore_completed(storage, out):
    """Restore final artifacts; the caller then verifies the current source/stage."""
    folder, out = Path(storage) / "completed", Path(out)
    marker = verify_completed(folder)
    need(not out.exists(), "Existing run preserved; restore into a fresh run directory")
    out.mkdir(parents=True)
    for name in marker["files"]:
        recovery.write(out / name, (folder / name).read_bytes())
    return out


def train(work, role, mode="train", backup_dir=None, resume_from=None, *, device=None, name=None, stop_after=None):
    import torch
    from ultralytics import SETTINGS, YOLO
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.models.yolo.pose.train import PoseTrainer
    from ultralytics.utils.torch_utils import init_seeds
    from quality_focal_r61 import make_criterion
    from audit_score_assignment_r65 import state_hash
    from initialization_r104 import architecture
    from pose_checkpoint import PINNED_TRAINER_DEFAULTS
    work = Path(work).resolve()
    need(role in ROLES, "Unknown training arm")
    plan = verify_stage(work)
    device = device or ("cpu" if mode == "cpu-pilot" else "0")
    need(device in ("cpu", "0") and (mode not in ("train", "gpu-pilot") or device == "0"), "Training requires declared GPU mode")
    settings, runtime = settings_for(mode, device), get_runtime(device)
    gates = prior_gates(work, role, mode, runtime, plan=plan)
    stop_after = 1 if mode in ("cpu-pilot", "gpu-pilot") else stop_after
    need((mode == "train" and stop_after is None) or (mode == "proof" and stop_after in (2, 4)) or mode in ("cpu-pilot", "gpu-pilot"), "Unexpected mode boundary")
    name = name or run_name(role, mode)
    need(Path(name).name == name, "Unsafe run name")
    out = work / "runs" / name
    need(not out.exists(), "Existing run preserved; select a new name or exact saved boundary")
    out.mkdir(parents=True)
    storage = Path(backup_dir).resolve() if backup_dir else work / "recovery" / name
    need(not storage.is_relative_to(ROOT) and not storage.is_relative_to(out), "Recovery must remain outside source/run")
    identity = {"schema": "orientation-mixture-r155-execution-identity-v1", "mode": mode, "role": role,
                "source_sha256": source_hashes(), "staging_sha256": sha(work / "staging.json"),
                "role_manifest_sha256": ROLE_SHA, "runtime": runtime, "recipe": settings,
                "initializer_sha256": CHECKPOINT_SHA, "gates": gates}
    progress = {**identity, "schema": SCHEMA, "status": "starting", "epochs": [], "batches": 0,
                "images": 0, "steps": 0, "optimizer_batch_indices": [], "updated": False,
                "model_forward_calls": {"train_model": 0, "ema_validation_model": 0},
                "training_dual_head_forwards": 0,
                "source_empty_presentations": 0, "validation_calls_skipped": 0,
                "criterion_boundaries": [],
                "C_detector_exposure": 0, "DEV_detector_exposure": 0, "artifacts": {},
                "fresh_optimizer_and_criterion": True, "native_fp16_resume": False,
                "constructor_stride_calibration_forwards_excluded": True,
                "head_weight_schedule": {"initial_o2m": 0.8, "initial_o2o": 0.2, "final_o2m": 0.1, "final_o2o": 0.9, "horizon_passes": PASSES}}
    restored, previous = None, None
    if resume_from is not None:
        need(mode in ("proof", "train"), "Pilots start fresh")
        restored, previous, marker = recovery.load(resume_from, identity, out)
        verify_progress(previous)
        verify_trace(out / "consumed-batches.jsonl", plan, previous)
        need(restored["epoch"] < (stop_after or PASSES), "Saved state is beyond requested boundary")
        for field in ("epochs", "batches", "images", "steps", "optimizer_batch_indices", "updated",
                      "model_forward_calls", "source_empty_presentations", "validation_calls_skipped"):
            progress[field] = deepcopy(previous[field])
        progress["criterion_boundaries"] = deepcopy(previous["criterion_boundaries"])
        progress["training_dual_head_forwards"] = previous["training_dual_head_forwards"]
        progress["restored_from"] = {"epoch": marker["epoch"], "ready_sha256": sha(Path(resume_from) / "ready.json")}
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    SETTINGS.update({key: False for key in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")})
    fit_ids = set(plan["source_fit_ids"])
    empty_ids = {r["id"] for r in plan["records"] if r["empty"]}
    trace = (out / "consumed-batches.jsonl").open("a" if restored is not None else "x")
    hooks, boundaries = [], {}
    observer = finite = None
    expected = None
    if role == "candidate" and mode in ("cpu-pilot", "gpu-pilot", "train"):
        reference = work / "runs" / run_name("reference", mode)
        verify_run(work, reference.name)
        expected = (reference / "consumed-batches.jsonl").open()
        for _ in range(progress["batches"]):
            need(bool(expected.readline()), "Reference trace ended before resume boundary")
    started = time.monotonic()

    def record():
        recovery.atomic_json(out / "progress.json", progress)

    class BoundaryDone(Exception):
        pass

    class Trainer(PoseTrainer):
        _do_train = recovery.exact.native_loop(BaseTrainer)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            need(self.world_size in (0, 1) and not self.ddp and self.args.resume is False, "One fresh native trainer required")
            self.fixed_criterion, self.last_actual_step = None, -1
            for event, callback in (("on_train_start", self.started), ("on_train_epoch_start", self.epoch_start),
                                    ("on_train_batch_end", self.batch_done), ("on_train_epoch_end", self.epoch_done),
                                    ("on_model_save", self.saved), ("on_fit_epoch_end", self.fit_done)):
                self.add_callback(event, callback)

        def get_model(self, cfg=None, weights=None, verbose=True):
            need(weights is None, "No implicit pretrained transfer is permitted")
            wrapper = YOLO(str(checked(work / "initializer/last.pt", CHECKPOINT_SHA)), task="pose")
            model = wrapper.model.float().cpu()
            head = model.model[-1]
            description = architecture(model)
            require_warm_start_architecture(description)
            need(wrapper.task == "pose" and wrapper.names == {0: "cassette_front"}, "Warm-start task/classes differ")
            need(any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()), "Unfused warm-start model required")
            need(state_hash(model) == LOADED_STATE_SHA, "Loaded R144 FP32 state differs")
            progress["construction_state_sha256"] = state_hash(model)
            progress["warm_start_architecture"] = description
            progress["warm_start_model_loads"] = 1
            progress["constructor_calibration_forwards"] = 0
            progress["constructor_calibration_basis"] = "Full authenticated model load; no architecture reconstruction or stride-calibration forward"
            model.criterion = None
            return model

        def _build_train_pipeline(self):
            nonlocal observer, finite
            super()._build_train_pipeline()
            need(self.batch_size == BATCH and self.args.workers == 0 and len(self.train_loader) == 57, "Fixed loader batch/workers differ")
            for loader in (self.train_loader, self.test_loader):
                need({Path(p).stem for p in loader.dataset.im_files} == fit_ids, "Non-F loader member")
            expected_args = {**PINNED_TRAINER_DEFAULTS, **settings, "model": str(ROOT / "models/cassette_lower_yolo26s_pose.yaml"),
                             "data": str(work / "dataset/data.yaml"), "device": device, "project": str(out), "save_dir": str(out / "fit")}
            need(vars(self.args) == expected_args, "Resolved trainer arguments differ")
            finite = FiniteView(work, plan, role, lambda: self.epoch + 1, settings["imgsz"])
            self.train_loader.dataset.transforms.transforms[0].transforms.insert(0, finite)
            observer = trace_helper.install_rotation_trace(self.train_loader.dataset, 0.0, torch.initial_seed, workers=0)
            if previous is not None:
                observer._index = previous["images"]
                last_row = None
                for last_row in trace_rows(out / "consumed-batches.jsonl"):
                    pass
                need(last_row is not None, "Missing preceding observation for continuation")
                observer._last_private_after = last_row["augmentation_trace"][-1]["albumentations"][0]["after"]
            recovery.exact.prepare_loaders(self)
            if restored is not None:
                recovery.restore_native_artifacts(resume_from, out)
            init_seeds(settings["seed"], deterministic=True)

        def install_hooks(self):
            for name, model in (("train_model", self.model), ("ema_validation_model", self.ema.ema)):
                def count(module, values, name=name):
                    progress["model_forward_calls"][name] += 1
                hooks.append(model.register_forward_pre_hook(count))
            def both_training_heads(module, values, output):
                need(module.training and isinstance(output, dict) and set(output) == {"one2many", "one2one"},
                     "A training forward did not execute both native branches")
                need(all(isinstance(branch, dict) and {"boxes", "scores", "kpts", "kpts_sigma"} <= set(branch)
                         and all(isinstance(branch[key], torch.Tensor) and branch[key].dtype == torch.float32
                                 and branch[key].requires_grad for key in ("boxes", "scores", "kpts", "kpts_sigma"))
                         for branch in output.values()), "A complete FP32 trainable raw pose branch is missing")
                progress["training_dual_head_forwards"] += 1
                return None
            hooks.append(self.model.model[-1].register_forward_hook(both_training_heads))

        def started(self, trainer):
            self.fixed_criterion = make_criterion(self.model, 2)
            self.model.criterion = self.fixed_criterion
            need(self.fixed_criterion.updates == 0 and self.fixed_criterion.o2m == 0.8, "Fresh head schedule differs")
            head = self.model.model[-1]
            branches = ("cv2", "cv3", "cv4", "cv4_kpts", "cv4_sigma",
                        "one2one_cv2", "one2one_cv3", "one2one_cv4", "one2one_cv4_kpts", "one2one_cv4_sigma")
            parameters = {name: list(getattr(head, name).parameters()) if getattr(head, name, None) is not None else [] for name in branches}
            need(all(parameters[name] and all(p.requires_grad for p in parameters[name]) for name in branches),
                 "Both complete head branches must be trainable")
            progress["both_native_head_branches_trainable"] = True
            self.metrics = {}
            self.install_hooks()
            record()

        def restore_exact_boundary(self):
            if restored is None:
                return -1
            self.last_actual_step = recovery.restore(self, restored)
            boundaries[f"restored-{restored['epoch']}"] = recovery.state_digests(recovery.exact.capture(self, self.last_actual_step, committed_epoch=restored["epoch"]))
            return self.last_actual_step

        def reject_recovery(self, epoch):
            need(self.loss is None or bool(torch.isfinite(self.loss).all()), "Nonfinite loss; no automatic replay")
            need(self.fitness is None, "Unexpected validation fitness")
            return False

        def validate(self):
            progress["validation_calls_skipped"] += 1
            return {}, None

        def final_eval(self):
            need(self.epoch == PASSES - 1 and len(progress["epochs"]) == PASSES, "Final checkpoint boundary differs")
            progress["final_native_validation_skipped"] = True

        def epoch_start(self, trainer):
            self.seen, self.epoch_batches = Counter(), 0
            need(self.model.criterion is self.fixed_criterion, "QFL2 criterion changed")
            need(self.fixed_criterion.updates == self.epoch, "Criterion epoch cursor differs")

        def preprocess_batch(self, batch):
            result = super().preprocess_batch(batch)
            self.ids = [Path(p).stem for p in result["im_file"]]
            need(set(self.ids) <= fit_ids, "Non-F model input")
            row = {"batch_index": progress["batches"], "epoch": self.epoch + 1, "image_ids": self.ids,
                   **consumed_trace(result), "augmentation_trace": observer.take_batch(self.ids),
                   "finite_views": finite.take_batch(self.ids)}
            verify_consumed_input_descriptors(row, settings["imgsz"])
            row["target_retention"] = {}
            for index, source_id in enumerate(self.ids):
                visible = result["keypoints"][result["batch_idx"] == index, :, 2].detach().cpu().contiguous()
                row["target_retention"][source_id] = {"fronts": len(visible), "known_endpoints": int((visible > 0).sum()),
                    "visibility_sha256": hashlib.sha256(visible.numpy().tobytes()).hexdigest()}
            verify_consumed_targets(row, plan, full_resolution=settings["imgsz"] == CANVAS)
            if expected is not None:
                line = expected.readline()
                need(bool(line), "Reference trace ended early")
                compare_batch(json.loads(line), row)
            trace.write(encoded(row).decode())
            trace.flush()
            return result

        def optimizer_step(self):
            need(bool(torch.isfinite(self.loss).all()), "Nonfinite training loss")
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            need(gradients and all(bool(torch.isfinite(g).all()) for g in gradients), "Missing/nonfinite gradients")
            selected = next((p for group in self.optimizer.param_groups if group["lr"] > 0 for p in group["params"]
                             if p.grad is not None and bool(torch.count_nonzero(p.grad))), None)
            need(selected is not None, "No gradient at a positive learning rate")
            before = selected.detach().clone()
            super().optimizer_step()
            need(bool(torch.isfinite(selected).all()), "Nonfinite updated parameter")
            progress["updated"] |= bool(torch.any(before != selected.detach()))
            self.last_actual_step = progress["batches"]
            progress["optimizer_batch_indices"].append(self.last_actual_step)
            progress["steps"] += 1

        def batch_done(self, trainer):
            need(bool(torch.isfinite(self.loss).all()), "Nonfinite batch loss")
            self.seen.update(self.ids)
            self.epoch_batches += 1
            progress["batches"] += 1
            progress["images"] += len(self.ids)
            progress["source_empty_presentations"] += sum(i in empty_ids for i in self.ids)

        def epoch_done(self, trainer):
            need(self.epoch_batches == 57 and self.seen == Counter(fit_ids), "F source exposure differs")
            self.metrics = {}

        def save_model(self):
            need(all(bool(torch.isfinite(v).all()) for model in (self.model, self.ema.ema) for v in model.state_dict().values()), "Nonfinite model/EMA")
            for hook in hooks:
                hook.remove()
            hooks.clear()
            try:
                return super().save_model()
            finally:
                self.install_hooks()

        def saved(self, trainer):
            need(self.last.is_file() and self.epoch + 1 == len(progress["epochs"]) + 1, "Native save order differs")
            progress["epochs"].append(self.epoch + 1)
            boundary = {key: getattr(self.fixed_criterion, key) for key in ("updates", "o2m", "o2o")}
            need(boundary == criterion_boundary(self.epoch + 1), "Executed head-loss weights differ")
            progress["criterion_boundaries"].append(boundary)
            verify_progress(progress)
            record()

        def fit_done(self, trainer):
            epoch = self.epoch + 1
            trace.flush()
            state = recovery.exact.capture(self, self.last_actual_step, committed_epoch=epoch)
            boundaries[f"boundary-{epoch}"] = recovery.state_digests(state)
            folder, marker = recovery.publish(storage, out, identity, state, progress, retain=None if mode == "proof" else 2)
            progress["last_recovery_checkpoint"] = {"directory": str(folder), "ready_sha256": sha(folder / "ready.json"), "epoch": epoch}
            record()
            if stop_after == epoch:
                raise BoundaryDone()

    try:
        trainer = Trainer(overrides={**settings, "model": str(ROOT / "models/cassette_lower_yolo26s_pose.yaml"),
                                    "data": str(work / "dataset/data.yaml"), "device": device, "workers": 0,
                                    "plots": False, "verbose": False, "project": str(out), "name": "fit", "exist_ok": False})
        trainer.train()
        need(mode == "train" and len(progress["epochs"]) == PASSES, "Unexpected training completion")
        progress["status"] = "complete"
    except BoundaryDone:
        need(stop_after == len(progress["epochs"]), "Software gate boundary differs")
        progress["status"] = "proof-complete" if mode == "proof" else "pilot-complete"
    except BaseException as error:
        progress["status"] = "failed-preserved"
        progress["failure"] = {"type": type(error).__name__, "message": str(error)}
        record()
        raise
    finally:
        trace.close()
        if expected is not None:
            expected.close()
        if observer is not None:
            observer.close()
        for hook in hooks:
            hook.remove()
    progress["wall_seconds"] = time.monotonic() - started
    verify_progress(progress)
    progress["exposure"] = verify_trace(out / "consumed-batches.jsonl", plan, progress)
    need(progress["updated"], "No optimizer update was observed")
    with (out / "fit/results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    need([int(row["epoch"]) for row in rows] == progress["epochs"]
         and not any(key.startswith(("val/", "metrics/")) for key in rows[0]), "CSV coverage/validation columns differ")
    progress["artifacts"] = {name: sha(out / name) for name in ("fit/weights/last.pt", "fit/results.csv", "fit/args.yaml", "consumed-batches.jsonl")}
    progress["fixed_output"] = {"epoch": len(progress["epochs"]), "path": "fit/weights/last.pt", "kind": "native-half-EMA",
                                "selection": "fixed-final-pass" if mode == "train" else "software-gate-only"}
    progress["boundary_state_components_sha256"] = boundaries
    record()
    recovery.write(out / "receipt.json", encoded(progress))
    if mode == "train":
        persist_completed(storage, out)
    return progress


def resume_proof(work, role, device="0", backup_dir=None):
    work = Path(work).resolve()
    proof = work / f"proof-{device}-{role}"
    need(not proof.exists(), "Existing proof preserved")
    proof.mkdir()
    storage = Path(backup_dir) if backup_dir else proof / "recovery"
    names = {part: f"proof-{device}-{role}-{part}" for part in ("baseline", "fork1", "fork3")}
    command = [sys.executable, str(Path(__file__)), "proof-run", "--work", str(work), "--role", role, "--device", device]
    subprocess.run([*command, "--name", names["baseline"], "--stop-after", "4", "--backup-dir", str(storage / "baseline")], check=True)
    baseline = verify_run(work, names["baseline"])
    evidence = {f"runs/{names['baseline']}/receipt.json": sha(work / "runs" / names["baseline"] / "receipt.json")}
    for boundary, stop in ((1, 2), (3, 4)):
        choices = list((storage / "baseline").glob(f"epoch-{boundary:04d}-*"))
        need(len(choices) == 1, "Proof saved-boundary inventory differs")
        name = names[f"fork{boundary}"]
        subprocess.run([*command, "--name", name, "--stop-after", str(stop), "--resume-from", str(choices[0]),
                        "--backup-dir", str(storage / f"fork{boundary}")], check=True)
        fork = verify_run(work, name)
        before, after = baseline["boundary_state_components_sha256"], fork["boundary_state_components_sha256"]
        need(before[f"boundary-{boundary}"] == after[f"restored-{boundary}"]
             and before[f"boundary-{stop}"] == after[f"boundary-{stop}"], "Independent-process exact state differs")
        base_rows = (work / "runs" / names["baseline"] / "consumed-batches.jsonl").read_bytes().splitlines()
        fork_rows = (work / "runs" / name / "consumed-batches.jsonl").read_bytes().splitlines()
        need(fork_rows == base_rows[:stop*57], "Independent-process consumed inputs/draws differ")
        evidence[f"runs/{name}/receipt.json"] = sha(work / "runs" / name / "receipt.json")
    result = {"schema": "orientation-mixture-r155-resume-proof-v1", "status": "passed", "role": role,
              "runtime": baseline["runtime"], "source_sha256": source_hashes(), "staging_sha256": sha(work / "staging.json"),
              "boundaries": [[1, 2], [3, 4]], "same_FP32_components": True, "same_consumed_inputs_and_draws": True,
              "evidence_sha256": evidence}
    recovery.write(proof / "verified.json", encoded(result))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "verify-stage", "budget", "cpu-pilot", "gpu-pilot", "proof-run", "resume-proof", "train", "verify-run", "verify-pair"))
    p.add_argument("--work", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--role", choices=ROLES, default="reference")
    p.add_argument("--mode", default="train")
    p.add_argument("--device", choices=("cpu", "0"))
    p.add_argument("--backup-dir", type=Path)
    p.add_argument("--resume-from", type=Path)
    p.add_argument("--name")
    p.add_argument("--stop-after", type=int)
    a = p.parse_args()
    if a.command == "budget":
        result = {"recipe": recipe(), "budget": expected_budget(),
                  "angle_occurrences": {role: schedule_counts(role) for role in ROLES},
                  "paired_exposure": expected_pair_exposure()}
    else:
        need(a.work is not None, "A private work directory is required")
        if a.command == "prepare":
            need(a.inputs is not None and a.checkpoint is not None, "Prepared inputs and R144 checkpoint required")
            result = prepare(a.inputs, a.checkpoint, a.work)
        elif a.command == "verify-stage":
            result = verify_stage(a.work)
        elif a.command == "verify-run":
            result = verify_run(a.work, a.name or run_name(a.role, a.mode))
        elif a.command == "verify-pair":
            result = verify_pair(a.work, a.mode)
        elif a.command == "resume-proof":
            result = resume_proof(a.work, a.role, a.device or "0", a.backup_dir)
        else:
            result = train(a.work, a.role, "proof" if a.command == "proof-run" else a.command,
                           a.backup_dir, a.resume_from, device=a.device, name=a.name, stop_after=a.stop_after)
    print(json.dumps(result if a.command == "budget" else {"command": a.command, "status": result.get("status", "passed"), "schema": result.get("schema")}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

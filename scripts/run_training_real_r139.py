#!/usr/bin/env python3
"""R139 fixed-slot real-photo comparison and full-pass native coverage pilots.

Historical R113/R127 modules remain unchanged. This runner owns its changed-data
contract and reuses their initialization, criterion, source checks and scoring.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import FunctionType

sys.dont_write_bytecode = True
import run_training_labels_r113 as frozen
import run_training_rotation_r127 as rotation
import real_front_data_r139 as data
from real_front_slots_r139 import FixedSlotSampling, compare_slot_trace_batches, slot_records, validate_state

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = data.EXPERIMENT
PROFILE = data.PROFILE
PREFIX = data.PREFIX
ROLES = ("reference", "candidate")
MODES = ("cpu-pilot", "gpu-pilot", "train")
BANK_ID = "frame_0127"
INITIALIZERS = deepcopy(frozen.INITIALIZERS)
need, sha, checked = frozen.need, frozen.sha, frozen.checked
encoded, save, read = frozen.encoded, frozen.save, frozen.read


def recipe(role="reference"):
    return data.recipe(role)


def execution_recipe(mode, role="reference"):
    need(mode in MODES and role in ROLES, "Unknown execution role or mode")
    return {**recipe(role), **({"imgsz": 320, "batch": 4} if mode == "cpu-pilot" else {})}


def run_name(role, mode="train"):
    return role if mode == "train" else mode + "-" + role


def budget_for(mode, role="reference"):
    budget = data.budget()
    if mode != "train":
        budget.update(epochs=1, batches=budget["batches_per_epoch"], images=142)
        budget["optimizer_batch_indices"] = [i for i in budget["optimizer_batch_indices"] if i < budget["batches"]]
        budget["steps"] = len(budget["optimizer_batch_indices"])
    return budget


def get_runtime(device):
    # This exact verifier authenticates the native and augmentation sources;
    # Torch/CUDA identities are recorded rather than claimed historical.
    return rotation.get_runtime(device)


def source_check(root, revision, script_sha):
    need(frozen.PROFILE == "r113", "Historical module was reconfigured")
    checked(root / "scripts/run_training_labels_r113.py", rotation.FROZEN_DRIVER_SHA)
    return data.source_check(root, revision, script_sha)


class TargetObserver:
    """Observe actual native keep masks and point-slot permutations; never edit targets."""

    def __init__(self):
        import numpy as np
        from ultralytics.data.augment import RandomPerspective, RandomFlip
        self.np, self.affine, self.flip = np, RandomPerspective, RandomFlip
        self.originals = (RandomPerspective.apply_keypoints, RandomPerspective.box_candidates,
                          RandomPerspective.apply_instances, RandomFlip.apply_instances)
        self.active, self.pending, self.closed = None, [], False
        original_points, original_candidates, original_affine, original_flip = self.originals
        owner = self

        def points(instance, keypoints, matrix, size):
            need(owner.active is not None, "Keypoint observation outside affine transform")
            before = keypoints[..., 2].copy()
            result = original_points(instance, keypoints, matrix, size)
            after = result[..., 2].copy()
            need(not np.any((before == 0) & (after > 0)), "Affine invented a known corner")
            owner.active.update(source_visibility=before, affine_visibility=after)
            return result

        def candidates(*args, **kwargs):
            need(owner.active is not None, "Keep-mask observation outside affine transform")
            result = original_candidates(*args, **kwargs)
            owner.active["keep"] = result.copy()
            return result

        def affine(instance, labels, params=None):
            need(owner.active is None, "Reentrant target observation")
            source_visibility = labels["instances"].keypoints[..., 2].copy()
            owner.active = {"source_visibility": source_visibility,
                            "affine_visibility": source_visibility.copy(),
                            "keep": np.ones(len(source_visibility), dtype=bool)}
            identity = Path(labels["im_file"]).stem
            try:
                result = original_affine(instance, labels, params)
                active = owner.active
                before, after, keep = active["source_visibility"], active["affine_visibility"], active["keep"]
                need(keep.shape == (len(before),) and after.shape == before.shape and
                     np.array_equal(result["instances"].keypoints[..., 2], after[keep]),
                     "Native retained target rows or visibility differ")
                owner.pending.append({
                    "image_id": identity, "source_rows": len(before),
                    "retained_source_rows_zero_based": np.flatnonzero(keep).tolist(),
                    "dropped_source_rows_zero_based": np.flatnonzero(~keep).tolist(),
                    "source_visibility": before.tolist(),
                    "affine_visibility_all_source_rows": after.tolist(),
                    "affine_matrix": params["M"].tolist(), "scale": float(params["scale"]),
                    "output_size": list(params["size"]), "flip_slot_order": [0, 1], "flip_events": []})
                return result
            finally:
                owner.active = None

        def flip(instance, labels, params=None):
            identity = Path(labels["im_file"]).stem
            need(owner.pending and owner.pending[-1]["image_id"] == identity,
                 "Flip target has no observed affine source")
            before = labels["instances"].keypoints[..., 2].copy()
            result = original_flip(instance, labels, params)
            row = owner.pending[-1]
            order = params.get("flip_idx") if params["flip"] else None
            expected = before[:, order] if order is not None else before
            need(np.array_equal(result["instances"].keypoints[..., 2], expected),
                 "Flip changed point availability outside its slot permutation")
            if order is not None:
                row["flip_slot_order"] = [row["flip_slot_order"][i] for i in order]
            row["flip_events"].append({"direction": params["direction"], "applied": bool(params["flip"]),
                                       "slot_order": list(order) if order is not None else [0, 1]})
            return result

        RandomPerspective.apply_keypoints = points
        RandomPerspective.box_candidates = staticmethod(candidates)
        RandomPerspective.apply_instances = affine
        RandomFlip.apply_instances = flip

    def take_batch(self, batch):
        np = self.np
        ids = [Path(path).stem for path in batch["im_file"]]
        need([r["image_id"] for r in self.pending] == ids, "Target trace/consumed order differs")
        rows, self.pending = self.pending, []
        for index, row in enumerate(rows):
            select = batch["batch_idx"] == index
            values = {key: batch[key][select].detach().cpu().numpy().copy()
                      for key in ("cls", "bboxes", "keypoints")}
            retained = row["retained_source_rows_zero_based"]
            expected = np.asarray(row["affine_visibility_all_source_rows"], dtype=np.float32).reshape(-1, 2)
            expected = expected[retained][:, row["flip_slot_order"]]
            need(len(values["cls"]) == len(retained) and
                 np.array_equal(values["keypoints"][..., 2], expected),
                 "Final transformed rows or corner-slot map differ")
            need(all(np.isfinite(v).all() for v in values.values()) and
                 ((values["bboxes"][:, 2:] > 0).all() if retained else True),
                 "Invalid transformed target")
            boxes = values["bboxes"]
            if retained:
                xyxy = np.concatenate((boxes[:, :2] - boxes[:, 2:] / 2,
                                       boxes[:, :2] + boxes[:, 2:] / 2), axis=1)
                need(bool((xyxy >= -1e-6).all() and (xyxy <= 1 + 1e-6).all()),
                     "Transformed box leaves the native image")
                known = values["keypoints"][..., 2] > 0
                known_xy = values["keypoints"][..., :2][known]
                need(bool((known_xy >= -1e-6).all() and (known_xy <= 1 + 1e-6).all()),
                     "Native known point leaves the image")
            row["final_visibility"] = values["keypoints"][..., 2].tolist()
            row["final_targets"] = {key: value.tolist() for key, value in values.items()} if row["image_id"] == BANK_ID else None
            row["final_tensor_sha256"] = {key: frozen.digest(value.tobytes()) for key, value in values.items()}
        return rows

    def close(self):
        if self.closed:
            return
        points, candidates, affine, flip = self.originals
        self.affine.apply_keypoints = points
        self.affine.box_candidates = staticmethod(candidates)
        self.affine.apply_instances = affine
        self.flip.apply_instances = flip
        self.closed = True


def trace_rows(folder):
    with (folder / "consumed-batches.jsonl").open() as stream:
        for line in stream:
            yield json.loads(line)


def earlier_modes(mode):
    return ("cpu-pilot",) if mode == "gpu-pilot" else ("cpu-pilot", "gpu-pilot") if mode == "train" else ()


def verify_run(root, work, plan, role, mode="train", current=None):
    import numpy as np
    folder = work / run_name(role, mode)
    result = read(folder / "receipt.json")
    budget = budget_for(mode, role)
    need(result["schema"] == "real-data-r139-training-receipt-v1" and
         result["experiment"] == EXPERIMENT and result["profile"] == PROFILE and
         result["role"] == role and result["mode"] == mode and result["source"] == plan["source"] and
         result["staging_sha256"] == sha(work / "staging.json") and result["updated"] and
         result["status"] == ("complete" if mode == "train" else "pilot-complete"), "Run identity differs")
    need(result["recipe"] == execution_recipe(mode, role) and result["initializer_source"] == INITIALIZERS[role] and
         result["initial_state_sha256"] == result["construction_state_sha256"], "Initial state or recipe differs")
    need(result["epochs"] == list(range(1, budget["epochs"] + 1)) and
         all(result[k] == budget[k] for k in ("batches", "images", "steps", "optimizer_batch_indices")),
         "Actual native budget differs")
    need(result["model_forward_calls"]["train_model"] == budget["batches"], "Unexpected training forwards")
    if current is not None:
        need(result["runtime"] == current, "Runtime changed")
    need(set(result["gates"]) == set(earlier_modes(mode)), "Required earlier gate receipts differ")
    for earlier in earlier_modes(mode):
        need(set(result["gates"][earlier]) == set(ROLES), "Earlier gate arm inventory differs")
        for prior_role, checksum in result["gates"][earlier].items():
            prior = read(checked(work / run_name(prior_role, earlier) / "receipt.json", checksum))
            need(prior["source"] == plan["source"] and prior["staging_sha256"] == result["staging_sha256"] and
                 prior["role"] == prior_role and prior["mode"] == earlier and prior["status"] == "pilot-complete",
                 "Earlier gate identity differs")
            if mode == "train" and earlier == "gpu-pilot":
                need(prior["runtime"] == result["runtime"], "Measured runtime differs from GPU pilot")
    source_visibility = {}
    for entry in plan["roles"][role]:
        if entry["split"] == "train":
            raw = checked(work / "datasets" / role / entry["label"], entry["label_sha256"]).read_text()
            rows = data.parse_pose_labels(raw, 1280, 720, entry["id"])
            source_visibility[entry["id"]] = [[point[2] for point in row["keypoints"]] for row in rows]
    checked(folder / "consumed-batches.jsonl", result["consumed_batches_sha256"])
    validate_state(result["slot_sampling"], plan["slot_schedule"], role, complete_passes=budget["epochs"])
    seen, total, bank, last_private, batches = Counter(), 0, 0, None, 0
    for index, row in enumerate(trace_rows(folder)):
        epoch = index // budget["batches_per_epoch"] + 1
        start = (index % budget["batches_per_epoch"]) * 4
        slots = slot_records(plan["slot_schedule"], role, epoch, start, min(4, 142-start))
        ids = row["image_ids"]
        need(row["batch_index"] == index and row["epoch"] == epoch and
             row["slot_trace"] == slots and ids == [slot["actual_image_id"] for slot in slots], "Trace slot order differs")
        need(set(row["labels_by_image"]) == set(row["images_by_image"]) == set(ids) and
             len(row["augmentation_trace"]) == len(row["target_trace"]) == len(ids), "Trace membership differs")
        for offset, (observation, target) in enumerate(zip(row["augmentation_trace"], row["target_trace"])):
            rotation_trace = __import__("rotation_trace_r127")
            rotation_trace._validate_row(observation, 0)
            need(observation["image_id"] == target["image_id"] == ids[offset] and
                 observation["image_index"] == total + offset, "Consumed observation identity differs")
            event, = observation["albumentations"]
            need(event["process_initial_seed"] == execution_recipe(mode, role)["seed"] and
                 (last_private is None or event["before"] == last_private), "Private RNG sequence differs")
            last_private = event["after"]
            retained, dropped = target["retained_source_rows_zero_based"], target["dropped_source_rows_zero_based"]
            need(target["source_visibility"] == source_visibility[ids[offset]],
                 "Observed source visibility differs from authenticated TXT row order")
            need(sorted(retained + dropped) == list(range(target["source_rows"])) and not set(retained) & set(dropped),
                 "Source-to-retained accounting differs")
            need(len(target["final_visibility"]) == row["labels_by_image"][ids[offset]]["cls"]["shape"][0] == len(retained),
                 "Retained target count differs")
            need(len(target["source_visibility"]) == len(target["affine_visibility_all_source_rows"]) == target["source_rows"] and
                 target["flip_slot_order"] in ([0, 1], [1, 0]) and
                 all(target["final_tensor_sha256"][key] == row["labels_by_image"][ids[offset]][key]["sha256"]
                     for key in ("cls", "bboxes", "keypoints")), "Final target tensor binding differs")
            for before, after in zip(target["source_visibility"], target["affine_visibility_all_source_rows"]):
                need(all(a == 0 or b > 0 for b, a in zip(before, after)), "Unknown corner became known")
            expected = [[target["affine_visibility_all_source_rows"][i][j] for j in target["flip_slot_order"]] for i in retained]
            need(expected == target["final_visibility"], "Final slot visibility differs")
            if ids[offset] == BANK_ID:
                bank += 1
                need(target["source_rows"] == 43 and target["final_targets"] is not None,
                     "New bank target coverage missing")
                for key, tail in (("cls", [1]), ("bboxes", [4]), ("keypoints", [2, 3])):
                    descriptor = row["labels_by_image"][BANK_ID][key]
                    need(descriptor["dtype"] == "torch.float32" and descriptor["shape"] == [len(retained)] + tail,
                         "Bank target dtype/shape differs from fixed native tensors")
                    value = np.asarray(target["final_targets"][key], dtype=np.dtype(descriptor["dtype"].removeprefix("torch.")))
                    if not retained:
                        value = value.reshape(descriptor["shape"])
                    need(list(value.shape) == descriptor["shape"] and np.isfinite(value).all() and
                         frozen.digest(value.tobytes()) == descriptor["sha256"] == target["final_tensor_sha256"][key],
                         "Numeric bank targets differ from their consumed tensor hash")
                    if key == "keypoints":
                        need(value[..., 2].tolist() == target["final_visibility"], "Numeric bank visibility differs")
        seen.update(ids)
        total += len(ids)
        batches += 1
    need(total == result["images"] and batches == result["batches"] and
         bank == (budget["epochs"] if role == "candidate" else 0), "Presentation coverage differs")
    need(result["slot_sampling"]["per_image"] == dict(sorted({identity: seen[identity]
         for identity in plan["slot_schedule"]["union_image_ids"]}.items())), "Stored sampler exposure differs from trace")
    need(result["target_coverage"]["bank_presentations"] == bank and
         result["target_coverage"]["all_new_source_rows_observed"] == (role == "candidate"), "Bank coverage receipt differs")
    for split in ("train", "val"):
        loader = result["actual_loader"][split]
        need(loader["counts"] == plan["counts"][role][split] and loader["exact_image_and_label_bytes"],
             "Native cache inventory differs")
    for path, checksum in result["artifacts"].items():
        checked(folder / path, checksum)
    return result


def verify_pair(root, work, plan, current=None, mode="train"):
    results = {role: verify_run(root, work, plan, role, mode, current) for role in ROLES}
    need(results["reference"]["runtime"] == results["candidate"]["runtime"] and
         results["reference"]["initial_state_sha256"] == results["candidate"]["initial_state_sha256"] and
         results["reference"]["gates"] == results["candidate"]["gates"], "Paired initialization/runtime/gates differ")
    control = trace_rows(work / run_name("reference", mode))
    candidate = trace_rows(work / run_name("candidate", mode))
    compared = 0
    for old, new in zip(control, candidate, strict=True):
        compare_slot_trace_batches(old, new, plan["slot_schedule"])
        compared += 1
    need(compared == results["reference"]["batches"], "Paired trace length differs")
    return results


def gate_hashes(root, work, plan, mode, current):
    gates = {}
    for earlier in earlier_modes(mode):
        verify_pair(root, work, plan, current=current if mode == "train" and earlier == "gpu-pilot" else None, mode=earlier)
        gates[earlier] = {role: sha(work / run_name(role, earlier) / "receipt.json") for role in ROLES}
    return gates


class EpochBackup:
    """Persist native saved epochs and immutable trace chunks; never restore optimization."""

    def __init__(self, base, work, plan, role, mode):
        self.folder = base.resolve() / PREFIX / plan["source"] / work.name / run_name(role, mode)
        need(not self.folder.is_relative_to(work) and not self.folder.is_relative_to(ROOT),
             "Backup must be outside the source and execution work directories")
        need(not self.folder.exists(), "Existing epoch backup preserved; choose a fresh work/backup destination")
        self.folder.mkdir(parents=True)
        self.work, self.role, self.mode, self.source = work, role, mode, plan["source"]
        self.offset, self.chunks, self.previous = 0, [], None
        self.fixed = {}
        for name in ("source-contract.json", "staging.json"):
            source = work / name
            shutil.copyfile(source, self.folder / name)
            self.fixed[name] = {"bytes": source.stat().st_size, "sha256": sha(source)}
            checked(self.folder / name, self.fixed[name]["sha256"])

    @staticmethod
    def atomic_bytes(path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        need(sha(temporary) == frozen.digest(content), "Backup temporary bytes differ")
        temporary.replace(path)

    def saved_epoch(self, out, progress, trace, slot_state):
        epoch = progress["epochs"][-1]
        need(epoch == len(self.chunks) + 1, "Backup epoch sequence differs")
        trace.flush()
        trace_path = out / "consumed-batches.jsonl"
        end = trace_path.stat().st_size
        with trace_path.open("rb") as incoming:
            incoming.seek(self.offset)
            raw = incoming.read(end - self.offset)
        rows = [json.loads(line) for line in raw.splitlines()]
        need(len(rows) == 36 and [row["batch_index"] for row in rows] == list(range((epoch-1)*36, epoch*36)) and
             all(row["epoch"] == epoch for row in rows), "Flushed backup chunk is not one complete native pass")
        chunk_name = f"traces/epoch-{epoch:04d}.jsonl"
        need(not (self.folder / chunk_name).exists(), "Existing immutable epoch trace chunk preserved")
        self.atomic_bytes(self.folder / chunk_name, raw)
        chunk = {"epoch": epoch, "file": chunk_name, "bytes": len(raw), "sha256": frozen.digest(raw),
                 "source_byte_start": self.offset, "source_byte_end": end}
        name = f"epoch-{epoch:04d}"
        temporary, destination = self.folder / (name + ".tmp"), self.folder / name
        need(not temporary.exists() and not destination.exists(), "Existing epoch generation preserved")
        temporary.mkdir()
        artifacts = {}
        for source_name, target_name in (("fit/weights/last.pt", "native-epoch-last.pt"),
                                         ("fit/results.csv", "results.csv"), ("fit/args.yaml", "args.yaml")):
            source = out / source_name
            checksum = sha(source)
            shutil.copyfile(source, temporary / target_name)
            checked(temporary / target_name, checksum)
            artifacts[target_name] = {"bytes": source.stat().st_size, "sha256": checksum}
        receipt = {"schema": "r139-saved-native-epoch-v1", "source": self.source,
                   "role": self.role, "mode": self.mode, "epoch": epoch,
                   "status": "native-validation-and-save-complete", "run_complete": False,
                   "partial_optimizer_resume_supported": False, "training_receipt_so_far": deepcopy(progress),
                   "slot_sampling": slot_state, "trace_chunk": chunk}
        self.atomic_bytes(temporary / "epoch-receipt.json", encoded(receipt))
        artifacts["epoch-receipt.json"] = {"bytes": (temporary / "epoch-receipt.json").stat().st_size,
                                           "sha256": sha(temporary / "epoch-receipt.json")}
        manifest = {"schema": "r139-epoch-backup-generation-v1", "source": self.source,
                    "role": self.role, "mode": self.mode, "epoch": epoch, "files": artifacts,
                    "fixed_files": self.fixed, "trace_chunk": chunk}
        self.atomic_bytes(temporary / "manifest.json", encoded(manifest))
        temporary.replace(destination)
        latest = {"schema": "r139-latest-epoch-backup-v1", "source": self.source,
                  "role": self.role, "mode": self.mode, "epoch": epoch, "generation": name,
                  "generation_manifest_sha256": sha(destination / "manifest.json"),
                  "trace_chunks": self.chunks + [chunk], "fixed_files": self.fixed,
                  "checkpoint_phase": "native epoch save before any final checkpoint stripping",
                  "partial_optimizer_resume_supported": False, "automatic_restore_supported": False}
        self.atomic_bytes(self.folder / "latest.json", encoded(latest))
        need(read(self.folder / "latest.json") == latest, "Committed backup index differs")
        save(out / "backup-latest.json", {"directory": str(self.folder), **latest})
        previous = self.previous
        self.offset, self.chunks, self.previous = end, latest["trace_chunks"], destination
        if previous is not None:
            need(previous.parent == self.folder and previous.name == f"epoch-{epoch-1:04d}" and
                 not previous.is_symlink(), "Unexpected previous backup generation")
            shutil.rmtree(previous)


def train(root, work, archive, role, mode="train", backup_dir=None):
    import torch
    from ultralytics.models.yolo.pose import PoseTrainer
    from ultralytics.utils import SETTINGS
    from ultralytics.utils.torch_utils import init_seeds
    from quality_focal_r61 import make_criterion
    from initialization_r104 import build_initialized_model, TARGET_YAML
    from rotation_trace_r127 import install_rotation_trace
    plan = data.verify_stage(root, work, archive)
    device = "cpu" if mode == "cpu-pilot" else "0"
    current, settings, budget = get_runtime(device), execution_recipe(mode, role), budget_for(mode, role)
    gates = gate_hashes(root, work, plan, mode, current)
    if role == "candidate":
        verify_run(root, work, plan, "reference", mode, current)
    folder, out = work / "datasets" / role, work / run_name(role, mode)
    if (out / "receipt.json").exists():
        verify_run(root, work, plan, role, mode, current)
        print("Reusing verified completed", out.name, flush=True)
        return
    need(not out.exists(), "Incomplete run preserved; select an explicitly fresh work directory: " + str(out))
    out.mkdir(parents=True)
    checkpoint = checked(work / "initializer" / INITIALIZERS[role]["file"], INITIALIZERS[role]["sha256"])
    sampling = FixedSlotSampling(plan["slot_schedule"], role, batch_size=4)
    progress = {"schema": "real-data-r139-training-receipt-v1", "experiment": EXPERIMENT, "profile": PROFILE,
                "role": role, "mode": mode, "source": plan["source"], "staging_sha256": sha(work / "staging.json"),
                "runtime": current, "recipe": settings, "initializer_source": INITIALIZERS[role], "focal_beta": 2,
                "gates": gates, "status": "starting", "epochs": [], "batches": 0, "images": 0, "steps": 0,
                "optimizer_batch_indices": [], "updated": False, "artifacts": {},
                "model_forward_calls": {"train_model": 0, "ema_validation_model": 0},
                "target_coverage": {"bank_presentations": 0, "all_new_source_rows_observed": False,
                                    "source_rows_per_bank_presentation": 43, "empty_presentations": 0}}
    backup = EpochBackup(backup_dir, work, plan, role, mode) if backup_dir is not None else None
    progress["backup"] = {"enabled": backup is not None, "directory": str(backup.folder) if backup else None,
                          "partial_optimizer_resume_supported": False, "automatic_restore_supported": False}
    observation, targets, hooks = None, None, []
    expected = (work / run_name("reference", mode) / "consumed-batches.jsonl").open() if role == "candidate" else None
    started_at = time.monotonic()

    def record():
        save(out / "progress.json", progress)

    class PilotDone(Exception):
        pass

    class Trainer(PoseTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            need(self.world_size in (0, 1) and not self.ddp, "One-device execution required")
            self.fixed_criterion = None
            for event, callback in (("on_train_start", self.started), ("on_train_epoch_start", self.epoch_start),
                                    ("on_train_batch_end", self.batch_done), ("on_train_epoch_end", self.epoch_done),
                                    ("on_model_save", self.saved), ("on_fit_epoch_end", self.fit_done)):
                self.add_callback(event, callback)

        def get_model(self, cfg=None, weights=None, verbose=True):
            need(weights is None and Path(str(cfg)).resolve() == (root / TARGET_YAML).resolve(),
                 "Implicit native initialization is forbidden")
            model, receipt = build_initialized_model(root, checkpoint, "reference", seed=settings["seed"], verbose=False)
            progress["initialization"] = receipt
            progress["construction_state_sha256"] = frozen.state_digest(model)
            return model

        def _build_train_pipeline(self):
            nonlocal observation, targets
            super()._build_train_pipeline()
            need(self.batch_size == 4 and self.args.workers == 0, "Fixed batch/workers changed")
            progress["actual_loader"] = {split: frozen.cohort.verify_loader(folder, plan, role, split, loader.dataset)
                                         for split, loader in (("train", self.train_loader), ("val", self.test_loader))}
            self.train_loader = sampling.install(self.train_loader)
            need(len(self.train_loader) == budget["batches_per_epoch"], "Native fixed-slot loader length differs")
            expected_args = {**frozen.PINNED_TRAINER_DEFAULTS, **settings, "model": str(root / TARGET_YAML),
                             "data": str(folder / "data.yaml"), "device": device, "project": str(out), "save_dir": str(out / "fit")}
            actual = dict(vars(self.args))
            need(actual == expected_args, "Resolved native settings differ: " + str({k: [actual.get(k), expected_args.get(k)]
                 for k in actual.keys() | expected_args.keys() if actual.get(k) != expected_args.get(k)}))
            progress["settings"] = actual
            observation = install_rotation_trace(self.train_loader.dataset, expected_degrees=0,
                                                  get_process_initial_seed=torch.initial_seed, workers=0)
            targets = TargetObserver()
            progress["augmentation_observer"] = observation.provenance()
            init_seeds(settings["seed"], deterministic=True)
            record()

        def started(self, trainer):
            progress["initial_state_sha256"] = frozen.state_digest(self.model)
            need(progress["initial_state_sha256"] == progress["construction_state_sha256"], "Setup changed initial tensors")
            self.install_count_hooks()
            record()

        def install_count_hooks(self):
            def counter(name):
                def count(module, args):
                    progress["model_forward_calls"][name] += 1
                return count
            hooks.extend((self.model.register_forward_pre_hook(counter("train_model")),
                          self.ema.ema.register_forward_pre_hook(counter("ema_validation_model"))))

        def save_model(self):
            # Native checkpoint serialization deep-copies EMA. Our observational
            # closures must never be copied into the saved inference model.
            for hook in hooks:
                hook.remove()
            hooks.clear()
            try:
                return super().save_model()
            finally:
                self.install_count_hooks()

        def epoch_start(self, trainer):
            sampling.start_epoch(self.epoch + 1)
            self.nb = 0
            if self.fixed_criterion is None:
                need(self.model is not self.ema.ema, "EMA must remain free of the training criterion")
                self.fixed_criterion = make_criterion(self.model, 2)
                self.model.criterion = self.fixed_criterion
            need(self.model.criterion is self.fixed_criterion, "QFL criterion changed")

        def preprocess_batch(self, batch):
            result = super().preprocess_batch(batch)
            self.ids = [Path(path).stem for path in result["im_file"]]
            row = {"batch_index": progress["batches"], "epoch": self.epoch + 1, "image_ids": self.ids,
                   **frozen.consumed_trace(result),
                   "images_by_image": {identity: frozen.tensor_description(result["img"][i]) for i, identity in enumerate(self.ids)},
                   "slot_trace": sampling.record_batch(self.ids, self.epoch + 1),
                   "augmentation_trace": observation.take_batch(self.ids), "target_trace": targets.take_batch(result)}
            if expected is not None:
                line = expected.readline()
                need(bool(line), "Candidate exceeded completed reference trace")
                compare_slot_trace_batches(json.loads(line), row, plan["slot_schedule"])
            for item in row["target_trace"]:
                progress["target_coverage"]["empty_presentations"] += item["source_rows"] == 0
                if item["image_id"] == BANK_ID:
                    need(item["source_rows"] == 43, "New source row count changed")
                    progress["target_coverage"]["bank_presentations"] += 1
                    progress["target_coverage"]["all_new_source_rows_observed"] = True
            trace.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            trace.flush()
            return result

        def optimizer_step(self):
            need(bool(torch.isfinite(self.loss).all()), "Nonfinite loss")
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            need(gradients and all(bool(torch.isfinite(g).all()) for g in gradients), "Nonfinite/missing gradients")
            selected = next((p for group in self.optimizer.param_groups if group["lr"] > 0 for p in group["params"]
                             if p.grad is not None and bool(torch.count_nonzero(p.grad))), None)
            need(selected is not None, "No nonzero gradient at positive learning rate")
            before = selected.detach().clone()
            super().optimizer_step()
            need(bool(torch.isfinite(selected).all()), "Nonfinite updated parameter")
            progress["updated"] |= bool(torch.any(before != selected.detach()))
            progress["steps"] += 1
            progress["optimizer_batch_indices"].append(progress["batches"])

        def batch_done(self, trainer):
            need(bool(torch.isfinite(self.loss).all()), "Nonfinite batch loss")
            self.nb += 1
            progress["batches"] += 1
            progress["images"] += len(self.ids)

        def epoch_done(self, trainer):
            need(self.nb == budget["batches_per_epoch"], "Virtual-pass batch count differs")
            sampling.finish_epoch(self.epoch + 1)

        def saved(self, trainer):
            need(self.last.is_file() and self.epoch + 1 == len(progress["epochs"]) + 1, "Saved epoch sequence differs")
            progress["epochs"].append(self.epoch + 1)
            record()
            if backup is not None:
                backup.saved_epoch(out, progress, trace, sampling.state())

        def fit_done(self, trainer):
            if mode != "train":
                need(progress["epochs"] == [1] and progress["updated"], "Pilot did not complete save/validation/update")
                raise PilotDone()

    SETTINGS.update({k: False for k in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")})
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    trace = (out / "consumed-batches.jsonl").open("x")
    try:
        trainer = Trainer(overrides={**settings, "model": str(root / TARGET_YAML), "data": str(folder / "data.yaml"),
            "device": device, "workers": 0, "plots": False, "verbose": False, "project": str(out), "name": "fit", "exist_ok": False})
        trainer.train()
        need(mode == "train", "Pilot failed to stop after its full native pass")
        progress["status"] = "complete"
    except PilotDone:
        progress["status"] = "pilot-complete"
    except BaseException as error:
        progress["status"], progress["error"] = "failed", str(error)
        record()
        raise
    finally:
        trace.close()
        for hook in hooks:
            hook.remove()
        if targets is not None:
            targets.close()
        if observation is not None:
            observation.close()
        if expected is not None:
            expected.close()
    need(all(progress[k] == budget[k] for k in ("batches", "images", "steps", "optimizer_batch_indices")),
         "Completed native budget differs")
    progress["slot_sampling"] = sampling.state()
    progress["elapsed_seconds"] = time.monotonic() - started_at
    progress["consumed_batches_sha256"] = sha(out / "consumed-batches.jsonl")
    progress["peak_cuda_memory_allocated_bytes"] = torch.cuda.max_memory_allocated() if device == "0" else None
    progress["artifacts"] = {path: sha(out / path) for path in ("fit/weights/last.pt", "fit/results.csv", "fit/args.yaml")}
    with (out / "fit/results.csv").open() as stream:
        need([int(row["epoch"]) for row in csv.DictReader(stream)] == list(range(1, budget["epochs"] + 1)), "Saved CSV epoch coverage differs")
    record()
    save(out / "receipt.json", progress)
    verify_run(root, work, plan, role, mode, current)
    if backup is not None:
        backup.atomic_bytes(backup.folder / "completed-run-receipt.json", (out / "receipt.json").read_bytes())
        latest = read(backup.folder / "latest.json")
        generation = read(backup.folder / latest["generation"] / "manifest.json")
        backup.atomic_bytes(backup.folder / "completion.json", encoded({
            "schema": "r139-epoch-backup-completion-v1", "source": plan["source"], "role": role, "mode": mode,
            "completed_run_receipt_sha256": sha(out / "receipt.json"),
            "latest_index_sha256": sha(backup.folder / "latest.json"),
            "saved_epoch_checkpoint_sha256": generation["files"]["native-epoch-last.pt"]["sha256"],
            "posttrain_checkpoint_sha256": progress["artifacts"]["fit/weights/last.pt"],
            "partial_optimizer_resume_supported": False, "automatic_restore_supported": False}))
    print(role, mode, "verified:", progress["batches"], "batches,", progress["steps"], "updates", flush=True)


def evaluation_api():
    namespace = vars(frozen).copy()
    for name in ("references_and_sources", "read_refs", "score_outputs", "evaluate", "verify_evaluation", "package_return", "verify_package"):
        original = getattr(frozen, name)
        rebound = FunctionType(original.__code__, namespace, name, original.__defaults__)
        rebound.__kwdefaults__ = original.__kwdefaults__
        namespace[name] = rebound
    original_scorer = namespace["score_outputs"]
    namespace.update(ROOT=ROOT, PROFILE=PROFILE, EXPERIMENT=EXPERIMENT, PREFIX=PREFIX,
                     verify_stage=data.verify_stage, verify_pair=verify_pair, get_runtime=get_runtime,
                     protocol=data.protocol, recipe=recipe, reference_specs=rotation.reference_specs,
                     score_outputs=lambda root, native, anchors: rotation.score_outputs(root, native, anchors, _native=original_scorer))
    return namespace


def run_pair(root, work, archive, *, mode, backup_dir=None):
    plan = data.verify_stage(root, work, archive)
    for role in ROLES:
        command = [sys.executable, "-B", str(Path(__file__).resolve()), mode, "--root", str(root),
                   "--work", str(work), "--archive", str(archive), "--role", role]
        if backup_dir is not None:
            command.extend(("--backup-dir", str(backup_dir)))
        with (work / (run_name(role, mode) + ".log")).open("a") as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                need(process.wait() == 0, run_name(role, mode) + " failed; incomplete work is preserved")
    verify_pair(root, work, plan, mode=mode)
    if mode == "gpu-pilot":
        timing = {role: read(work / run_name(role, mode) / "receipt.json")["elapsed_seconds"] for role in ROLES}
        estimate = {"schema": "r139-pilot-runtime-extrapolation-v1", "observed_complete_pass_seconds": timing,
                    "planned_virtual_passes_per_arm": 200, "planned_updates_per_arm": 463,
                    "rough_seconds_per_arm": {role: value * 200 for role, value in timing.items()},
                    "rough_pair_hours": sum(timing.values()) * 200 / 3600,
                    "limitation": "First-pass timing includes setup/cache, validation and any enabled epoch backup; a rough planning extrapolation, not a runtime guarantee."}
        save(work / "runtime-estimate.json", estimate)
        print(json.dumps(estimate, indent=2), flush=True)


def package(root, work, archive, output):
    """Return measured evidence when complete, and honest diagnostics at any stage."""
    from zipfile import ZIP_DEFLATED, ZipFile
    output.mkdir(parents=True, exist_ok=True)
    validation = {"staging": False, "paired_modes": [], "evaluation": False, "errors": []}
    try:
        plan = data.verify_stage(root, work, archive)
        validation["staging"] = True
        for mode in MODES:
            if all((work / run_name(role, mode) / "receipt.json").exists() for role in ROLES):
                verify_pair(root, work, plan, mode=mode)
                validation["paired_modes"].append(mode)
        if (work / "evaluation/summary.json").exists():
            evaluation_api()["verify_evaluation"](root, work, archive)
            validation["evaluation"] = True
    except Exception as error:
        validation["errors"].append(type(error).__name__ + ": " + str(error))
    selected = {}
    for name in ("staging.json", "runtime-estimate.json", "source-contract.json"):
        if (work / name).is_file():
            selected[name] = work / name
    for mode in MODES:
        for role in ROLES:
            name = run_name(role, mode)
            for relative in ("receipt.json", "progress.json", "backup-latest.json", "consumed-batches.jsonl", "fit/args.yaml", "fit/results.csv"):
                if (work / name / relative).is_file():
                    selected[name + "/" + relative] = work / name / relative
            if (work / (name + ".log")).is_file():
                selected["logs/" + name + ".log"] = work / (name + ".log")
    for folder in ("inputs", "evaluation"):
        if (work / folder).is_dir():
            for path in sorted((work / folder).rglob("*")):
                if path.is_file() and not path.is_symlink():
                    selected[path.relative_to(work).as_posix()] = path
    for relative in data.local_source_files(root):
        selected["source/" + relative] = root / relative
    for relative in (data.PROTOCOL_PATH, data.BANK_PATH):
        selected["source/" + relative] = root / relative
    for role in ROLES:
        folder = work / "datasets" / role
        if (folder / "data.yaml").is_file():
            selected[f"datasets/{role}/data.yaml"] = folder / "data.yaml"
        for path in sorted((folder / "labels").rglob("*.txt")):
            need(not path.is_symlink(), "Dataset label symlink cannot enter the return")
            selected[path.relative_to(work).as_posix()] = path
    from initialization_r104 import TARGET_YAML, TARGET_YAML_SHA
    selected["source/" + TARGET_YAML] = checked(root / TARGET_YAML, TARGET_YAML_SHA)
    selected["source/data/manifest.json"] = root / "data/manifest.json"
    for name, directory, manifest_sha in data.reference_specs():
        manifest_path = checked(root / directory / "manifest.json", manifest_sha)
        selected["source/" + directory + "/manifest.json"] = manifest_path
        for entry in read(manifest_path)["files"].values():
            path = directory + "/" + entry["path"]
            selected["source/" + path] = checked(root / path, entry["sha256"])
    scope = {"schema": "r139-delivery-scope-v1", "experiment": EXPERIMENT, "validation": validation,
             "recognition_result": validation["evaluation"],
             "partial_optimizer_resume_supported": False,
             "note": "Pilot receipts establish native coverage only. Incomplete work is diagnostic evidence, not a trained comparison."}
    diagnostics = output / (PREFIX + "-diagnostics.zip")
    temporary = diagnostics.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        bundle.writestr("delivery-scope.json", encoded(scope))
        for name, path in sorted(selected.items()):
            bundle.write(path, name)
    temporary.replace(diagnostics)
    delivery = {**scope, "diagnostics_zip": diagnostics.name, "diagnostics_sha256": sha(diagnostics),
                "full_bundle_zip": None, "full_bundle_sha256": None}
    if validation["evaluation"] and validation["paired_modes"] == list(MODES):
        files = {name + (".gz" if name.endswith(".jsonl") else ""):
                 gzip.compress(path.read_bytes(), mtime=0) if name.endswith(".jsonl") else path.read_bytes()
                 for name, path in selected.items()}
        files["delivery-scope.json"] = encoded(scope)
        files["README.txt"] = ("R139 fixed-slot real-data comparison. Both arms are fresh zero-added-rotation runs.\n"
            "The candidate substitutes the reviewed frame_0127 in one of142 slots per pass.\n"
            "Read the source-bound protocol, paired traces, actual update counts and evaluation.\n"
            "This reused development collection does not establish independent-video generalization.\n"
            "JSONL trace members are individually gzip-compressed. Pilot weights are omitted; final models are complete.\n"
            "Partial optimizer resume is unsupported; retain all evidence and restart an incomplete arm fresh.\n").encode()
        evaluation_api()["package_return"](output, files,
            {role: work / role / "fit/weights/last.pt" for role in ROLES})
        complete = output / (PREFIX + "-upload.zip")
        delivery.update(full_bundle_zip=complete.name, full_bundle_sha256=sha(complete))
    save(output / "delivery.json", delivery)
    print(json.dumps(delivery, indent=2), flush=True)
    return delivery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("source-check", "download", "prepare", "verify", "cpu-pilot", "gpu-pilot", "train", "run-pair", "verify-pair", "evaluate", "verify-evaluation", "package"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--inputs-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--source-revision")
    parser.add_argument("--script-sha256")
    parser.add_argument("--role", choices=ROLES, default="candidate")
    parser.add_argument("--mode", choices=MODES, default="cpu-pilot")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "source-check":
        print(json.dumps(source_check(root, args.source_revision, args.script_sha256), indent=2))
        return
    if args.command == "download":
        need(args.archive is not None and args.inputs_dir is not None, "--archive and --inputs-dir are required")
        data.obtain_inputs(root, args.inputs_dir.resolve(), args.archive.resolve())
        return
    need(args.work is not None and args.archive is not None, "--work and --archive are required")
    work, archive = args.work.resolve(), args.archive.resolve()
    if args.command == "prepare":
        need(args.inputs_dir is not None, "--inputs-dir is required")
        data.prepare(root, work, archive, args.inputs_dir.resolve())
    elif args.command == "verify":
        data.verify_stage(root, work, archive)
    elif args.command in MODES:
        train(root, work, archive, args.role, args.command,
              backup_dir=args.backup_dir.resolve() if args.backup_dir else None)
    elif args.command == "run-pair":
        run_pair(root, work, archive, mode=args.mode,
                 backup_dir=args.backup_dir.resolve() if args.backup_dir else None)
    elif args.command == "verify-pair":
        verify_pair(root, work, data.verify_stage(root, work, archive), mode=args.mode)
    elif args.command == "evaluate":
        evaluation_api()["evaluate"](root, work, archive)
    elif args.command == "verify-evaluation":
        evaluation_api()["verify_evaluation"](root, work, archive)
    else:
        package(root, work, archive, args.output_dir.resolve() if args.output_dir else work / "delivery")


if __name__ == "__main__":
    main()

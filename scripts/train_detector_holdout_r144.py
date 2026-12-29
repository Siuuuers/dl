#!/usr/bin/env python3
"""One source-pinned generic detector trained only on the prospective R144 F113.

The ordinary native loader presents every F photograph once per pass. Calibration
and DEV never enter a training or structural-validation loader. Native validation
and final best-checkpoint validation are explicitly disabled. The fixed final
epoch's native EMA export is separate from authenticated FP32 recovery state.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import detector_holdout_data_r144 as data
import detector_holdout_state_r144 as recovery
from initialization_r104 import INIT_NAMES, INIT_SHA, TARGET_YAML, TARGET_YAML_SHA

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "detector-holdout-r144-training-v1"
NATIVE_STAGING_SHA = "501bfff9171b4a4fcce34fdc274b8a0388e82841034a2bdf2650cb0cf753da19"
ROLE_AUDIT_SHA = "6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385"
PROTOCOL = "docs/thesis/evidence/detector-holdout-r144/protocol.json"
MODES = ("cpu-pilot", "gpu-pilot", "proof", "train")
INITIALIZERS = {"candidate": {"file": INIT_NAMES["candidate"], "sha256": INIT_SHA["candidate"]}}
NATIVE_EXTRA = {
    "engine/trainer.py": "7016131a47b61a8b9b9ea51ef5a9e59b0fb896a328eed4901c89ac7a83169655",
    "models/yolo/detect/train.py": "584e9c89f73f4c4ff68e2870c9e0778d254d808c421746c7ad66163b143b36d6",
    "models/yolo/pose/train.py": "5a5a0fe8f913209266e60ce9620e31c1faa39734493dad593cf4ed6b8af655d2",
    "models/yolo/detect/val.py": "811a23927aab993fcc70e57ac189fdff5b373b27ddf3dd4301990e75f7b52f6d",
    "models/yolo/pose/val.py": "a23ede43337bdcf9d2478609f043d3822cbbde7b4b2a951e658067d5dfc32713",
    "data/utils.py": "9109755bc14f8629038351303346e20c35a98fb35d18114fa043c7e7a4a0e237",
    "data/build.py": "16f13c60db87c051aec086eae82263dc7227207a8c2326c0365f013471c2609f",
    "data/base.py": "4c8827598a093257a1e3218db2028f591dcd1d5ce68c63f8cdbf5741096b5f96",
    "data/dataset.py": "a962f2535b9e322e211ac3df75907f77e649999df4375a834458a4548584ce5f",
    "utils/torch_utils.py": "274357cc6841205d1eb5a6016ff81bfd2ec961c53d1f689380bd0222ec3b1c33",
}
HELPER_PINS = {
    "scripts/r139_continuation/r139_exact_state.py": "9b8772762ee81652115b23e9eb8d1b375add106ca40ac706462d0cea3a7adecb",
    "scripts/r139_continuation/resume_augmentation_seed_r124.py": "71a03c1936c30ffea6bed59ce2cfb3312156da3b650de005c08da283becc064d",
}
RECIPE_DATA_PINS = {
    "docs/thesis/evidence/training-recovery-return-r125/rotation-ablation-design.json":
        "60efb89f5e2a1e0589235324e8a4940a5c4423fdc2959f2b08eb4cf5d61a8704",
    "docs/thesis/evidence/training-seed-r121/protocol.json":
        "74281923e8f8f8ef2e64fa62c2c15594e7dcbdaf94fd9e30015d181833cd08eb",
}
need, encoded, sha = recovery.need, recovery.encoded, recovery.sha


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(path, expected):
    path = Path(path)
    need(path.is_file() and sha(path) == expected, "File identity differs: " + str(path))
    return path


def fresh_json(path, value):
    recovery.write(path, encoded(value))


def recipe():
    from run_training_rotation_r127 import recipe as fixed_recipe
    value = fixed_recipe("candidate")
    need(value["epochs"] == 200 and value["seed"] == 47 and value["batch"] == 4
         and value["nbs"] == 64 and value["degrees"] == 0 and value["val"] is True,
         "Prior fixed recipe differs")
    value["val"] = False
    return value


def settings_for(mode, device):
    need(mode in MODES and device in ("cpu", "0"), "Unsupported mode/device")
    value = recipe()
    if device == "cpu":
        value["imgsz"] = 320
    return value


def expected_budget(settings=None):
    from run_initialization_r104 import expected_budget as fixed_budget
    result = fixed_budget(113, settings or recipe())
    need((result["epochs"], result["images"], result["batches"], result["steps"])
         == (200, 22600, 5800, 373), "Prospective F113 budget differs")
    return result


def source_hashes(root=ROOT):
    root = Path(root)
    pending = {Path(__file__).name, "detector_holdout_data_r144.py", "detector_holdout_state_r144.py"}
    found = {}
    while pending:
        name = pending.pop()
        if name in found:
            continue
        path = root / "scripts" / name
        found[name] = sha(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([item.name for item in node.names] if isinstance(node, ast.Import) else
                       [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                candidate = module.split(".")[0] + ".py"
                if (root / "scripts" / candidate).is_file():
                    pending.add(candidate)
    result = {"scripts/" + name: value for name, value in sorted(found.items())}
    for relative, expected in {**HELPER_PINS, **RECIPE_DATA_PINS}.items():
        checked(root / relative, expected)
        result[relative] = expected
    need((root / PROTOCOL).is_file(), "The prospective R144 protocol is required before staging")
    result[PROTOCOL] = sha(root / PROTOCOL)
    return result


def native_sources():
    from initialization_r104 import verify_native_sources as initialization_sources
    from quality_focal_r61 import verify_native_sources as loss_sources
    package = Path(importlib.util.find_spec("ultralytics").origin).parent
    for relative, expected in NATIVE_EXTRA.items():
        checked(package / relative, expected)
    return {**initialization_sources(), **loss_sources(), **NATIVE_EXTRA}


def get_runtime(device):
    from run_training_rotation_r127 import get_runtime as pinned_runtime
    import polars as pl
    result = pinned_runtime(device)
    result["native_r144_sources_sha256"] = native_sources()
    # Native save_model reads results.csv through Polars; fail before training if absent.
    need(importlib.metadata.version("polars") == pl.__version__ == "1.38.1", "Pinned Polars 1.38.1 required")
    need(pl.read_csv(b"epoch,train/example\n1,1.25\n", infer_schema_length=None).to_dict(as_series=False)
         == {"epoch": [1], "train/example": [1.25]}, "Native checkpoint CSV-reader preflight failed")
    result["packages"]["polars"] = "1.38.1"
    result["native_csv_reader_preflight_passed"] = True
    return result


def config(work):
    return {"path": str((Path(work) / "dataset").resolve()), "train": "images/train",
            "val": "images/train", "names": ["cassette_front"],
            "kpt_shape": [2, 3], "flip_idx": [1, 0]}


def prepare(root, work, input_manifest, previous_split, generic_checkpoint, native_staging,
            target_yaml=None):
    root, work = Path(root).resolve(), Path(work).resolve()
    need(not work.exists() and not work.is_relative_to(root), "Use a fresh external work directory")
    input_manifest = Path(input_manifest).resolve()
    audit = data.audit_and_split(input_manifest, previous_split)
    native = read(checked(native_staging, NATIVE_STAGING_SHA))
    dev = [{"id": row["id"], "image_sha256": row["image_sha256"]}
           for row in native["roles"]["candidate"] if row["split"] == "val"]
    need(len(dev) == 20 and len({row["id"] for row in dev}) == 20, "DEV metadata inventory differs")
    dev_ids, dev_hashes = {row["id"] for row in dev}, {row["image_sha256"] for row in dev}
    need(not dev_ids.intersection(row["id"] for row in audit["records"])
         and not dev_hashes.intersection(row["image_sha256"] for row in audit["records"]),
         "TRAIN source identity overlaps DEV")
    generic = INITIALIZERS["candidate"]
    checked(generic_checkpoint, generic["sha256"])
    target_yaml = Path(target_yaml or root / TARGET_YAML)
    checked(target_yaml, TARGET_YAML_SHA)
    work.mkdir(parents=True)
    data.write_audit(audit, work / "inputs")
    for name, path in (("train-manifest.json", input_manifest), ("previous-split.json", previous_split),
                       ("native-staging.json", native_staging)):
        recovery.write(work / "inputs" / name, Path(path).read_bytes())
    records = []
    for row in audit["records"]:
        folder = "dataset" if row["role"] == "detector_fit" else "heldout"
        image_rel = f"{folder}/images/" + ("train/" if folder == "dataset" else "") + row["image_file"]
        label_rel = f"{folder}/labels/" + ("train/" if folder == "dataset" else "") + row["label_file"]
        for relative, source, expected in ((image_rel, row["image_relative_path"], row["image_sha256"]),
                                           (label_rel, row["label_relative_path"], row["label_sha256"])):
            source = checked(input_manifest.parent / source, expected)
            recovery.write(work / relative, source.read_bytes())
        records.append({**row, "staged_image": image_rel, "staged_label": label_rel})
    recovery.write(work / "initializer" / generic["file"], Path(generic_checkpoint).read_bytes())
    recovery.write(work / "architecture" / TARGET_YAML, target_yaml.read_bytes())
    fresh_json(work / "dataset/data.yaml", config(work))
    plan = {"schema": "detector-holdout-r144-staging-v1", "records": records,
            "split": audit["split"], "role_counts": audit["role_counts"],
            "source_files_sha256": source_hashes(root), "recipe": recipe(),
            "budget": expected_budget(), "initializer": generic,
            "architecture_sha256": TARGET_YAML_SHA, "dev_metadata_only": sorted(dev, key=lambda r: r["id"]),
            "native_staging_sha256": NATIVE_STAGING_SHA,
            "inputs_sha256": {path.name: sha(path) for path in sorted((work / "inputs").iterdir())},
            "validation": {"actual_forwards": 0, "structural_loader": "same F113 as training",
                           "checkpoint_selection": "fixed epoch200 EMA", "DEV_bytes_staged": False}}
    fresh_json(work / "staging.json", plan)
    verify_stage(root, work)
    return plan


def verify_stage(root, work):
    root, work = Path(root).resolve(), Path(work).resolve()
    plan = read(work / "staging.json")
    need(plan["schema"] == "detector-holdout-r144-staging-v1"
         and plan["source_files_sha256"] == source_hashes(root)
         and plan["recipe"] == recipe() and plan["budget"] == expected_budget(), "Staging source/recipe differs")
    for name, expected in plan["inputs_sha256"].items():
        checked(work / "inputs" / name, expected)
    audit = read(checked(work / "inputs/audit.json", ROLE_AUDIT_SHA))
    need(plan["split"] == audit["split"] and plan["role_counts"] == audit["role_counts"],
         "Staging role assignment differs from the immutable source-only audit")
    expected_records = []
    for row in audit["records"]:
        folder, middle = ("dataset", "train/") if row["role"] == "detector_fit" else ("heldout", "")
        expected_records.append({**row, "staged_image": f"{folder}/images/{middle}" + row["image_file"],
                                 "staged_label": f"{folder}/labels/{middle}" + row["label_file"]})
    need(plan["records"] == expected_records, "Staging records/paths differ from the immutable role audit")
    need(read(work / "inputs/split.json") == plan["split"], "Role split differs")
    need(len(plan["split"]["detector_fit"]) == 113 and len(plan["split"]["heldout"]) == 30,
         "Prospective role size differs")
    native = read(checked(work / "inputs/native-staging.json", NATIVE_STAGING_SHA))
    dev = sorted([{"id": r["id"], "image_sha256": r["image_sha256"]}
                  for r in native["roles"]["candidate"] if r["split"] == "val"], key=lambda r: r["id"])
    need(dev == plan["dev_metadata_only"] and len(dev) == 20, "DEV exclusion metadata differs")
    checked(work / "initializer" / plan["initializer"]["file"], INITIALIZERS["candidate"]["sha256"])
    checked(work / "architecture" / TARGET_YAML, TARGET_YAML_SHA)
    need(read(work / "dataset/data.yaml") == config(work), "Structural F-only data configuration differs")
    for row in plan["records"]:
        need(row["role"] in ("detector_fit", "heldout"), "Unknown image role")
        checked(work / row["staged_image"], row["image_sha256"])
        checked(work / row["staged_label"], row["label_sha256"])
    fit = [row for row in plan["records"] if row["role"] == "detector_fit"]
    held = [row for row in plan["records"] if row["role"] == "heldout"]
    need(sorted(r["id"] for r in fit) == plan["split"]["detector_fit"]
         and sorted(r["id"] for r in held) == plan["split"]["heldout"], "Record roles differ")
    for key in ("id", "image_sha256", "decoded_rgb_sha256"):
        need(not {r[key] for r in fit}.intersection(r[key] for r in held), "Cross-role identity overlap")
    for key in ("id", "image_sha256"):
        need(not {r[key] for r in plan["records"]}.intersection(r[key] for r in dev), "DEV overlap")
    need(len(fit) == 113 and sum(r["empty"] for r in fit) == 10
         and sum(r["front_count"] for r in fit) == 3131, "F source supervision inventory differs")
    for sub, field in (("images", "staged_image"), ("labels", "staged_label")):
        actual = {p.relative_to(work).as_posix() for p in (work / "dataset" / sub).rglob("*")
                  if p.is_file() and p.suffix in ((".png", ".jpg", ".jpeg") if sub == "images" else (".txt",))}
        need(actual == {r[field] for r in fit}, "Extra/missing trainer source file")
    return plan


def verify_loader(work, plan, loader):
    import numpy as np
    from ultralytics.data.utils import img2label_paths
    rows = {str((Path(work) / r["staged_image"]).resolve()): r for r in plan["records"]
            if r["role"] == "detector_fit"}
    dataset, seen = loader.dataset, set()
    need(len(dataset) == len(dataset.im_files) == len(dataset.labels) == 113
         and loader.num_workers == 0 and not loader.drop_last, "Actual F loader inventory differs")
    for image, label, cached in zip(dataset.im_files, img2label_paths(dataset.im_files), dataset.labels, strict=True):
        key = str(Path(image).resolve())
        need(key in rows and key not in seen, "Loader exposes a non-F or repeated image")
        row = rows[key]
        need(Path(label).resolve() == (Path(work) / row["staged_label"]).resolve(), "Loader label path differs")
        checked(image, row["image_sha256"])
        raw = checked(label, row["label_sha256"]).read_text()
        expected = np.asarray([[float(v) for v in line.split()] for line in raw.splitlines() if line.strip()],
                              dtype=np.float32).reshape(-1, 11)
        actual = np.concatenate((cached["cls"], cached["bboxes"], cached["keypoints"].reshape(-1, 6)), axis=1)
        need(cached.get("normalized") is True and cached.get("bbox_format") == "xywh"
             and expected.shape == actual.shape and np.allclose(expected, actual, rtol=0, atol=1e-7),
             "Cached labels differ from authenticated TXT")
        seen.add(key)
    need(seen == set(rows), "F loader membership differs")
    return {"photographs": 113, "empty_photographs": 10, "fronts": 3131, "C_photographs": 0,
            "DEV_photographs": 0, "exact_image_and_label_bytes": True,
            "cached_coordinate_atol": 1e-7, "batches": len(loader),
            "images_sha256": {r["id"]: r["image_sha256"] for r in sorted(rows.values(), key=lambda r: r["id"])}}


def verify_progress(progress, budget, *, epoch=None):
    epoch = len(progress["epochs"]) if epoch is None else epoch
    batches = epoch * 29
    indices = [i for i in budget["optimizer_batch_indices"] if i < batches]
    need(progress["epochs"] == list(range(1, epoch + 1))
         and (progress["batches"], progress["images"], progress["steps"]) == (batches, epoch * 113, len(indices))
         and progress["optimizer_batch_indices"] == indices
         and progress["model_forward_calls"] == {"train_model": batches, "ema_validation_model": 0}
         and progress["source_empty_presentations"] == epoch * 10, "Committed budget/exposure differs")


def verify_trace(path, plan, progress):
    fit = Counter(plan["split"]["detector_fit"])
    batches, images, seen = 0, 0, Counter()
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            need(row["batch_index"] == batches and row["epoch"] == batches // 29 + 1,
                 "Consumed trace cursor differs")
            need(set(row["image_ids"]) <= set(fit) and len(row["image_ids"]) in (1, 4),
                 "Consumed trace contains non-F images")
            seen.update(row["image_ids"])
            batches += 1
            images += len(row["image_ids"])
            if batches % 29 == 0:
                need(seen == fit, "Ordinary once-per-F-image pass differs")
                seen.clear()
    need(not seen and (batches, images) == (progress["batches"], progress["images"]),
         "Incomplete consumed trace")


def run_receipt(work, name):
    return Path(work) / "runs" / name / "receipt.json"


def prior_gates(root, work, mode, runtime):
    result = {}
    if mode != "cpu-pilot":
        p = run_receipt(work, "cpu-pilot")
        value = verify_run(root, work, "cpu-pilot")
        need(value["status"] == "pilot-complete" and value["mode"] == "cpu-pilot", "CPU full-pass gate missing")
        result["cpu-pilot"] = sha(p)
    if mode in ("proof", "train") and runtime["device"] == "0":
        p = run_receipt(work, "gpu-pilot")
        value = verify_run(root, work, "gpu-pilot")
        need(value["status"] == "pilot-complete" and value["runtime"] == runtime, "GPU full-pass runtime gate differs")
        result["gpu-pilot"] = sha(p)
    if mode == "train":
        p = Path(work) / "proof-0/verified.json"
        value = read(p)
        need(value["status"] == "passed" and value["runtime"] == runtime
             and value["staging_sha256"] == sha(Path(work) / "staging.json")
             and value["source_sha256"] == source_hashes(root), "Same-runtime resume proof missing")
        for relative, checksum in value["evidence_sha256"].items():
            checked(Path(work) / relative, checksum)
        result["exact-resume-proof"] = sha(p)
    return result


def train(root, work, mode="train", backup_dir=None, resume_from=None, *, device=None,
          run_name=None, stop_after=None):
    import torch
    from ultralytics import SETTINGS
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.models.yolo.pose.train import PoseTrainer
    from ultralytics.utils.torch_utils import init_seeds
    from initialization_r104 import build_initialized_model
    from quality_focal_r61 import make_criterion
    from run_training_labels_r113 import consumed_trace, state_digest
    from pose_checkpoint import PINNED_TRAINER_DEFAULTS
    root, work = Path(root).resolve(), Path(work).resolve()
    plan = verify_stage(root, work)
    device = device or ("cpu" if mode == "cpu-pilot" else "0")
    need(mode in MODES and (mode != "cpu-pilot" or device == "cpu")
         and (mode not in ("gpu-pilot", "train") or device == "0"), "Execution mode/device differs")
    settings, runtime = settings_for(mode, device), get_runtime(device)
    budget, gates = expected_budget(settings), prior_gates(root, work, mode, runtime)
    stop_after = 1 if mode in ("cpu-pilot", "gpu-pilot") else stop_after
    need((mode == "train" and stop_after is None) or (mode == "proof" and stop_after in (2, 4))
         or mode in ("cpu-pilot", "gpu-pilot"), "Unsupported stop boundary")
    name = run_name or mode
    need(Path(name).name == name and name not in (".", ".."), "Unsafe run name")
    out = work / "runs" / name
    need(not out.exists(), "Existing completed/failed run preserved; use a fresh --run-name")
    out.mkdir(parents=True)
    storage = Path(backup_dir).resolve() if backup_dir else work / "recovery" / name
    need(not storage.is_relative_to(root) and not storage.is_relative_to(out), "Recovery must be outside source/run")
    identity = {"schema": "detector-holdout-r144-execution-identity-v1", "mode": mode,
                "source_sha256": plan["source_files_sha256"], "staging_sha256": sha(work / "staging.json"),
                "role_manifest_sha256": sha(work / "inputs/audit.json"),
                "source_manifest_sha256": data.SOURCE_MANIFEST_SHA256,
                "runtime": runtime, "recipe": settings, "initializer_source": plan["initializer"], "gates": gates}
    progress = {"schema": SCHEMA, **identity, "status": "starting", "epochs": [], "batches": 0,
                "images": 0, "steps": 0, "optimizer_batch_indices": [], "updated": False,
                "model_forward_calls": {"train_model": 0, "ema_validation_model": 0},
                "source_empty_presentations": 0, "validation_calls_skipped": 0,
                "C_detector_exposure": 0, "DEV_detector_exposure": 0, "artifacts": {},
                "constructor_stride_calibration_forwards_excluded": True,
                "native_fp16_resume": False, "exact_continuation_requires_runtime_proof": True}
    progress["schema"] = SCHEMA
    restored, previous = None, None
    if resume_from is not None:
        need(mode in ("proof", "train"), "Pilots always start fresh")
        restored, previous, marker = recovery.load(resume_from, identity, out)
        verify_progress(previous, budget)
        verify_trace(out / "consumed-batches.jsonl", plan, previous)
        need(restored["epoch"] < (stop_after or 200), "Recovery is already beyond requested boundary")
        for field in ("epochs", "batches", "images", "steps", "optimizer_batch_indices", "updated",
                      "model_forward_calls", "source_empty_presentations", "validation_calls_skipped"):
            progress[field] = deepcopy(previous[field])
        progress["restored_from"] = {"epoch": marker["epoch"], "ready_sha256": sha(Path(resume_from) / "ready.json")}
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    SETTINGS.update({key: False for key in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")})
    architecture_root = work / "architecture"
    checkpoint = checked(work / "initializer" / plan["initializer"]["file"], plan["initializer"]["sha256"])
    fit_ids = set(plan["split"]["detector_fit"])
    empty_ids = {row["id"] for row in plan["records"] if row["role"] == "detector_fit" and row["empty"]}
    trace = (out / "consumed-batches.jsonl").open("a" if restored is not None else "x")
    hooks, boundary_witness = [], {}
    started_at = time.monotonic()

    def record():
        recovery.atomic_json(out / "progress.json", progress)

    class BoundaryDone(Exception):
        pass

    class Trainer(PoseTrainer):
        _do_train = recovery.exact.native_loop(BaseTrainer)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            need(self.world_size in (0, 1) and not self.ddp and self.args.resume is False,
                 "One fresh native trainer is required")
            self.fixed_criterion = None
            self.last_actual_step = -1
            for event, callback in (("on_train_start", self.started), ("on_train_epoch_start", self.epoch_start),
                                    ("on_train_batch_end", self.batch_done), ("on_train_epoch_end", self.epoch_done),
                                    ("on_model_save", self.saved), ("on_fit_epoch_end", self.fit_done)):
                self.add_callback(event, callback)

        def get_model(self, cfg=None, weights=None, verbose=True):
            need(weights is None and Path(str(cfg)).resolve() == (architecture_root / TARGET_YAML).resolve(),
                 "Implicit/pre-exposed model initialization is forbidden")
            model, receipt = build_initialized_model(architecture_root, checkpoint, "candidate",
                                                      seed=settings["seed"], verbose=False)
            progress["initialization"] = receipt
            progress["construction_state_sha256"] = state_digest(model)
            return model

        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            need(self.batch_size == 4 and len(self.train_loader) == 29, "Fixed ordinary F batch changed")
            progress["actual_loaders"] = {key: verify_loader(work, plan, loader)
                                           for key, loader in (("train", self.train_loader), ("structural_F", self.test_loader))}
            expected = {**PINNED_TRAINER_DEFAULTS, **settings, "model": str(architecture_root / TARGET_YAML),
                        "data": str(work / "dataset/data.yaml"), "device": device,
                        "project": str(out), "save_dir": str(out / "fit")}
            need(vars(self.args) == expected, "Resolved native arguments differ: " + str({
                key: [vars(self.args).get(key), expected.get(key)] for key in vars(self.args).keys() | expected.keys()
                if vars(self.args).get(key) != expected.get(key)}))
            recovery.exact.prepare_loaders(self)
            if restored is not None:
                recovery.restore_native_artifacts(resume_from, out)
            init_seeds(settings["seed"], deterministic=True)

        def install_hooks(self):
            def counter(name):
                def count(module, args):
                    progress["model_forward_calls"][name] += 1
                return count
            hooks.extend((self.model.register_forward_pre_hook(counter("train_model")),
                          self.ema.ema.register_forward_pre_hook(counter("ema_validation_model"))))

        def started(self, trainer):
            progress["initial_state_sha256"] = state_digest(self.model)
            need(progress["initial_state_sha256"] == progress["construction_state_sha256"], "Setup changed initialization")
            if previous is not None:
                need(progress["initial_state_sha256"] == previous["initial_state_sha256"], "Fresh pre-restore initializer differs")
            self.fixed_criterion = make_criterion(self.model, 2)
            self.model.criterion = self.fixed_criterion
            self.metrics = {}
            self.install_hooks()
            record()

        def restore_exact_boundary(self):
            if restored is None:
                return -1
            self.last_actual_step = recovery.restore(self, restored)
            boundary_witness[f"restored-{restored['epoch']}"] = recovery.state_digests(
                recovery.exact.capture(self, self.last_actual_step, committed_epoch=restored["epoch"]))
            return self.last_actual_step

        def reject_recovery(self, epoch):
            need(self.loss is None or bool(torch.isfinite(self.loss).all()), "Nonfinite loss; no NaN replay permitted")
            need(self.fitness is None, "Validation fitness must remain absent")
            return False

        def validate(self):
            progress["validation_calls_skipped"] += 1
            return {}, None

        def final_eval(self):
            # Keep native epoch200 EMA bytes exactly as saved; no best.pt loading or validation.
            need(self.epoch == 199 and len(progress["epochs"]) == 200, "Unexpected finalization boundary")
            progress["final_native_validation_skipped"] = True

        def epoch_start(self, trainer):
            self.seen, self.epoch_batches = Counter(), 0
            need(self.model.criterion is self.fixed_criterion, "QFL2 criterion changed")

        def preprocess_batch(self, batch):
            result = super().preprocess_batch(batch)
            self.ids = [Path(path).stem for path in result["im_file"]]
            need(set(self.ids) <= fit_ids, "A non-F photograph entered model preprocessing")
            row = {"batch_index": progress["batches"], "epoch": self.epoch + 1,
                   "image_ids": self.ids, **consumed_trace(result)}
            trace.write(encoded(row).decode())
            trace.flush()
            return result

        def optimizer_step(self):
            need(bool(torch.isfinite(self.loss).all()), "Nonfinite training loss")
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            need(grads and all(bool(torch.isfinite(g).all()) for g in grads), "Missing/nonfinite gradients")
            selected = next((p for group in self.optimizer.param_groups if group["lr"] > 0
                             for p in group["params"] if p.grad is not None and bool(torch.count_nonzero(p.grad))), None)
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
            progress["source_empty_presentations"] += sum(identity in empty_ids for identity in self.ids)

        def epoch_done(self, trainer):
            need(self.epoch_batches == 29 and self.seen == Counter(fit_ids), "Ordinary F-only full pass differs")
            self.metrics = {}  # Native first-batch placeholders are not measured validation metrics.

        def save_model(self):
            need(all(bool(torch.isfinite(v).all()) for model in (self.model, self.ema.ema)
                     for v in model.state_dict().values()), "Nonfinite model/EMA; native sanitization forbidden")
            for hook in hooks:
                hook.remove()
            hooks.clear()
            try:
                return super().save_model()
            finally:
                self.install_hooks()

        def saved(self, trainer):
            need(self.last.is_file() and self.epoch + 1 == len(progress["epochs"]) + 1, "Native save sequence differs")
            progress["epochs"].append(self.epoch + 1)
            verify_progress(progress, budget)
            record()

        def fit_done(self, trainer):
            epoch = self.epoch + 1
            trace.flush()
            state = recovery.exact.capture(self, self.last_actual_step, committed_epoch=epoch)
            boundary_witness[f"boundary-{epoch}"] = recovery.state_digests(state)
            checkpoint_dir, marker = recovery.publish(storage, out, identity, state, progress,
                                                      retain=None if mode == "proof" else 2)
            progress["last_recovery_checkpoint"] = {"directory": str(checkpoint_dir),
                                                    "ready_sha256": sha(checkpoint_dir / "ready.json"), "epoch": epoch}
            record()
            if stop_after == epoch:
                raise BoundaryDone()

    try:
        trainer = Trainer(overrides={**settings, "model": str(architecture_root / TARGET_YAML),
            "data": str(work / "dataset/data.yaml"), "device": device, "workers": 0,
            "plots": False, "verbose": False, "project": str(out), "name": "fit", "exist_ok": False})
        trainer.train()
        need(mode == "train" and len(progress["epochs"]) == 200, "Training finished at an unexpected boundary")
        progress["status"] = "complete"
    except BoundaryDone:
        need(stop_after == len(progress["epochs"]), "Pilot/proof boundary differs")
        progress["status"] = "proof-complete" if mode == "proof" else "pilot-complete"
    except BaseException as error:
        progress["status"] = "failed-preserved"
        progress["failure"] = {"type": type(error).__name__, "message": str(error)}
        record()
        raise
    finally:
        trace.close()
        for hook in hooks:
            hook.remove()
    progress["wall_seconds"] = time.monotonic() - started_at
    verify_progress(progress, budget)
    verify_trace(out / "consumed-batches.jsonl", plan, progress)
    need(progress["updated"], "No actual optimizer update")
    with (out / "fit/results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    need([int(row["epoch"]) for row in rows] == progress["epochs"]
         and not any(key.startswith(("val/", "metrics/")) for key in rows[0]),
         "CSV epoch coverage or unmeasured validation columns differ")
    progress["artifacts"] = {name: sha(out / name) for name in
                             ("fit/weights/last.pt", "fit/results.csv", "fit/args.yaml", "consumed-batches.jsonl")}
    progress["fixed_output"] = {"epoch": len(progress["epochs"]), "path": "fit/weights/last.pt",
                                "kind": "native-half-EMA", "selection": "fixed-final-epoch" if mode == "train" else "pilot/proof-only"}
    progress["boundary_state_components_sha256"] = boundary_witness
    record()
    fresh_json(out / "receipt.json", progress)
    if mode == "train":
        recovery.persist_completed(storage, out)
    return progress


def verify_run(root, work, name):
    plan = verify_stage(root, work)
    path = run_receipt(work, name)
    result = read(path)
    need(result["schema"] == SCHEMA and result["source_sha256"] == source_hashes(root)
         and result["staging_sha256"] == sha(Path(work) / "staging.json")
         and result["role_manifest_sha256"] == sha(Path(work) / "inputs/audit.json")
         and result["source_manifest_sha256"] == data.SOURCE_MANIFEST_SHA256,
         "Run source/staging identity differs")
    need(result["recipe"] == settings_for(result["mode"], result["runtime"]["device"]), "Run recipe differs")
    verify_progress(result, expected_budget(result["recipe"]))
    verify_trace(path.parent / "consumed-batches.jsonl", plan, result)
    for relative, expected in result["artifacts"].items():
        checked(path.parent / relative, expected)
    need(result["status"] in ("complete", "pilot-complete", "proof-complete")
         and result["C_detector_exposure"] == result["DEV_detector_exposure"] == 0,
         "Run status/exposure differs")
    expected_status = "complete" if result["mode"] == "train" else "proof-complete" if result["mode"] == "proof" else "pilot-complete"
    need(result["status"] == expected_status and
         (len(result["epochs"]) == 200 if result["mode"] == "train" else
          len(result["epochs"]) in (2, 4) if result["mode"] == "proof" else len(result["epochs"]) == 1),
         "Mode-specific completion boundary differs")
    return result


def resume_proof(root, work, device="0", backup_dir=None):
    work = Path(work).resolve()
    proof = work / ("proof-" + device)
    need(not proof.exists(), "Existing proof preserved")
    proof.mkdir()
    storage = Path(backup_dir).resolve() if backup_dir else proof / "recovery"
    names = {part: f"proof-{device}-{part}" for part in ("baseline", "fork1", "fork3")}
    base = [sys.executable, str(ROOT / "scripts/train_detector_holdout_r144.py"), "proof-run",
            "--root", str(root), "--work", str(work), "--device", device]
    subprocess.run([*base, "--run-name", names["baseline"], "--stop-after", "4",
                    "--backup-dir", str(storage / "baseline")], check=True)
    baseline = verify_run(root, work, names["baseline"])
    evidence = {str(run_receipt(work, names["baseline"]).relative_to(work)): sha(run_receipt(work, names["baseline"]))}
    for boundary, stop in ((1, 2), (3, 4)):
        choices = sorted((storage / "baseline").glob(f"epoch-{boundary:04d}-*"))
        need(len(choices) == 1, "Exact proof boundary inventory differs")
        name = names[f"fork{boundary}"]
        subprocess.run([*base, "--run-name", name, "--stop-after", str(stop), "--resume-from", str(choices[0]),
                        "--backup-dir", str(storage / f"fork{boundary}")], check=True)
        fork = verify_run(root, work, name)
        a = baseline["boundary_state_components_sha256"]
        b = fork["boundary_state_components_sha256"]
        need(a[f"boundary-{boundary}"] == b[f"restored-{boundary}"]
             and a[f"boundary-{stop}"] == b[f"boundary-{stop}"], "Independent-process exact-state proof differs")
        before = (work / "runs" / names["baseline"] / "consumed-batches.jsonl").read_bytes().splitlines()
        after = (work / "runs" / name / "consumed-batches.jsonl").read_bytes().splitlines()
        need(after == before[:stop * 29], "Independent-process consumed tensors differ")
        evidence[str(run_receipt(work, name).relative_to(work))] = sha(run_receipt(work, name))
    result = {"schema": "detector-holdout-r144-resume-proof-v1", "status": "passed",
              "runtime": baseline["runtime"], "staging_sha256": sha(work / "staging.json"),
              "source_sha256": source_hashes(root), "boundaries": [[1, 2], [3, 4]],
              "same_consumed_tensors": True, "same_FP32_components": True,
              "native_FP16_resume": False, "evidence_sha256": evidence}
    fresh_json(proof / "verified.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "source-check", "verify-stage", "cpu-pilot", "gpu-pilot",
                                            "proof-run", "resume-proof", "train", "verify-run"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--previous-split", type=Path)
    parser.add_argument("--generic-checkpoint", type=Path)
    parser.add_argument("--native-staging", type=Path)
    parser.add_argument("--target-yaml", type=Path)
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--device", choices=("cpu", "0"))
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        need(all((args.input_manifest, args.previous_split, args.generic_checkpoint, args.native_staging)),
             "prepare requires all four authenticated input paths")
        result = prepare(args.root, args.work, args.input_manifest, args.previous_split, args.generic_checkpoint,
                         args.native_staging, args.target_yaml)
    elif args.command == "source-check":
        result = {"source_sha256": source_hashes(args.root), "native_sha256": native_sources(),
                  "recipe": recipe(), "budget": expected_budget()}
    elif args.command == "verify-stage":
        result = verify_stage(args.root, args.work)
    elif args.command == "verify-run":
        result = verify_run(args.root, args.work, args.run_name or "train")
    elif args.command == "resume-proof":
        result = resume_proof(args.root, args.work, args.device or "0", args.backup_dir)
    else:
        result = train(args.root, args.work, "proof" if args.command == "proof-run" else args.command,
                       args.backup_dir, args.resume_from, device=args.device, run_name=args.run_name,
                       stop_after=args.stop_after)
    print(json.dumps({"command": args.command, "status": result.get("status", "passed"),
                      "schema": result.get("schema"), "work": str(args.work.resolve())}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

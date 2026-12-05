#!/usr/bin/env python3
"""Fixed seed 47 comparison of added rotation 5 versus rotation 0.

Both arms use the accepted corrected TRAIN labels. The frozen R113/R121
driver is reused through an explicit private function namespace; neither its
module globals nor its strict label-comparison gates are modified. R127 has
its own source-label and realized non-rotation augmentation gates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from types import FunctionType

sys.dont_write_bytecode = True
import run_training_labels_r113 as frozen

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "baomai-training-rotation-r127"
PROFILE = "r127-rotation"
EXPERIMENT = "training-rotation-r127"
PROTOCOL_PATH = "docs/thesis/evidence/training-rotation-r127/protocol.json"
DESIGN_PATH = "docs/thesis/evidence/training-recovery-return-r125/rotation-ablation-design.json"
DESIGN_SHA = "60efb89f5e2a1e0589235324e8a4940a5c4423fdc2959f2b08eb4cf5d61a8704"
FROZEN_DRIVER = "scripts/run_training_labels_r113.py"
FROZEN_DRIVER_SHA = "93c21fe0da79cc5430cd969ff5612928f584fcd59baedb0b818f5d94bee49d24"
R121_PROTOCOL_PATH = "docs/thesis/evidence/training-seed-r121/protocol.json"
R121_PROTOCOL_SHA = "74281923e8f8f8ef2e64fa62c2c15594e7dcbdaf94fd9e30015d181833cd08eb"
LEGACY_PROTOCOL_PATH = "docs/thesis/evidence/training-labels-r113/protocol.json"
LEGACY_PROTOCOL_SHA = "f9ce84092e6bc07d88ee72a9cad21c9fbde84f742a8db7665f6724a02fd465a3"
TRACE_HELPER = "scripts/rotation_trace_r127.py"
ROLES = ("reference", "candidate")
DEGREES = {"reference": 5.0, "candidate": 0.0}
PINS = {"ultralytics": "8.4.182", "albumentations": "2.0.8",
        "albucore": "0.0.24", "numpy": "2.4.6", "Pillow": "13.0.0",
        "opencv-python-headless": "5.0.0.93"}
CV_PROVIDERS = ("opencv-python", "opencv-python-headless",
                "opencv-contrib-python", "opencv-contrib-python-headless")
need, digest, sha, checked = frozen.need, frozen.digest, frozen.sha, frozen.checked
encoded, put, save, read = frozen.encoded, frozen.put, frozen.save, frozen.read
INITIALIZERS = deepcopy(frozen.INITIALIZERS)

# These exact function code objects are reused. New globals are private to
# this runner. No setattr/patch of the imported frozen module is performed.
ADAPTED_FUNCTIONS = (
    "local_source_files", "references_and_sources", "read_refs", "source_check",
    "verify_stage", "train", "backup_paths", "backup_marker",
    "restore_completed_backup", "save_completed_backup", "score_outputs",
    "evaluate", "verify_evaluation", "package_return", "verify_package",
    "package_fixture", "package",
)


def design():
    return read(checked(ROOT / DESIGN_PATH, DESIGN_SHA))


def recipe(role="reference"):
    need(role in ROLES, "Unknown rotation arm")
    return deepcopy(design()["arms"]["control" if role == "reference" else "candidate"])


def execution_recipe(mode, role="reference"):
    need(mode in ("train", "cpu-prefix", "trial"), "Unknown execution mode")
    return {**recipe(role), **({"imgsz": 320, "batch": 2} if mode == "cpu-prefix" else {})}


def protocol():
    source = read(checked(ROOT / R121_PROTOCOL_PATH, R121_PROTOCOL_SHA))
    planned = design()
    recipes = {role: recipe(role) for role in ROLES}
    need({k for k in recipes["reference"] if recipes["reference"][k] != recipes["candidate"][k]}
         == {"degrees"}, "The fixed treatment must change degrees alone")
    need(recipes["reference"] == source["recipe"], "R125 control differs from the frozen R121 recipe")
    budget = frozen.expected_budget(settings=recipes["reference"])
    need(budget == source["per_arm_budget"] and budget["steps"] == 463, "Fixed budget differs")
    return {
        "schema": "training-rotation-r127-protocol-v1", "experiment": EXPERIMENT,
        "profile": PROFILE, "question": planned["question"],
        "design": {"path": DESIGN_PATH, "sha256": DESIGN_SHA},
        "frozen_driver": {"path": FROZEN_DRIVER, "sha256": FROZEN_DRIVER_SHA,
                          "reused_function_code": list(ADAPTED_FUNCTIONS),
                          "original_module_globals_and_gates_unchanged": True},
        "source_protocol": {"path": R121_PROTOCOL_PATH, "sha256": R121_PROTOCOL_SHA},
        "arms": {role: {"degrees": DEGREES[role], "labels": "corrected_R113_overlay",
                       "meaning": "control" if role == "reference" else "candidate"}
                 for role in ROLES},
        "recipes": recipes, "native_resolved_defaults": deepcopy(frozen.PINNED_TRAINER_DEFAULTS),
        "initializers": INITIALIZERS, "architecture": planned["architecture"],
        "training_overlay": planned["cohort"]["corrected_overlay_both_arms"],
        "cohort": planned["cohort"], "loss": source["loss"],
        "criterion_contract": source["criterion_contract"], "per_arm_budget": budget,
        "seed": 47, "precision": "FP32", "workers": 0, "single_gpu": True,
        "augmentation_contract": {
            **planned["augmentation_contract"],
            "implementation": TRACE_HELPER,
            "trace_location": "each consumed-batches.jsonl row.augmentation_trace",
            "observer_installed": "exact native train dataset after pipeline construction before first consumption",
            "worker_control": "resolved workers0 checked against pinned native loader construction",
            "candidate_compared_to_control": "every consumed batch before model training and again at final verification",
            "global_and_private_rng_boundaries": "SHA256 digests with generator identity and alias topology",
            "private_state_archive": False,
        },
        "cpu_prefix": {"imgsz": 320, "batch": 2, "consumed_batches": 2,
                       "both_rotation_arms": True, "recognition_result": False},
        "gpu_prefix": {"imgsz": 1280, "batch": 4, "consumed_batches": 4,
                       "both_rotation_arms": True},
        "continuation": {
            "fresh_arms_only": True, "partial_optimizer_resume": False,
            "incomplete_work": "preserve and stop; use explicit fresh directories",
            "completed_arm_backup": "exact source/staging/runtime/trace/artifact identities required",
            "previous_CPU_restore_receipt_is_not_GPU_validation": True,
        },
        "runtime": {
            "prospective_package_pins": PINS,
            "historical_optional_package_identity_claim": False,
            "opencv_provider": "opencv-python-headless",
            "opencv_metadata_substitution": "standard ultralytics declares opencv-python; the sole headless provider supplies cv2",
            "pip_check_clean_claim": False,
            "record_cv2_module_and_binary_hashes": True,
            "record_augmentation_python_source_hashes": True,
        },
        "checkpoint_selection": planned["checkpoint_selection"],
        "evaluation": planned["evaluation"], "references": planned["references"],
        "outcomes": {
            **planned["decision"],
            "common_endpoint_comparison": "same fixed reference ID and endpoint slot, usable in both arms",
            "common_endpoint_rows_retained": True,
            "common_endpoint_conditioning_reported": True,
            "complete_pair_denominator": 583,
        },
        "recording_scope": planned["recording_scope"],
        "automatic_promotion": False, "development_only": True,
        "new_angle_or_threshold_search": False, "additional_trajectory_forwards": 0,
    }


def reference_specs():
    return (("r116", frozen.CURRENT_REFERENCE, frozen.CURRENT_REFERENCE_SHA),
            ("r111", frozen.REFERENCE, frozen.REFERENCE_SHA))


def _api(role="reference", observation=None):
    """Bind selected unchanged code into an isolated, explicit R127 namespace."""
    need(role in ROLES, "Unknown arm")
    namespace = vars(frozen).copy()
    for name in ADAPTED_FUNCTIONS:
        original = getattr(frozen, name)
        need(original.__closure__ is None, "Unexpected frozen function closure")
        rebound = FunctionType(original.__code__, namespace, name, original.__defaults__)
        rebound.__kwdefaults__ = original.__kwdefaults__
        namespace[name] = rebound
    namespace.update(
        __file__=__file__, PROFILE=PROFILE, PREFIX=PREFIX, EXPERIMENT=EXPERIMENT,
        PROTOCOL_PATH=PROTOCOL_PATH, ROOT=ROOT, INITIALIZERS=INITIALIZERS,
        protocol=protocol, recipe=lambda: recipe(role),
        execution_recipe=lambda mode: execution_recipe(mode, role),
        reference_specs=reference_specs, label_plan=label_plan,
        verify_role_inputs=verify_role_inputs, get_runtime=get_runtime,
        verify_run=verify_run, verify_prefix_pair=verify_prefix_pair,
        verify_pair=verify_pair,
    )
    native_scorer, native_packager = namespace["score_outputs"], namespace["package_return"]
    namespace["score_outputs"] = lambda root, native, anchors: score_outputs(
        root, native, anchors, _native=native_scorer)
    namespace["package_return"] = lambda work, files, checkpoints, upload_limit_bytes=20 * 1024 * 1024: _package_return(
        native_packager, work, files, checkpoints, upload_limit_bytes)
    if observation is not None:
        namespace["cohort"] = _ObservedCohort(observation)
        namespace["consumed_trace"] = observation.consumed_trace
    return namespace


def source_check(root, revision, script_sha):
    need(frozen.PROFILE == "r113", "Imported legacy module was reconfigured")
    checked(root / FROZEN_DRIVER, FROZEN_DRIVER_SHA)
    checked(root / DESIGN_PATH, DESIGN_SHA)
    checked(root / R121_PROTOCOL_PATH, R121_PROTOCOL_SHA)
    checked(root / LEGACY_PROTOCOL_PATH, LEGACY_PROTOCOL_SHA)
    return _api()["source_check"](root, revision, script_sha)


def local_source_files(root):
    return _api()["local_source_files"](root)


def verify_role_inputs(plan):
    need(plan["roles"]["reference"] == plan["roles"]["candidate"],
         "Rotation arms must have identical source images and corrected labels")
    need(plan["counts"]["reference"] == plan["counts"]["candidate"],
         "Rotation source-label census differs")
    need(plan["counts"]["reference"]["train"] == [142, 3998, 7259, 737, 13],
         "Corrected TRAIN census differs")


def label_plan(root, archive):
    # This original call proves the exact existing correction before selecting
    # its candidate bytes for BOTH R127 arms. Its legacy gates remain active.
    need(frozen.PROFILE == "r113", "Imported legacy module was reconfigured")
    old, old_payload, provenance = frozen.label_plan(root, archive)
    plan = deepcopy(old)
    for role in ROLES:
        plan["roles"][role] = deepcopy(old["roles"]["candidate"])
        plan["counts"][role] = deepcopy(old["counts"]["candidate"])
    payload = {role: dict(old_payload["candidate"]) for role in ROLES}
    _, references = _api()["references_and_sources"](root, plan["roles"]["reference"])
    plan.update(
        schema="baomai-training-rotation-r127-v1", experiment=EXPERIMENT, profile=PROFILE,
        source_files_sha256=local_source_files(root), initializers=INITIALIZERS,
        recipe={"id": "corrected-labels-rotation5-versus0-seed47-r127-v1",
                "settings_by_role": {role: recipe(role) for role in ROLES}},
        references=references, protocol=protocol(), protocol_sha256=sha(root / PROTOCOL_PATH),
        evaluation_protocol=protocol()["evaluation"],
        budgets={role: frozen.expected_budget(settings=recipe(role)) for role in ROLES},
        treatment={
            "only_recipe_difference": "degrees", "degrees_by_role": DEGREES,
            "training_overlay_path": frozen.OVERLAY, "training_overlay_sha256": frozen.OVERLAY_SHA,
            "corrected_labels_both_arms": True, "same_source_images_and_labels": True,
            "same_final_architecture": True, "same_initializer": True, "both_arms_focal_beta": 2,
            "realized_non_rotation_controls_equal_required": True,
            "same_consumed_augmented_pixels_required": False,
            "transformed_supervision_may_differ_due_to_rotation": True,
            "equal_image_exposure": True, "equal_optimizer_updates": True,
            "automatic_promotion": False,
        },
    )
    verify_role_inputs(plan)
    return json.loads(encoded(plan)), payload, provenance


def prepare(root, work, archive, inputs, source_contract=None):
    plan, payload, provenance = label_plan(root, archive)
    if source_contract:
        need(plan["source"] == source_contract["source"] and
             plan["source_files_sha256"] == source_contract["source_files_sha256"],
             "Prepared source differs")
    need(root != work and not work.is_relative_to(root) and not root.is_relative_to(work),
         "Source and work must be separate")
    original = read(root / "data/manifest.json")
    for item in INITIALIZERS.values():
        put(work / "initializer" / item["file"],
            checked(inputs / original["model_checkpoint"], item["sha256"]).read_bytes())
    for role in ROLES:
        folder = work / "datasets" / role
        for entry in plan["roles"][role]:
            data = checked(inputs / entry["image_source"], entry["image_sha256"]).read_bytes()
            need(frozen.cohort.image_size(data) == (1280, 720), "Original image size differs")
            put(folder / entry["image"], data)
            put(folder / entry["label"], payload[role][entry["id"]])
        put(folder / "data.yaml", encoded(frozen.cohort.dataset_config(folder)))
    for name, data in provenance.items():
        put(work / "inputs" / name, data)
    put(work / "staging.json", encoded(plan))
    verify_stage(root, work, archive)
    print("R127 staged: 142 identical TRAIN images, 3998 corrected fronts, 7259 known corners; degrees 5 versus 0", flush=True)
    return plan


def verify_stage(root, work, archive):
    return _api()["verify_stage"](root, work, archive)


def _distribution_sources(name, prefix, suffixes):
    distribution = importlib.metadata.distribution(name)
    paths = [p for p in distribution.files or ()
             if str(p).startswith(prefix + "/") and str(p).endswith(suffixes)]
    need(paths, "Missing installed source inventory: " + name)
    return {str(path): sha(distribution.locate_file(path)) for path in sorted(paths, key=str)}


def get_runtime(device):
    import cv2
    runtime = frozen.get_runtime(device)
    present = {}
    for name in CV_PROVIDERS:
        try:
            present[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    need(present == {"opencv-python-headless": PINS["opencv-python-headless"]},
         "R127 requires exactly one pinned headless cv2 provider")
    for name, expected in PINS.items():
        need(importlib.metadata.version(name) == expected, "Prospective package differs: " + name)
        runtime["packages"][name] = expected
    runtime["cv2_source_and_binary_sha256"] = _distribution_sources(
        "opencv-python-headless", "cv2", (".py", ".so", ".pyd"))
    need(any(path.endswith((".so", ".pyd")) for path in runtime["cv2_source_and_binary_sha256"]),
         "cv2 native binary was not identified")
    distribution = importlib.metadata.distribution("opencv-python-headless")
    loaded = Path(cv2.__file__).resolve()
    matching = [relative for relative in runtime["cv2_source_and_binary_sha256"]
                if distribution.locate_file(relative).resolve() == loaded]
    need(len(matching) == 1, "Imported cv2 is outside the declared sole provider")
    runtime["cv2_loaded_module"] = {"path_within_distribution": matching[0], "sha256": sha(loaded)}
    native = getattr(cv2, "_native", None)
    if native is not None and getattr(native, "__file__", None):
        loaded_native = Path(native.__file__).resolve()
        matching_native = [relative for relative in runtime["cv2_source_and_binary_sha256"]
                           if distribution.locate_file(relative).resolve() == loaded_native]
        need(len(matching_native) == 1 and matching_native[0].endswith((".so", ".pyd")),
             "Loaded cv2 native module differs from the declared provider")
        runtime["cv2_loaded_native_module"] = {
            "path_within_distribution": matching_native[0], "sha256": sha(loaded_native)}
    runtime["augmentation_source_sha256"] = {
        name: _distribution_sources(name, name, (".py",)) for name in ("albumentations", "albucore")}
    runtime["prospective_augmentation_pins"] = True
    runtime["historical_optional_package_identity_claim"] = False
    runtime["opencv_metadata_substitution"] = protocol()["runtime"]["opencv_metadata_substitution"]
    return runtime


class _ObservedCohort:
    def __init__(self, observation):
        self.observation = observation

    def __getattr__(self, name):
        return getattr(frozen.cohort, name)

    def verify_loader(self, folder, plan, role, split, dataset):
        receipt = frozen.cohort.verify_loader(folder, plan, role, split, dataset)
        if split == "train":
            receipt["augmentation_trace"] = self.observation.install(dataset)
        return receipt


class _Observation:
    def __init__(self, root, work, role, mode):
        self.root, self.work, self.role, self.mode = root, work, role, mode
        self.observer = None
        self.expected = None
        self.batches = 0
        self.receipt = None

    def install(self, dataset):
        import torch
        from rotation_trace_r127 import install_rotation_trace
        need(self.observer is None, "Unexpected rebuilt training transform pipeline")
        self.observer = install_rotation_trace(
            dataset, expected_degrees=DEGREES[self.role],
            get_process_initial_seed=torch.initial_seed, workers=0)
        if self.role == "candidate":
            self.expected = (self.work / frozen.run_name("reference", self.mode) /
                             "consumed-batches.jsonl").open()
        self.receipt = {
            "helper_sha256": sha(self.root / TRACE_HELPER),
            "expected_degrees": DEGREES[self.role],
            "resolved_workers": 0, "worker_control": "exact resolved args and pinned native loader",
            "observer": self.observer.provenance(),
            "observed_batches": 0, "incrementally_compared_batches": 0,
        }
        return self.receipt

    def consumed_trace(self, batch):
        from rotation_trace_r127 import compare_rotation_trace_batches
        need(self.observer is not None, "Augmentation observer was not installed before consumption")
        ids = [Path(path).stem for path in batch["im_file"]]
        result = frozen.consumed_trace(batch)
        actual = self.observer.take_batch(ids)
        result["augmentation_trace"] = actual
        if self.expected is not None:
            line = self.expected.readline()
            need(bool(line), "Candidate exceeded the completed control trace")
            expected = json.loads(line)
            need(expected["batch_index"] == self.batches and expected["image_ids"] == ids,
                 "Incremental source image order differs")
            compare_rotation_trace_batches(expected["augmentation_trace"], actual)
            self.receipt["incrementally_compared_batches"] += 1
        self.batches += 1
        self.receipt["observed_batches"] = self.batches
        return result

    def close(self):
        if self.expected is not None:
            self.expected.close()
        if self.observer is not None:
            self.observer.close()


def _rows(folder):
    with (folder / "consumed-batches.jsonl").open() as stream:
        for line in stream:
            yield json.loads(line)


def verify_run(root, work, plan, role, mode="train", current=None):
    """Stream the expanded trace while preserving the original budget checks."""
    folder = work / frozen.run_name(role, mode)
    result = read(folder / "receipt.json")
    need(result.get("experiment") == EXPERIMENT and result.get("profile") == PROFILE,
         "Training experiment differs")
    need(result["status"] == ("complete" if mode == "train" else "prefix-complete") and
         result["role"] == role and result["mode"] == mode and result["source"] == plan["source"] and
         result["staging_sha256"] == sha(work / "staging.json") and
         result["focal_beta"] == 2 and result["updated"], "Run identity differs")
    if current is not None:
        need(result["runtime"] == current, "Runtime changed")
    settings = execution_recipe(mode, role)
    need(result["initializer_source"] == INITIALIZERS[role] and result["recipe"] == settings,
         "Initialization or arm-specific recipe differs")
    need(result["initial_state_sha256"] == result["construction_state_sha256"],
         "Setup changed initialized model state")
    checked(folder / "consumed-batches.jsonl", result["consumed_batches_sha256"])
    budget = frozen.expected_budget(settings=settings)
    exposed, batches, images, last_private = Counter(), 0, 0, None
    allowed = {row["id"] for row in plan["roles"][role] if row["split"] == "train"}
    for index, row in enumerate(_rows(folder)):
        ids = row["image_ids"]
        need(row["batch_index"] == index and row["epoch"] == index // budget["batches_per_epoch"] + 1 and
             len(ids) == len(set(ids)) and set(ids) <= allowed and
             set(row["labels_by_image"]) == set(ids) and
             len(row["augmentation_trace"]) == len(ids), "Consumed trace membership differs")
        for offset, observation in enumerate(row["augmentation_trace"]):
            need(observation["image_id"] == ids[offset] and observation["image_index"] == images + offset,
                 "Augmentation trace is not bound to the consumed image position")
            event, = observation["albumentations"]
            need(event["process_initial_seed"] == settings["seed"], "Observed CPU initial seed differs")
            if last_private is not None:
                need(event["before"] == last_private, "Private generator positions changed between images")
            last_private = event["after"]
        exposed.update(ids)
        batches, images = index + 1, images + len(ids)
    need((batches, images) == (result["batches"], result["images"]), "Trace totals differ")
    if mode == "train":
        need(result["epochs"] == list(range(1, 201)) and
             all(result[key] == budget[key] for key in ("batches", "images", "steps", "optimizer_batch_indices")) and
             exposed == Counter({identity: 200 for identity in allowed}), "Completed budget/exposure differs")
        need(set(result["artifacts"]) == {"fit/weights/last.pt", "fit/results.csv"},
             "Completed artifact set differs")
    else:
        limit = protocol()["cpu_prefix" if mode == "cpu-prefix" else "gpu_prefix"]["consumed_batches"]
        need(result["epochs"] == [] and batches == result["steps"] == limit and
             images == limit * settings["batch"] and
             result["optimizer_batch_indices"] == budget["optimizer_batch_indices"][:limit],
             "Prefix budget differs")
    for path, expected in result["artifacts"].items():
        checked(folder / path, expected)
    for split in ("train", "val"):
        loader = result["actual_loader"][split]
        need(loader["counts"] == plan["counts"][role][split] and loader["exact_image_and_label_bytes"],
             "Actual loader census differs")
    observation = result["actual_loader"]["train"]["augmentation_trace"]
    need(observation["helper_sha256"] == sha(root / TRACE_HELPER) and
         observation["expected_degrees"] == DEGREES[role] and observation["resolved_workers"] == 0 and
         observation["observed_batches"] == batches and
         observation["incrementally_compared_batches"] == (batches if role == "candidate" else 0),
         "Augmentation observation receipt differs")
    for package, version in PINS.items():
        need(result["runtime"]["packages"].get(package) == version, "Recorded prospective runtime differs")
    return result


def verify_rotation_pair(root, work, plan, mode, current=None):
    from itertools import zip_longest
    from rotation_trace_r127 import compare_rotation_trace_batches
    results = {role: verify_run(root, work, plan, role, mode, current) for role in ROLES}
    a, b = (results[role] for role in ROLES)
    need(a["runtime"] == b["runtime"] and
         a["initial_state_sha256"] == b["initial_state_sha256"] and
         a["gates"] == b["gates"], "Paired runtime, initial state or preflight identity differs")
    counts = {"batches": 0, "image_presentations": 0,
              "different_augmented_pixel_batches": 0, "different_transformed_label_batches": 0}
    streams = [_rows(work / frozen.run_name(role, mode)) for role in ROLES]
    for left, right in zip_longest(*streams):
        need(left is not None and right is not None, "Paired trace lengths differ")
        need(all(left[key] == right[key] for key in ("batch_index", "epoch", "image_ids")),
             "Paired image order differs")
        compare_rotation_trace_batches(left["augmentation_trace"], right["augmentation_trace"])
        counts["batches"] += 1
        counts["image_presentations"] += len(left["image_ids"])
        counts["different_augmented_pixel_batches"] += left["image_tensor"] != right["image_tensor"]
        counts["different_transformed_label_batches"] += left["labels_by_image"] != right["labels_by_image"]
    pairing = {
        "schema": "training-rotation-r127-pair-verification-v1", "mode": mode,
        "same_source_image_order": True, "same_corrected_source_labels": True,
        "realized_non_rotation_draws_and_decisions_equal": True,
        "rotation_angle_bounds_by_role": {"reference": [-5.0, 5.0], "candidate": [0.0, 0.0]},
        "augmented_pixels_and_transformed_supervision_may_differ": True,
        "original_label_only_gate_unchanged": True, **counts,
    }
    return results, pairing


def verify_prefix_pair(root, work, plan, mode):
    verify_rotation_pair(root, work, plan, mode)
    return {role: sha(work / frozen.run_name(role, mode) / "receipt.json") for role in ROLES}


def verify_pair(root, work, plan, current=None):
    results, pairing = verify_rotation_pair(root, work, plan, "train", current)
    put(work / "paired-training-trace.json", encoded(pairing))
    return results


def train(root, work, archive, role, mode="train"):
    if role == "candidate":
        verify_run(root, work, verify_stage(root, work, archive), "reference", mode)
    observation = _Observation(root, work, role, mode)
    try:
        _api(role, observation)["train"](root, work, archive, role, mode)
    finally:
        observation.close()


def run_pair(root, work, archive, backup=None):
    plan = verify_stage(root, work, archive)
    verify_prefix_pair(root, work, plan, "cpu-prefix")
    api = _api()
    for mode, role in (("trial", "reference"), ("trial", "candidate"),
                       ("train", "reference"), ("train", "candidate")):
        name = frozen.run_name(role, mode)
        api["restore_completed_backup"](root, work, backup, plan, role, mode)
        command = [sys.executable, "-B", str(Path(__file__).resolve()), mode,
                   "--root", str(root), "--work", str(work), "--archive", str(archive),
                   "--role", role, "--source-revision", plan["source"],
                   "--script-sha256", sha(Path(__file__))]
        # A verified reuse must still execute the child runtime/source checks,
        # but its stdout must not change evidence already packaged for return.
        complete = (work / name / "receipt.json").exists()
        log_context = nullcontext(None) if complete else (work / (name + ".log")).open("a")
        with log_context as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    if log is not None:
                        log.write(line)
                        log.flush()
                need(process.wait() == 0, name + " failed; partial work is preserved and not resumed")
        api["save_completed_backup"](root, work, backup, plan, role, mode)
    verify_pair(root, work, plan)


def _statistics(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    values = sorted(values)
    need(all(math.isfinite(value) and value >= 0 for value in values), "Invalid endpoint distance")
    position = .95 * (len(values) - 1)
    low, high = math.floor(position), math.ceil(position)
    p95 = values[low] + (values[high] - values[low]) * (position - low)
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": p95, "max": values[-1]}


def score_outputs(root, native, anchors, *, _native=None):
    if _native is None:
        return _api()["score_outputs"](root, native, anchors)
    measurement, details = _native(root, native, anchors)
    refs = _api()["read_refs"](root)
    details["paired_endpoint_comparisons"] = {}
    for ref, gold in refs.items():
        details["paired_endpoint_comparisons"][ref] = {}
        for head in ("one2many", "one2one"):
            cases = {role: {case["reference_id"]: case for case in
                           details["references"][ref][role][head]["cases"]} for role in ROLES}
            rows = []
            for image, targets in sorted(gold.items()):
                for index, target in enumerate(targets):
                    identity = image + "/R" + str(index + 1).zfill(3)
                    for slot, point in enumerate(target["keypoints"]):
                        if point[2] != 2:
                            continue
                        row = {"reference_id": identity, "slot": slot}
                        for role in ROLES:
                            available = {item["slot"]: item for item in cases[role][identity]["known_corner_outcomes"]}
                            value = available.get(slot)
                            row[role + "_available"] = value is not None and value["available"]
                            row[role + "_error_px"] = value["error_px"] if row[role + "_available"] else None
                        row["candidate_minus_reference_px"] = (
                            row["candidate_error_px"] - row["reference_error_px"]
                            if all(row[role + "_available"] for role in ROLES) else None)
                        rows.append(row)
            need(len(rows) == 1226, "Fixed known-endpoint denominator differs")
            common = [row for row in rows if row["candidate_minus_reference_px"] is not None]
            counts = {"known_endpoint_opportunities": len(rows), "usable_in_both": len(common),
                      "usable_in_reference": sum(row["reference_available"] for row in rows),
                      "usable_in_candidate": sum(row["candidate_available"] for row in rows),
                      "reference_only": sum(row["reference_available"] and not row["candidate_available"] for row in rows),
                      "candidate_only": sum(row["candidate_available"] and not row["reference_available"] for row in rows),
                      "neither": sum(not row["reference_available"] and not row["candidate_available"] for row in rows)}
            comparison = {
                **counts, "complete_pair_opportunities_retained": 583,
                "conditioning": "same reference endpoint slot usable in both arms",
                "inference_scope": "conditional distance comparison; availability and all 583 pair outcomes remain separate",
                "reference_errors_px": _statistics([row["reference_error_px"] for row in common]),
                "candidate_errors_px": _statistics([row["candidate_error_px"] for row in common]),
                "improved": sum(row["candidate_minus_reference_px"] < 0 for row in common),
                "worsened": sum(row["candidate_minus_reference_px"] > 0 for row in common),
                "equal": sum(row["candidate_minus_reference_px"] == 0 for row in common),
                "mean_candidate_minus_reference_px": statistics.mean(
                    row["candidate_minus_reference_px"] for row in common) if common else None,
            }
            measurement["paired_changes"][ref][head]["common_endpoint_distance_comparison"] = comparison
            details["paired_endpoint_comparisons"][ref][head] = rows
    return measurement, details


def _package_return(native_packager, work, files, checkpoints, limit):
    if "staging.json" in files:
        files = dict(files)
        files["README.txt"] = (
            "R127 fixed rotation comparison: corrected labels in BOTH arms; reference degrees 5, candidate degrees 0.\n"
            "Same 142 TRAIN images, 3998 fronts, 7259 known corners, seed 47, epoch 173 initializer, beta 2 QFL.\n"
            "Fixed 200 epochs, 463 updates, 28400 presentations per arm; final native EMA checkpoint only.\n"
            "Realized nonrotation draws/private generator boundaries are paired; rotated pixels/targets may differ.\n"
            "Exact augmentation records are embedded in each consumed-batches.jsonl row and included here.\n"
            "R116 is primary and R111 replication; both heads share 40 original-view detector forwards.\n"
            "Common-endpoint distances retain fixed identity/slot and report changed availability separately.\n"
            "Fresh arms only. Completed backup copying is not optimizer-state continuation.\n"
            "No automatic promotion, angle/threshold search or independent-video generalization claim.\n"
            "Legacy receipt/return schema identifiers describe the reused container; experiment/profile identify R127.\n"
        ).encode()
        files["source-design/rotation-ablation-design.json"] = checked(ROOT / DESIGN_PATH, DESIGN_SHA).read_bytes()
        files["source-design/training-seed-r121-protocol.json"] = checked(
            ROOT / R121_PROTOCOL_PATH, R121_PROTOCOL_SHA).read_bytes()
        files["source-design/training-labels-r113-protocol.json"] = checked(
            ROOT / LEGACY_PROTOCOL_PATH, LEGACY_PROTOCOL_SHA).read_bytes()
    return native_packager(work, files, checkpoints, upload_limit_bytes=limit)


def _run_pair_retry_fixture():
    """Exercise retained-log retry behavior with fake children, never training."""
    import tempfile
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory(prefix="r127-retry-check-") as temporary:
        work = Path(temporary)
        combinations = (("trial", "reference"), ("trial", "candidate"),
                        ("train", "reference"), ("train", "candidate"))
        for mode, role in combinations[:3]:
            folder = work / frozen.run_name(role, mode)
            folder.mkdir()
            put(folder / "receipt.json", encoded({"fixture_only": True, "role": role, "mode": mode}))
        old_logs = {"trial-reference.log": b"original completed GPU-prefix output\n",
                    "reference.log": b"original completed control output\n"}
        for name, payload in old_logs.items():
            put(work / name, payload)
        missing_log = work / "trial-candidate.log"
        calls, pair_checks = [], []

        class FakeProcess:
            def __init__(self, command, **kwargs):
                mode, role = command[3], command[command.index("--role") + 1]
                need((mode, role) in combinations, "Unexpected fixture child")
                need(command[command.index("--source-revision") + 1] == "1" * 40 and
                     command[command.index("--script-sha256") + 1] == sha(Path(__file__)),
                     "Retry bypassed the source-bound child entry point")
                name = frozen.run_name(role, mode)
                completed = (work / name / "receipt.json").exists()
                line = "fixture child " + name + " call " + str(len(calls) + 1) + "\n"
                calls.append({"name": name, "completed_before_child": completed, "stdout": line})
                if not completed:
                    put(work / name / "receipt.json",
                        encoded({"fixture_only": True, "role": role, "mode": mode}))
                self.stdout = iter([line])

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def wait(self):
                return 0

        namespace = globals().copy()
        namespace.update(
            verify_stage=lambda *args: {"source": "1" * 40},
            verify_prefix_pair=lambda *args: None,
            verify_pair=lambda *args: pair_checks.append(True),
            _api=lambda: {"restore_completed_backup": lambda *args: None,
                          "save_completed_backup": lambda *args: None},
            subprocess=SimpleNamespace(Popen=FakeProcess, PIPE=object(), STDOUT=object()),
            print=lambda *args, **kwargs: None,
        )
        orchestration = FunctionType(run_pair.__code__, namespace, run_pair.__name__,
                                     run_pair.__defaults__)
        orchestration(ROOT, work, work / "unused-fixture-capsule.zip")
        need(all((work / name).read_bytes() == payload for name, payload in old_logs.items()),
             "Completed-arm output was appended during verification")
        need(not missing_log.exists(), "Verification created a missing completed-arm log")
        need((work / "candidate.log").read_text() == calls[3]["stdout"],
             "New-arm output was not retained")

        def package_inputs():
            files = {"README.txt": b"Synthetic orchestration fixture. No trained model or runtime validation.\n"}
            for mode, role in combinations:
                name = frozen.run_name(role, mode)
                files[name + "/receipt.json"] = (work / name / "receipt.json").read_bytes()
                log = work / (name + ".log")
                if log.is_file():
                    files["logs/" + name + ".txt"] = log.read_bytes()
            return files

        checkpoints = {}
        for role in ROLES:
            checkpoints[role] = work / role / "synthetic-checkpoint.bin"
            put(checkpoints[role], ("synthetic checkpoint fixture " + role).encode())
        first_inputs = package_inputs()
        packager = _api()["package_return"]
        first_package = packager(work, first_inputs, checkpoints, upload_limit_bytes=8192)
        first_archive_sha = sha(work / (PREFIX + "-upload.zip"))
        before_retry = {path.relative_to(work).as_posix(): sha(path)
                        for path in work.rglob("*") if path.is_file()}
        orchestration(ROOT, work, work / "unused-fixture-capsule.zip")
        after_retry = {path.relative_to(work).as_posix(): sha(path)
                       for path in work.rglob("*") if path.is_file()}
        need(after_retry == before_retry and package_inputs() == first_inputs,
             "Verification-only retry changed retained files or package inputs")
        need(packager(work, package_inputs(), checkpoints, upload_limit_bytes=8192) == first_package and
             sha(work / (PREFIX + "-upload.zip")) == first_archive_sha,
             "Completed retry changed the deterministic return package")
        need(len(calls) == 8 and sum(row["completed_before_child"] for row in calls) == 7 and
             len(pair_checks) == 2, "Completed retry skipped its child or final verification path")
        return {
            "status": "passed", "fake_child_invocations": len(calls),
            "completed_child_entry_points_still_invoked": 7, "new_arm_output_retained": True,
            "existing_completed_logs_unchanged": True, "missing_completed_log_not_created": True,
            "retained_files_and_package_inputs_unchanged_on_retry": True,
            "synthetic_return_package_bytes_unchanged": True,
            "scope": "actual run_pair orchestration with isolated fake child processes and synthetic package bytes; no runtime/model validation",
        }


def self_check():
    """Bounded stdlib checks; no image, model, optimizer or GPU execution."""
    import tempfile
    before = vars(frozen).copy()
    checked(ROOT / FROZEN_DRIVER, FROZEN_DRIVER_SHA)
    need(digest(encoded(frozen.protocol())) == LEGACY_PROTOCOL_SHA,
         "Legacy canonical protocol changed")
    generated = protocol()
    negatives = {}

    def rejected(name, action):
        try:
            action()
        except (RuntimeError, ValueError, KeyError) as error:
            negatives[name] = str(error)
        else:
            raise RuntimeError("Malformed fixture was accepted: " + name)

    for role in ROLES:
        api = _api(role)
        for name in ADAPTED_FUNCTIONS:
            if name not in ("score_outputs", "package_return"):
                need(api[name].__code__ is getattr(frozen, name).__code__,
                     "Reused function implementation changed: " + name)
        need(api["train"].__globals__ is not vars(frozen) and
             api["verify_pair"] is verify_pair and api["recipe"]()["degrees"] == DEGREES[role],
             "Private adapter binding differs")
    example = {"batch_index": 0, "epoch": 1, "image_ids": ["untreated"],
               "image_tensor": {"sha256": "a" * 64}, "labels_by_image": {"untreated": {}},
               "consumed_tensor_sha256": "b" * 64}
    changed = deepcopy(example)
    changed["image_tensor"]["sha256"] = "c" * 64
    rejected("legacy_gate_still_rejects_different_pixels",
             lambda: frozen.verify_trace_pair([example], [changed]))
    need(frozen.verify_trace_pair([example], [example])["same_augmented_image_tensors"],
         "Legacy equality control failed")
    counts = {"train": [142, 3998, 7259, 737, 13], "val": [20, 664, 1227, 101, 3]}
    plan = {"roles": {role: [{"id": "fixture", "label_sha256": "a" * 64}] for role in ROLES},
            "counts": {role: deepcopy(counts) for role in ROLES}}
    verify_role_inputs(plan)
    changed_plan = deepcopy(plan)
    changed_plan["roles"]["candidate"][0]["label_sha256"] = "b" * 64
    rejected("different_source_label", lambda: verify_role_inputs(changed_plan))
    changed_plan = deepcopy(plan)
    changed_plan["counts"]["candidate"]["train"][1] = 3999
    rejected("uncorrected_source_census", lambda: verify_role_inputs(changed_plan))
    rejected("arbitrary_arm", lambda: recipe("rotation10"))
    rejected("arbitrary_mode", lambda: execution_recipe("resume"))
    budget = generated["per_arm_budget"]
    need([index for index in budget["optimizer_batch_indices"] if 36 <= index < 72] == [41, 49, 58, 68],
         "Frozen second-epoch optimizer positions differ")
    need(all(execution_recipe("cpu-prefix", role)["imgsz"] == 320 and
             execution_recipe("cpu-prefix", role)["batch"] == 2 for role in ROLES),
         "CPU prefix scope differs")

    # Fixed public labels define identities; synthetic outcomes exercise only
    # the common-availability arithmetic, never a recognition result.
    refs = _api()["read_refs"](ROOT)
    def fake_scorer(root, native, anchors):
        measurements = {"paired_changes": {ref: {head: {} for head in ("one2many", "one2one")} for ref in refs}}
        details = {"references": {}}
        for ref, gold in refs.items():
            details["references"][ref] = {}
            for role in ROLES:
                details["references"][ref][role] = {}
                for head in ("one2many", "one2one"):
                    cases, endpoint_index = [], 0
                    for image, targets in sorted(gold.items()):
                        for index, target in enumerate(targets):
                            outcomes = []
                            for slot, point in enumerate(target["keypoints"]):
                                if point[2] != 2:
                                    continue
                                available = endpoint_index == 0 or (endpoint_index == 1 and role == "candidate")
                                error = (10.0 if role == "reference" else 5.0 if endpoint_index == 0 else 20.0)
                                outcomes.append({"slot": slot, "available": available,
                                                 "error_px": error if available else None})
                                endpoint_index += 1
                            cases.append({"reference_id": image + "/R" + str(index + 1).zfill(3),
                                          "known_corner_outcomes": outcomes})
                    details["references"][ref][role][head] = {"cases": cases}
        return measurements, details
    measured, details = score_outputs(ROOT, {}, {}, _native=fake_scorer)
    for ref in refs:
        for head in ("one2many", "one2one"):
            row = measured["paired_changes"][ref][head]["common_endpoint_distance_comparison"]
            need((row["known_endpoint_opportunities"], row["usable_in_both"], row["reference_only"],
                  row["candidate_only"], row["neither"], row["improved"], row["worsened"]) ==
                 (1226, 1, 0, 1, 1224, 1, 0), "Common-endpoint identity/availability fixture differs")
            need(row["reference_errors_px"]["median"] == 10.0 and
                 row["candidate_errors_px"]["median"] == 5.0 and
                 row["mean_candidate_minus_reference_px"] == -5.0,
                 "Common-endpoint distances were mixed with conditional new availability")
            need(len(details["paired_endpoint_comparisons"][ref][head]) == 1226,
                 "Endpoint opportunity rows were dropped")
    with tempfile.TemporaryDirectory(prefix="r127-package-check-") as temporary:
        wrapping = _api()["package_fixture"](Path(temporary))
    retry = _run_pair_retry_fixture()
    need(set(vars(frozen)) == set(before) and all(vars(frozen)[key] is value for key, value in before.items()),
         "R127 changed the original frozen module globals")
    closure = local_source_files(ROOT)
    need(FROZEN_DRIVER in closure and TRACE_HELPER in closure and
         "scripts/run_training_rotation_r127.py" in closure, "Source closure omitted an adapter component")
    return {"schema": "training-rotation-r127-runner-check-v1", "status": "passed",
            "scope": "stdlib recipe/budget, immutable-source, isolated-adapter, source-label, common-endpoint and package fixtures",
            "legacy_module_globals_unchanged": True, "legacy_protocol_sha256": LEGACY_PROTOCOL_SHA,
            "frozen_driver_sha256": FROZEN_DRIVER_SHA, "source_closure_files": len(closure),
            "paired_budgets": {"batches_per_arm": 7200, "optimizer_updates_per_arm": 463,
                               "image_presentations_per_arm": 28400},
            "common_endpoint_fixture": {"references": 2, "heads": 2, "fixed_opportunities_each": 1226,
                                        "common_usable_each": 1, "candidate_only_each": 1},
            "negative_controls_rejected": negatives, "packaging_fixture": wrapping,
            "completed_run_retry_fixture": retry,
            "actual_loader_or_model_execution": False, "cpu_prefix_executed": False,
            "gpu_prefix_executed": False, "full_training_executed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("source-check", "prepare", "verify", "cpu-prefix", "trial",
        "train", "run-pair", "evaluate", "verify-evaluation", "package", "verify-package", "package-fixture",
        "check"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--source-revision")
    parser.add_argument("--script-sha256")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--inputs-dir", type=Path)
    parser.add_argument("--download-inputs", action="store_true")
    parser.add_argument("--role", choices=ROLES, default="candidate")
    parser.add_argument("--backup-dir", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        print(json.dumps(self_check(), indent=2, sort_keys=True))
        return
    need(args.work is not None, "--work is required")
    root, work = args.root.resolve(), args.work.resolve()
    contract = source_check(root, args.source_revision, args.script_sha256)
    if args.command == "source-check":
        return
    need(root != work and not work.is_relative_to(root) and not root.is_relative_to(work),
         "Source and work must be separate")
    api = _api(args.role)
    if args.command == "package-fixture":
        print(json.dumps(api["package_fixture"](work), indent=2))
        return
    backup = args.backup_dir.resolve() if args.backup_dir else None
    if backup is not None:
        need(all(backup != path and not backup.is_relative_to(path) and not path.is_relative_to(backup)
                 for path in (root, work)), "Backup, source and work must be separate")
        backup.mkdir(parents=True, exist_ok=True)
    if args.command == "verify-package":
        print(json.dumps(api["verify_package"](work), indent=2))
        return
    archive = args.archive.resolve() if args.archive else frozen.prior.obtain_archive(work / "cache/pr137")
    if args.command == "prepare":
        inputs = (args.inputs_dir or work / "cache/assets").resolve()
        if args.download_inputs:
            plan, _, _ = label_plan(root, archive)
            frozen.r47.obtain_inputs(root, inputs)
            frozen.cohort.obtain_supplementary(root, inputs, plan["roles"]["reference"])
        prepare(root, work, archive, inputs, contract)
    elif args.command == "verify":
        verify_stage(root, work, archive)
    elif args.command in ("cpu-prefix", "trial", "train"):
        plan = verify_stage(root, work, archive)
        api["restore_completed_backup"](root, work, backup, plan, args.role, args.command)
        train(root, work, archive, args.role, args.command)
        api["save_completed_backup"](root, work, backup, plan, args.role, args.command)
    elif args.command == "run-pair":
        run_pair(root, work, archive, backup)
    elif args.command in ("evaluate", "verify-evaluation", "package"):
        result = api[args.command.replace("-", "_")](root, work, archive)
        if args.command == "package":
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

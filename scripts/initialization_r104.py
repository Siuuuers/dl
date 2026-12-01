#!/usr/bin/env python3
"""Explicit, byte-verified initialization policies for the R104 paired study.

Both policies rebuild the same cassette Pose26 target and use the pinned native
compatible-tensor loader. Construction has its own CPU RNG scope so its random
draw count cannot silently shift the caller's augmentation stream. This module
does not resume optimizer state, run inference or choose a training schedule.
"""
from contextlib import contextmanager
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import random

VERSION = "8.4.182"
TARGET_YAML = "models/cassette_lower_yolo26s_pose.yaml"
TARGET_YAML_SHA = "f913eff210db1571926fdb3c3fc6a401a8125023005d51ecddfb0bdf330e54af"
INIT_SHA = {
    "reference": "e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e",
    "candidate": "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
}
INIT_NAMES = {"reference": "cassette_lower_epoch173.pt", "candidate": "yolo26s-pose.pt"}
NATIVE_SOURCE_SHA = {
    "nn/tasks.py": "1048ab8db7504e7c57a77d05bfbd855e9de0ef477e15a5aae8cdb7e8a958246a",
    "nn/modules/head.py": "b471bb8a39cc1e38672c20feaa8c28bdf43739adb8eafd14226807b34b31f3ee",
    "engine/model.py": "baff966d3f3340917e4dc5e434a8211f8532bec50d4e878b65679e8c733eb5b0",
    "models/yolo/pose/train.py": "5a5a0fe8f913209266e60ce9620e31c1faa39734493dad593cf4ed6b8af655d2",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def tensor_sha(tensor):
    """Hash dtype, shape and contiguous tensor bytes, including scalar buffers."""
    import torch
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode())
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def state_sha(state):
    return json_sha({name: tensor_sha(value) for name, value in sorted(state.items())})


def verify_native_sources():
    require(importlib.metadata.version("ultralytics") == VERSION,
            "R104 requires pinned Ultralytics " + VERSION)
    package = Path(importlib.util.find_spec("ultralytics").origin).parent
    for relative, expected in NATIVE_SOURCE_SHA.items():
        require(file_sha(package / relative) == expected, "Native initialization source differs: " + relative)
    return dict(NATIVE_SOURCE_SHA)


def architecture(model):
    """Describe structure and tensor schema, independent of learned values."""
    head = model.model[-1]
    schema = [{"name": name, "shape": list(t.shape), "dtype": str(t.dtype)}
              for name, t in sorted(model.state_dict().items())]
    modules = [{"name": name, "type": type(module).__module__ + "." + type(module).__qualname__}
               for name, module in model.named_modules()]
    return {
        "model": type(model).__name__, "head": type(head).__name__,
        "scale": model.yaml.get("scale"), "classes": head.nc,
        "keypoint_shape": list(head.kpt_shape), "end2end": bool(model.yaml.get("end2end")),
        "inference_one2one_enabled": bool(head.end2end),
        "one2one_branches_present": all(getattr(head, key, None) is not None for key in
            ("one2one_cv2", "one2one_cv3", "one2one_cv4", "one2one_cv4_kpts", "one2one_cv4_sigma")),
        "reg_max": head.reg_max, "input_channels": model.model[0].conv.in_channels,
        "strides": [int(v) for v in head.stride.tolist()],
        "parameter_elements": sum(p.numel() for p in model.parameters()),
        "parameter_tensors": len(list(model.parameters())),
        "buffer_tensors": len(list(model.buffers())),
        "state_tensors": len(schema), "tensor_schema_sha256": json_sha(schema),
        "module_structure_sha256": json_sha(modules),
    }


@contextmanager
def _isolated_cpu_seed(seed):
    import numpy as np
    import torch
    require(type(seed) is int and 0 <= seed < 2**32, "Seed must fit NumPy's integer seed range")
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.default_generator.manual_seed(seed)
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def _rng_sha():
    import numpy as np
    import torch
    numpy_state = np.random.get_state()
    return {
        "python": json_sha(random.getstate()),
        "numpy": json_sha([numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]]),
        "torch_cpu": tensor_sha(torch.random.get_rng_state()),
    }


def _source_contract(wrapper, role):
    source = wrapper.model
    shape = [2, 3] if role == "reference" else [17, 3]
    names = {0: "cassette_front" if role == "reference" else "person"}
    description = architecture(source)
    require(wrapper.task == "pose" and wrapper.names == names,
            "Initialization task or class identity differs")
    require(description["model"] == "PoseModel" and description["head"] == "Pose26"
            and description["scale"] == "s" and description["classes"] == 1
            and description["keypoint_shape"] == shape and description["end2end"]
            and description["one2one_branches_present"]
            and description["reg_max"] == 1 and description["input_channels"] == 3
            and description["strides"] == [8, 16, 32], "Initialization architecture differs")
    require(not source.is_fused(), "Training initialization must retain the unfused model")
    return {"task": wrapper.task, "names": names, "architecture": description}


def build_initialized_model(root, checkpoint, role, seed=46, verbose=False):
    """Return ``(native PoseModel on CPU, portable initialization receipt)``.

    The direct trainer must still set its ordinary task/loss attributes, create
    fresh optimizer/EMA state, and verify consumed training batches across arms.
    Source classifier tensors can transfer by shape although person and cassette
    semantics differ. This is an initialization-policy comparison, not a claim
    of backbone-only transfer or semantic equivalence of those logits.
    """
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import PoseModel

    require(role in INIT_SHA, "Unknown R104 initialization role")
    root, checkpoint = Path(root).resolve(), Path(checkpoint).resolve()
    yaml_path = root / TARGET_YAML
    require(checkpoint.is_file() and file_sha(checkpoint) == INIT_SHA[role],
            "Source checkpoint does not match the declared initialization policy")
    require(yaml_path.is_file() and file_sha(yaml_path) == TARGET_YAML_SHA,
            "Target architecture YAML does not match the frozen cassette model")
    native = verify_native_sources()
    caller_rng = _rng_sha()
    with _isolated_cpu_seed(seed):
        wrapper = YOLO(str(checkpoint), task="pose")
        source = wrapper.model.float().cpu()
        source_contract = _source_contract(wrapper, role)
        model = PoseModel(str(yaml_path), nc=1, ch=3, data_kpt_shape=[2, 3], verbose=verbose).float().cpu()
        model.names = {0: "cassette_front"}
        expected_architecture = architecture(model)
        require(model.yaml["backbone"] == source.yaml["backbone"]
                and model.yaml["head"] == source.yaml["head"],
                "Initializer family differs from the fixed target architecture")
        before = {name: tensor_sha(value) for name, value in model.state_dict().items()}
        source_state = source.state_dict()
        source_state_hash = state_sha(source_state)
        target_state = model.state_dict()
        compatible = {name for name, value in source_state.items()
                      if name in target_state and value.shape == target_state[name].shape}
        model.load(source, verbose=verbose)
        require(architecture(model) == expected_architecture,
                "Native transfer changed the final target architecture")
        require(model.names == {0: "cassette_front"}, "Native transfer changed cassette class semantics")
        require(state_sha(source_state) == source_state_hash, "Transfer mutated the loaded source tensor values")
        parameters = dict(model.named_parameters())
        target_state = model.state_dict()
        inventory = []
        for name, value in sorted(target_state.items()):
            copied = name in compatible
            expected = tensor_sha(source_state[name]) if copied else before[name]
            require(tensor_sha(value) == expected,
                    "Native transfer differs from compatible-copy/new-initialization contract: " + name)
            inventory.append({"name": name, "kind": "parameter" if name in parameters else "buffer",
                "shape": list(value.shape), "dtype": str(value.dtype),
                "status": "transferred" if copied else "newly_initialized",
                "source_shape": list(source_state[name].shape) if name in source_state else None,
                "value_sha256": expected})
        unused = [{"name": name, "shape": list(value.shape),
                   "reason": "shape_mismatch" if name in target_state else "absent_from_target"}
                  for name, value in sorted(source_state.items()) if name not in compatible]
        require(bool(compatible), "No pretrained tensors were transferred")
        require(role != "reference" or len(compatible) == len(target_state),
                "Supplied cassette control must transfer every target tensor")
        require(role != "candidate" or len(compatible) < len(target_state),
                "Generic human-pose source unexpectedly transfers the complete two-corner target")
        receipt = {
            "schema": "initialization-r104-v1", "role": role,
            "policy": "supplied_cassette" if role == "reference" else "original_generic_coco_pose",
            "source_filename": checkpoint.name, "source_sha256": INIT_SHA[role],
            "source_bytes": checkpoint.stat().st_size, "source_contract": source_contract,
            "source_state_sha256": source_state_hash,
            "target_yaml": TARGET_YAML, "target_yaml_sha256": TARGET_YAML_SHA,
            "native_sources_sha256": native, "ultralytics": VERSION, "torch": torch.__version__,
            "constructor_seed": seed, "constructor_device": "cpu", "precision": "float32",
            "final_architecture": expected_architecture,
            "transferred_tensors": len(compatible),
            "newly_initialized_tensors": len(target_state) - len(compatible),
            "tensor_inventory": inventory, "unused_source_tensors": unused,
            "initial_state_sha256": state_sha(target_state),
            "initial_parameters_sha256": state_sha(parameters),
            "initial_buffers_sha256": state_sha(dict(model.named_buffers())),
            "optimizer_state_loaded": False, "scheduler_state_loaded": False,
            "source_weights_unchanged": True, "target_architecture_unchanged_by_transfer": True,
            "native_compatible_tensor_values_verified": True,
            "generic_person_classifier_transfer_is_shape_compatible_not_semantically_equivalent": role == "candidate",
        }
    require(_rng_sha() == caller_rng, "Constructor changed caller CPU/Python/NumPy RNG state")
    receipt["caller_cpu_python_numpy_rng_preserved"] = True
    return model, receipt


def validate_initializers(root, reference, candidate, inputs, archive):
    """Check construction and a disposable finite update on a fixed small batch.

    Reuses the established two-photo/blank differentiation fixture. Its resize,
    single update and absent training scheduler are explicitly a software check,
    not the production training run or an accuracy experiment.
    """
    import gc
    import platform
    from types import SimpleNamespace
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.engine.trainer import BaseTrainer
    from check_partial_classification_r51 import make_batch
    from quality_focal_r61 import make_criterion, verify_native_sources as verify_loss_sources

    root = Path(root).resolve()
    verify_loss_sources()
    batch, sources = make_batch(root, Path(inputs), Path(archive))
    batch_hash = state_sha(batch)
    result = {
        "schema": "initialization-validation-r104-v1", "status": "passed",
        "scope": "CPU construction and disposable QFL/AdamW update on two real training photos resized to320x192 plus a synthetic blank. Not a recognition or full-schedule experiment.",
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "ultralytics": importlib.metadata.version("ultralytics"), "device": "cpu",
                    "cuda_available": torch.cuda.is_available(), "threads": torch.get_num_threads()},
        "source_files_sha256": {"scripts/" + name: file_sha(root / "scripts" / name) for name in
            ("initialization_r104.py", "check_partial_classification_r51.py", "quality_focal_r61.py")},
        "native_initialization_sources_sha256": verify_native_sources(),
        "native_loss_sources_sha256": verify_loss_sources(),
        "fixture": {"sources": sources, "shape": list(batch["img"].shape),
                    "targets": len(batch["cls"]), "synthetic_blank_images": 1,
                    "tensor_sha256": batch_hash,
                    "selection": "Existing R51/R61 guard's fixed new_000001 and new_000094 training photographs, not selected by current model outcomes."},
        "roles": {}, "model_constructions": 4, "real_batch_train_forwards": 2,
        "backward_calls": 2, "optimizer_updates": 2, "checkpoints_written": 0,
        "initialization_only_repeats_have_no_updates": True,
        "native_constructor_stride_calibration_forwards_excluded_from_real_batch_count": True,
    }
    for role, path in (("reference", reference), ("candidate", candidate)):
        model, receipt = build_initialized_model(root, path, role, seed=46)
        repeat_model, repeat = build_initialized_model(root, path, role, seed=46)
        require(receipt["initial_state_sha256"] == repeat["initial_state_sha256"],
                "Repeated constructor differs under identical seed")
        require(receipt["tensor_inventory"] == repeat["tensor_inventory"],
                "Repeated initialization transfer inventory differs")
        del repeat_model, repeat
        gc.collect()
        model.args = get_cfg(overrides={"epochs": 200, "batch": 4, "imgsz": 320,
                                      "lr0": .001, "warmup_bias_lr": .001, "amp": False})
        model.train().requires_grad_(True)
        model.criterion = make_criterion(model, 2)
        optimizer = BaseTrainer.build_optimizer(SimpleNamespace(args=model.args, data={"nc": 1}),
            model, name="AdamW", lr=.001, momentum=.937, decay=.0005)
        consumed = {name: tensor.clone() for name, tensor in batch.items()}
        require(state_sha(consumed) == batch_hash, "Finite-update arms consumed different tensors")
        before_parameters = state_sha(dict(model.named_parameters()))
        optimizer.zero_grad(set_to_none=True)
        loss, items = model(consumed)
        require(isinstance(items, dict) and bool(items), "Native loss items must be a named dictionary")
        require(bool(torch.isfinite(loss).all()) and all(bool(torch.isfinite(v).all()) for v in items.values()),
                "Nonfinite initialization loss")
        loss.sum().backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        require(gradients and all(bool(torch.isfinite(g).all()) for g in gradients),
                "Nonfinite or absent initialization gradients")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.)
        require(bool(torch.isfinite(norm)) and float(norm) > 0, "No finite nonzero gradient")
        optimizer.step()
        require(all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()),
                "Nonfinite state after the disposable optimizer update")
        after_parameters = state_sha(dict(model.named_parameters()))
        require(after_parameters != before_parameters, "Disposable optimizer step did not change weights")
        require(file_sha(path) == INIT_SHA[role], "The source checkpoint file changed")
        receipt["repeat_initial_state_bitwise_equal"] = True
        receipt["finite_update"] = {
            "consumed_tensor_sha256": batch_hash, "training_mode": True,
            "criterion": type(model.criterion).__name__, "focal_beta": 2,
            "native_one2one_loss_items": {name: float(v.detach()) for name, v in items.items()},
            "loss_sum": float(loss.detach().sum()), "gradient_tensors": len(gradients),
            "gradient_norm_before_clip": float(norm), "clip_max_norm": 10.,
            "optimizer": "native_parameter_grouped_AdamW", "learning_rate": .001,
            "momentum_beta1": .937, "weight_decay": .0005,
            "optimizer_updates": 1, "parameters_changed": True,
            "parameters_before_sha256": before_parameters, "parameters_after_sha256": after_parameters,
            "finite_loss_gradients_and_final_state": True,
            "production_schedule_or_convergence_test": False, "source_file_unchanged": True,
        }
        result["roles"][role] = receipt
        del model, optimizer, loss, items, gradients, consumed
        gc.collect()
    a, b = result["roles"]["reference"], result["roles"]["candidate"]
    require(a["final_architecture"] == b["final_architecture"], "Arm target architectures differ")
    require(a["initial_state_sha256"] != b["initial_state_sha256"], "Initializer contrast disappeared")
    require(state_sha(batch) == batch_hash, "Finite-update check mutated the shared source batch")
    result["same_final_architecture"] = True
    result["paired_initial_states_intentionally_different"] = True
    result["same_consumed_fixture_tensors"] = True
    return result


def main():
    import argparse
    import torch
    parser = argparse.ArgumentParser(description="Validate both R104 initializer policies without full training")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Preserve an existing initializer validation receipt")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result = validate_initializers(args.root, args.reference, args.candidate, args.inputs, args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "optimizer_updates": result["optimizer_updates"],
        "same_final_architecture": result["same_final_architecture"],
        "transferred": {role: r["transferred_tensors"] for role, r in result["roles"].items()},
        "new": {role: r["newly_initialized_tensors"] for role, r in result["roles"].items()}}, indent=2))


if __name__ == "__main__":
    main()

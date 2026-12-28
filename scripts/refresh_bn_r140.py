"""One TRAIN-only population-moment BatchNorm refresh; no optimizer or labels.

Only BN running_mean/running_var may change. Every BN must run exactly once
per batch. All counts use the actual BN input (N and every spatial dimension),
not the outer image count. Native running_var is unbiased; undo its Bessel
correction before pooling. Float64 shifted second moments avoid cancellation.

This is one fixed simultaneous refresh: later layers observe activations
normalized by earlier layers' current batch statistics, not by final pooled
statistics. No iterative or per-layer recalibration is implemented.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable, Iterable, Sequence

import torch
from torch import nn


STAGING_SHA256 = "cf426fddc85e7f37763602f60b04f08beeda69efa39663cb4fd89ccb129547d5"
_CACHE_NAMES = ("shape", "anchors", "strides")
_LOCAL_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


@dataclass(frozen=True)
class CalibrationBatch:
    image_ids: tuple[str, ...]
    tensor: torch.Tensor


def _need(condition, message):
    if not condition:
        raise RuntimeError(message)


def tensor_sha256(tensor):
    value = tensor.detach().cpu().contiguous()
    h = hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode())
    h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _tensor_records(modules):
    records = []
    for name, module in modules:
        for kind in ("_parameters", "_buffers"):
            for key, value in getattr(module, kind).items():
                records.append((name, module, kind, key, value))
    return records


def _state_digest(records, excluded):
    h = hashlib.sha256()
    for name, module, kind, key, value in records:
        if (id(module), key) in excluded:
            continue
        h.update(json.dumps([name, kind, key], separators=(",", ":")).encode())
        h.update(("None" if value is None else tensor_sha256(value)).encode())
    return h.hexdigest()


def refresh_batchnorm_population(
    model: nn.Module,
    batches: Iterable[CalibrationBatch],
    *,
    expected_ids: Sequence[str],
    batch_size: int = 4,
    expected_bn_layers: int | None = None,
    on_batch: Callable[[dict], None] | None = None,
) -> dict:
    """Refresh in place, transactionally; return a JSON-serializable ledger.

    Inputs must already be clean model tensors. Supply exact TRAIN identities
    in their fixed order. Parameters, gradients, registered buffers other than
    BN means/vars, module training flags, BN momentum/counters and native head
    shape/anchor caches are preserved. Any exception restores original means
    and variances too. No mixed precision, gradient or optimizer step is used.
    """
    expected_ids = tuple(expected_ids)
    _need(expected_ids and len(set(expected_ids)) == len(expected_ids), "Expected identities must be unique")
    _need(batch_size > 0, "Invalid batch size")
    modules = list(model.named_modules())
    aliases = list(model.named_modules(remove_duplicate=False))
    bn = [(name, module) for name, module in modules if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    _need(bool(bn), "No BatchNorm modules")
    if expected_bn_layers is not None:
        _need(len(bn) == expected_bn_layers, "BatchNorm layer count differs")
    for name, module in bn:
        _need(type(module) in _LOCAL_BN_TYPES, "Unsupported or synchronized BN: " + name)
        _need(sum(other is module for _, other in aliases) == 1, "Aliased/reused BN: " + name)
        _need(module.track_running_stats and module.running_mean is not None and
              module.running_var is not None and module.num_batches_tracked is not None,
              "Untracked BN: " + name)
        _need(module.running_mean.dtype in (torch.float32, torch.float64), "BN statistics must be FP32/FP64: " + name)
        _need(bool(torch.isfinite(module.running_mean).all()) and bool(torch.isfinite(module.running_var).all()) and
              bool((module.running_var >= 0).all()), "Invalid original BN statistics: " + name)

    records = _tensor_records(modules)
    _need(all(value is None or value.layout == torch.strided for *_, value in records), "Unsupported state tensor layout")
    snapshots = {id(value): value.detach().cpu().clone() for *_, value in records if value is not None}
    mappings = [(module, kind, dict(getattr(module, kind))) for _, module in modules for kind in ("_parameters", "_buffers")]
    flags = [(module, module.training) for _, module in modules]
    parameters = [(parameter, parameter.requires_grad, parameter.grad,
                   None if parameter.grad is None else parameter.grad.detach().cpu().clone())
                  for parameter in model.parameters()]
    momenta = [(module, module.momentum) for _, module in bn]
    caches = [(module, key, key in vars(module), getattr(module, key),
               getattr(module, key).detach().clone() if isinstance(getattr(module, key), torch.Tensor) else None)
              for _, module in modules for key in _CACHE_NAMES if hasattr(module, key)]
    allowed = {(id(module), key) for _, module in bn for key in ("running_mean", "running_var")}
    temporary = allowed | {(id(module), "num_batches_tracked") for _, module in bn}
    state_before = _state_digest(records, allowed)
    hooks, seen, active, ledger = [], {}, None, []
    accum = {name: {"count": 0, "calls": 0, "origin": None, "first": None, "second": None,
                    "batch_elements": [], "input_shapes": [], "batch_moments": []} for name, _ in bn}
    committed = False
    final_stats = {}
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None

    def before_bn(name, module, args):
        _need(active is not None and name not in seen, "Reused BN within one batch: " + name)
        _need(module.training and module.momentum == 1.0 and module.track_running_stats,
              "BN refresh mode changed: " + name)
        _need(args and isinstance(args[0], torch.Tensor), "BN input is not a tensor: " + name)
        x = args[0]
        _need(x.ndim >= 2 and x.shape[1] == module.num_features and x.numel() > 0,
              "BN channel/input contract differs: " + name)
        n = x.numel() // x.shape[1]
        _need(n > 1, "BN needs more than one reduced element: " + name)
        seen[name] = (int(n), tuple(x.shape))

    def after_bn(name, module, args, output):
        n, shape = seen[name]
        mean = module.running_mean.detach().to(device="cpu", dtype=torch.float64)
        unbiased = module.running_var.detach().to(device="cpu", dtype=torch.float64)
        _need(bool(torch.isfinite(mean).all()) and bool(torch.isfinite(unbiased).all()) and
              bool((unbiased >= 0).all()), "Nonfinite/negative batch BN statistics: " + name)
        row = accum[name]
        if row["origin"] is None:
            row["origin"] = mean.clone()
            row["first"] = torch.zeros_like(mean)
            row["second"] = torch.zeros_like(mean)
        delta = mean - row["origin"]
        population_var = unbiased * ((n - 1) / n)
        row["first"].add_(delta, alpha=n)
        row["second"].add_(population_var + delta.square(), alpha=n)
        row["count"] += n
        row["calls"] += 1
        row["batch_elements"].append(n)
        row["input_shapes"].append(list(shape))
        row["batch_moments"].append({"elements_per_channel": n, "mean": mean.tolist(),
                                     "native_unbiased_variance": unbiased.tolist()})

    try:
        for module, _ in flags:
            module.training = False
        for parameter, *_ in parameters:
            parameter.requires_grad_(False)
        for name, module in bn:
            module.training, module.momentum = True, 1.0
            hooks.append(module.register_forward_pre_hook(lambda mod, args, name=name: before_bn(name, mod, args)))
            hooks.append(module.register_forward_hook(lambda mod, args, out, name=name: after_bn(name, mod, args, out)))
        offset = 0
        with torch.no_grad():
            for index, batch in enumerate(batches):
                ids = tuple(batch.image_ids)
                planned = expected_ids[offset:offset + batch_size]
                _need(planned and ids == planned, "Batch identity/order/size differs from fixed manifest")
                x = batch.tensor
                _need(isinstance(x, torch.Tensor) and x.ndim >= 2 and x.shape[0] == len(ids) and
                      x.is_floating_point() and bool(torch.isfinite(x).all()), "Invalid calibration tensor")
                seen.clear()
                active = index
                model(x)
                active = None
                _need(set(seen) == set(accum), "Unused BN modules: " + ", ".join(sorted(set(accum) - set(seen))))
                _need(all(accum[name]["calls"] == index + 1 for name in accum), "BN post-hook count differs")
                _need([(name, id(module)) for name, module in model.named_modules()] ==
                      [(name, id(module)) for name, module in modules], "Module topology changed")
                ledger.append({"index": index, "image_ids": list(ids), "input_shape": list(x.shape),
                               "input_sha256": tensor_sha256(x)})
                offset += len(ids)
                if on_batch is not None:
                    on_batch({"completed_batches": index + 1, "completed_images": offset,
                              "total_batches": (len(expected_ids) + batch_size - 1) // batch_size,
                              "total_images": len(expected_ids)})
            _need(offset == len(expected_ids), "Incomplete calibration cohort")
            for module, kind, mapping in mappings:
                current = getattr(module, kind)
                _need(current.keys() == mapping.keys() and all(current[key] is value for key, value in mapping.items()),
                      "Registered state identity changed")
            for name, module, kind, key, value in records:
                if value is not None and (id(module), key) not in temporary:
                    _need(tensor_sha256(value) == tensor_sha256(snapshots[id(value)]), "Non-BN state changed: " + name + "." + key)
            for parameter, _, grad, grad_copy in parameters:
                _need(parameter.grad is grad and (grad is None or tensor_sha256(grad) == tensor_sha256(grad_copy)),
                      "Parameter gradient changed")
            for name, module in bn:
                row = accum[name]
                shift = row["first"] / row["count"]
                second = row["second"] / row["count"]
                mean = row["origin"] + shift
                variance = second - shift.square()
                tolerance = 64 * torch.finfo(torch.float64).eps * (second.abs() + shift.square() + 1)
                _need(bool(torch.isfinite(mean).all()) and bool(torch.isfinite(variance).all()) and
                      bool((variance >= -tolerance).all()), "Invalid pooled BN statistics: " + name)
                row["raw_pooled_variance_min"] = float(variance.min())
                row["clamped_negative_channels"] = int((variance < 0).sum())
                row["roundoff_tolerance_max"] = float(tolerance.max())
                variance = variance.clamp_min(0)
                converted = (mean.to(module.running_mean), variance.to(module.running_var))
                _need(all(bool(torch.isfinite(value).all()) for value in converted), "Pooled BN cast overflow: " + name)
                final_stats[name] = converted
            committed = True
    finally:
        for hook in hooks:
            hook.remove()
        with torch.no_grad():
            for module, kind, mapping in mappings:
                getattr(module, kind).clear()
                getattr(module, kind).update(mapping)
            for _, module, _, key, value in records:
                if value is not None:
                    value.copy_(snapshots[id(value)].to(value))
            if committed:
                for name, module in bn:
                    module.running_mean.copy_(final_stats[name][0])
                    module.running_var.copy_(final_stats[name][1])
            for parameter, requires_grad, grad, grad_copy in parameters:
                parameter.requires_grad_(requires_grad)
                parameter.grad = grad
                if grad is not None:
                    grad.copy_(grad_copy.to(grad))
            for module, momentum in momenta:
                module.momentum = momentum
            for module, training in flags:
                module.training = training
            for module, key, own, value, value_copy in caches:
                if value_copy is not None:
                    # Baseline inference can leave these caches as inference
                    # tensors; no_grad alone cannot legally write those.
                    with torch.inference_mode():
                        value.copy_(value_copy)
                if own:
                    setattr(module, key, value)
                else:
                    vars(module).pop(key, None)
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

    state_after = _state_digest(records, allowed)
    _need(state_after == state_before, "Non-running-stat state restoration failed")
    layers = []
    for name, module in bn:
        row = accum[name]
        layers.append({"name": name, "channels": module.num_features, "calls": row["calls"],
                       "elements_per_channel": row["count"], "batch_elements": row["batch_elements"],
                       "input_shapes": row["input_shapes"], "batch_moments": row["batch_moments"],
                       "raw_pooled_variance_min": row["raw_pooled_variance_min"],
                       "clamped_negative_channels": row["clamped_negative_channels"],
                       "roundoff_tolerance_max": row["roundoff_tolerance_max"],
                       "mean_before_sha256": tensor_sha256(snapshots[id(module.running_mean)]),
                       "variance_before_sha256": tensor_sha256(snapshots[id(module.running_var)]),
                       "mean_after_sha256": tensor_sha256(module.running_mean),
                       "variance_after_sha256": tensor_sha256(module.running_var),
                       "pooled_mean_float64": (row["origin"] + row["first"] / row["count"]).tolist(),
                       "pooled_population_variance_float64":
                           (row["second"] / row["count"] - (row["first"] / row["count"]).square()).clamp_min(0).tolist()})
    return {"schema": "r140-bn-population-refresh-v1", "status": "complete", "images": len(expected_ids),
            "batches": len(ledger), "batch_size": batch_size, "batch_sizes": [len(row["image_ids"]) for row in ledger],
            "optimizer_updates": 0, "parameter_updates": 0, "labels_read": False, "bn_layers": len(bn),
            "aggregation": "float64 element-weighted shifted first/second moments; native unbiased variance corrected by (n-1)/n",
            "simultaneous_bn_train_mode": True, "non_running_state_sha256_before": state_before,
            "non_running_state_sha256_after": state_after, "non_running_state_unchanged": True,
            "module_flags_momentum_counters_restored": True, "batches_ledger": ledger, "layers": layers}


def refresh_r133_train(model: nn.Module, images_dir: Path | str, staging_path: Path | str) -> dict:
    """Exact 142-image TRAIN procedure with clean R133 preprocessing, batch4/final2.

    Caller supplies an authenticated, unfused FP32 R127 model. This function
    never loads weights, reads labels/DEV pixels, performs evaluation or saves a
    checkpoint. The returned audit must be retained with the caller's provenance.
    """
    import cv2
    import numpy as np
    from ultralytics.data.augment import LetterBox

    staging_bytes = Path(staging_path).read_bytes()
    _need(hashlib.sha256(staging_bytes).hexdigest() == STAGING_SHA256, "R133 staging identity differs")
    entries = json.loads(staging_bytes)["roles"]["candidate"]
    _need(len(entries) == 162 and len({row["id"] for row in entries}) == 162, "Staging membership differs")
    rows = sorted((row for row in entries if row["split"] == "train"), key=lambda row: row["id"])
    _need(len(rows) == 142, "Expected exactly 142 TRAIN photographs")
    parameters = list(model.parameters())
    _need(parameters and all(p.dtype == torch.float32 and p.device == parameters[0].device for p in parameters),
          "Expected one-device FP32 model")
    device = parameters[0].device
    letterbox = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)

    def batches():
        for offset in range(0, len(rows), 4):
            tensors, ids = [], []
            for row in rows[offset:offset + 4]:
                path = Path(images_dir) / Path(row["image"]).name
                _need(path.stem == row["id"] and hashlib.sha256(path.read_bytes()).hexdigest() == row["image_sha256"],
                      "TRAIN image identity differs: " + row["id"])
                raster = cv2.imread(str(path))
                _need(raster is not None and raster.shape == (720, 1280, 3) and raster.dtype == np.uint8,
                      "Original raster differs: " + row["id"])
                processed = letterbox(image=raster)
                x = torch.from_numpy(np.ascontiguousarray(processed[:, :, ::-1].transpose(2, 0, 1))).float() / 255
                _need(tuple(x.shape) == (3, 736, 1280), "R133 clean input shape differs")
                tensors.append(x)
                ids.append(row["id"])
            yield CalibrationBatch(tuple(ids), torch.stack(tensors).to(device))

    head = model.model[-1]
    _need(type(head).__name__ == "Pose26", "Expected unfused R127 Pose26 head")
    old_end2end = head.end2end
    try:
        head.end2end = False
        result = refresh_batchnorm_population(model, batches(), expected_ids=[row["id"] for row in rows],
                                             batch_size=4, expected_bn_layers=126,
                                             on_batch=lambda row: print(json.dumps({"phase": "calibration", **row}), flush=True))
    finally:
        head.end2end = old_end2end
    result.update({"source_split": "train", "staging_sha256": STAGING_SHA256,
                   "preprocessing": "native LetterBox1280 auto stride32 scaleupFalse; BGR to RGB CHW FP32/255; 736x1280",
                   "train_order": [row["id"] for row in rows], "dev_images_read": 0})
    return result

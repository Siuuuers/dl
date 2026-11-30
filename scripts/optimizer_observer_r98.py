#!/usr/bin/env python3
"""Passive, bounded observation of the native FP32 AdamW optimizer boundary.

This module never forwards a model, computes a loss/Jacobian, or changes an
optimizer equation. It wraps the existing unscale/clip/step/zero/EMA boundary.
Only selected one-to-one classifier tensors are retained; all other parameter
copies are temporary and used solely for actual group-delta statistics.

The driver must report each contributing batch and supply detached Jacobians
from its existing graph. A Jacobian projection here is explicitly a classifier
projection at fixed detached features, not a full next-forward logit change.
Enabled AMP, concurrent boundaries, optimizer closures, sparse gradients and
non-FP32 model parameters are outside this deliberately narrow contract.
"""
from __future__ import annotations

from functools import wraps
import hashlib
import inspect
import json
import math
import threading
from typing import Any, Callable, Mapping

import torch


SCHEMA = "native-optimizer-observer-r98-v1"
PROJECTION_NAME = "classifier_fixed_feature_first_order_projection"
_MISSING = object()
_CLIP_OWNER = None


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu", copy=True)


def _number(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        require(value.numel() == 1, "Only scalar optimizer settings belong in JSON")
        value = value.detach().item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    value = _number(value)
    json.dumps(value, allow_nan=False)
    return value


def _fingerprint(function: Callable) -> dict:
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        source = None
    return {"module": function.__module__, "qualname": function.__qualname__,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest() if source else None}


def _state_hash(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        tensor = _cpu(tensor).contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _steps(optimizer, named_parameters) -> dict:
    """Read scalar state without creating missing optimizer-state entries."""
    result, by_device = {}, {}
    for name, parameter in named_parameters:
        step = optimizer.state.get(parameter, {}).get("step")
        if isinstance(step, torch.Tensor):
            by_device.setdefault(step.device, []).append((name, step.detach()))
        else:
            result[name] = None if step is None else float(step)
    for pairs in by_device.values():
        values = torch.stack([step.reshape(()) for _, step in pairs]).cpu().tolist()
        result.update((name, float(value)) for (name, _), value in zip(pairs, values))
    return result


def _gradient_stats(groups, names) -> list[dict]:
    """FP64 reductions of the actual gradients; not the native clip return."""
    result = []
    for index, group in enumerate(groups):
        gradients = [p.grad.detach() for p in group["params"] if p.grad is not None]
        require(all(g.layout == torch.strided for g in gradients), "Sparse gradients are unsupported")
        squares = [g.to(torch.float64).square().sum() for g in gradients]
        square_sum = float(torch.stack(squares).sum().cpu()) if squares else 0.0
        result.append({"index": index, "label": str(group.get("param_group", index)),
                       "gradient_parameter_count": len(gradients),
                       "gradient_element_count": sum(g.numel() for g in gradients),
                       "gradient_l2_fp64": _number(math.sqrt(square_sum)),
                       "finite": math.isfinite(square_sum),
                       "gradient_parameter_names": [names[id(p)] for p in group["params"] if p.grad is not None]})
    return result


def _combined_norm(groups, key):
    values = [row[key] for row in groups]
    return _number(math.sqrt(sum(value * value for value in values))) if all(isinstance(x, (int, float)) for x in values) else "nonfinite"


class NativeOptimizerObserver:
    """Reversible observer for one native trainer, optimizer and disabled scaler.

    ``sink(record, tensors)`` receives each completed boundary, with an empty
    tensor dict at unselected indices. Without a sink, selected tensor mappings
    remain in ``snapshots[index]``. Records contain JSON-safe metadata only.
    No automatic flush of pending native accumulation is performed at exit.
    """

    def __init__(self, trainer, *, capture_updates=(5, 40, 80),
                 classifier_prefix="model.23.one2one_cv3.", sink=None):
        self.trainer, self.optimizer, self.scaler = trainer, trainer.optimizer, trainer.scaler
        self.capture_updates = tuple(sorted(set(capture_updates)))
        require(all(type(index) is int and index > 0 for index in self.capture_updates), "Invalid capture indices")
        self.classifier_prefix, self.sink = classifier_prefix, sink
        self.named_parameters = list(trainer.model.named_parameters())
        self.names = {id(parameter): name for name, parameter in self.named_parameters}
        self.classifier = {name: parameter for name, parameter in self.named_parameters
                           if name.startswith(classifier_prefix)}
        require(bool(self.classifier), "Classifier parameter prefix matched nothing")
        self.records, self.snapshots, self.failures = [], {}, []
        self._pending_batches, self._pending_projections = [], []
        self._attempts, self._unscoped_invocations = 0, 0
        self._active, self._installed = None, False
        self._attributes, self._hooks = [], []
        self._last_batch_index = -1

    @property
    def next_update_index(self):
        return self._attempts + 1

    @property
    def pending_batch_count(self):
        return len(self._pending_batches)

    @property
    def will_capture_next_update(self):
        return self.next_update_index in self.capture_updates

    def _validate_runtime(self):
        require(not self.scaler.is_enabled(), "R98 supports disabled AMP only; enabled GradScaler is unsupported")
        require(not bool(getattr(self.trainer, "amp", False)), "R98 requires trainer.amp=False")
        require(isinstance(self.optimizer, torch.optim.AdamW), "R98 requires native torch AdamW")
        require(all(parameter.dtype == torch.float32 for _, parameter in self.named_parameters),
                "R98 requires FP32 model parameters")
        devices = {parameter.device for _, parameter in self.named_parameters}
        require(len(devices) == 1, "R98 is single-device only")
        parameters = [p for group in self.optimizer.param_groups for p in group["params"]]
        require(len({id(p) for p in parameters}) == len(parameters)
                and {id(p) for p in parameters} == set(self.names),
                "Optimizer must contain each model parameter exactly once")
        require(not any(group.get("differentiable") or group.get("capturable")
                        for group in self.optimizer.param_groups), "Differentiable/captured optimizer is unsupported")

    def record_batch(self, metadata: Mapping):
        require(self._installed and self._active is None, "Record batches only outside an installed optimizer boundary")
        require(not self._pending_projections, "Projection inputs must come from the final contributing batch")
        record = _json(metadata)
        require(all(key in record for key in ("batch_id", "global_batch_index", "branch_schedule")),
                "Batch metadata requires batch_id, global_batch_index and branch_schedule")
        index = record["global_batch_index"]
        require(type(index) is int and index > self._last_batch_index, "Global batch indices must strictly increase")
        require(isinstance(record["branch_schedule"], dict), "branch_schedule must be a mapping")
        criterion = getattr(self.trainer.model, "criterion", None)
        if criterion is not None and all(hasattr(criterion, key) for key in ("updates", "o2m", "o2o")):
            live = {"updates": int(criterion.updates), "one2many": float(criterion.o2m), "one2one": float(criterion.o2o)}
            require(all(record["branch_schedule"].get(key) == value for key, value in live.items()),
                    "Reported branch schedule differs from live criterion")
            record["live_branch_schedule"] = live
        record["live_accumulate"] = int(self.trainer.accumulate)
        self._pending_batches.append(record)
        self._last_batch_index = index

    def record_classifier_projection(self, identity, jacobian_by_name, *, logit_value=None, metadata=None):
        """Accept, never calculate, a detached Jacobian from the existing graph.

        ``jacobian_by_name=None`` records a preselected target without an owner;
        it is never replaced by another, prediction-selected target.
        """
        require(self._installed and self._active is None and self._pending_batches, "Projection lacks current batch")
        require(self.will_capture_next_update, "Projection requested at an unselected boundary")
        require(len(self._pending_projections) < 3, "At most three preselected targets per boundary")
        record = {"identity": _json(identity), "metadata": _json(metadata or {}),
                  "batch_id": self._pending_batches[-1]["batch_id"],
                  "global_batch_index": self._pending_batches[-1]["global_batch_index"],
                  "pre_step_logit": _number(logit_value), "jacobian": None}
        if jacobian_by_name is not None:
            require(set(jacobian_by_name) == set(self.classifier), "Jacobian must name the entire classifier block")
            copied = {}
            for name, value in jacobian_by_name.items():
                if value is not None:
                    require(not value.requires_grad and value.shape == self.classifier[name].shape
                            and value.dtype == torch.float32 and value.layout == torch.strided,
                            "Jacobian must be detached, FP32, dense, and parameter-shaped")
                    copied[name] = _cpu(value)
                else:
                    copied[name] = None
            record["jacobian"] = copied
        self._pending_projections.append(record)

    def _replace(self, owner, name, replacement):
        self._attributes.append((owner, name, owner.__dict__.get(name, _MISSING)))
        setattr(owner, name, replacement)

    def install(self):
        require(not self._installed, "Observer is already installed")
        self._validate_runtime()
        original_boundary = self.trainer.optimizer_step
        original_unscale, original_step = self.scaler.unscale_, self.scaler.step
        self.native_sources = {"trainer_optimizer_step": _fingerprint(original_boundary),
                               "clip_grad_norm": _fingerprint(torch.nn.utils.clip_grad_norm_),
                               "adamw_step": _fingerprint(self.optimizer.step)}

        @wraps(original_boundary)
        def boundary(*args, **kwargs):
            return self._observe_boundary(original_boundary, args, kwargs)

        @wraps(original_unscale)
        def unscale(optimizer, *args, **kwargs):
            result = original_unscale(optimizer, *args, **kwargs)
            if self._active is not None:
                require(optimizer is self.optimizer, "Unexpected optimizer at unscale boundary")
                active = self._active
                active["events"].append("unscale")
                active["record"]["gradient_groups_before_clip"] = _gradient_stats(optimizer.param_groups, self.names)
                active["record"]["full_gradient_l2_fp64_before_clip"] = _combined_norm(
                    active["record"]["gradient_groups_before_clip"], "gradient_l2_fp64")
                self._capture_gradients("gradient_before_clip")
            return result

        @wraps(original_step)
        def step(optimizer, *args, **kwargs):
            if self._active is None:
                return original_step(optimizer, *args, **kwargs)
            require(optimizer is self.optimizer and not args and not kwargs,
                    "Unexpected optimizer or closure at scaler.step boundary")
            self._before_step()
            result = original_step(optimizer)
            self._after_step()
            return result

        self._replace(self.trainer, "optimizer_step", boundary)
        self._replace(self.scaler, "unscale_", unscale)
        self._replace(self.scaler, "step", step)

        def pre_hook(optimizer, args, kwargs):
            if self._active is None:
                self._unscoped_invocations += 1
            else:
                self._active["record"]["optimizer_step_invocations"] += 1

        def post_hook(optimizer, args, kwargs):
            if self._active is not None:
                self._active["record"]["optimizer_step_completions"] += 1

        self._hooks = [self.optimizer.register_step_pre_hook(pre_hook),
                       self.optimizer.register_step_post_hook(post_hook)]
        self._installed = True
        return self

    def close(self):
        require(self._active is None, "Cannot detach during an optimizer boundary")
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        for owner, name, previous in reversed(self._attributes):
            if previous is _MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, previous)
        self._attributes.clear()
        self._installed = False

    def __enter__(self):
        return self.install()

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def _capture_gradients(self, stage):
        active = self._active
        if active["selected"]:
            for name, parameter in self.classifier.items():
                if parameter.grad is not None:
                    active["tensors"][f"{stage}/{name}"] = _cpu(parameter.grad)

    def _capture_moments(self, stage):
        active = self._active
        if not active["selected"]:
            return
        inventory = {}
        for name, parameter in self.classifier.items():
            state = self.optimizer.state.get(parameter, {})
            inventory[name] = sorted(state)
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    active["tensors"][f"{stage}/{name}/{key}"] = _cpu(value)
                else:
                    active["record"].setdefault("optimizer_state_non_tensors", {}).setdefault(stage, {})[name + "/" + key] = _json(value)
        active["record"][stage + "_keys"] = inventory

    def _ema_state(self, stage):
        ema = getattr(self.trainer, "ema", None)
        record = {"present": ema is not None, "enabled": bool(getattr(ema, "enabled", False)),
                  "updates": int(ema.updates) if ema is not None else None}
        if ema is not None and self._active["selected"]:
            record["full_state_sha256"] = _state_hash(ema.ema)
            for name, parameter in ema.ema.named_parameters():
                if name in self.classifier:
                    self._active["tensors"][f"ema_{stage}/{name}"] = _cpu(parameter)
        return record

    def _before_step(self):
        active, optimizer = self._active, self.optimizer
        active["events"].append("scaler_step")
        record = active["record"]
        record["gradient_groups_after_clip"] = _gradient_stats(optimizer.param_groups, self.names)
        record["full_gradient_l2_fp64_after_clip"] = _combined_norm(record["gradient_groups_after_clip"], "gradient_l2_fp64")
        record["parameter_groups"] = [{**_json({k: v for k, v in group.items() if k != "params"}),
                                       "index": index, "parameter_names": [self.names[id(p)] for p in group["params"]]}
                                      for index, group in enumerate(optimizer.param_groups)]
        active["parameters_before"] = {name: _cpu(parameter) for name, parameter in self.named_parameters}
        active["steps_before"] = _steps(optimizer, self.named_parameters)
        self._capture_gradients("gradient_after_clip")
        self._capture_moments("optimizer_before")
        if active["selected"]:
            for name in self.classifier:
                active["tensors"][f"parameter_before/{name}"] = active["parameters_before"][name]
            errors = []
            for name in self.classifier:
                before = active["tensors"].get(f"gradient_before_clip/{name}")
                after = active["tensors"].get(f"gradient_after_clip/{name}")
                require((before is None) == (after is None), "Gradient presence changed during clipping")
                if before is not None:
                    expected = before * active["tensors"]["clip/coefficient"]
                    errors.append(float((expected.to(torch.float64) - after.to(torch.float64)).abs().max()))
            record["classifier_clipping_reconstruction_max_abs_error"] = _number(max(errors, default=0.0))

    def _after_step(self):
        active, record = self._active, self._active["record"]
        before, before_steps = active.pop("parameters_before"), active.pop("steps_before")
        after_steps = _steps(self.optimizer, self.named_parameters)
        groups, changed_count, advanced_count = [], 0, 0
        for index, group in enumerate(self.optimizer.param_groups):
            square_sum, maximum, changed = 0.0, 0.0, 0
            for parameter in group["params"]:
                name, after = self.names[id(parameter)], _cpu(parameter)
                delta = after.to(torch.float64) - before[name].to(torch.float64)
                square_sum += float(delta.square().sum())
                maximum = max(maximum, float(delta.abs().max()) if delta.numel() else 0.0)
                changed += int(not torch.equal(after, before[name]))
                advanced_count += int(after_steps[name] is not None and
                                      after_steps[name] > (before_steps[name] or 0.0))
                if active["selected"] and name in self.classifier:
                    active["tensors"][f"parameter_after/{name}"] = after
                    active["tensors"][f"parameter_delta_fp64/{name}"] = delta
            groups.append({"index": index, "label": str(group.get("param_group", index)),
                           "parameter_delta_l2_fp64": _number(math.sqrt(square_sum)),
                           "parameter_delta_max_abs": _number(maximum), "changed_parameter_count": changed})
            changed_count += changed
        record.update(parameter_group_deltas=groups, changed_parameter_count=changed_count,
                      optimizer_state_steps_advanced_count=advanced_count,
                      optimizer_state_advanced=advanced_count > 0,
                      parameter_change_observed=changed_count > 0)
        record["full_parameter_delta_l2_fp64"] = _combined_norm(groups, "parameter_delta_l2_fp64")
        if active["selected"]:
            record["classifier_state_steps_before"] = {name: before_steps[name] for name in self.classifier}
            record["classifier_state_steps_after"] = {name: after_steps[name] for name in self.classifier}
        self._capture_moments("optimizer_after")
        self._project()

    def _project(self):
        active = self._active
        projected = []
        for index, item in enumerate(self._pending_projections):
            result = {key: value for key, value in item.items() if key != "jacobian"}
            result.update(projection_name=PROJECTION_NAME, full_model_logit_change_measured=False,
                          finite_held_feature_logit_change_measured=False)
            jacobian = item["jacobian"]
            if jacobian is None:
                result.update(status="no_supplied_jacobian", **{PROJECTION_NAME: None})
            else:
                dot, pre_dot, post_dot, jac_square = 0.0, 0.0, 0.0, 0.0
                for name, value in jacobian.items():
                    if value is None:
                        continue
                    active["tensors"][f"projection/{index:03d}/jacobian/{name}"] = value
                    value64 = value.to(torch.float64)
                    dot += float((value64 * active["tensors"][f"parameter_delta_fp64/{name}"]).sum())
                    jac_square += float(value64.square().sum())
                    for stage, target in (("gradient_before_clip", "before"), ("gradient_after_clip", "after")):
                        gradient = active["tensors"].get(stage + "/" + name)
                        contribution = 0.0 if gradient is None else float((value64 * -gradient.to(torch.float64)).sum())
                        if target == "before":
                            pre_dot += contribution
                        else:
                            post_dot += contribution
                result.update(status="projected", **{PROJECTION_NAME: _number(dot)},
                              jacobian_l2_fp64=_number(math.sqrt(jac_square)),
                              jacobian_dot_negative_accumulated_gradient_before_clip=_number(pre_dot),
                              jacobian_dot_negative_accumulated_gradient_after_clip=_number(post_dot),
                              absent_jacobian_parameter_names=[name for name, value in jacobian.items() if value is None])
            projected.append(result)
        active["record"]["classifier_projections"] = projected

    def _observe_boundary(self, original, args, kwargs):
        global _CLIP_OWNER
        self._validate_runtime()
        require(self._active is None and _CLIP_OWNER is None, "Concurrent or nested optimizer observation is unsupported")
        require(bool(self._pending_batches), "Native boundary has no driver-reported contributing batches")
        self._attempts += 1
        index = self._attempts
        record = {"schema": SCHEMA, "native_boundary_index": index, "capture_selected": index in self.capture_updates,
                  "amp_enabled": False, "amp_step_skipped": False,
                  "amp_step_skip_interpretation": "not_applicable_disabled_GradScaler",
                  "scaler_scale_before": float(self.scaler.get_scale()),
                  "optimizer_step_invocations": 0, "optimizer_step_completions": 0,
                  "contributing_batch_count": len(self._pending_batches), "contributing_batches": self._pending_batches,
                  "live_accumulate_at_boundary": int(self.trainer.accumulate),
                  "raw_tensor_scope": "selected_classifier_block_only", "classifier_prefix": self.classifier_prefix}
        active = self._active = {"record": record, "selected": record["capture_selected"], "events": [], "tensors": {}}
        original_clip, owner_thread = torch.nn.utils.clip_grad_norm_, threading.get_ident()

        @wraps(original_clip)
        def clip(parameters, *clip_args, **clip_kwargs):
            require(threading.get_ident() == owner_thread, "Concurrent clipping is unsupported")
            total_norm = original_clip(parameters, *clip_args, **clip_kwargs)  # Forward the iterator exactly once.
            active["events"].append("clip")
            bound = inspect.signature(original_clip).bind(parameters, *clip_args, **clip_kwargs)
            bound.apply_defaults()
            settings = {key: _json(value) for key, value in bound.arguments.items() if key != "parameters"}
            factor = torch.clamp(float(settings["max_norm"]) / (total_norm.detach() + 1e-6), max=1.0)
            record["native_clipping"] = {**settings, "returned_preclip_total_norm": _number(total_norm),
                                         "returned_norm_dtype": str(total_norm.dtype),
                                         "factor_from_native_return_and_pinned_epsilon": _number(factor),
                                         "coefficient_epsilon": 1e-6}
            if active["selected"]:
                active["tensors"]["clip/native_total_norm"] = _cpu(total_norm)
                active["tensors"]["clip/coefficient"] = _cpu(factor)
            return total_norm

        _CLIP_OWNER = self
        torch.nn.utils.clip_grad_norm_ = clip
        try:
            record["ema_before"] = self._ema_state("before")
            result = original(*args, **kwargs)
            require(active["events"] == ["unscale", "clip", "scaler_step"], "Native optimizer boundary order differs")
            require(record["optimizer_step_invocations"] == record["optimizer_step_completions"] == 1,
                    "Disabled-scaler native boundary did not invoke AdamW exactly once")
            record["ema_after"] = self._ema_state("after")
            record["scaler_scale_after"] = float(self.scaler.get_scale())
            record["gradient_parameters_remaining_after_zero"] = sum(p.grad is not None for _, p in self.named_parameters)
            record["native_events"] = active["events"]
            record["status"] = "completed"
            self.records.append(record)
            self._pending_batches, self._pending_projections = [], []
        except BaseException as error:
            self.failures.append({"native_boundary_index": index, "exception_type": type(error).__name__,
                                  "message": str(error), "events": list(active["events"])})
            raise
        finally:
            torch.nn.utils.clip_grad_norm_ = original_clip
            _CLIP_OWNER, self._active = None, None
        if self.sink is not None:
            self.sink(record, active["tensors"])
        elif active["selected"]:
            self.snapshots[index] = active["tensors"]
        return result

    def summary(self):
        return {"schema": SCHEMA, "native_boundary_attempts": self._attempts,
                "completed_native_boundaries": len(self.records),
                "optimizer_step_invocations": sum(row["optimizer_step_invocations"] for row in self.records),
                "optimizer_state_advancing_boundaries": sum(row["optimizer_state_advanced"] for row in self.records),
                "parameter_changing_boundaries": sum(row["parameter_change_observed"] for row in self.records),
                "selected_capture_indices": [row["native_boundary_index"] for row in self.records if row["capture_selected"]],
                "requested_capture_indices": list(self.capture_updates), "pending_unstepped_batches": _json(self._pending_batches),
                "unscoped_optimizer_invocations": self._unscoped_invocations, "failures": list(self.failures),
                "observer_model_forwards": 0, "observer_autograd_calls": 0,
                "AMP_supported": False, "native_sources": getattr(self, "native_sources", {}),
                "torch_version": torch.__version__, "projection_name": PROJECTION_NAME,
                "projection_limitation": "Classifier first-order projection at fixed detached features; not a full next-forward logit change"}

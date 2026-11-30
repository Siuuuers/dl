#!/usr/bin/env python3
"""Independently audit saved R98 optimizer observations with NumPy only.

No Torch import, model forward, autodiff, or native optimizer call occurs here.
The FP64 AdamW formula is checked against observed FP32 parameters/moments with
the fixed bounds below. Exact bitwise CPU/fused-CUDA optimizer replay is NOT
claimed. Current captured betas are used in PyTorch's beta**step correction;
this does not assert that native AdamW betas change during warmup.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np


OBSERVER_SCHEMA = "native-optimizer-observer-r98-v1"
SCHEMA = "independent-optimizer-arithmetic-r98-v1"
PROJECTION_NAME = "classifier_fixed_feature_first_order_projection"
EPS32 = float(np.finfo(np.float32).eps)
EPS64 = float(np.finfo(np.float64).eps)
TINY32 = float(np.nextafter(np.float32(0), np.float32(1)))

# Declared before opening observer fixtures or native captures. No CLI override.
# Parameter bounds include representational rounding and a separately reported
# adaptive-update allowance for FP32 scalar/bias-correction CUDA arithmetic.
TOLERANCES = {
    "policy": "predeclared_r98_v1_no_runtime_override",
    "clip_coefficient_and_elementwise_product": "exact_FP32_values",
    "scalar_record_atol": 1e-12,
    "scalar_record_rtol": 1e-11,
    "native_FP32_norm_vs_full_FP64_norm_rtol": 3e-6,
    "gradient_norm_scaling_FP32_epsilon_multiplier": 8,
    "moment_operand_scale_FP32_epsilon_multiplier": 16,
    "moment_bound_includes_FP32_beta_conversion": True,
    "parameter_roundoff_max_spacing_multiplier": 4,
    "parameter_adaptive_update_relative_allowance": 1e-4,
    "parameter_decay_relative_allowance": 2e-6,
    "projection_abs_tolerance": 1e-12,
    "projection_sum_abs_FP64_epsilon_multiplier": 256,
    "subnormal_absolute_allowance": 4 * TINY32,
    "exact_bitwise_optimizer_replay_claimed": False,
}

# A preserved native-prefix failure exposed an operation-order bug in this
# verifier. This changes the reconstructed operation, not any tolerance.
CORRECTION_PROVENANCE = {
    "kind": "FP32_clipping_reverse_division_operation_order",
    "superseded_source_commit": "214069c93d9822420d44f48750c16ea58e443ca1",
    "superseded_verifier_sha256": "75e680a4dd5cd0d86f338d0526f58f5a22d99d4b515e6306101dab16c3dda573",
    "preserved_failed_capture": "cpu-guard/reference-on/observer/update-005",
    "failed_record_sha256": "1edf1e0697f1a039313cbe7f7db69779e2bdb62a9daf9aa0939a77143e5cc9a0",
    "failed_raw_sha256": "e783c7f76edf40a90199be7b4a3a6202a41b730576c57e545aca607d297a6612",
    "failed_verification_receipt_sha256": "0d4c7ba4f7608ec111d3b24300f0bb39b03bf097d3e17929627687a34539cc9e",
    "inspected_torch_version": "2.15.0+cpu",
    "torch_tensor_source_sha256": "90296bfbf2b0db6dda8b33e535c7373924f4df918878fcce4bd28f191b03c1d7",
    "torch_clip_grad_source_sha256": "5e30dac17eb0311ab1a12e46ed2484decb66165427644d2601d13570ab0ee4d7",
    "source_basis": "clip_grad._clip_grads_with_norm_ uses Python float / Tensor; Tensor.__rtruediv__ aliases __rdiv__, which returns self.reciprocal() * other.",
    "unchanged_tolerances_sha256": "b10a22b77da0b32798a40b0ac96d143c6a59c31a0010f16a4754e21d1a4c34c7",
}


class AuditError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise AuditError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value, context):
    need(isinstance(value, (int, float, np.integer, np.floating))
         and not isinstance(value, (bool, np.bool_)), context + ": numeric scalar required")
    value = float(value)
    need(math.isfinite(value), context + ": nonfinite scalar")
    return value


def scalar_close(actual, expected, context, *, atol=None, rtol=None):
    actual, expected = number(actual, context), number(expected, context)
    atol = TOLERANCES["scalar_record_atol"] if atol is None else atol
    rtol = TOLERANCES["scalar_record_rtol"] if rtol is None else rtol
    need(abs(actual - expected) <= atol + rtol * abs(expected),
         f"{context}: {actual!r} differs from {expected!r}")


def array(raw, key, *, shape=None, dtype=None):
    need(key in raw, "Missing array: " + key)
    value = np.asarray(raw[key])
    need(value.dtype.kind in "fiub" and np.isfinite(value).all(), "Invalid/nonfinite array: " + key)
    if shape is not None:
        need(value.shape == shape, "Array shape differs: " + key)
    if dtype is not None:
        need(value.dtype == np.dtype(dtype), "Array dtype differs: " + key)
    return value


def exact(actual, expected, context, *, bits=False):
    need(actual.shape == expected.shape and actual.dtype == expected.dtype, context + ": metadata differs")
    same = actual.tobytes() == expected.tobytes() if bits else np.array_equal(actual, expected)
    need(same, context + ": exact values differ")


def bounded(actual, expected, bound, context):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    bound = np.broadcast_to(np.asarray(bound, dtype=np.float64), actual.shape)
    need(actual.shape == expected.shape and np.isfinite(expected).all()
         and np.isfinite(bound).all() and (bound >= 0).all(), context + ": invalid reference/bound")
    errors = np.abs(actual - expected)
    maximum = float(errors.max(initial=0))
    denominator = np.maximum(bound, np.finfo(np.float64).tiny)
    ratio = float((errors / denominator).max(initial=0))
    need(bool((errors <= bound).all()),
         f"{context}: max absolute error {maximum:.12g}, max predeclared-bound ratio {ratio:.6g}")
    return {"max_abs_error": maximum, "error_l2": float(np.linalg.norm(errors.reshape(-1))),
            "max_bound_ratio": ratio, "max_allowed_abs_error": float(bound.max(initial=0))}


def norm(values):
    return math.sqrt(math.fsum(float(np.square(np.asarray(v, dtype=np.float64)).sum()) for v in values))


def native_clip_coefficient(total_norm, max_norm, epsilon=1e-6):
    """Reconstruct Torch's FP32 reverse-division sequence, then clamp.

    Python ``max_norm / tensor`` calls Tensor.__rtruediv__: first reciprocal,
    then multiplication. Direct NumPy division has one fewer FP32 rounding
    point and can differ by one ULP. Exact coefficient checks stay exact.
    """
    denominator = np.add(np.asarray(total_norm, dtype=np.float32), np.float32(epsilon), dtype=np.float32)
    reciprocal = np.reciprocal(denominator, dtype=np.float32)
    unclamped = np.multiply(reciprocal, np.float32(max_norm), dtype=np.float32)
    return np.minimum(np.float32(1), unclamped)


def group_maps(record):
    groups = record.get("parameter_groups")
    need(isinstance(groups, list) and groups, "Missing parameter-group inventory")
    by_name, by_index = {}, {}
    for group in groups:
        index = group.get("index")
        need(type(index) is int and index not in by_index, "Invalid/duplicate parameter-group index")
        names = group.get("parameter_names")
        need(isinstance(names, list) and names and len(set(names)) == len(names), "Invalid parameter names")
        need(all(isinstance(n, str) and n and n not in by_name for n in names), "Repeated parameter name")
        need(group.get("decoupled_weight_decay", True) is True, "AdamW decoupled decay is required")
        need(not group.get("differentiable", False) and not group.get("capturable", False),
             "Differentiable/capturable optimizers are outside this contract")
        for key in ("lr", "eps", "weight_decay"):
            need(number(group.get(key), "group " + key) >= 0, "Negative optimizer setting: " + key)
        betas = group.get("betas")
        need(isinstance(betas, (list, tuple)) and len(betas) == 2
             and all(0 <= number(b, "beta") < 1 for b in betas), "Invalid live betas")
        for key in ("amsgrad", "maximize"):
            need(type(group.get(key, False)) is bool, "Optimizer flag must be boolean: " + key)
        for name in names:
            by_name[name] = group
        by_index[index] = group
    return by_name, by_index


def gradient_inventory(record, field, groups):
    rows = record.get(field)
    need(isinstance(rows, list) and len(rows) == len(groups), "Incomplete " + field)
    present, by_index = set(), {}
    for row in rows:
        index = row.get("index")
        need(index in groups and index not in by_index, "Invalid gradient group index")
        names = row.get("gradient_parameter_names")
        need(isinstance(names, list) and len(set(names)) == len(names)
             and set(names).issubset(groups[index]["parameter_names"]), "Invalid gradient-presence list")
        need(row.get("gradient_parameter_count") == len(names), "Gradient parameter count differs")
        need(type(row.get("gradient_element_count")) is int and row["gradient_element_count"] >= len(names),
             "Invalid gradient element count")
        need(row.get("finite") is True and number(row.get("gradient_l2_fp64"), field) >= 0,
             "Invalid full-group gradient norm")
        present.update(names)
        by_index[index] = row
    return present, by_index


def state_value(record, raw, stage, name, key):
    path = f"{stage}/{name}/{key}"
    if path in raw:
        return array(raw, path)
    value = record.get("optimizer_state_non_tensors", {}).get(stage, {}).get(name + "/" + key)
    need(value is not None and key == "step", "Missing optimizer state: " + path)
    return np.asarray(number(value, path))


def read_state(record, raw, stage, name, shape, *, amsgrad):
    inventory = record.get(stage + "_keys", {})
    need(name in inventory and isinstance(inventory[name], list), "Missing state-key inventory: " + name)
    keys = inventory[name]
    need(len(set(keys)) == len(keys), "Repeated state key: " + name)
    step_field = "classifier_state_steps_" + ("before" if stage == "optimizer_before" else "after")
    need(name in record.get(step_field, {}), "Missing classifier step metadata: " + name)
    step_json = record[step_field][name]
    matching = {k[len(stage + "/" + name + "/"):] for k in raw if k.startswith(stage + "/" + name + "/")}
    need(matching.issubset(keys), "Uninventoried state array: " + name)
    if not keys:
        need(step_json is None and not matching, "Empty optimizer state has step/arrays: " + name)
        return {"initialized": False, "step": 0, "exp_avg": np.zeros(shape), "exp_avg_sq": np.zeros(shape)}
    expected = {"step", "exp_avg", "exp_avg_sq"} | ({"max_exp_avg_sq"} if amsgrad else set())
    need(set(keys) == expected, "Unexpected native optimizer state keys: " + name)
    step_array = state_value(record, raw, stage, name, "step")
    need(step_array.size == 1, "Optimizer step must be scalar: " + name)
    step = number(step_array.item(), "optimizer step")
    need(step.is_integer() and 0 <= step < 2**24, "Invalid/non-exact FP32 optimizer step")
    scalar_close(step_json, step, "Recorded optimizer step", atol=0, rtol=0)
    result = {"initialized": True, "step": int(step)}
    for key in expected - {"step"}:
        result[key] = array(raw, f"{stage}/{name}/{key}", shape=shape, dtype=np.float32)
        if key != "exp_avg":
            need((result[key] >= 0).all(), "Negative squared moment: " + name)
    return result


def adamw_formula(parameter, gradient, state, group):
    """Canonical FP64 formula from live state; never invokes an optimizer."""
    parameter, gradient = parameter.astype(np.float64), gradient.astype(np.float64)
    if group.get("maximize", False):
        gradient = -gradient
    beta1, beta2 = map(float, group["betas"])
    lr, decay, epsilon = (float(group[k]) for k in ("lr", "weight_decay", "eps"))
    m0, v0 = np.asarray(state["exp_avg"], dtype=np.float64), np.asarray(state["exp_avg_sq"], dtype=np.float64)
    m = beta1 * m0 + (1 - beta1) * gradient
    v = beta2 * v0 + (1 - beta2) * np.square(gradient)
    step = state["step"] + 1
    max_v = np.maximum(np.asarray(state.get("max_exp_avg_sq", np.zeros_like(v)), dtype=np.float64), v)
    denominator_v = max_v if group.get("amsgrad", False) else v
    # PyTorch uses the CURRENT group's beta**step, not a product reconstructed
    # from previous group settings. Earlier moment history is already in m0/v0.
    correction1, correction2 = 1 - beta1**step, 1 - beta2**step
    denominator = np.sqrt(denominator_v) / math.sqrt(correction2) + epsilon
    with np.errstate(invalid="ignore", divide="ignore"):
        adaptive = -(lr / correction1) * m / denominator
    decay_delta = -lr * decay * parameter
    expected = parameter + decay_delta + adaptive
    need(np.isfinite(expected).all(), "Nonfinite canonical AdamW formula")
    moment_scale = TOLERANCES["moment_operand_scale_FP32_epsilon_multiplier"] * EPS32
    m_bound = (moment_scale * (np.abs(beta1 * m0) + np.abs((1-beta1) * gradient))
               + abs(beta1 - float(np.float32(beta1))) * (np.abs(m0) + np.abs(gradient))
               + TOLERANCES["subnormal_absolute_allowance"])
    v_bound = (moment_scale * (np.abs(beta2 * v0) + (1-beta2) * np.square(gradient))
               + abs(beta2 - float(np.float32(beta2))) * (np.abs(v0) + np.square(gradient))
               + TOLERANCES["subnormal_absolute_allowance"])
    spacing = np.maximum(np.abs(np.spacing(parameter.astype(np.float32))).astype(np.float64),
                         np.abs(np.spacing(expected.astype(np.float32))).astype(np.float64))
    parameter_bound = (TOLERANCES["parameter_roundoff_max_spacing_multiplier"] * spacing
        + TOLERANCES["parameter_adaptive_update_relative_allowance"] * np.abs(adaptive)
        + TOLERANCES["parameter_decay_relative_allowance"] * np.abs(decay_delta)
        + TOLERANCES["subnormal_absolute_allowance"])
    return {"parameter": expected, "exp_avg": m, "exp_avg_sq": v, "max_exp_avg_sq": max_v,
            "step": step, "decay_delta": decay_delta, "adaptive_delta": adaptive,
            "parameter_bound": parameter_bound, "m_bound": m_bound, "v_bound": v_bound,
            "bias_correction1": correction1, "bias_correction2": correction2}


def projection_check(recorded, expected, absolute_sum, context):
    bound = (TOLERANCES["projection_abs_tolerance"]
             + TOLERANCES["projection_sum_abs_FP64_epsilon_multiplier"] * EPS64 * absolute_sum)
    actual = number(recorded, context)
    need(abs(actual - expected) <= bound,
         f"{context}: error {abs(actual-expected):.12g} exceeds fixed bound {bound:.12g}")
    return {"value": expected, "record_abs_error": abs(actual - expected), "record_error_bound": bound}


def finite_capture(record, raw, batches):
    """Bind the archived full feature values to the driver's typed tree hash."""
    metadata = record.get("finite_probe")
    if metadata is None:
        need(not any(k.startswith("finite_probe/") for k in raw), "Finite-probe arrays lack scope metadata")
        return None
    need(metadata.get("scope") == "classifier_only_at_fixed_detached_features"
         and metadata.get("feature_arrays_saved") is True
         and metadata.get("feature_dtype") == "torch.float32"
         and metadata.get("extra_full_model_forward_calls") == 0
         and metadata.get("all_live_state_equal_before_after") is True,
         "Finite-probe capture scope/restoration contract differs")
    shapes = metadata.get("feature_shapes")
    need(isinstance(shapes, list) and len(shapes) == 3, "Native classifier must retain all three feature scales")
    expected_keys = {f"finite_probe/features/{i}" for i in range(len(shapes))}
    need({k for k in raw if k.startswith("finite_probe/features/")} == expected_keys, "Incomplete/extra feature-scale arrays")
    h = hashlib.sha256()
    h.update(b"list" + str(len(shapes)).encode())
    features = []
    for i, shape in enumerate(shapes):
        need(isinstance(shape, list) and len(shape) == 4 and all(type(x) is int and x > 0 for x in shape),
             "Invalid retained feature shape")
        feature = array(raw, f"finite_probe/features/{i}", shape=tuple(shape), dtype=np.float32)
        h.update(b"tensor" + b"torch.float32" + str(tuple(feature.shape)).encode()
                 + np.ascontiguousarray(feature).tobytes())
        features.append(feature)
    need(len({f.shape[0] for f in features}) == 1, "Feature scales have different batch extents")
    image_shape = batches[-1].get("image_tensor_shape")
    if image_shape is not None:
        need(isinstance(image_shape, list) and len(image_shape) == 4
             and image_shape[0] == features[0].shape[0], "Cached feature batch extent differs from consumed image tensor")
    need(metadata.get("fixed_feature_sha256") == h.hexdigest(), "Saved complete feature-tree hash differs")
    need(metadata.get("classifier_scale_forward_calls") == len(features), "Finite classifier call count differs")
    strides = metadata.get("feature_strides")
    need(isinstance(strides, list) and len(strides) == len(features)
         and all(isinstance(s, list) and len(s) == 4 and all(type(v) is int and v > 0 for v in s) for s in strides),
         "Missing/invalid original feature-stride metadata")
    targets = metadata.get("preselected_targets")
    need(isinstance(targets, list) and len(targets) <= 3
         and metadata.get("no_targets_case") == (not targets), "Preselected target metadata differs")
    need(len(targets) == len(record.get("classifier_projections", [])), "Finite target/projection counts differ")
    for target, row in zip(targets, record["classifier_projections"]):
        identity = row.get("identity")
        need(isinstance(target, dict) and isinstance(identity, dict)
             and all(identity.get(k) == v for k, v in target.items())
             and identity.get("selected_before_predictions") is True, "Finite target order/identity differs")
    live = metadata.get("live_state_sha256")
    required = {"parameters_and_persistent_buffers", "all_buffers", "module_modes", "requires_grad",
                "gradients", "optimizer", "scaler", "ema", "rng"}
    need(isinstance(live, dict) and required.issubset(live)
         and all(isinstance(live[k], str) and len(live[k]) == 64
                 and all(c in "0123456789abcdef" for c in live[k]) for k in required),
         "Finite-probe live-state hash inventory is incomplete")
    need(type(live.get("ema_updates")) is int and live["ema_updates"] >= 0, "Invalid finite-probe EMA counter")
    buffers = {k for k in raw if k.startswith("finite_probe/pre_forward_classifier_buffer/")}
    need(buffers, "Original TRAIN classifier buffers were not archived")
    for key in buffers:
        value = array(raw, key)
        if key.endswith("num_batches_tracked"):
            need(value.dtype == np.int64 and value.shape == () and value.item() >= 0, "Invalid BatchNorm batch counter")
        else:
            need(value.dtype == np.float32 and value.ndim == 1, "Invalid classifier BatchNorm buffer")
            if key.endswith("running_var"):
                need((value >= 0).all(), "Negative classifier running variance")
    return {"fixed_feature_sha256": h.hexdigest(), "feature_scale_count": len(features),
            "batch_size": features[0].shape[0], "anchor_count": sum(f.shape[2]*f.shape[3] for f in features),
            "archived_pre_forward_buffer_count": len(buffers), "archived_feature_values_hash_verified": True,
            "original_strides_are_metadata_only": True}


def finite_probe(row, raw, index, shared):
    probe = row.get("finite_held_feature_probe")
    if probe is None:
        need(row.get("finite_held_feature_logit_change_measured", False) is False,
             "Finite change claimed without its probe record")
        return {"status": "not_present", "model_rerun": False}
    need(isinstance(probe, dict), "Finite probe must be a mapping")
    need(shared is not None and row.get("finite_held_feature_logit_change_measured") is True,
         "Finite result lacks its shared capture/measurement flag")
    for flag in ("training_mode_preserved", "full_cached_batch_and_spatial_extent", "fixed_anchor",
                 "buffers_restored", "rng_restored", "optimizer_state_restored", "ema_state_restored"):
        need(probe.get(flag) is True, "Finite-probe contract missing: " + flag)
    for flag in ("parameters_unchanged", "gradients_unchanged", "parameters_restored", "gradients_restored"):
        if flag in probe:
            need(probe[flag] is True, "Finite-probe state check failed: " + flag)
    fingerprint = probe.get("fixed_feature_sha256")
    need(isinstance(fingerprint, str) and len(fingerprint) == 64
         and all(c in "0123456789abcdef" for c in fingerprint), "Invalid fixed-feature hash")
    need(fingerprint == shared["fixed_feature_sha256"], "Row feature hash differs from retained arrays")
    need(type(probe.get("classifier_forward_calls")) is int and probe["classifier_forward_calls"] > 0
         and probe.get("full_model_forward_calls") == 0, "Unexpected finite-probe forward scope")
    before, after = number(probe.get("pre_step_logit"), "finite pre-logit"), number(probe.get("post_step_logit"), "finite post-logit")
    values = array(raw, f"finite_probe/{index:03d}/pre_post_logits", shape=(2,), dtype=np.float64)
    exact(values, np.array([before, after], np.float64), "Archived pre/post finite logits")
    identity, target = row.get("identity", {}), row.get("metadata", {})
    need(type(identity.get("image_index")) is int and 0 <= identity["image_index"] < shared["batch_size"]
         and type(target.get("fixed_anchor")) is int and 0 <= target["fixed_anchor"] < shared["anchor_count"],
         "Finite probe has an invalid fixed image/anchor index")
    scalar_close(before, row.get("pre_step_logit"), "Finite/gradient graph pre-logit")
    change = after - before
    scalar_close(probe.get("logit_change"), change, "Finite logit subtraction")
    residual = change - number(row.get(PROJECTION_NAME), "classifier projection")
    if "first_order_residual" in probe:
        scalar_close(probe["first_order_residual"], residual, "Finite first-order residual")
    if "finite_minus_linear_projection" in probe:
        scalar_close(probe["finite_minus_linear_projection"], residual, "Finite-minus-linear projection")
    return {"status": "record_arithmetic_and_scope_checked", "logit_change": change,
            "finite_minus_first_order": residual, "fixed_feature_sha256": fingerprint,
            "archived_pre_post_values_verified": True,
            "restoration_status_is_recorded_evidence_not_independent_execution": True,
            "model_rerun": False}


def audit_capture(record, raw, *, expected_classifier_tensors=None):
    need(record.get("schema") == OBSERVER_SCHEMA and record.get("status") == "completed", "Unsupported/incomplete capture")
    need(record.get("capture_selected") is True, "Raw audit requires a selected capture")
    need(record.get("amp_enabled") is False and record.get("amp_step_skipped") is False,
         "Enabled/skipped AMP is outside this fixed FP32 audit")
    need(record.get("native_events") == ["unscale", "clip", "scaler_step"], "Native event order differs")
    need(record.get("optimizer_step_invocations") == record.get("optimizer_step_completions") == 1,
         "Capture did not contain exactly one completed optimizer call")
    need(record.get("gradient_parameters_remaining_after_zero") == 0, "Gradients remain after native zero_grad")
    for key in ("scaler_scale_before", "scaler_scale_after"):
        scalar_close(record.get(key), 1, "Disabled scaler " + key, atol=0, rtol=0)
    by_name, groups = group_maps(record)
    prefix = record.get("classifier_prefix")
    need(isinstance(prefix, str) and prefix, "Missing classifier prefix")
    names = sorted(name for name in by_name if name.startswith(prefix))
    need(names, "Classifier inventory is empty")
    if expected_classifier_tensors is not None:
        need(len(names) == expected_classifier_tensors, "Classifier tensor count differs from requested scope")
    before_present, before_groups = gradient_inventory(record, "gradient_groups_before_clip", groups)
    after_present, after_groups = gradient_inventory(record, "gradient_groups_after_clip", groups)
    need(before_present == after_present, "Clipping changed gradient presence")
    for stage in ("parameter_before", "parameter_after", "parameter_delta_fp64"):
        need({key[len(stage)+1:] for key in raw if key.startswith(stage + "/")} == set(names),
             "Incomplete/extra classifier parameter array inventory: " + stage)
    for stage in ("gradient_before_clip", "gradient_after_clip"):
        need({key[len(stage)+1:] for key in raw if key.startswith(stage + "/")} == set(names) & before_present,
             "Gradient array inventory disagrees with None/present metadata: " + stage)
    clipping = record.get("native_clipping", {})
    need(number(clipping.get("coefficient_epsilon"), "clip epsilon") == 1e-6,
         "Pinned clipping epsilon differs")
    scalar_close(clipping.get("norm_type"), 2, "Native norm type", atol=0, rtol=0)
    native_norm = array(raw, "clip/native_total_norm", shape=(), dtype=np.float32)
    coefficient = array(raw, "clip/coefficient", shape=(), dtype=np.float32)
    need(float(native_norm) >= 0 and clipping.get("returned_norm_dtype") == "torch.float32", "Invalid native clip norm")
    max_norm = number(clipping.get("max_norm"), "clip max norm")
    need(max_norm > 0, "Nonpositive clip limit")
    expected_coefficient = native_clip_coefficient(native_norm, max_norm)
    exact(coefficient, np.asarray(expected_coefficient, dtype=np.float32), "Native FP32 clipping coefficient")
    scalar_close(clipping.get("returned_preclip_total_norm"), float(native_norm), "Native clip return", atol=0, rtol=0)
    scalar_close(clipping.get("factor_from_native_return_and_pinned_epsilon"), float(coefficient), "Recorded clip coefficient", atol=0, rtol=0)
    full_norms = {}
    for label, rows in (("before", before_groups), ("after", after_groups)):
        value = math.sqrt(math.fsum(float(r["gradient_l2_fp64"])**2 for r in rows.values()))
        full_norms[label] = value
        key = "full_gradient_l2_fp64_" + label + "_clip"
        if key in record:
            scalar_close(record[key], value, key)
    scalar_close(float(native_norm), full_norms["before"], "Native FP32/full recorded FP64 gradient norm",
                 atol=4*TINY32, rtol=TOLERANCES["native_FP32_norm_vs_full_FP64_norm_rtol"])
    scalar_close(full_norms["after"], float(coefficient)*full_norms["before"], "Full-gradient norm scaling",
                 atol=4*TINY32, rtol=TOLERANCES["gradient_norm_scaling_FP32_epsilon_multiplier"]*EPS32)
    results, arrays_by_name, new_states, none_names, zero_names = [], {}, [], [], []
    for name in names:
        p0 = array(raw, "parameter_before/" + name, dtype=np.float32)
        p1 = array(raw, "parameter_after/" + name, shape=p0.shape, dtype=np.float32)
        delta = array(raw, "parameter_delta_fp64/" + name, shape=p0.shape, dtype=np.float64)
        exact(delta, p1.astype(np.float64)-p0.astype(np.float64), "Observed FP64 parameter difference: " + name)
        group = by_name[name]
        amsgrad = bool(group.get("amsgrad", False))
        state0 = read_state(record, raw, "optimizer_before", name, p0.shape, amsgrad=amsgrad)
        state1 = read_state(record, raw, "optimizer_after", name, p0.shape, amsgrad=amsgrad)
        row = {"parameter": name, "group_index": group["index"], "shape": list(p0.shape),
               "gradient_present": name in before_present, "step_before": state0["step"] if state0["initialized"] else None,
               "step_after": state1["step"] if state1["initialized"] else None,
               "observed_delta_l2": norm([delta]), "observed_delta_max_abs": float(np.abs(delta).max(initial=0))}
        if name not in before_present:
            none_names.append(name)
            exact(p1, p0, "grad=None parameter must be skipped: " + name, bits=True)
            need(state0["initialized"] == state1["initialized"] and state0["step"] == state1["step"],
                 "grad=None optimizer state advanced: " + name)
            for key in set(state0) - {"initialized", "step"}:
                exact(np.asarray(state1[key]), np.asarray(state0[key]), "grad=None moment changed: " + name, bits=True)
            arrays_by_name[name] = {"delta": delta, "before_gradient": np.zeros_like(p0), "after_gradient": np.zeros_like(p0)}
            row["state_transition"] = "skipped_None_gradient"
        else:
            g0 = array(raw, "gradient_before_clip/" + name, shape=p0.shape, dtype=np.float32)
            g1 = array(raw, "gradient_after_clip/" + name, shape=p0.shape, dtype=np.float32)
            exact(g1, np.multiply(g0, coefficient, dtype=np.float32), "Captured elementwise FP32 clipping: " + name)
            need(state1["initialized"] and state1["step"] == state0["step"] + 1, "AdamW step did not advance once: " + name)
            if not state0["initialized"]:
                new_states.append(name)
            if not np.any(g0):
                zero_names.append(name)
            formula = adamw_formula(p0, g1, state0, group)
            row["first_moment_formula"] = bounded(state1["exp_avg"], formula["exp_avg"], formula["m_bound"], "AdamW first moment: " + name)
            row["second_moment_formula"] = bounded(state1["exp_avg_sq"], formula["exp_avg_sq"], formula["v_bound"], "AdamW second moment: " + name)
            if amsgrad:
                row["maximum_second_moment_formula"] = bounded(state1["max_exp_avg_sq"], formula["max_exp_avg_sq"], formula["v_bound"], "AMSGrad maximum: " + name)
            if group["lr"] == 0:
                exact(p1, p0, "Zero-LR parameters must remain unchanged: " + name, bits=True)
            row["parameter_formula"] = bounded(p1, formula["parameter"], formula["parameter_bound"], "AdamW parameter formula: " + name)
            row.update(state_transition="updated_present_gradient", zero_gradient=not bool(np.any(g0)),
                       bias_correction1=formula["bias_correction1"], bias_correction2=formula["bias_correction2"],
                       canonical_decay_delta_l2=norm([formula["decay_delta"]]),
                       canonical_adaptive_delta_l2=norm([formula["adaptive_delta"]]))
            arrays_by_name[name] = {"delta": delta, "before_gradient": g0, "after_gradient": g1,
                                   "formula": formula}
        results.append(row)
    for index, group in groups.items():
        selected = [n for n in names if by_name[n]["index"] == index]
        for stage, rows, field in (("before", before_groups, "before_gradient"), ("after", after_groups, "after_gradient")):
            subset_norm = norm([arrays_by_name[n][field] for n in selected])
            complete_norm = float(rows[index]["gradient_l2_fp64"])
            need(subset_norm <= complete_norm + 1e-11*max(1, complete_norm), "Classifier norm exceeds containing group")
            if set(group["parameter_names"]).issubset(names):
                scalar_close(complete_norm, subset_norm, "Complete captured group gradient norm")
                count = sum(array(raw, "parameter_before/"+n).size for n in selected if n in before_present)
                need(count == rows[index]["gradient_element_count"], "Captured group element count differs")
    delta_groups = record.get("parameter_group_deltas")
    need(isinstance(delta_groups, list) and {g.get("index") for g in delta_groups} == set(groups), "Incomplete parameter-delta groups")
    for group in delta_groups:
        index = group["index"]
        selected = [n for n in names if by_name[n]["index"] == index]
        subset_norm = norm([arrays_by_name[n]["delta"] for n in selected])
        recorded_norm = number(group.get("parameter_delta_l2_fp64"), "Group parameter delta")
        need(subset_norm <= recorded_norm + 1e-11*max(1, recorded_norm), "Classifier delta exceeds containing group")
        if set(groups[index]["parameter_names"]).issubset(names):
            scalar_close(recorded_norm, subset_norm, "Complete captured group delta norm")
            maximum = max((float(np.abs(arrays_by_name[n]["delta"]).max(initial=0)) for n in selected), default=0)
            scalar_close(group.get("parameter_delta_max_abs"), maximum, "Complete captured group maximum delta")
            need(group.get("changed_parameter_count") == sum(bool(np.any(arrays_by_name[n]["delta"])) for n in selected), "Changed parameter count differs")
    full_delta = math.sqrt(math.fsum(float(g["parameter_delta_l2_fp64"])**2 for g in delta_groups))
    if "full_parameter_delta_l2_fp64" in record:
        scalar_close(record["full_parameter_delta_l2_fp64"], full_delta, "Full parameter delta norm")
    need(record.get("changed_parameter_count") == sum(g["changed_parameter_count"] for g in delta_groups), "Full changed-parameter count differs")
    need(record.get("parameter_change_observed") == (record["changed_parameter_count"] > 0), "Parameter-change flag differs")
    batches = record.get("contributing_batches")
    need(isinstance(batches, list) and len(batches) == record.get("contributing_batch_count") and batches,
         "Accumulation window inventory differs")
    indices = [b.get("global_batch_index") for b in batches]
    need(all(type(i) is int for i in indices) and indices == sorted(set(indices)), "Invalid contributing batch order")
    finite_shared = finite_capture(record, raw, batches)
    projections, used_jacobians = [], set()
    rows = record.get("classifier_projections", [])
    need(isinstance(rows, list) and len(rows) <= 3, "Projection target budget differs")
    for index, row in enumerate(rows):
        need(row.get("projection_name") == PROJECTION_NAME and row.get("full_model_logit_change_measured") is False,
             "Projection scope differs")
        need(row.get("global_batch_index") == indices[-1] and row.get("batch_id") == batches[-1].get("batch_id"),
             "Projection did not come from final contributing batch")
        prefix_j = f"projection/{index:03d}/jacobian/"
        actual_j = {key[len(prefix_j):] for key in raw if key.startswith(prefix_j)}
        if row.get("status") == "no_supplied_jacobian":
            need(row.get(PROJECTION_NAME) is None and not actual_j, "Absent Jacobian has projection data")
            need("finite_held_feature_probe" not in row, "Absent Jacobian cannot have this finite-probe comparison")
            projections.append({"index": index, "status": "no_supplied_jacobian", "replacement_inferred": False})
            continue
        need(row.get("status") == "projected", "Unknown projection status")
        absent = row.get("absent_jacobian_parameter_names")
        need(isinstance(absent, list) and len(absent) == len(set(absent)) and set(absent).issubset(names),
             "Invalid absent-Jacobian inventory")
        need(actual_j == set(names)-set(absent), "Jacobian presence inventory differs")
        values = {k: [] for k in ("actual", "negative_before", "negative_after")}
        jac_arrays = []
        for name in names:
            if name in absent:
                continue
            key = prefix_j + name
            jac = array(raw, key, shape=arrays_by_name[name]["delta"].shape, dtype=np.float32).astype(np.float64)
            used_jacobians.add(key)
            jac_arrays.append(jac)
            values["actual"].append(jac*arrays_by_name[name]["delta"])
            values["negative_before"].append(-jac*arrays_by_name[name]["before_gradient"])
            values["negative_after"].append(-jac*arrays_by_name[name]["after_gradient"])
        row_result = {"index": index, "status": "projected", "identity": row.get("identity")}
        for label, field in (("actual", PROJECTION_NAME),
                             ("negative_before", "jacobian_dot_negative_accumulated_gradient_before_clip"),
                             ("negative_after", "jacobian_dot_negative_accumulated_gradient_after_clip")):
            value = math.fsum(float(v.sum()) for v in values[label])
            abs_sum = math.fsum(float(np.abs(v).sum()) for v in values[label])
            row_result[label] = projection_check(row.get(field), value, abs_sum, "Selected-logit " + label)
        scalar_close(row.get("jacobian_l2_fp64"), norm(jac_arrays), "Selected-logit Jacobian norm")
        row_result["finite_probe"] = finite_probe(row, raw, index, finite_shared)
        projections.append(row_result)
    need({key for key in raw if key.startswith("projection/")} == used_jacobians, "Unmatched projection arrays")
    expected_logit_arrays = {f"finite_probe/{i:03d}/pre_post_logits" for i, row in enumerate(rows)
                             if "finite_held_feature_probe" in row}
    actual_logit_arrays = {key for key in raw if key.startswith("finite_probe/")
                          and not key.startswith(("finite_probe/features/", "finite_probe/pre_forward_classifier_buffer/"))}
    need(actual_logit_arrays == expected_logit_arrays, "Unmatched finite-probe arrays")
    ema0, ema1 = record.get("ema_before", {}), record.get("ema_after", {})
    need(ema0.get("present") == ema1.get("present") and ema0.get("enabled") == ema1.get("enabled"), "EMA mode changed during boundary")
    if ema0.get("present"):
        need(ema1.get("updates") == ema0.get("updates") + int(ema0.get("enabled", False)), "EMA update counter differs")
        for stage in ("ema_before", "ema_after"):
            for name in names:
                array(raw, stage+"/"+name, shape=arrays_by_name[name]["delta"].shape, dtype=np.float32)
    return {"native_boundary_index": record.get("native_boundary_index"), "status": "passed",
            "classifier_tensor_count": len(names), "classifier_element_count": sum(array(raw, "parameter_before/"+n).size for n in names),
            "contributing_global_batch_indices": indices, "full_recorded_gradient_norms": full_norms,
            "native_clip_norm": float(native_norm), "native_clip_coefficient": float(coefficient),
            "None_gradient_parameters": none_names, "present_zero_gradient_parameters": zero_names,
            "newly_initialized_optimizer_parameters": new_states, "parameters": results, "projections": projections,
            "finite_capture": finite_shared,
            "scope": "Independent classifier-array audit. Full-model norms are scalar consistency checks; non-classifier arrays are not present. EMA update count checked, EMA formula not reconstructed."}


def audit_directory(folder):
    folder = Path(folder).resolve()
    need(folder.is_dir(), "Capture directory does not exist")
    paths = sorted(folder.rglob("record.json"))
    need(paths, "No record.json captures found")
    results, failures, artifacts = [], [], {}
    for path in paths:
        relative = path.relative_to(folder).as_posix()
        raw_path = path.with_name("raw.npz")
        try:
            need(raw_path.is_file(), "Missing sibling raw.npz")
            artifacts[relative] = {"sha256": sha(path), "bytes": path.stat().st_size}
            artifacts[raw_path.relative_to(folder).as_posix()] = {"sha256": sha(raw_path), "bytes": raw_path.stat().st_size}
            record = json.loads(path.read_text())
            if "raw_sha256" in record:
                need(record["raw_sha256"] == sha(raw_path), "Recorded raw-array hash differs")
            if "raw_npz_sha256" in record:
                need(record["raw_npz_sha256"] == sha(raw_path), "Recorded raw NPZ hash differs")
            if "raw_npz_bytes" in record:
                need(type(record["raw_npz_bytes"]) is int and record["raw_npz_bytes"] == raw_path.stat().st_size,
                     "Recorded raw NPZ byte size differs")
            with np.load(raw_path, allow_pickle=False) as archive:
                need(len(archive.files) == len(set(archive.files)), "Duplicate NPZ array keys")
                raw = {key: archive[key] for key in archive.files}
            expected = 42 if record.get("classifier_prefix") == "model.23.one2one_cv3." else None
            checked = audit_capture(record, raw, expected_classifier_tensors=expected)
            checked["record_path"] = relative
            results.append(checked)
        except (AuditError, ValueError, TypeError, KeyError, OSError) as error:
            failures.append({"record_path": relative, "error_type": type(error).__name__, "message": str(error)})
    return {"schema": SCHEMA, "status": "failed" if failures else "passed", "input_directory": str(folder),
            "verification_script_sha256": sha(Path(__file__)), "numpy_version": np.__version__, "python_version": platform.python_version(),
            "tolerances": TOLERANCES, "correction_provenance": CORRECTION_PROVENANCE,
            "capture_count": len(paths), "passed_capture_count": len(results),
            "captures": results, "failures": failures, "artifacts": artifacts,
            "new_model_forwards": 0, "new_autograd_calls": 0, "native_optimizer_calls": 0,
            "bitwise_optimizer_replay_claimed": False,
            "limits": "FP64 formula and saved-data arithmetic verification, with predeclared FP32 bounds. It does not rerun the model, prove an exact CUDA replay, independently execute restoration, or recreate missing full-model gradients."}


def synthetic_fixture():
    """Small, explicitly synthetic arrays; no model or optimizer is executed."""
    names = ["classifier." + n for n in ("new", "zero", "none", "history", "zero_lr")]
    groups = [{"index": 0, "parameter_names": names[:-1], "param_group": "weight", "lr": .007,
               "betas": [.8, .95], "eps": 1e-8, "weight_decay": .03, "amsgrad": False,
               "maximize": False, "decoupled_weight_decay": True, "fused": False, "foreach": False},
              {"index": 1, "parameter_names": names[-1:], "param_group": "zero_lr", "lr": 0.,
               "betas": [.6, .9], "eps": 1e-8, "weight_decay": .02, "amsgrad": False,
               "maximize": False, "decoupled_weight_decay": True, "fused": False, "foreach": False}]
    gradients = {names[0]: np.array([.2, -.3], np.float32), names[1]: np.zeros(2, np.float32),
                 names[2]: None, names[3]: np.array([-.4, .5], np.float32),
                 names[4]: np.array([-.1, .1], np.float32)}
    total_norm = np.asarray(norm(g for g in gradients.values() if g is not None), dtype=np.float32)
    coefficient = native_clip_coefficient(total_norm, .25)
    raw = {"clip/native_total_norm": total_norm, "clip/coefficient": np.asarray(coefficient)}
    record = {"schema": OBSERVER_SCHEMA, "status": "completed", "capture_selected": True,
              "native_boundary_index": 5, "classifier_prefix": "classifier.", "amp_enabled": False,
              "amp_step_skipped": False, "native_events": ["unscale", "clip", "scaler_step"],
              "optimizer_step_invocations": 1, "optimizer_step_completions": 1,
              "gradient_parameters_remaining_after_zero": 0, "scaler_scale_before": 1., "scaler_scale_after": 1.,
              "parameter_groups": groups, "optimizer_before_keys": {}, "optimizer_after_keys": {},
              "classifier_state_steps_before": {}, "classifier_state_steps_after": {},
              "contributing_batch_count": 1, "contributing_batches": [{"batch_id": "synthetic-only",
              "global_batch_index": 0, "branch_schedule": {"one2many": .1, "one2one": .9}}],
              "ema_before": {"present": False, "enabled": False, "updates": None},
              "ema_after": {"present": False, "enabled": False, "updates": None},
              "native_clipping": {"coefficient_epsilon": 1e-6, "norm_type": 2., "max_norm": .25,
              "returned_norm_dtype": "torch.float32", "returned_preclip_total_norm": float(total_norm),
              "factor_from_native_return_and_pinned_epsilon": float(coefficient)}}
    states = {}
    for i, name in enumerate(names):
        group = groups[int(i == 4)]
        parameter = np.array([.2+i*.1, -.3-i*.1], dtype=np.float32)
        raw["parameter_before/"+name] = parameter
        initialized = i != 0
        state = {"initialized": initialized, "step": 7 if initialized else 0,
                 "exp_avg": np.array([.3, -.2], np.float32) if initialized else np.zeros(2),
                 "exp_avg_sq": np.array([.1, .3], np.float32) if initialized else np.zeros(2)}
        states[name] = state
        record["optimizer_before_keys"][name] = ["exp_avg", "exp_avg_sq", "step"] if initialized else []
        record["classifier_state_steps_before"][name] = 7. if initialized else None
        if initialized:
            for key in ("exp_avg", "exp_avg_sq"):
                raw[f"optimizer_before/{name}/{key}"] = state[key].copy()
            raw[f"optimizer_before/{name}/step"] = np.asarray(7., np.float32)
        gradient = gradients[name]
        if gradient is None:
            post_parameter = parameter.copy()
            post_state = {key: state[key] for key in ("exp_avg", "exp_avg_sq", "step")}
        else:
            clipped = np.multiply(gradient, coefficient, dtype=np.float32)
            raw["gradient_before_clip/"+name], raw["gradient_after_clip/"+name] = gradient, clipped
            formula = adamw_formula(parameter, clipped, state, group)
            post_parameter = formula["parameter"].astype(np.float32)
            post_state = {key: formula[key] for key in ("exp_avg", "exp_avg_sq", "step")}
        record["optimizer_after_keys"][name] = ["exp_avg", "exp_avg_sq", "step"]
        record["classifier_state_steps_after"][name] = float(post_state["step"])
        for key in ("exp_avg", "exp_avg_sq", "step"):
            raw[f"optimizer_after/{name}/{key}"] = np.asarray(post_state[key], dtype=np.float32)
        raw["parameter_after/"+name] = post_parameter
        raw["parameter_delta_fp64/"+name] = post_parameter.astype(np.float64)-parameter.astype(np.float64)
    for stage, key in (("before", "gradient_before_clip"), ("after", "gradient_after_clip")):
        rows = []
        for group in groups:
            present = [n for n in group["parameter_names"] if gradients[n] is not None]
            rows.append({"index": group["index"], "gradient_parameter_names": present,
                         "gradient_parameter_count": len(present), "gradient_element_count": 2*len(present),
                         "finite": True, "gradient_l2_fp64": norm(raw[key+"/"+n] for n in present)})
        record["gradient_groups_"+stage+"_clip"] = rows
        record["full_gradient_l2_fp64_"+stage+"_clip"] = norm(raw[key+"/"+n] for n in names if gradients[n] is not None)
    delta_rows = []
    for group in groups:
        deltas = [raw["parameter_delta_fp64/"+n] for n in group["parameter_names"]]
        delta_rows.append({"index": group["index"], "parameter_delta_l2_fp64": norm(deltas),
                           "parameter_delta_max_abs": max(float(np.abs(d).max()) for d in deltas),
                           "changed_parameter_count": sum(bool(np.any(d)) for d in deltas)})
    record["parameter_group_deltas"] = delta_rows
    record["changed_parameter_count"] = sum(r["changed_parameter_count"] for r in delta_rows)
    record["parameter_change_observed"] = record["changed_parameter_count"] > 0
    record["full_parameter_delta_l2_fp64"] = norm(raw["parameter_delta_fp64/"+n] for n in names)
    row = {"identity": "synthetic-scalar", "status": "projected", "projection_name": PROJECTION_NAME,
           "batch_id": "synthetic-only", "global_batch_index": 0, "pre_step_logit": .4,
           "full_model_logit_change_measured": False, "finite_held_feature_logit_change_measured": False,
           "absent_jacobian_parameter_names": []}
    for name in names:
        raw["projection/000/jacobian/"+name] = np.array([.6, -.7], np.float32)
    for stage, field, sign in (("parameter_delta_fp64", PROJECTION_NAME, 1),
                               ("gradient_before_clip", "jacobian_dot_negative_accumulated_gradient_before_clip", -1),
                               ("gradient_after_clip", "jacobian_dot_negative_accumulated_gradient_after_clip", -1)):
        row[field] = math.fsum(float((sign * raw["projection/000/jacobian/"+n].astype(np.float64)
                                     * raw[stage+"/"+n]).sum()) for n in names if stage+"/"+n in raw)
    row["jacobian_l2_fp64"] = norm(raw["projection/000/jacobian/"+n] for n in names)
    record["classifier_projections"] = [row]
    return record, raw


def self_test():
    tolerance_sha = hashlib.sha256(json.dumps(TOLERANCES, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    need(tolerance_sha == CORRECTION_PROVENANCE["unchanged_tolerances_sha256"], "Original declared tolerances changed")
    regression_norm = np.asarray(717.503173828125, np.float32)
    reconstructed = native_clip_coefficient(regression_norm, 10.)
    direct = np.divide(np.float32(10), np.add(regression_norm, np.float32(1e-6), dtype=np.float32), dtype=np.float32)
    need(int(np.asarray(reconstructed).view(np.uint32)) == 1013209328
         and int(np.asarray(direct).view(np.uint32)) == 1013209329,
         "Native reciprocal-multiply clipping regression failed")
    need(native_clip_coefficient(np.float32(0), 10.) == np.float32(1), "Zero-norm clamp regression failed")
    record, raw = synthetic_fixture()
    baseline = audit_capture(record, raw, expected_classifier_tensors=5)
    need(baseline["None_gradient_parameters"] == ["classifier.none"]
         and baseline["present_zero_gradient_parameters"] == ["classifier.zero"]
         and baseline["newly_initialized_optimizer_parameters"] == ["classifier.new"],
         "Synthetic semantic cases were not exercised")
    cases = []
    mutations = {
        "clipping_one_FP32_value_corrupted": lambda r, a: a["gradient_after_clip/classifier.history"].__setitem__(0, np.nextafter(a["gradient_after_clip/classifier.history"][0], np.float32(np.inf))),
        "first_moment_corrupted": lambda r, a: a["optimizer_after/classifier.history/exp_avg"].__setitem__(0, np.float32(10)),
        "second_moment_corrupted": lambda r, a: a["optimizer_after/classifier.history/exp_avg_sq"].__setitem__(0, np.float32(10)),
        "None_gradient_parameter_moved": lambda r, a: a["parameter_after/classifier.none"].__setitem__(0, np.float32(10)),
        "zero_gradient_momentum_incorrectly_skipped": lambda r, a: a["optimizer_after/classifier.zero/exp_avg"].__setitem__(slice(None), a["optimizer_before/classifier.zero/exp_avg"]),
        "live_beta_not_used": lambda r, a: r["parameter_groups"][0]["betas"].__setitem__(0, .5),
        "live_learning_rate_not_used": lambda r, a: r["parameter_groups"][0].__setitem__("lr", .02),
        "decoupled_decay_removed": lambda r, a: r["parameter_groups"][0].__setitem__("weight_decay", 0.),
        "projection_corrupted": lambda r, a: r["classifier_projections"][0].__setitem__(PROJECTION_NAME, 10.),
        "present_gradient_array_missing": lambda r, a: a.pop("gradient_before_clip/classifier.history"),
        "clip_epsilon_changed": lambda r, a: r["native_clipping"].__setitem__("coefficient_epsilon", 1e-5),
    }
    for label, mutate in mutations.items():
        changed_record, changed_raw = copy.deepcopy(record), {k: v.copy() for k, v in raw.items()}
        mutate(changed_record, changed_raw)
        try:
            audit_capture(changed_record, changed_raw, expected_classifier_tensors=5)
        except AuditError as error:
            cases.append({"case": label, "status": "rejected_as_required", "reason": str(error)})
        else:
            raise AuditError("Deliberate corruption was accepted: " + label)
    return {"schema": SCHEMA, "status": "passed", "self_test_only": True,
            "verification_script_sha256": sha(Path(__file__)), "tolerances": TOLERANCES,
            "correction_provenance": CORRECTION_PROVENANCE,
            "clipping_operation_order_regression": {"status": "passed", "native_norm": float(regression_norm),
                "captured_and_reconstructed_FP32_bits": 1013209328, "superseded_direct_division_FP32_bits": 1013209329,
                "tolerances_unchanged_sha256": tolerance_sha},
            "positive_semantic_cases": ["uninitialized_state", "nonzero_initial_moments", "None_gradient_skipped",
                "zero_gradient_moments_advance", "live_per_group_betas_and_lr", "zero_lr_moments_advance",
                "decoupled_decay", "clipping", "Jacobian_actual_delta_projection"],
            "deliberate_corruptions": cases, "failures": [], "new_model_forwards": 0,
            "new_autograd_calls": 0, "native_optimizer_calls": 0,
            "limits": "Synthetic NumPy fixtures exercise checker semantics, not model behavior or fused CUDA arithmetic."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="Directory containing record.json/raw.npz capture pairs, recursively")
    inputs.add_argument("--self-test", action="store_true", help="NumPy-only semantic fixtures and deliberate-corruption rejection checks")
    parser.add_argument("--output", type=Path, required=True, help="Independent JSON audit receipt")
    args = parser.parse_args()
    output = args.output.resolve()
    need(output.name not in {"record.json", "raw.npz"}, "Output must not replace an input capture")
    try:
        receipt = self_test() if args.self_test else audit_directory(args.input)
    except (AuditError, ValueError, TypeError, KeyError, OSError) as error:
        receipt = {"schema": SCHEMA, "status": "failed", "tolerances": TOLERANCES,
                   "correction_provenance": CORRECTION_PROVENANCE,
                   "verification_script_sha256": sha(Path(__file__)), "failures": [{"message": str(error)}],
                   "new_model_forwards": 0, "new_autograd_calls": 0, "native_optimizer_calls": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": receipt["status"], "capture_count": receipt.get("capture_count", 0),
                      "passed_capture_count": receipt.get("passed_capture_count", 0),
                      "failures": receipt["failures"], "output": str(output)}, sort_keys=True))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())

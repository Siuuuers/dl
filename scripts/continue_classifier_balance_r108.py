#!/usr/bin/env python3
"""Recover one serialized R108 graph and execute only its unconsumed second graph.

The initial mixed graph completed all scientific and restoration checks, saved
raw arrays, then failed exporting a NumPy boolean to JSON. This explicit repair
does not repeat that graph or alter its intervention, selection, or tolerances.
"""
from __future__ import annotations

import argparse
import gc
import importlib.metadata as metadata
from pathlib import Path
import random
import sys
import time

import numpy as np

import probe_classifier_balance_r108 as core


def recover_mixed(args):
    """All recalculation is on saved arrays; unavailable run metadata stays absent."""
    protocol = core.read(core.output(args, "protocol.json"))
    targets = protocol["preselected_targets"]["mixed"]
    with np.load(core.output(args, "mixed.npz"), allow_pickle=False) as archive:
        raw = {name: archive[name] for name in archive.files}
    core.require(all(np.isfinite(v).all() for v in raw.values()), "Nonfinite initial raw array")
    g = raw["component_gradients"].astype(np.float64)
    native = raw["native_classification_gradient"].astype(np.float64)
    baseline, candidate = g.sum(0), np.array([2., 1., 1.]) @ g
    closure_error = np.abs(native - baseline)
    closure_bound = core.BOUNDS["gradient_closure_atol"] + core.BOUNDS["gradient_closure_operand_rtol"] * np.abs(g).sum(0)
    core.require(np.all(closure_error <= closure_bound), "Recovered native gradient closure failed")
    q, z = raw["quality_targets"], raw["logits"]
    # The exact original Torch reduction result was in the lost JSON, not NPZ.
    # Keep this explicitly reconstructed NumPy scale distinct from native scale.
    qsum64 = float(q.astype(np.float64).sum())
    scale64 = .9 * .5 * 4 / max(qsum64, 1.)
    analytic = core.derivative_analytic(z, q, scale64)
    direct = raw["direct_native_logit_gradient"].astype(np.float64)
    error = np.abs(direct - analytic)
    bound = core.BOUNDS["analytic_derivative_atol"] + core.BOUNDS["analytic_derivative_rtol"] * np.abs(analytic)
    core.require(np.all(error <= bound), "Recovered analytic derivative check failed")
    records, jacobian_index = [], 0
    for target in targets:
        bi, local = target["batch_image_index"], target["retained_image_target_row"]
        anchors = np.flatnonzero(raw["foreground"][bi] & (raw["owner"][bi] == local)).tolist()
        if not anchors:
            records.append({**target, "status": "no_foreground_assignment", "replacement_selected": False})
            continue
        anchor = min(anchors, key=lambda a: (-float(q[bi, a, 0]), a))
        j = raw["selected_logit_jacobians"][jacobian_index].astype(np.float64)
        a = float(direct[bi, anchor, 0])
        own, own_partial = a * j, target["group"] == "partial"
        parts = {"own": own, "other_partial_foreground": g[0] - own if own_partial else g[0],
                 "other_complete_foreground": g[1] if own_partial else g[1] - own, "background": g[2]}
        changed_parts = {name: value * (2 if name == "other_partial_foreground" or (name == "own" and own_partial) else 1)
                         for name, value in parts.items()}
        directions = {"baseline": core.dot_report(j, baseline, negative=True),
                      "partial_factor2": core.dot_report(j, candidate, negative=True),
                      "native_direct_baseline": core.dot_report(j, native, negative=True)}
        propagated, observed = float(np.abs(j) @ closure_bound), float(np.abs(j) @ closure_error)
        for name in ("baseline", "partial_factor2"):
            directions[name]["native_gradient_closure_envelope"] = propagated
            directions[name]["observed_native_gradient_closure_projection_bound"] = observed
            directions[name]["sign_exceeds_closure_envelope"] = bool(abs(directions[name]["value"]) > propagated + directions[name]["reduction_bound"])
        probability = float(np.exp(-np.logaddexp(0., -float(z[bi, anchor, 0]))))
        quality = float(q[bi, anchor, 0])
        request = 1 if a < 0 else -1 if a > 0 else 0
        records.append({**target, "status": "measured", "anchor": anchor, "native_owner_anchor_count": len(anchors),
            "actual_foreground": True, "zero_quality_positive": quality == 0,
            "logit": float(z[bi, anchor, 0]), "probability": probability, "quality_target": quality,
            "probability_relative_to_quality": "below" if probability < quality else "above" if probability > quality else "equal",
            "direct_dloss_dlogit": a, "analytic_dloss_dlogit": float(analytic[bi, anchor, 0]),
            "analytic_scale_source": "Recovered NumPy float64 target sum; original native scale unavailable",
            "own_requested_logit_direction": request, "jacobian_array_row": jacobian_index,
            "own_gradient_factor_candidate": 2 if own_partial else 1,
            "baseline_own_and_other_directions": {name: core.dot_report(j, value, negative=True) for name, value in parts.items()},
            "candidate_own_and_other_directions": {name: core.dot_report(j, value, negative=True) for name, value in changed_parts.items()},
            "negative_gradient_logit_directions": directions,
            "negative_gradient_probability_directions": {name: probability * (1 - probability) * value["value"] for name, value in directions.items()},
            "direction_agrees_with_own_request": {name: bool(d["resolved_sign"] == request) if request and d["resolved_sign"] else None
                                                for name, d in directions.items()},
            "candidate_minus_baseline_direction": core.dot_report(j, g[0], negative=True)})
        jacobian_index += 1
    core.require(jacobian_index == len(raw["selected_logit_jacobians"]) == 6, "Initial saved Jacobian ordering/count differs")
    gram = g @ g.T
    aggregates = {**dict(zip(core.COMPONENTS, g)), "foreground": g[0] + g[1], "candidate_weighted_foreground": 2 * g[0] + g[1]}
    p = np.exp(-np.logaddexp(0., -z.astype(np.float64)))
    q64 = q.astype(np.float64)
    terms = (np.logaddexp(0., z.astype(np.float64)) - q64 * z) * (p - q64)**2
    scalar_parts = [float(terms[mask].sum() * scale64) for mask in
                    (raw["partial_foreground"], raw["complete_foreground"], ~raw["foreground"])]
    return {"batch": "mixed", "record_status": "recovered_from_saved_raw_after_JSON_serialization_failure",
        "recovery_model_loads": 0, "recovery_model_forwards": 0,
        "raw_sha256": core.sha(core.output(args, "mixed.npz")), "components": list(core.COMPONENTS),
        "reconstructed_numpy_scaling": {"class_gain": .5, "batch_multiplier": 4, "one2one_weight": .9,
            "float64_target_sum": qsum64, "normalizer": max(qsum64, 1.), "scale": scale64},
        "reconstructed_numpy_scalars": {"baseline": sum(scalar_parts), "components": scalar_parts,
                                        "candidate": 2 * scalar_parts[0] + scalar_parts[1] + scalar_parts[2]},
        "branch_schedule": protocol["branch_schedule"],
        "counts": {"partial_foreground": int(raw["partial_foreground"].sum()), "complete_foreground": int(raw["complete_foreground"].sum()),
            "background": int((~raw["foreground"]).sum()), "foreground": int(raw["foreground"].sum()),
            "foreground_zero_quality": int((raw["foreground"] & (q[..., 0] == 0)).sum())},
        "classifier_parameter_count": int(g.shape[1]), "parameter_tensor_count_from_frozen_graph_assertion": 42,
        "component_gram": gram.tolist(), "component_norms": dict(zip(core.COMPONENTS, np.sqrt(np.diag(gram)).tolist())),
        "component_dots_complete_gradients": {name: {"baseline": core.dot_report(value, baseline), "partial_factor2": core.dot_report(value, candidate)}
                                              for name, value in aggregates.items()},
        "partial_vs_complete": core.dot_report(g[0], g[1]), "foreground_vs_background": core.dot_report(g[0] + g[1], g[2]),
        "baseline_vs_candidate": core.dot_report(baseline, candidate), "selected_target_directions": records,
        "checks": {"native_gradient_reconstructed": True, "gradient_max_absolute_error": float(closure_error.max()),
            "gradient_max_fraction_of_envelope": float((closure_error / closure_bound).max()), "recovered_analytic_derivative_passed": True,
            "recovered_analytic_max_absolute_error": float(error.max()), "recovered_analytic_max_fraction_of_envelope": float((error / bound).max()),
            "original_native_scalar_and_derivative_checks": "Passed before raw save, as established by frozen source control flow; original scalar/vector JSON was not serialized.",
            "state_restoration": "frozen_graph returned only after finally restoration and equality/hash assertions; raw was saved after return. Original before/after hashes unavailable.",
            "all_raw_values_finite": True},
        "unavailable_initial_record_fields": ["original native loss vector and scalar", "original native target-sum/scale rounding",
            "original parameter names/shapes", "temporarily changed buffer names", "elapsed timing", "process memory readings", "before/after state hashes"],
        "complete_state_restored": True, "restoration_evidence": "Source control flow and post-return raw-save location, not a recovered state-hash record"}


def verify_repair(args):
    initial = core.output(args, "initial-runner.py").read_text()
    current = Path(core.__file__).read_text()
    old = 'direction[name]["sign_exceeds_closure_envelope"] = abs(direction[name]["value"]) > propagated + direction[name]["reduction_bound"]'
    new = 'direction[name]["sign_exceeds_closure_envelope"] = bool(abs(direction[name]["value"]) > propagated + direction[name]["reduction_bound"])'
    core.require(initial.count(old) == 1 and initial.replace(old, new) == current, "Core scientific runner changed beyond one serialization boolean")
    freeze = core.read(core.output(args, "initial-protocol-freeze.json"))
    core.require(core.sha(core.output(args, "initial-runner.py")) == freeze["runner_sha256"], "Initial runner snapshot differs")
    core.require(core.sha(core.output(args, "initial-protocol.json")) == core.sha(core.output(args, "protocol.json")) == freeze["protocol_sha256"],
                 "Initial protocol changed")
    receipt = core.read(core.output(args, "initial-execution.json"))
    expected = {"status": "failed", "batch": "mixed", "error_type": "TypeError", "model_forwards_started": 1,
                "model_forwards_completed": 1, "component_parameter_calls": 4, "direct_logit_calls": 1,
                "selected_jacobian_calls": 6, "optimizer_updates": 0, "EMA_updates": 0, "recognition_evaluations": 0}
    core.require(all(receipt[k] == v for k, v in expected.items()), "Initial bounded failure receipt differs")
    return freeze, receipt


def prepare(args):
    core.require(not core.output(args, "continuation-protocol.json").exists(), "Continuation already frozen")
    core.require(not core.output(args, "nonempty.npz").exists(), "Second graph already exists")
    freeze, receipt = verify_repair(args)
    _, verified = core.verify_inputs(args)
    core.require(core.encoded(verified) == core.output(args, "input-validation.json").read_bytes(), "Inputs changed")
    mixed = recover_mixed(args)
    core.save(core.output(args, "mixed.json"), mixed)
    spec = {"schema": "classifier-balance-r108-continuation-v1",
        "reason": "First graph passed scientific and restoration checks and saved raw, then JSON rejected a NumPy bool. Preserve it, recalculate only saved-array metrics, run only unconsumed nonempty graph.",
        "original_protocol_sha256": freeze["protocol_sha256"], "original_runner_sha256": freeze["runner_sha256"],
        "patched_runner_sha256": core.sha(core.__file__), "continuation_runner_sha256": core.sha(__file__),
        "initial_execution_sha256": core.sha(core.output(args, "initial-execution.json")),
        "preserved_mixed_raw_sha256": core.sha(core.output(args, "mixed.npz")),
        "recovered_mixed_record_sha256": core.sha(core.output(args, "mixed.json")),
        "allowed_model_graphs": ["nonempty"], "additional_model_loads": 1, "additional_model_forwards": 1,
        "cumulative_model_forwards": 2, "cumulative_model_loads": 2,
        "selection_intervention_bounds_unchanged": True, "numerical_bounds": core.BOUNDS,
        "additional_derivative_budget": {"component_parameter_calls": 4, "direct_logit_calls": 1, "selected_jacobian_calls_max": 6},
        "optimizer_updates": 0, "EMA_updates": 0, "recognition_evaluations": 0,
        "initial_scientific_graphs_completed": receipt["model_forwards_completed"],
        "unavailable_metadata_policy": "Do not invent native loss vector, timing, memory, parameter metadata, state hashes or exact original scalar rounding.",
        "prepared_before_continuation_model_import": True, "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    core.save(core.output(args, "continuation-protocol.json"), spec)
    core.save(core.output(args, "continuation-freeze.json"), {"protocol_sha256": core.sha(core.output(args, "continuation-protocol.json")),
        "runner_sha256": core.sha(__file__), "core_runner_sha256": core.sha(core.__file__), "model_loads": 0, "model_forwards": 0})
    print(core.encoded(spec).decode(), flush=True)


def run(args):
    core.require(not core.output(args, "continuation-execution.json").exists(), "Existing continuation preserved; no automatic retry")
    _, initial = verify_repair(args)
    freeze = core.read(core.output(args, "continuation-freeze.json"))
    protocol = core.read(core.output(args, "continuation-protocol.json"))
    core.require(core.sha(core.output(args, "continuation-protocol.json")) == freeze["protocol_sha256"]
        and core.sha(__file__) == freeze["runner_sha256"] and core.sha(core.__file__) == freeze["core_runner_sha256"], "Continuation executable/protocol differs")
    core.require(core.sha(core.output(args, "mixed.npz")) == protocol["preserved_mixed_raw_sha256"]
        and core.sha(core.output(args, "mixed.json")) == protocol["recovered_mixed_record_sha256"], "Preserved initial evidence differs")
    batches, verification = core.verify_inputs(args)
    core.require(core.encoded(verification) == core.output(args, "input-validation.json").read_bytes(), "Reverified inputs differ")
    names = ("model_loads", "model_forwards_started", "model_forwards_completed", "component_parameter_calls", "direct_logit_calls",
             "selected_jacobian_calls", "optimizer_updates", "EMA_updates", "recognition_evaluations")
    counters = {name: initial[name] for name in names}
    progress = {"phase": "runtime_import", "batch": "nonempty", "counts_include_preserved_initial_graph": True}
    core.save(core.output(args, "continuation-execution.json"), {"status": "running", **progress, **counters})
    hooks, outer_rng, torch = [], None, None
    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import BaseModel
        import quality_focal_r61 as focal
        core.require(torch.__version__ == "2.14.1+cpu" and metadata.version("ultralytics") == "8.4.182", "Declared runtime differs")
        core.require(Path(ultralytics.__file__).resolve().parent == (args.native_root / "ultralytics").resolve(), "Native import path differs")
        focal.verify_native_sources()
        outer_rng = core.rng_snapshot(torch)
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        random.seed(46)
        np.random.seed(46)
        torch.manual_seed(46)
        core.save(core.output(args, "continuation-runtime.json"), {"torch": torch.__version__, "torchvision": metadata.version("torchvision"),
            "ultralytics": metadata.version("ultralytics"), "opencv_python_headless": metadata.version("opencv-python-headless"),
            "opencv_note": "Headless OpenCV package substitutes the GUI package in this isolated CPU environment; saved tensors bypass image loading/augmentation.",
            "python": sys.version.split()[0], "numpy": np.__version__, "device": "cpu", "native_commit": core.NATIVE_COMMIT,
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(), "memory_before_load": core.memory_record()})

        def started(module, inputs):
            if isinstance(module, BaseModel):
                core.require(counters["model_forwards_started"] == 1 and progress["phase"] == "frozen_graph", "Only remaining nonempty graph allowed")
                counters["model_forwards_started"] += 1
                core.save(core.output(args, "continuation-execution.json"), {"status": "running", **progress, **counters})

        def completed(module, inputs, result):
            if isinstance(module, BaseModel):
                counters["model_forwards_completed"] += 1

        hooks = [torch.nn.modules.module.register_module_forward_pre_hook(started), torch.nn.modules.module.register_module_forward_hook(completed)]
        core.require(core.available_memory() >= 4 * 1024**3, "Available memory below original guard")
        progress["phase"] = "model_load"
        counters["model_loads"] += 1
        model = YOLO(str(args.r104_work / "models/reference-last.pt")).model.float().cpu()
        core.require(counters["model_forwards_started"] == 1, "Model load consumed graph")
        model.args = get_cfg(overrides={**verification["recipe"], "task": "pose", "mode": "train", "workers": 0})
        head = model.model[-1]
        core.require(type(head).__name__ == "Pose26" and head.reg_max == 1 and head.nc == 1 and list(head.kpt_shape) == [2, 3], "Model architecture differs")
        core.require(sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()) > 10, "Unfused model required")
        progress["phase"] = "frozen_graph"
        print("Executing only remaining nonempty graph; preserved mixed graph is not rerun.", flush=True)
        record, raw = core.frozen_graph("nonempty", model, batches["nonempty"], verification["preselected_targets"]["nonempty"], focal, torch, counters, args)
        core.require(counters["model_forwards_started"] == counters["model_forwards_completed"] == 2
            and counters["component_parameter_calls"] == 8 and counters["direct_logit_calls"] == 2
            and counters["selected_jacobian_calls"] <= 12, "Cumulative graph/gradient budget differs")
        np.savez_compressed(core.output(args, "nonempty.npz"), **raw)
        record["raw_sha256"] = core.sha(core.output(args, "nonempty.npz"))
        core.save(core.output(args, "nonempty.json"), record)
        core.require(core.sha(args.r104_work / "models/reference-last.pt") == core.MODEL_SHA, "Checkpoint bytes changed")
        core.require(core.sha(core.output(args, "mixed.npz")) == protocol["preserved_mixed_raw_sha256"], "Initial raw changed")
        result = {"schema": "classifier-balance-r108-results-v1", "status": "completed_with_documented_serialization_recovery",
            "original_protocol_sha256": protocol["original_protocol_sha256"], "continuation_protocol_sha256": freeze["protocol_sha256"],
            "graphs": [core.read(core.output(args, "mixed.json")), record], "counters": counters,
            "preflight_forwards": 0, "automatic_promotion": False, "scope": core.make_protocol(verification)["limits"],
            "recovery": "First mixed graph never repeated; its raw arrays support recovered metrics. Nonempty is the second and final cumulative model graph."}
        core.save(core.output(args, "results.json"), result)
        core.save(core.output(args, "continuation-execution.json"), {"status": "completed", "completed_scientific_graphs": 2, **counters})
        del raw, model
        gc.collect()
    except BaseException as exc:
        core.save(core.output(args, "continuation-execution.json"), {"status": "failed", **progress, "error_type": type(exc).__name__, "error": str(exc), **counters})
        raise
    finally:
        for hook in hooks:
            hook.remove()
        if outer_rng is not None:
            core.rng_restore(torch, outer_rng)
            core.require(core.encoded(core.rng_record(core.rng_snapshot(torch))) == core.encoded(core.rng_record(outer_rng)), "Outer RNG not restored")
    artifacts = {p.name: {"bytes": p.stat().st_size, "sha256": core.sha(p)} for p in args.output.glob("classifier-*")
                 if p.is_file() and p.name != "classifier-validation.json"}
    core.save(core.output(args, "validation.json"), {"status": "passed_with_documented_serialization_recovery", "artifacts": artifacts,
        "counters": counters, "outer_rng_restored": True, "initial_raw_preserved": True, "initial_graph_not_repeated": True,
        "nonempty_state_restoration_verified": True,
        "mixed_restoration_evidence": "Frozen source control flow establishes restoration before raw save; original hashes unavailable.",
        "both_graph_numerical_gates_passed": True, "no_updates_or_recognition": True})
    print("Completed cumulative two graphs; no training, recognition evaluation, or initial-graph rerun.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--r93-work", type=Path, required=True)
    parser.add_argument("--r104-work", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else run)(args)


if __name__ == "__main__":
    main()

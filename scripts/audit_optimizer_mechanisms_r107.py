#!/usr/bin/env python3
"""Audit six saved R98 classifier updates and one conditional moment ablation.

NumPy only. No model, autograd, optimizer, or training is executed. The inherited
R98 verifier must pass unchanged before the new saved-array calculations begin.
The observed second moment is fixed in both the decomposition and the single
counterfactual. This is not R104 replay, finite counterfactual inference, or a
recognition comparison.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import resource
import sys
import time

sys.dont_write_bytecode = True
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/thesis/evidence/optimizer-mechanisms-r107/protocol.json"
PROTOCOL_SHA256 = "26095d8f5116af24a51c4463a6366d91778d12efb2dcba9560aaeeb138a4e190"
FIELDS = (
    "ordinary_unclipped", "ordinary_clipped", "signed_clipped",
    "lr_weighted_clipped", "bias_lr_weighted_clipped", "current", "history",
    "decay", "modelled_total", "history_ablated", "observed_actual",
    "canonical_formula_delta", "denominator_bridge", "actual_minus_modelled",
)
MECHANISMS = ("current", "history", "decay", "modelled_total", "history_ablated")
GRADIENT_FIELDS = ("ordinary_unclipped", "ordinary_clipped", "signed_clipped",
                   "lr_weighted_clipped", "bias_lr_weighted_clipped")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_verifier(return_root, protocol):
    path = return_root / "source/scripts/verify_optimizer_observer_r98.py"
    need(path.is_file() and sha(path) == protocol["original_verifier_sha256"],
         "Returned verifier differs from the fixed protocol")
    spec = importlib.util.spec_from_file_location("r107_pinned_r98_verifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def round_bound(verifier, absolute_sum):
    t = verifier.TOLERANCES
    return (t["projection_abs_tolerance"]
            + t["projection_sum_abs_FP64_epsilon_multiplier"] * verifier.EPS64 * absolute_sum)


def sign(value, bound):
    need(math.isfinite(value) and math.isfinite(bound) and bound >= 0, "Invalid sign interval")
    return "positive" if value > bound else "negative" if value < -bound else "indeterminate"


def scalar_projection(verifier, parts, absolute_parts, sensitivity=None):
    value, absolute_sum = math.fsum(parts), math.fsum(absolute_parts)
    bound = round_bound(verifier, absolute_sum)
    return {"value": value, "sum_absolute_products": absolute_sum,
            "fp64_reduction_bound": bound, "algebraic_sign": sign(value, bound),
            "bridge_envelope_bound": None if sensitivity is None else sensitivity + bound,
            "bridge_envelope_sign": "not_applicable" if sensitivity is None else sign(value, sensitivity + bound)}


def parameter_components(verifier, parameter, gradient_before, gradient_after,
                         state0, state1, group, observed_delta, present):
    """One parameter, with recorded updated v fixed in all new formulas."""
    p = np.asarray(parameter, dtype=np.float64)
    zero = np.zeros_like(p)
    if not present:
        need(np.array_equal(observed_delta, zero), "grad=None parameter changed")
        return {**{key: zero for key in FIELDS}, "native_bound": zero,
                "bridge_absolute": zero, "native_gate_ratio": 0.0,
                "derived_bridge_ratio": 0.0, "denominator_min": None,
                "denominator_max": None, "step": state0["step"],
                "current_scalar_factor": 0.0, "gradient_present": False}
    g0 = np.asarray(gradient_before, dtype=np.float64)
    g1 = np.asarray(gradient_after, dtype=np.float64)
    g = -g1 if group.get("maximize", False) else g1
    beta1, beta2 = map(float, group["betas"])
    lr, decay, epsilon = (float(group[k]) for k in ("lr", "weight_decay", "eps"))
    step = int(state1["step"])
    need(step == state0["step"] + 1, "Parameter optimizer step did not advance once")
    c1, c2 = 1.0 - beta1 ** step, 1.0 - beta2 ** step
    second = state1["max_exp_avg_sq"] if group.get("amsgrad", False) else state1["exp_avg_sq"]
    denominator = np.sqrt(np.asarray(second, dtype=np.float64)) / math.sqrt(c2) + epsilon
    need(np.isfinite(denominator).all() and (denominator > 0).all(), "Invalid observed denominator")
    factor = lr * (1.0 - beta1) / c1
    current = -(lr / c1) * ((1.0 - beta1) * g) / denominator
    history = -(lr / c1) * (beta1 * np.asarray(state0["exp_avg"], dtype=np.float64)) / denominator
    weight_decay = -lr * decay * p
    modelled = current + history + weight_decay
    ablated = current + weight_decay
    actual = np.asarray(observed_delta, dtype=np.float64)
    canonical = verifier.adamw_formula(parameter, gradient_after, state0, group)
    canonical_delta = canonical["parameter"] - p
    bridge = canonical_delta - modelled
    derived = canonical["parameter_bound"] + np.abs(bridge)
    # The original gate is also executed by audit_directory before this routine.
    native_gate = verifier.bounded(p + actual, canonical["parameter"], canonical["parameter_bound"],
                                   "Unchanged canonical parameter gate")
    # A distinct triangle bound translates that gate to the observed-v formula.
    # This does not modify or replace the inherited canonical tolerance.
    translated_gate = verifier.bounded(actual, modelled, derived,
                                       "Observed-v parameter bridge")
    return {"ordinary_unclipped": -g0, "ordinary_clipped": -g1,
            "signed_clipped": -g, "lr_weighted_clipped": -lr * g,
            "bias_lr_weighted_clipped": -factor * g,
            "current": current, "history": history, "decay": weight_decay,
            "modelled_total": modelled, "history_ablated": ablated,
            "observed_actual": actual, "canonical_formula_delta": canonical_delta,
            "denominator_bridge": bridge, "actual_minus_modelled": actual - modelled,
            "native_bound": canonical["parameter_bound"], "bridge_absolute": np.abs(bridge),
            "native_gate_ratio": native_gate["max_bound_ratio"],
            "derived_bridge_ratio": translated_gate["max_bound_ratio"],
            "denominator_min": float(denominator.min()),
            "denominator_max": float(denominator.max()), "step": step,
            "current_scalar_factor": factor, "gradient_present": True}


def synthetic_checks(verifier):
    """Exercise implementation edge cases; these are not training observations."""
    cases = []
    parameter = np.array([0.2, -0.4], dtype=np.float32)
    raw_gradient = np.array([0.3, -0.7], dtype=np.float32)
    for label in ("ordinary", "maximize", "amsgrad", "zero_lr", "zero_gradient", "grad_None"):
        group = {"betas": [.8, .95], "lr": .007, "eps": 1e-8, "weight_decay": .03,
                 "maximize": label == "maximize", "amsgrad": label == "amsgrad"}
        if label == "zero_lr":
            group["lr"] = 0.0
        gradient = np.zeros(2, dtype=np.float32) if label == "zero_gradient" else raw_gradient
        state0 = {"initialized": True, "step": 7,
                  "exp_avg": np.array([.04, -.03], np.float32),
                  "exp_avg_sq": np.array([.02, .01], np.float32)}
        if group["amsgrad"]:
            state0["max_exp_avg_sq"] = np.array([.05, .03], np.float32)
        formula = verifier.adamw_formula(parameter, gradient, state0, group)
        state1 = {"initialized": True, "step": 8,
                  "exp_avg": formula["exp_avg"].astype(np.float32),
                  "exp_avg_sq": formula["exp_avg_sq"].astype(np.float32)}
        if group["amsgrad"]:
            state1["max_exp_avg_sq"] = formula["max_exp_avg_sq"].astype(np.float32)
        delta = formula["parameter"].astype(np.float32).astype(np.float64) - parameter.astype(np.float64)
        present = label != "grad_None"
        if not present:
            state1, delta = state0, np.zeros(2, dtype=np.float64)
        result = parameter_components(verifier, parameter, gradient, gradient, state0, state1,
                                      group, delta, present)
        need(np.array_equal(result["modelled_total"], result["current"] + result["history"] + result["decay"]),
             "Synthetic decomposition closure failed")
        need(np.array_equal(result["history_ablated"], result["current"] + result["decay"]),
             "Synthetic ablation closure failed")
        if label in ("zero_lr", "grad_None"):
            need(not any(np.any(result[k]) for k in MECHANISMS), "Skipped/zero-LR update nonzero")
        if label == "zero_gradient":
            need(not np.any(result["current"]) and np.any(result["history"]), "Zero gradient lost history")
        if label == "maximize":
            need(np.array_equal(result["signed_clipped"], gradient.astype(np.float64)), "Maximize sign incorrect")
        cases.append({"case": label, "status": "passed"})
    return {"status": "passed", "scope": "Synthetic arithmetic semantics, not model/native optimizer execution",
            "cases": cases, "native_optimizer_calls": 0}


def project_capture(verifier, record, raw, role, update):
    by_name, groups = verifier.group_maps(record)
    names = sorted(n for n in by_name if n.startswith(record["classifier_prefix"]))
    present, _ = verifier.gradient_inventory(record, "gradient_groups_after_clip", groups)
    components, parameter_rows = {}, []
    for name in names:
        p = verifier.array(raw, "parameter_before/" + name, dtype=np.float32)
        amsgrad = bool(by_name[name].get("amsgrad", False))
        before = verifier.read_state(record, raw, "optimizer_before", name, p.shape, amsgrad=amsgrad)
        after = verifier.read_state(record, raw, "optimizer_after", name, p.shape, amsgrad=amsgrad)
        g0 = verifier.array(raw, "gradient_before_clip/" + name) if name in present else None
        g1 = verifier.array(raw, "gradient_after_clip/" + name) if name in present else None
        component = parameter_components(verifier, p, g0, g1, before, after, by_name[name],
                                         verifier.array(raw, "parameter_delta_fp64/" + name), name in present)
        components[name] = component
        parameter_rows.append({"name": name, "group_index": by_name[name]["index"],
                               **{key: component[key] for key in ("gradient_present", "step", "current_scalar_factor",
                                   "native_gate_ratio", "derived_bridge_ratio", "denominator_min", "denominator_max")}})
    observations = []
    need(len(record["classifier_projections"]) == 3, "Expected all three retained targets per capture")
    for index, probe in enumerate(record["classifier_projections"]):
        need(probe["status"] == "projected", "A retained full-run target lacks a saved Jacobian")
        need(probe["identity"]["selected_before_predictions"] is True
             and probe["identity"]["known_corners"] < 2, "Probe cohort identity differs")
        accumulated = {g: {key: ([], []) for key in FIELDS} for g in groups}
        bounds = {g: {"native": [], "bridge": []} for g in groups}
        for name in names:
            if name in probe["absent_jacobian_parameter_names"]:
                continue
            jac = verifier.array(raw, f"projection/{index:03d}/jacobian/{name}", dtype=np.float32).astype(np.float64)
            group_index, component = by_name[name]["index"], components[name]
            for key in FIELDS:
                products = jac * component[key]
                accumulated[group_index][key][0].append(float(products.sum()))
                accumulated[group_index][key][1].append(float(np.abs(products).sum()))
            bounds[group_index]["native"].append(float((np.abs(jac) * component["native_bound"]).sum()))
            bounds[group_index]["bridge"].append(float((np.abs(jac) * component["bridge_absolute"]).sum()))
        native_bound = math.fsum(v for b in bounds.values() for v in b["native"])
        bridge_bound = math.fsum(v for b in bounds.values() for v in b["bridge"])
        sensitivity = native_bound + bridge_bound
        projected = {key: scalar_projection(verifier,
            [v for g in accumulated.values() for v in g[key][0]],
            [v for g in accumulated.values() for v in g[key][1]],
            None if key in GRADIENT_FIELDS else sensitivity) for key in FIELDS}
        group_projected = {}
        for group_index, per_group in accumulated.items():
            group_sensitivity = math.fsum(bounds[group_index]["native"] + bounds[group_index]["bridge"])
            group_projected[str(group_index)] = {key: scalar_projection(verifier, *parts,
                                                None if key in GRADIENT_FIELDS else group_sensitivity)
                                                for key, parts in per_group.items()}
        for ours, inherited in (("observed_actual", verifier.PROJECTION_NAME),
                                ("ordinary_unclipped", "jacobian_dot_negative_accumulated_gradient_before_clip"),
                                ("ordinary_clipped", "jacobian_dot_negative_accumulated_gradient_after_clip")):
            p = projected[ours]
            verifier.projection_check(probe[inherited], p["value"], p["sum_absolute_products"],
                                      "Retained projection " + ours)
        closures = {}
        for label, terms, total in (("three_component_sum", ("current", "history", "decay"), "modelled_total"),
                                   ("history_ablation", ("current", "decay"), "history_ablated")):
            value = math.fsum(projected[k]["value"] for k in terms)
            bound = math.fsum(projected[k]["fp64_reduction_bound"] for k in (*terms, total))
            error = abs(value - projected[total]["value"])
            need(error <= bound, "Projection sum closure failed")
            closures[label] = {"absolute_error": error, "bound": bound, "passed": True}
        residual = projected["observed_actual"]["value"] - projected["modelled_total"]["value"]
        residual_bound = sensitivity + projected["observed_actual"]["fp64_reduction_bound"] + projected["modelled_total"]["fp64_reduction_bound"]
        need(abs(residual) <= residual_bound, "Projected actual-v bridge exceeds derived bound")
        finite = probe["finite_held_feature_probe"]
        finite_change = float(finite["logit_change"])
        linear = projected["observed_actual"]["value"]
        difference = finite_change - linear
        verifier.scalar_close(difference, finite["finite_minus_linear_projection"], "Saved finite-minus-linear difference")
        row = {"role": role, "update": update, "probe_index": index,
               "identity": probe["identity"], "metadata": probe["metadata"],
               "projections": projected, "per_group_projections": group_projected,
               "numerical_envelope": {"projected_original_native_parameter_bound": native_bound,
                   "projected_absolute_canonical_v_bridge": bridge_bound,
                   "shared_bridge_sensitivity_envelope": sensitivity,
                   "meaning": "Conservative model-discrepancy sensitivity screen; not a statistical CI or componentwise native error theorem."},
               "closures": closures,
               "actual_v_projection_check": {"actual_minus_modelled": residual,
                   "derived_bound": residual_bound, "passed": True},
               "saved_actual_finite_probe": {"pre_step_logit": finite["pre_step_logit"],
                   "post_step_logit": finite["post_step_logit"], "logit_change": finite_change,
                   "first_order_projection": linear, "finite_minus_first_order": difference,
                   "absolute_finite_minus_first_order": abs(difference),
                   "fixed_feature_sha256": finite["fixed_feature_sha256"],
                   "new_probe_forward_calls": 0, "counterfactual_finite_probe_available": False,
                   "scope": "Archived actual update through nonlinear whole classifier at fixed features; no new model replay."}}
        observations.append(row)
    metadata = [{k: v for k, v in group.items() if k != "parameter_names"}
                for group in record["parameter_groups"]]
    return {"role": role, "update": update, "parameter_groups": metadata,
            "contributing_batches": [r["global_batch_index"] for r in record["contributing_batches"]],
            "classifier_parameter_tensor_count": len(names), "parameter_checks": parameter_rows,
            "observations": observations}


def opposite(a, b):
    return a in ("positive", "negative") and b in ("positive", "negative") and a != b


def summarize(observations):
    summaries = {}
    for role in ("all", "reference", "candidate"):
        rows = [r for r in observations if role == "all" or r["role"] == role]
        counts = {"observations": len(rows)}
        for field in FIELDS:
            for classification in ("algebraic_sign", "bridge_envelope_sign"):
                if field in GRADIENT_FIELDS and classification == "bridge_envelope_sign":
                    continue
                counts[field + "/" + classification] = dict(sorted(Counter(r["projections"][field][classification] for r in rows).items()))
        raised = [r for r in rows if r["metadata"]["foreground_qfl_beta2_unscaled_dloss_dlogit"] < 0]
        counts["foreground_requests_increase"] = len(raised)
        counts["foreground_requests_increase_actual_finite_decreases"] = sum(r["saved_actual_finite_probe"]["logit_change"] < 0 for r in raised)
        counts["foreground_requests_increase_actual_finite_increases"] = sum(r["saved_actual_finite_probe"]["logit_change"] > 0 for r in raised)
        counts["foreground_requests_increase_ablated_positive"] = sum(r["projections"]["history_ablated"]["bridge_envelope_sign"] == "positive" for r in raised)
        counts["foreground_requests_increase_actual_positive_ablated_negative"] = sum(
            r["projections"]["observed_actual"]["bridge_envelope_sign"] == "positive"
            and r["projections"]["history_ablated"]["bridge_envelope_sign"] == "negative" for r in raised)
        counts["foreground_requests_increase_actual_negative_ablated_positive"] = sum(
            r["projections"]["observed_actual"]["bridge_envelope_sign"] == "negative"
            and r["projections"]["history_ablated"]["bridge_envelope_sign"] == "positive" for r in raised)
        for a, b in (("ordinary_clipped", "lr_weighted_clipped"), ("lr_weighted_clipped", "bias_lr_weighted_clipped"),
                     ("bias_lr_weighted_clipped", "current"), ("current", "modelled_total"),
                     ("history_ablated", "modelled_total"), ("history_ablated", "observed_actual")):
            for kind in ("algebraic_sign", "bridge_envelope_sign"):
                if kind == "bridge_envelope_sign" and (a in GRADIENT_FIELDS or b in GRADIENT_FIELDS):
                    continue
                counts[f"opposite/{a}/{b}/{kind}"] = sum(opposite(r["projections"][a][kind], r["projections"][b][kind]) for r in rows)
        counts["history_ablation_changes_modelled_sign_positive_to_negative"] = sum(
            r["projections"]["modelled_total"]["bridge_envelope_sign"] == "positive"
            and r["projections"]["history_ablated"]["bridge_envelope_sign"] == "negative" for r in rows)
        counts["history_ablation_changes_modelled_sign_negative_to_positive"] = sum(
            r["projections"]["modelled_total"]["bridge_envelope_sign"] == "negative"
            and r["projections"]["history_ablated"]["bridge_envelope_sign"] == "positive" for r in rows)
        summaries[role] = counts
    return summaries


def report_markdown(result):
    s = result["summary"]["all"]
    out = ["# R107 — recorded optimizer mechanisms at fixed classifier features", "",
        "Prepared 2 December 2026, Asia/Hong_Kong. This saved-array audit uses every one of the 18 prespecified partial-training probes from the six full-resolution R98 captures. The reference arm is the paired control; no complete-front probes were captured. It performs **0 model loads, forwards, autograd calls, or optimizer updates**.", "",
        "## Fixed question and result", "",
        "The audit decomposes the recorded update into the current clipped-gradient contribution, inherited first-moment contribution and decoupled decay, while conditioning all terms on the recorded updated second moment. Its only counterfactual removes the inherited first moment. Second-moment history remains present. This is a conditional first-order calculation, not a fresh optimizer, a new training trajectory, or a recognition result.", "",
        f"All 6 captures passed the unchanged R98 NumPy verifier before new scoring. The current foreground term requests an increase in {s['foreground_requests_increase']}/18 probes; the archived actual finite classifier response decreases in {s['foreground_requests_increase_actual_finite_decreases']} of those. The new analysis preserves those prior observations.", "",
        f"Removing the inherited first moment changes the modelled projection from positive to negative in {s['history_ablation_changes_modelled_sign_positive_to_negative']} probes and from negative to positive in {s['history_ablation_changes_modelled_sign_negative_to_positive']} probes under the declared conservative bridge-envelope sign screen. Counts include all retained probes, including cases whose pointwise foreground term requests a decrease.", "",
        f"Among the 16 probes whose own foreground term requests a score increase, the actual finite response increases in {s['foreground_requests_increase_actual_finite_increases']}, while the history-ablated first-order projection is positive in {s['foreground_requests_increase_ablated_positive']}. The ablation changes {s['foreground_requests_increase_actual_positive_ablated_negative']} actual-positive projections to negative and {s['foreground_requests_increase_actual_negative_ablated_positive']} actual-negative projections to positive in that group. Thus the six overall reversals must not all be described as helpful: the candidate update-80 new_000125 probe is already above its target, and its pointwise foreground term requests a decrease.", "",
        "The ordinary clipped gradient, LR-weighted gradient, bias-factor-weighted gradient and current adaptive component have the same algebraic sign in all 18 probes. There is no observed sign reversal at those scaling stages in this retained cohort. This does not prove a general claim about adaptive preconditioning or other training states.", "",
        "## All retained observations", "",
        "Values below are classifier-logit first-order projections. `C` is the current-gradient contribution after the recorded adaptive denominator, `H` is the inherited first moment, and `W` is decay. The ablation is C+W. `Actual linear` uses the recorded FP32 parameter difference. `Actual finite` is the previously measured nonlinear classifier response on the same retained features. These are different quantities; the counterfactual has no finite model replay.", "",
        "| Arm | Update / image / local target | Ordinary clipped | LR-weighted | C | H | W | C+H+W | C+W | Actual linear | Actual finite |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in result["observations"]:
        p, identity = r["projections"], r["identity"]
        vals = [p[k]["value"] for k in ("ordinary_clipped", "lr_weighted_clipped", "current", "history", "decay", "modelled_total", "history_ablated", "observed_actual")]
        vals.append(r["saved_actual_finite_probe"]["logit_change"])
        out.append(f"| {r['role']} | {r['update']} / {identity['image_id']} / {identity['target_local_index']} | " + " | ".join(f"{v:+.6g}" for v in vals) + " |")
    out.extend(["", "Target indices are augmented-batch annotation indices, not original-image R identifiers. Every selected target has fewer than two known corners; this is not a measured visible-area fraction.", "",
        "## What the numerical checks mean", "",
        "The original canonical FP64 AdamW reconstruction and its original FP32 parameter/moment bounds are unchanged. The new decomposition instead uses the observed updated second moment. The audit retains both reconstructions and explicitly reports their bridge. The derived comparison bound is the original parameter bound plus the elementwise absolute bridge, projected through the absolute Jacobian. This translation never substitutes for the inherited gate.", "",
        "Every projection has an algebraic sign with the original FP64 reduction bound. Update-unit projections additionally have a separate sign under a shared conservative bridge-envelope sensitivity screen. Gradient-direction comparators use only their FP64 reduction bounds; a native parameter-update discrepancy envelope is not an error model for their differently scaled units. An interval crossing zero is indeterminate. That shared screen is not a statistical confidence interval and does not claim a component-specific native rounding theorem. The machine-readable results preserve all bounds, per-group projections, sum closure, actual-versus-modelled residuals, and the actual finite-versus-first-order residual.", "",
        "The ordinary gradient, group-learning-rate-weighted gradient, and bias-factor-weighted gradient are all retained before adaptive division. At update 5 the bias group has a different learning rate from weight and batch-normalization groups. Thus a sign change between an ordinary gradient and C must not automatically be attributed solely to adaptive preconditioning. Per-group evidence and the intermediate comparators identify which algebraic transformation changes direction.", "",
        "## Limits and next use", "",
        "These are the older R98 training states. They do not reconstruct R104 training history or prove why a final R104 development front is missed. The two R98 arms have evolved different weights, features, assignments and moments; comparing their projections is descriptive, not a same-state causal effect of the background loss variant.", "",
        "A score-raising pointwise foreground signal does not determine the combined shared-parameter gradient or actual optimizer update. Conversely, an adverse local update does not prove that the optimizer rule is unsuitable or that changing it would improve recognition. The ablation is retained as a mechanistic calculation, not a recommendation to reset momentum.", "",
        "The R104 final last.pt is stripped EMA and cannot supply historical raw weights and Adam moments. A future observer on that checkpoint would begin a newly declared trajectory. No GPU notebook, new long training run, label change, inference change or model promotion is adopted here.", "",
        "## Reproduction", "", "```bash",
        "python3 -B scripts/audit_optimizer_mechanisms_r107.py \\",
        "  --return-root /path/to/recovered-r98-return \\",
        "  --output /path/to/new-r107-audit", "```", "",
        f"Fixed protocol SHA-256: `{result['protocol_sha256']}`. The protocol was written and communicated before new scoring. The results bind the script, exact captures and inherited verifier. See `results.json`, `validation.json`, `synthetic-arithmetic-checks.json`, and the two unchanged-verifier receipts.", ""])
    return "\n".join(out)


def run(args):
    start = time.monotonic()
    protocol_path = args.protocol.resolve()
    need(sha(protocol_path) == PROTOCOL_SHA256, "Fixed R107 protocol hash differs")
    protocol = read(protocol_path)
    output, source = args.output.resolve(), args.return_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("execution-start.json", "results.json", "validation.json", "note.md",
                 "reference-inherited-verifier.json", "candidate-inherited-verifier.json",
                 "synthetic-arithmetic-checks.json"):
        need(not (output / name).exists(), "Prior output preserved; select a new output directory: " + name)
    write_new(output / "execution-start.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": PROTOCOL_SHA256,
        "audit_script_sha256": sha(__file__), "return_root": str(source),
        "new_model_forwards": 0, "new_optimizer_updates": 0})
    verifier = load_verifier(source, protocol)
    input_hashes, inherited = {}, {}
    for role in protocol["cohort"]["roles"]:
        folder = source / role / "observer"
        expected = protocol["inputs"][role]["capture_artifacts"]
        need({p.relative_to(folder).as_posix() for p in folder.rglob("record.json")} ==
             {f"update-{u:03d}/record.json" for u in protocol["cohort"]["updates"]}, "Capture membership differs")
        for relative, identity in expected.items():
            path = folder / relative
            need(path.is_file() and path.stat().st_size == identity["bytes"] and sha(path) == identity["sha256"],
                 "Pinned capture identity differs: " + str(path))
            input_hashes[f"{role}/observer/{relative}"] = identity
        print("Running unchanged inherited verifier:", role, flush=True)
        receipt = verifier.audit_directory(folder)
        write_new(output / f"{role}-inherited-verifier.json", receipt)
        need(receipt["status"] == "passed" and receipt["passed_capture_count"] == 3,
             "Inherited verifier failed; no new scoring permitted")
        need(receipt["artifacts"] == expected, "Inherited audited inventory differs")
        inherited[role] = {"status": receipt["status"], "passed_captures": receipt["passed_capture_count"],
                           "receipt_sha256": sha(output / f"{role}-inherited-verifier.json")}
    print("All six inherited gates passed; beginning fixed R107 calculations", flush=True)
    checks = synthetic_checks(verifier)
    write_new(output / "synthetic-arithmetic-checks.json", checks)
    captures = []
    for role in protocol["cohort"]["roles"]:
        for update in protocol["cohort"]["updates"]:
            folder = source / role / "observer" / f"update-{update:03d}"
            record = read(folder / "record.json")
            need(record["native_boundary_index"] == update, "Capture update differs")
            with np.load(folder / "raw.npz", allow_pickle=False) as archive:
                raw = {key: archive[key] for key in archive.files}
            captures.append(project_capture(verifier, record, raw, role, update))
            del raw
            print("Completed fixed calculations:", role, update, flush=True)
    observations = [row for capture in captures for row in capture.pop("observations")]
    need(len(captures) == 6 and len(observations) == 18, "Complete probe cohort was not retained")
    result = {"schema": "optimizer-mechanisms-r107-results-v1", "status": "passed",
              "protocol_sha256": PROTOCOL_SHA256, "audit_script_sha256": sha(__file__),
              "inherited_verifier_sha256": protocol["original_verifier_sha256"],
              "return_commit": protocol["return_commit"], "source_commit": protocol["original_executable_source_commit"],
              "input_artifacts": input_hashes, "inherited_gates": inherited,
              "original_tolerances": verifier.TOLERANCES, "captures": captures,
              "observations": observations, "summary": summarize(observations),
              "scope": protocol["limits"], "operations": protocol["operation_budget"]}
    write_new(output / "results.json", result)
    with (output / "note.md").open("x") as stream:
        stream.write(report_markdown(result))
    validation = {"schema": "optimizer-mechanisms-r107-validation-v1", "status": "passed",
                  "protocol_sha256": PROTOCOL_SHA256, "audit_script_sha256": sha(__file__),
                  "inherited_gates_passed_before_new_calculation": True,
                  "inherited_gate_count": 6, "retained_observations": 18,
                  "all_component_sum_and_ablation_closures_passed": True,
                  "all_original_native_parameter_gates_passed": True,
                  "all_observed_v_derived_bridges_passed": True,
                  "synthetic_arithmetic_cases_passed": len(checks["cases"]),
                  "numpy_version": np.__version__, "python_version": platform.python_version(),
                  "elapsed_seconds": time.monotonic() - start,
                  "process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "operations": protocol["operation_budget"],
                  "artifacts": {name: {"sha256": sha(output / name), "bytes": (output / name).stat().st_size}
                                for name in ("execution-start.json", "results.json", "note.md",
                                             "reference-inherited-verifier.json", "candidate-inherited-verifier.json",
                                             "synthetic-arithmetic-checks.json")}}
    write_new(output / "validation.json", validation)
    print(json.dumps({"status": "passed", "observations": 18, "output": str(output),
                      "summary": result["summary"]["all"]}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        output = args.output.resolve()
        if output.is_dir() and not (output / "failure.json").exists():
            write_new(output / "failure.json", {"status": "failed", "error_type": type(error).__name__,
                      "message": str(error), "audit_script_sha256": sha(__file__),
                      "protocol_sha256": PROTOCOL_SHA256, "new_model_forwards": 0,
                      "new_optimizer_updates": 0})
        raise


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Independent arithmetic on retained R111 arrays; no model or runner import."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np


GROUPS = (
    "target_foreground", "other_foreground", "background_same_reference",
    "background_other_reference", "background_no_reference_overlap",
)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def close(actual, expected, message, atol=1e-12, rtol=1e-11):
    require(abs(actual - expected) <= atol + rtol * abs(expected), message)


def projection(jacobian, gradient, bounds):
    """Use compensated Python summation, separate from runner's NumPy reduction."""
    j, g = np.asarray(jacobian, np.float64), np.asarray(gradient, np.float64)
    products = j * g
    value = -math.fsum(products)
    bound = bounds["dot_atol"] + bounds["dot_epsilon64_multiplier"] * np.finfo(np.float64).eps * math.fsum(abs(products))
    norm = math.sqrt(math.fsum(g * g))
    return {
        "negative_gradient_logit_direction": value,
        "reduction_bound": bound,
        "resolved_sign": int(value > bound) - int(value < -bound),
        "gradient_norm": norm,
        "direction_per_unit_gradient_norm": value / norm if norm else None,
    }


def compare_projection(actual, reported, differences):
    for key in ("negative_gradient_logit_direction", "reduction_bound", "gradient_norm", "direction_per_unit_gradient_norm"):
        if actual[key] is None:
            require(reported[key] is None, "Unexpected normalized projection")
        else:
            close(actual[key], reported[key], "Reported projection differs: " + key)
            differences[key] = max(differences[key], abs(actual[key] - reported[key]))
    require(actual["resolved_sign"] == reported["resolved_sign"], "Projection sign differs")


def level_slices(names, shapes, size):
    levels, offset = [[] for _ in range(3)], 0
    require(len(names) == len(shapes) == 42, "Classifier tensor metadata differs")
    for name, shape in zip(names, shapes):
        require(name.startswith("model.23.one2one_cv3."), "Unexpected classifier parameter")
        level = int(name.split(".")[3])
        count = math.prod(shape)
        levels[level].extend(range(offset, offset + count))
        offset += count
    require(offset == size, "Parameter metadata does not cover arrays")
    return [np.asarray(x, np.int64) for x in levels]


def per_level(jacobian, native, components, indices, bounds):
    rows = []
    for level, ix in enumerate(indices):
        j = np.asarray(jacobian[ix], np.float64)
        rows.append({
            "level": level, "parameter_coordinates": len(ix),
            "jacobian_nonzero_coordinates": int(np.count_nonzero(j)),
            "jacobian_norm": math.sqrt(math.fsum(j * j)),
            "native": projection(j, native[ix], bounds),
            "components": {name: projection(j, component[ix], bounds) for name, component in zip(GROUPS, components)},
        })
    return rows


def geometric_owners(decoded, input_boxes):
    boxes = decoded[0, :4].T.astype(np.float64).copy()
    boxes[:, (0, 2)] = np.clip(boxes[:, (0, 2)], 0, 1280)
    boxes[:, (1, 3)] = np.clip(boxes[:, (1, 3)] - 8, 0, 720)
    targets = input_boxes.copy()
    targets[:, (1, 3)] -= 8
    areas = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    best, owner = np.zeros(len(boxes)), np.full(len(boxes), -1, dtype=np.int64)
    for gi, target in enumerate(targets):
        intersection = np.maximum(np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2]), 0).prod(axis=1)
        area = np.maximum(target[2:] - target[:2], 0).prod()
        iou = intersection / np.maximum(areas + area - intersection, 1e-12)
        replace = iou > best
        best[replace], owner[replace] = iou[replace], gi
    owner[best < 0.5] = -1
    return owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    started, folder = time.perf_counter(), args.evidence
    result = read(folder / "mechanism-results.json")
    protocol = read(folder / "mechanism-protocol.json")
    cohort = read(folder / "mechanism-cohort.json")
    freeze = read(folder / "mechanism-freeze.json")
    bounds = protocol["bounds"]
    require(result["status"] == "completed", "Mechanism did not complete")
    require(result["counters"] == protocol["budget"] == cohort["budget"], "Frozen execution budget differs")
    for key, filename in (("protocol_sha256", "mechanism-protocol.json"), ("cohort_sha256", "mechanism-cohort.json")):
        require(result[key] == freeze[key] == sha(folder / filename), "Frozen input identity differs")
    require(result["runner_sha256"] == freeze["runner_sha256"], "Runner identity differs")
    require([r["image"] for r in result["images"]] == cohort["images"], "Image cohort differs")
    measured = {p["probe_id"]: p for p in cohort["probes"] if p["anchor"] is not None}
    require(len(measured) == 31 and len(cohort["probes"]) == 32, "Probe accounting differs")
    all_probes, margins, image_checks, source_files = [], [], [], {}
    differences = collections.defaultdict(float)
    group_count, total_coordinates = 0, 0
    for record in result["images"]:
        image = record["image"]
        json_path, raw_path = folder / (image + "-mechanism.json"), folder / (image + "-mechanism.npz")
        require(read(json_path) == record, "Per-image record differs from aggregate")
        require(sha(raw_path) == record["raw_sha256"], "Retained raw arrays differ")
        source_files[image] = {"json_sha256": sha(json_path), "raw_sha256": sha(raw_path)}
        require(record["state_restored"] and record["buffers_modes_flags_rng_restored"] and record["state_sha256_before"] == record["state_sha256_after"], "State restoration receipt failed")
        with np.load(raw_path, allow_pickle=False) as retained:
            arrays = {k: retained[k] for k in retained.files}
        require(all(np.isfinite(a).all() for a in arrays.values()), "Nonfinite retained arrays")
        z, q = arrays["logits"].astype(np.float64), arrays["quality_targets"].astype(np.float64)
        fg, owner, geom = arrays["foreground"][0], arrays["native_owner"][0], arrays["geometric_owner"]
        native, components, jacobians = arrays["native_classifier_gradient"], arrays["component_classifier_gradients"], arrays["selected_logit_jacobians"]
        require(z.shape == q.shape == (1, 19320, 1), "Dense class shape differs")
        require(np.all(q[0, ~fg, 0] == 0), "Background quality target is nonzero")
        require(np.array_equal(geom, geometric_owners(arrays["decoded"], arrays["reference_box_xyxy_input"])), "Geometric ownership differs")
        require(int(fg.sum()) == record["foreground_count"] and int((~fg).sum()) == record["background_count"], "Foreground counts differ")
        normalizer = max(math.fsum(q.ravel()), 1.0)
        close(record["normalizer"], normalizer, "Normalizer differs", atol=1e-6, rtol=4e-6)
        require(record["batch_multiplier"] == 1 and record["class_gain"] == 0.5 and record["one2one_weight"] == 0.9, "Objective scaling differs")
        close(record["loss_scale"], 0.45 / normalizer, "Loss coefficient differs", atol=1e-8, rtol=4e-6)
        scale = record["loss_scale"]
        p = np.exp(-np.logaddexp(0.0, -z))
        bce = np.logaddexp(0.0, z) - q * z
        terms = bce * (p - q) ** 2
        scalar = scale * math.fsum(terms.ravel())
        close(scalar, record["classification_scalar"], "QFL scalar differs", atol=bounds["native_scalar_atol"], rtol=bounds["native_scalar_rtol"])
        expected_direct = scale * ((p - q) ** 3 + 2 * (p - q) * p * (1 - p) * bce)
        direct_error = np.abs(expected_direct - arrays["direct_logit_gradient"])
        direct_bound = bounds["analytic_derivative_atol"] + bounds["analytic_derivative_rtol"] * np.abs(expected_direct)
        require(np.all(direct_error <= direct_bound), "Retained analytic QFL derivative differs")
        close(float(direct_error.max()), record["direct_derivative_max_error"], "Derivative discrepancy receipt differs")
        groups, envelopes, max_closure, max_fraction = record["component_groups"], [], 0.0, 0.0
        require(len(groups) == components.shape[0] == cohort["unique_reference_groups_per_image"][image], "Unique component group count differs")
        for gi, group in enumerate(groups):
            target = int(group["reference_id"].rsplit("R", 1)[1]) - 1
            masks = [fg & (owner == target), fg & (owner != target), ~fg & (geom == target), ~fg & (geom >= 0) & (geom != target), ~fg & (geom < 0)]
            require(np.all(np.sum(masks, axis=0) == 1), "Masks do not partition anchors")
            require(dict(zip(GROUPS, (int(m.sum()) for m in masks))) == group["counts"], "Component membership counts differ")
            require(np.flatnonzero(masks[0]).tolist() == group["native_assigned_anchors"], "Native assigned anchor identities differ")
            for name, mask in zip(GROUPS, masks):
                close(scale * math.fsum(terms[0, mask, 0]), group["scalars"][name], "Component scalar differs", atol=bounds["native_scalar_atol"], rtol=bounds["native_scalar_rtol"])
            g = components[gi].astype(np.float64)
            closure = np.abs(native.astype(np.float64) - g.sum(axis=0))
            envelope = bounds["gradient_closure_atol"] + bounds["gradient_closure_operand_rtol"] * np.abs(g).sum(axis=0)
            require(np.all(closure <= envelope), "Gradient component closure failed")
            close(float(closure.max()), group["gradient_closure_max_error"], "Closure error receipt differs")
            close(float((closure / envelope).max()), group["gradient_closure_max_fraction_of_envelope"], "Closure fraction receipt differs")
            envelopes.append(envelope)
            max_closure, max_fraction = max(max_closure, float(closure.max())), max(max_fraction, float((closure / envelope).max()))
        indices = level_slices(record["parameter_names"], record["parameter_shapes"], native.size)
        require([len(x) for x in indices] == [36225, 54017, 89601], "Classifier level dimensions differ")
        local = {}
        for probe in record["probes"]:
            for key, value in measured[probe["probe_id"]].items():
                require(probe[key] == value, "Frozen probe identity differs")
            target, anchor, group_index = probe["reference_index"], probe["anchor"], probe["gradient_group_index"]
            require(groups[group_index]["reference_id"] == probe["reference_id"], "Probe component group differs")
            j = jacobians[probe["jacobian_index"]].astype(np.float64)
            g = components[group_index]
            current_native = projection(j, native, bounds)
            compare_projection(current_native, probe["native_gradient_projection"], differences)
            component_reports = {}
            for name, grad in zip(GROUPS, g):
                component_reports[name] = projection(j, grad, bounds)
                compare_projection(component_reports[name], probe["component_projections"][name], differences)
            derivative = float(arrays["direct_logit_gradient"][0, anchor, 0])
            compare_projection(projection(j, derivative * j, bounds), probe["own_scalar_projection"], differences)
            close(derivative, probe["direct_dloss_dlogit"], "Individual derivative differs", atol=0, rtol=0)
            require((int(derivative < 0) - int(derivative > 0)) == probe["own_scalar_requested_direction"], "Individual request sign differs")
            require(bool(fg[anchor]) == probe["native_foreground"], "Probe native foreground differs")
            assigned = image + f"/R{int(owner[anchor]) + 1:03d}" if fg[anchor] else None
            require(assigned == probe["native_owner_reference"], "Probe native owner differs")
            close(float(q[0, anchor, 0]), probe["quality_target"], "Probe quality target differs", atol=0, rtol=0)
            closure_envelope = math.fsum(np.abs(j) * envelopes[group_index])
            close(closure_envelope, probe["native_gradient_projection"]["component_closure_projection_envelope"], "Projection closure envelope differs")
            require((abs(current_native["negative_gradient_logit_direction"]) > closure_envelope + current_native["reduction_bound"]) == probe["native_gradient_projection"]["sign_exceeds_component_closure_envelope"], "Closure sign qualification differs")
            levels = per_level(j, native, g, indices, bounds)
            outside = sum(row["jacobian_nonzero_coordinates"] for row in levels if row["level"] != probe["level"])
            require(outside == 0, "Selected logit Jacobian crosses classifier levels")
            close(math.fsum(row["native"]["negative_gradient_logit_direction"] for row in levels), current_native["negative_gradient_logit_direction"], "Level projections do not reconstruct native direction")
            row = {"probe_id": probe["probe_id"], "role": probe["role"], "reference_id": probe["reference_id"], "anchor": anchor, "level": probe["level"],
                "native_foreground": probe["native_foreground"], "native_owner_reference": assigned, "own_scalar_requested_direction": probe["own_scalar_requested_direction"],
                "native": current_native, "components": component_reports, "component_closure_projection_envelope": closure_envelope,
                "jacobian_nonzero_outside_selected_level": outside, "levels": levels}
            all_probes.append(row)
            local[probe["probe_id"]] = (probe, j, g, group_index)
        for pair in record["suppression_margins"]:
            eligible, ej, eg, ei = local[pair["eligible_probe_id"]]
            competitor, sj, sg, si = local[pair["competitor_probe_id"]]
            require(ei == si and np.array_equal(eg, sg), "Ranking pair does not use shared gradient group")
            difference = ej - sj
            native_margin = projection(difference, native, bounds)
            compare_projection(native_margin, pair["native_gradient_margin_direction"], differences)
            close(float(z[0, eligible["anchor"], 0] - z[0, competitor["anchor"], 0]), pair["eligible_minus_competitor_logit_margin"], "Current ranking margin differs", atol=0, rtol=0)
            group_margins = {}
            for name, grad in zip(GROUPS, eg):
                group_margins[name] = projection(difference, grad, bounds)
                compare_projection(group_margins[name], pair["component_margin_directions"][name], differences)
            envelope = math.fsum(np.abs(difference) * envelopes[ei])
            close(envelope, pair["native_gradient_margin_direction"]["component_closure_projection_envelope"], "Paired closure envelope differs")
            require((abs(native_margin["negative_gradient_logit_direction"]) > envelope + native_margin["reduction_bound"]) == pair["native_gradient_margin_direction"]["sign_exceeds_component_closure_envelope"], "Paired closure sign qualification differs")
            margins.append({"reference_id": pair["reference_id"], "eligible_anchor": eligible["anchor"], "competitor_anchor": competitor["anchor"],
                "current_logit_margin": pair["eligible_minus_competitor_logit_margin"], "native": native_margin, "components": group_margins,
                "component_closure_projection_envelope": envelope, "levels": per_level(difference, native, eg, indices, bounds)})
        image_checks.append({"image": image, "parameter_coordinates": int(native.size), "parameter_coordinates_by_level": [len(x) for x in indices],
            "reference_groups": len(groups), "jacobians": len(record["probes"]), "QFL_scalar_fp64": scalar,
            "max_direct_derivative_error": float(direct_error.max()), "max_component_gradient_closure_error": max_closure,
            "max_gradient_closure_fraction_of_envelope": max_fraction})
        group_count += len(groups)
        total_coordinates += z.size
    require(len(all_probes) == 31 and len(margins) == 2 and group_count == 28, "Final review accounting differs")
    require({p["probe_id"] for p in all_probes} == set(measured), "Retained probe set differs")
    by_role = {}
    for role in sorted({p["role"] for p in all_probes}):
        selected = [p for p in all_probes if p["role"] == role]
        by_role[role] = {"measured": len(selected), "native_direction_signs": dict(collections.Counter(str(p["native"]["resolved_sign"]) for p in selected)),
            "levels": dict(collections.Counter(str(p["level"]) for p in selected))}
    output = {
        "schema": "r111-independent-mechanism-arithmetic-review-v1", "status": "passed",
        "reviewer": "Separate implementation; imports only standard library and NumPy. No mechanism-runner import, model execution, derivative call, scorer or optimizer update.",
        "review_source_sha256": sha(Path(__file__)), "result_sha256": sha(folder / "mechanism-results.json"),
        "protocol_sha256": sha(folder / "mechanism-protocol.json"), "cohort_sha256": sha(folder / "mechanism-cohort.json"),
        "source_files": source_files, "images": image_checks, "retained_probes": 32, "measured_probes": 31,
        "direct_logit_coordinates_checked": total_coordinates, "unique_component_groups_checked": group_count,
        "component_parameter_arrays_checked": group_count * 5, "paired_margin_rows_checked": len(margins),
        "projection_max_discrepancies": dict(differences), "role_summary": by_role,
        "probes": all_probes, "suppression_margins": margins,
        "all_jacobians_zero_outside_selected_classifier_level": True,
        "review_model_calls": 0, "review_derivative_calls": 0, "review_full_scorer_calls": 0,
        "limits": ["Retained-vector arithmetic verifies calculation, not a finite training intervention.",
            "Native inference-statistics assignments and a single-image development objective are not historical training state.",
            "Complete controls are cross-level for all eight subjects with defined levels. Their aggregate directions cannot isolate a causal visibility effect.",
            "Gradient groups shared by probes and images reused across cases are not independent samples."],
        "elapsed_seconds": time.perf_counter() - started,
    }
    dump(folder / "independent-arithmetic-review.json", output)
    lines = ["# R111 retained-vector arithmetic review", "", "**Result: passed.** A separate implementation recomputed the retained QFL derivatives, partition membership, component closure, selected-logit projections and both suppression-pair margins. It imported no production runner and made no model, derivative, optimizer or recognition-evaluation call.", "",
        f"The review covers {total_coordinates:,} direct logit coordinates across nine images, 28 reference groups and 140 component vectors, 31 measured probes, and two paired-margin rows. The unmeasured no-geometry case remains in the 32-probe cohort.", "",
        "## Classifier-level support", "", "Every selected-logit Jacobian is exactly zero outside its selected classifier level. Each of the 42 parameter tensors is mapped to level 0, 1 or 2 from its retained native name and shape. The JSON gives native and five-component projections and gradient norms within each level for every probe and pair.", "",
        "All eight complete controls with defined subject levels are cross-level; the ninth subject has no eligible geometry. A direction difference between these complete controls and partial cases therefore does not isolate visibility. Full-classifier gradient norms also include levels outside a selected logit's support; use the supplied per-level values when comparing alignment.", "",
        "## Paired ranking directions", "", "| Reference | Eligible / suppressor anchors | Current logit margin | First-order native margin direction | Closure envelope |", "|---|---|---:|---:|---:|"]
    for pair in margins:
        lines.append(f"| {pair['reference_id']} | A{pair['eligible_anchor']} / A{pair['competitor_anchor']} | {pair['current_logit_margin']:.9f} | {pair['native']['negative_gradient_logit_direction']:.9f} | {pair['component_closure_projection_envelope']:.9f} |")
    lines.extend(["", "These are eligible-minus-suppressor logit derivatives along the negative diagnostic gradient. A positive direction does not establish a finite ranking reversal, an optimizer response, or recovered detection.", "", "## Reproduction", "", "Run this review source with --evidence pointing to the mechanism evidence directory. The adjacent JSON binds every retained array and image record by SHA256, preserves all probe/component/per-level values, and lists the numerical discrepancies against the production report.", ""])
    (folder / "independent-arithmetic-review.md").write_text("\n".join(lines))
    print(json.dumps({"status": output["status"], "images": len(image_checks), "probes": len(all_probes), "role_summary": by_role,
        "max_discrepancies": dict(differences), "elapsed_seconds": output["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()

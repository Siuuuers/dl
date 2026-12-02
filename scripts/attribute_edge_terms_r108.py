#!/usr/bin/env python3
"""Post hoc attribution of two already selected R108 edge terms, from saved vectors.

No Torch, model loading, autograd, new target selection, weighting variant, or
recognition evaluation is used. Prepare freezes the exact reduction protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

SPECS = {
    "mixed": {"image_id": "new_000101", "saved_batch_global_target_row": 45,
              "retained_image_target_row": 3, "known_corner_count": 1, "border": "top"},
    "nonempty": {"image_id": "new_000069", "saved_batch_global_target_row": 38,
                 "retained_image_target_row": 0, "known_corner_count": 0, "border": "bottom"},
}
BOUNDS = {"vector_closure_atol": 1e-12, "vector_closure_eps64_multiplier": 8,
          "dot_atol": 1e-12, "dot_eps64_multiplier": 256, "fraction_minimum_denominator_bounds": 10}
ZERO_WORK = {"model_loads": 0, "model_forwards": 0, "autograd_calls": 0,
             "optimizer_updates": 0, "recognition_evaluations": 0, "new_selected_targets": 0,
             "new_weighting_candidates": 0}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def save(path, value):
    Path(path).write_bytes(encoded(value))


def artifact(folder, name):
    return folder / ("edge-" + name)


def verify_inputs(folder):
    manifest = read(folder / "classifier-validation.json")
    names = ["classifier-protocol.json", "classifier-results.json", "classifier-validation.json",
             "classifier-mixed.npz", "classifier-mixed.json", "classifier-nonempty.npz", "classifier-nonempty.json"]
    identities = {name: {"bytes": (folder / name).stat().st_size, "sha256": sha(folder / name)} for name in names}
    for name, identity in identities.items():
        if name != "classifier-validation.json":
            require(identity == manifest["artifacts"][name], "Sealed classifier artifact differs: " + name)
    records, selections = {}, {}
    for kind, spec in SPECS.items():
        record = read(folder / f"classifier-{kind}.json")
        rows = record["selected_target_directions"]
        require(len(rows) == 6, "Existing six-probe cohort required")
        hits = [r for r in rows if all(r[k] == v for k, v in spec.items() if k != "border")]
        require(len(hits) == 1 and hits[0]["status"] == "measured" and hits[0]["group"] == "partial", "Specified existing edge probe differs")
        edge = hits[0]
        x, y, w, h = edge["saved_normalized_box_xywh"]
        geometry = {"width_pixels": w * 1280, "height_pixels": h * 736,
                    "box_xyxy_pixels": [(x - w / 2) * 1280, (y - h / 2) * 736, (x + w / 2) * 1280, (y + h / 2) * 736]}
        border_distance = geometry["box_xyxy_pixels"][1] if spec["border"] == "top" else 736 - geometry["box_xyxy_pixels"][3]
        require(abs(border_distance) < 1e-4, "Declared saved-tensor border differs")
        selections[kind] = {**spec, "jacobian_array_row": edge["jacobian_array_row"], "batch_image_index": edge["batch_image_index"],
                            "anchor": edge["anchor"], "direct_dloss_dlogit": edge["direct_dloss_dlogit"], "geometry": geometry}
        records[kind] = record
    return identities, records, selections


def prepare(folder):
    require(not artifact(folder, "protocol.json").exists(), "Existing edge protocol preserved")
    identities, _, selections = verify_inputs(folder)
    protocol = {"schema": "r108-posthoc-edge-attribution-protocol-v1", "analysis_type": "explicitly post hoc saved-vector attribution",
        "question": "How much of the already measured partial-gradient projections and partial/background/complete interactions is attributable to each specified selected edge term?",
        "inputs": identities, "selected_existing_terms": selections,
        "cohort": "Only the six already saved probes in each batch. No new target, image, score, or derivative-sign selection.",
        "definitions": {"edge": "G_edge = a_i * J_i using the stored native direct logit derivative and its stored classifier Jacobian, promoted to float64.",
                        "remaining_partial": "G_remaining = stored G_P - G_edge. This is a saved-vector residual, not a newly differentiated loss.",
                        "probe_projection": "For each existing probe j, report -J_j dot G_edge, -J_j dot G_remaining, and -J_j dot G_P.",
                        "aggregate_interactions": "Report G_BG dot each vector and G_complete dot each vector. Their sum is the existing partial-weighting contribution to each objective's complete-gradient dot.",
                        "existing_factor2_background_change": "G_BG dot G_factor2 - G_BG dot G_baseline = G_BG dot G_P; decompose that existing change into edge plus remaining contributions."},
        "signed_fraction": "Edge contribution divided by total partial contribution only if |total| exceeds10 declared dot-reduction bounds; allow negative or >1 fractions to reveal cancellation, never clip them.",
        "normalization": "Keep native stored gradients, original class/batch/branch scaling and target normalization; no new weighting candidate or renormalized objective.",
        "numerical_bounds": BOUNDS,
        "checks": "Finite arrays; a_i/anchor/probe correspondence; own-plus-residual elementwise closure; projected and aggregate dot closure within propagated floating-point envelopes; all source files unchanged.",
        "interpretation": "Attribution of the existing factor2 sensitivity at one frozen state. It neither tests a fragment-removal intervention nor identifies their exact unaugmented original annotation rows.",
        "not_claimed": ["Exact provenance to original-photo R identifiers", "proof that augmentation created these two edge strips", "recognition gain", "duplicate or miss count change", "label deletion recommendation"],
        "budget": ZERO_WORK, "runner_sha256": sha(__file__), "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    save(artifact(folder, "protocol.json"), protocol)
    receipt = {"protocol_sha256": sha(artifact(folder, "protocol.json")), "runner_sha256": sha(__file__),
               "saved_vector_reductions_started": False, **ZERO_WORK}
    save(artifact(folder, "freeze.json"), receipt)
    print(encoded(receipt).decode(), flush=True)


def dot(left, right, negative=False):
    products = left * right
    value = float(products.sum(dtype=np.float64)) * (-1 if negative else 1)
    bound = BOUNDS["dot_atol"] + BOUNDS["dot_eps64_multiplier"] * np.finfo(np.float64).eps * float(np.abs(products).sum())
    return {"value": value, "reduction_bound": float(bound), "resolved_sign": 1 if value > bound else -1 if value < -bound else 0}


def attribution(left, edge, remaining, partial, closure_bound, negative=False):
    reports = {"edge": dot(left, edge, negative), "remaining_partial": dot(left, remaining, negative), "all_partial": dot(left, partial, negative)}
    discrepancy = abs(reports["edge"]["value"] + reports["remaining_partial"]["value"] - reports["all_partial"]["value"])
    bound = sum(v["reduction_bound"] for v in reports.values()) + float(np.abs(left) @ closure_bound)
    require(discrepancy <= bound, "Projected/dot own-plus-residual closure failed")
    total = reports["all_partial"]
    denominator_resolved = abs(total["value"]) > BOUNDS["fraction_minimum_denominator_bounds"] * total["reduction_bound"]
    reports.update(closure_absolute_error=discrepancy, closure_bound=bound,
                   signed_edge_fraction_of_all_partial=reports["edge"]["value"] / total["value"] if denominator_resolved else None,
                   signed_remaining_fraction_of_all_partial=reports["remaining_partial"]["value"] / total["value"] if denominator_resolved else None)
    return reports


def calculate(kind, record, spec, folder):
    with np.load(folder / f"classifier-{kind}.npz", allow_pickle=False) as archive:
        raw = {name: archive[name] for name in archive.files}
    require(all(np.isfinite(v).all() for v in raw.values()), "Nonfinite source array")
    require(raw["component_gradients"].shape == (3, 179843) and raw["selected_logit_jacobians"].shape == (6, 179843), "Saved vector scope differs")
    g = raw["component_gradients"].astype(np.float64)
    jacobians = raw["selected_logit_jacobians"].astype(np.float64)
    bi, anchor = spec["batch_image_index"], spec["anchor"]
    require(bool(raw["partial_foreground"][bi, anchor]) and bool(raw["foreground"][bi, anchor])
        and int(raw["owner"][bi, anchor]) == spec["retained_image_target_row"], "Edge anchor assignment differs")
    require(int(raw["owner_known_corners"][bi, anchor]) == spec["known_corner_count"], "Known-corner metadata differs")
    a = float(raw["direct_native_logit_gradient"][bi, anchor, 0])
    require(a == spec["direct_dloss_dlogit"], "Stored native scalar derivative differs")
    edge = a * jacobians[spec["jacobian_array_row"]]
    partial, remaining = g[0], g[0] - edge
    error = np.abs((edge + remaining) - partial)
    closure_bound = BOUNDS["vector_closure_atol"] + BOUNDS["vector_closure_eps64_multiplier"] * np.finfo(np.float64).eps * (np.abs(edge) + np.abs(remaining) + np.abs(partial))
    require(np.isfinite(edge).all() and np.isfinite(remaining).all() and np.all(error <= closure_bound), "Own-plus-residual vector closure failed")
    probes = []
    for row in record["selected_target_directions"]:
        require(row["status"] == "measured", "Original cohort contains unavailable probe")
        j = jacobians[row["jacobian_array_row"]]
        projection = attribution(j, edge, remaining, partial, closure_bound, negative=True)
        own_term = row["jacobian_array_row"] == spec["jacobian_array_row"]
        if own_term:
            direct_own = -a * float(j @ j)
            require(abs(direct_own - projection["edge"]["value"]) <= projection["edge"]["reduction_bound"] * 2,
                    "Own scalar/Jacobian identity failed")
        probes.append({key: row[key] for key in ("image_id", "saved_batch_global_target_row", "retained_image_target_row", "group", "known_corner_count", "jacobian_array_row")} |
            {"is_attributed_edge_term": own_term, "own_requested_logit_direction": row["own_requested_logit_direction"],
             "partial_gradient_logit_projection": projection,
             "existing_baseline_logit_direction": row["negative_gradient_logit_directions"]["baseline"]["value"],
             "existing_factor2_logit_direction": row["negative_gradient_logit_directions"]["partial_factor2"]["value"]})
    interactions = {"background": attribution(g[2], edge, remaining, partial, closure_bound),
                    "complete_foreground": attribution(g[1], edge, remaining, partial, closure_bound)}
    existing = {}
    baseline, candidate = g.sum(0), np.array([2., 1., 1.]) @ g
    for name, vector in (("background", g[2]), ("complete_foreground", g[1])):
        b, c = dot(vector, baseline), dot(vector, candidate)
        difference = c["value"] - b["value"]
        total = interactions[name]["all_partial"]
        difference_bound = b["reduction_bound"] + c["reduction_bound"] + total["reduction_bound"]
        require(abs(difference - total["value"]) <= difference_bound, "Existing factor2 interaction increment does not reconstruct")
        existing[name] = {"baseline_component_dot_complete_gradient": b, "factor2_component_dot_complete_gradient": c,
                          "difference": difference, "partial_increment_closure_bound": difference_bound,
                          "sign_convention": "Positive component dot means negative-gradient descent decreases this component objective to first order."}
    return {"batch": kind, "selected_existing_edge_term": spec,
        "scalar_derivative": a, "partial_gradient_norm": float(np.linalg.norm(partial)),
        "edge_gradient_norm": float(np.linalg.norm(edge)), "remaining_partial_gradient_norm": float(np.linalg.norm(remaining)),
        "edge_vs_remaining_dot": dot(edge, remaining), "probes": probes, "aggregate_interactions": interactions,
        "existing_factor2_interaction_change": existing,
        "checks": {"finite": True, "vector_closure_max_absolute_error": float(error.max()),
                   "vector_closure_max_fraction_of_envelope": float((error / closure_bound).max()),
                   "own_term_identity_passed": True, "all_projection_and_dot_closures_passed": True}, **ZERO_WORK}


def run(folder):
    require(not artifact(folder, "execution.json").exists(), "Existing attribution execution preserved")
    frozen = read(artifact(folder, "freeze.json"))
    require(sha(__file__) == frozen["runner_sha256"] and sha(artifact(folder, "protocol.json")) == frozen["protocol_sha256"], "Frozen edge protocol/source differs")
    protocol = read(artifact(folder, "protocol.json"))
    identities, records, selections = verify_inputs(folder)
    require(identities == protocol["inputs"] and selections == protocol["selected_existing_terms"], "Attribution inputs differ")
    save(artifact(folder, "execution.json"), {"status": "running", **ZERO_WORK})
    try:
        batches = [calculate(kind, records[kind], selections[kind], folder) for kind in SPECS]
        require("torch" not in sys.modules, "Unexpected Torch import")
        require(verify_inputs(folder)[0] == identities, "Sealed classifier evidence changed")
        result = {"schema": "r108-posthoc-edge-attribution-results-v1", "status": "completed",
                  "protocol_sha256": frozen["protocol_sha256"], "runner_sha256": frozen["runner_sha256"],
                  "batches": batches, "scope": protocol["interpretation"], **ZERO_WORK}
        save(artifact(folder, "results.json"), result)
        save(artifact(folder, "execution.json"), {"status": "completed", "torch_imported": False, "classifier_inputs_unchanged": True, **ZERO_WORK})
    except BaseException as exc:
        save(artifact(folder, "execution.json"), {"status": "failed", "error_type": type(exc).__name__, "error": str(exc), **ZERO_WORK})
        raise
    artifacts = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in folder.glob("edge-*") if p.is_file() and p.name != "edge-validation.json"}
    save(artifact(folder, "validation.json"), {"status": "passed", "artifacts": artifacts, "sealed_classifier_input_hashes": identities,
        "torch_imported": False, "all_own_residual_closures_passed": True, "existing_probes_only": True,
        "not_an_independent_remaining_loss_backward": True, **ZERO_WORK})
    print("Completed post hoc saved-vector attribution; no model, autograd, weighting candidate or recognition work.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else run)(args.evidence)

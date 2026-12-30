#!/usr/bin/env python3
"""Separate cached R146 pair geometry, score gates and output selection.

No detector, image reader or training runtime is imported. Ungated matching is
a reference-aware capacity diagnostic, not an implementable detection policy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analyze_orientation_sensitivity_r146 import authenticate, read_json
from orientation_sensitivity_r146 import (
    ROOT, affine_for, canonical, inverse_affine, need, sha,
)

HEADS = ("one2many", "one2one")
VIEWS = ("original", "canvas_-20", "canvas_-10", "canvas_0", "canvas_10", "canvas_20")
RADII = (5, 10)
MASKS = ("geometry", "object", "points", "joint", "native", "final")
CATEGORIES = ("geometry_absent", "neither_gate_available", "object_gate_only",
              "point_gate_only", "gates_on_different_anchors", "joint_available")
PROTOCOL_SHA = "f0cef7576e8b80daa0f180c3ccb48b830335218e50e29d0e380fe8e8411ebfa3"


def source_points(array, view):
    """Return N x 2 x 3 original-space points, preserving R146 FP32 unpadding."""
    points = array[0, 5:, :].T.reshape(-1, 2, 3).copy()
    if view == "original":
        points[:, :, 1] -= np.float32(8)
        return points.astype(np.float64)
    points = points.astype(np.float64)
    inverse = np.asarray(inverse_affine(affine_for(int(view.split("_")[1]))))
    points[:, :, :2] = points[:, :, :2] @ inverse[:, :2].T + inverse[:, 2]
    return points


def maximum_matching(edges):
    """Reference-to-anchor augmenting paths; stable ordering, maximum size."""
    anchor_owners = {}

    def augment(reference, visited):
        for anchor in edges[reference]:
            if anchor in visited:
                continue
            visited.add(anchor)
            if anchor not in anchor_owners or augment(anchor_owners[anchor], visited):
                anchor_owners[anchor] = reference
                return True
        return False

    for reference in edges:
        augment(reference, set())
    return sorted((reference, anchor) for anchor, reference in anchor_owners.items())


def pair_graph(gold, points, radius):
    """Keep both endpoint errors on each single anchor, including unknown policy."""
    need(radius in RADII, "Radius differs from fixed protocol")
    complete = [i for i, row in enumerate(gold) if row["class_id"] == 0
                and len(row["keypoints"]) == 2 and all(p[2] == 2 for p in row["keypoints"])]
    supported = (np.isfinite(points).all(axis=(1, 2))
                 & (points[:, :, 0] >= 0).all(axis=1) & (points[:, :, 0] < 1280).all(axis=1)
                 & (points[:, :, 1] >= 0).all(axis=1) & (points[:, :, 1] < 720).all(axis=1))
    edges, distances = {}, {}
    for gi in complete:
        expected = np.asarray(gold[gi]["keypoints"], dtype=np.float64)[:, :2]
        delta = points[:, :, :2] - expected
        errors = np.hypot(delta[:, :, 0], delta[:, :, 1])
        anchors = np.flatnonzero(supported & (errors <= radius).all(axis=1))
        ordered = sorted(anchors.tolist(), key=lambda a: (float(errors[a].max()), float(errors[a].sum()), a))
        edges[gi] = ordered
        for anchor in ordered:
            distances[gi, anchor] = errors[anchor].tolist()
    return complete, supported, edges, distances


def analyze_array(gold, array, view, native_ids, final_ids):
    """Analyze all declared gates once per decoded head; details stay private."""
    points = source_points(array, view)
    scores = array[0, 4, :]
    object_gate = scores > .25
    point_gate = (points[:, :, 2] >= .5).all(axis=1)
    joint_gate = object_gate & point_gate
    native_gate, final_gate = np.zeros(scores.shape, dtype=bool), np.zeros(scores.shape, dtype=bool)
    native_gate[native_ids], final_gate[final_ids] = True, True
    gates = {"geometry": np.ones(scores.shape, dtype=bool), "object": object_gate,
             "points": point_gate, "joint": joint_gate,
             "native": joint_gate & native_gate, "final": joint_gate & final_gate}
    public, private = {}, {}
    for radius in RADII:
        complete, supported, edges, distances = pair_graph(gold, points, radius)
        masks, mask_detail = {}, {}
        available = {}
        for name in MASKS:
            selected = {gi: [a for a in anchors if gates[name][a]] for gi, anchors in edges.items()}
            matches = maximum_matching(selected)
            available[name] = {gi for gi, anchors in selected.items() if anchors}
            degrees = Counter(a for anchors in selected.values() for a in anchors)
            masks[name] = {
                "complete_reference_pairs": len(complete), "matched_complete_pairs": len(matches),
                "missing_complete_pairs": len(complete) - len(matches),
                "coverage": len(matches) / len(complete) if complete else None,
                "references_with_any_candidate": len(available[name]),
                "availability_minus_matching": len(available[name]) - len(matches),
                "eligible_anchor_pairs": int((supported & gates[name]).sum()),
                "graph_edges": sum(len(anchors) for anchors in selected.values()),
                "anchors_with_multiple_reference_edges": sum(n > 1 for n in degrees.values()),
                "references_with_multiple_anchor_edges": sum(len(v) > 1 for v in selected.values()),
            }
            mask_detail[name] = {
                "matches": [{"gold_index": gi, "anchor": anchor,
                             "endpoint_errors_px": distances[gi, anchor],
                             "object_score": float(scores[anchor]),
                             "point_scores": points[anchor, :, 2].tolist()} for gi, anchor in matches],
                "references_with_any_candidate": sorted(available[name]),
                "candidate_anchor_ids_by_reference": {str(gi): anchors for gi, anchors in selected.items()},
            }
        categories = {name: [] for name in CATEGORIES}
        for gi in complete:
            if gi not in available["geometry"]:
                category = "geometry_absent"
            elif gi in available["joint"]:
                category = "joint_available"
            elif gi in available["object"] and gi in available["points"]:
                category = "gates_on_different_anchors"
            elif gi in available["object"]:
                category = "object_gate_only"
            elif gi in available["points"]:
                category = "point_gate_only"
            else:
                category = "neither_gate_available"
            categories[category].append(gi)
        counts = {name: len(values) for name, values in categories.items()}
        need(sum(counts.values()) == len(complete), "Support categories fail to partition references")
        matched = {k: v["matched_complete_pairs"] for k, v in masks.items()}
        need(matched["geometry"] >= matched["object"] >= matched["joint"] >= matched["native"] >= matched["final"]
             and matched["geometry"] >= matched["points"] >= matched["joint"], "Nested capacity differs")
        public[str(radius)] = {"masks": masks, "reference_support_categories": counts}
        private[str(radius)] = {"masks": mask_detail, "reference_support_categories": categories}
    return public, private


def reconstruct_retained(array, view, branch):
    """Require saved point/score records to equal the corresponding dense anchors."""
    points = array[0, 5:, :].T.reshape(-1, 2, 3).copy()
    if view == "original":
        points[:, :, 1] -= np.float32(8)
    for ids_key, rows_key in (("native_anchor_ids", "native_predictions"),
                              ("final_anchor_ids", "predictions")):
        for anchor, row in zip(branch[ids_key], branch[rows_key]):
            need(points[anchor].tolist() == row["keypoints"]
                 and float(array[0, 4, anchor]) == row["confidence"], "Dense/saved retained points or score differ")


def aggregate(photos):
    result = {}
    sum_keys = ("complete_reference_pairs", "matched_complete_pairs", "missing_complete_pairs",
                "references_with_any_candidate", "availability_minus_matching", "eligible_anchor_pairs",
                "graph_edges", "anchors_with_multiple_reference_edges", "references_with_multiple_anchor_edges")
    for view in VIEWS:
        result[view] = {}
        for head in HEADS:
            result[view][head] = {}
            for radius in map(str, RADII):
                snapshots = [p["views"][view][head][radius] for p in photos]
                masks = {}
                for name in MASKS:
                    rows = [s["masks"][name] for s in snapshots]
                    totals = {k: sum(r[k] for r in rows) for k in sum_keys}
                    fractions = [r["coverage"] for r in rows if r["complete_reference_pairs"]]
                    totals["pooled_coverage"] = totals["matched_complete_pairs"] / totals["complete_reference_pairs"]
                    totals["unweighted_mean_occupied_photo_coverage"] = sum(fractions) / len(fractions)
                    masks[name] = totals
                result[view][head][radius] = {"masks": masks,
                    "reference_support_categories": {c: sum(s["reference_support_categories"][c] for s in snapshots) for c in CATEGORIES}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--capsule", type=Path, default=ROOT / "docs/thesis/evidence/detector-holdout-r144/inputs.zip")
    parser.add_argument("--protocol", type=Path, default=ROOT / "docs/thesis/evidence/orientation-failure-r147/protocol.json")
    parser.add_argument("--r146-results", type=Path, default=ROOT / "docs/thesis/evidence/orientation-sensitivity-r146/results.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    need(not args.output.exists() and not args.private_output.exists(), "Existing results preserved")
    need(not args.private_output.resolve().is_relative_to(ROOT), "Private output must remain outside Git")
    for path in (args.output, args.private_output):
        need(not path.resolve().is_relative_to(args.run_directory.resolve()), "Raw R146 run must remain unchanged")
    protocol_bytes = args.protocol.read_bytes()
    need(sha(protocol_bytes) == PROTOCOL_SHA, "Fixed R147 protocol differs")
    protocol = json.loads(protocol_bytes)
    source = protocol["source"]
    prior_dir = ROOT / "docs/thesis/evidence/orientation-sensitivity-r146"
    need(sha((prior_dir / "source-seal.json").read_bytes()) == source["r146_source_seal_sha256"], "R146 source seal differs")
    prior_args = SimpleNamespace(protocol=prior_dir / "protocol.json",
        protocol_sha256=source["r146_protocol_sha256"], source_seal=prior_dir / "source-seal.json",
        run_directory=args.run_directory, roles=args.roles, capsule=args.capsule)
    auth, panel_manifest, panel, gold, frames, receipt = authenticate(prior_args)
    earlier = read_json(args.r146_results)
    need(earlier["authentication"]["receipt_sha256"] == auth["receipt_sha256"], "R146 result belongs to another run")
    prior_photos = {p["panel_label"]: p for p in earlier["anonymous_photographs"]}
    traces = {(t["image_id"], t["view"]): t for t in read_json(args.run_directory / "traces.json")[1:]}
    public_photos, private_photos, verified_counts = [], [], 0
    for record in panel:
        identity, label = record["id"], record["panel_label"]
        photo = {"panel_label": label, "panel_stratum": record["panel_stratum"],
                 "fronts": len(gold[identity]), "empty": record["empty"], "views": {}}
        detail = {"image_id": identity, "panel_label": label, "views": {}}
        for view in VIEWS:
            frame, trace = frames[identity][view], traces[identity, view]
            photo["views"][view], detail["views"][view] = {}, {}
            with np.load(args.run_directory / frame["dense_arrays_file"], allow_pickle=False) as dense:
                need(set(dense.files) == set(HEADS), "Dense head set differs")
                for head in HEADS:
                    array, branch, signature = dense[head], frame[head], trace["heads"][head]
                    need(array.dtype == np.float32 and list(array.shape) == signature["decoded_shape"]
                         and np.isfinite(array).all() and sha(array.tobytes()) == signature["decoded_sha256"],
                         "Dense type, shape, finiteness or content digest differs")
                    reconstruct_retained(array, view, branch)
                    public, private = analyze_array(gold[identity], array, view,
                        branch["native_anchor_ids"], branch["final_anchor_ids"])
                    for radius in map(str, RADII):
                        for stage in ("native", "final"):
                            expected = prior_photos[label]["views"][view][head][stage]["pairs"][radius]
                            actual = public[radius]["masks"][stage]
                            need(actual["matched_complete_pairs"] == expected["matched_complete_pairs"]
                                 and actual["complete_reference_pairs"] == expected["complete_reference_pairs"]
                                 and actual["eligible_anchor_pairs"] == expected["eligible_output_pairs"],
                                 "Dense replay does not reproduce published R146 stage/radius coverage")
                            verified_counts += 1
                    photo["views"][view][head], detail["views"][view][head] = public, private
        public_photos.append(photo)
        private_photos.append(detail)
    private_raw = gzip.compress(canonical({"schema": "r147-private-pair-decomposition-v1", "photographs": private_photos}), mtime=0)
    public = {
        "schema": "r147-cached-orientation-failure-results-v1", "status": "complete",
        "protocol_sha256": PROTOCOL_SHA, "analysis_source_sha256": sha(Path(__file__).read_bytes()),
        "r146_authentication": auth, "r146_results_sha256": sha(args.r146_results.read_bytes()),
        "private_detail_sha256": sha(private_raw), "panel": panel_manifest,
        "cached_analysis_work": {**protocol["work_boundary"], "dense_head_arrays_scored": 96,
            "r146_stage_radius_reproduction_checks": verified_counts},
        "controls": aggregate(public_photos), "anonymous_photographs": public_photos,
        "interpretation": protocol["interpretation"],
        "additional_limits": [
            "Maximum matching is recomputed under each mask; cardinality differences need not identify the same reference owners.",
            "Reference support categories count any adequate candidate separately for each reference; they are not additive causal error labels.",
            "Native selection combines existing top-300/score processing for primary and ordinary NMS for alternate; no new native policy is fitted.",
            "R146 enclosure proxies are unchanged and are not used to define the dense pair association."
        ]}
    for path, raw in ((args.private_output, private_raw), (args.output, canonical(public))):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
        if path == args.private_output:
            path.chmod(0o600)
    print(json.dumps({"status": "complete", "dense_arrays": 96, "reproduced_r146_counts": verified_counts,
                      "new_model_forwards": 0, "public_output": str(args.output)}))


if __name__ == "__main__":
    main()

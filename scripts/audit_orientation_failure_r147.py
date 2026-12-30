#!/usr/bin/env python3
"""Independent cached R147 audit: direct label parser and SciPy Hopcroft-Karp.

Does not import repository code, Torch, Ultralytics, image readers or detectors.
Only the aggregate audit receipt is suitable for public publication.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy import __version__ as scipy_version
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

VIEWS = ("original", "canvas_-20", "canvas_-10", "canvas_0", "canvas_10", "canvas_20")
HEADS = ("one2many", "one2one")
MASKS = ("geometry", "object", "points", "joint", "native", "final")
CATEGORIES = ("geometry_absent", "neither_gate_available", "object_gate_only",
              "point_gate_only", "gates_on_different_anchors", "joint_available")
CHECKS = Counter()


def check(condition, label):
    if not condition:
        raise AssertionError(label)
    CHECKS[label] += 1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def compare(got, expected, label):
    if isinstance(expected, float):
        check(isinstance(got, (float, int)) and math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12), label)
    else:
        check(got == expected, label)


def original_points(arr, view):
    # Direct channel extraction, independent of the repository reshape helper.
    x = np.stack((arr[0, 5], arr[0, 8]), axis=1)
    y = np.stack((arr[0, 6], arr[0, 9]), axis=1)
    visibility = np.stack((arr[0, 7], arr[0, 10]), axis=1).astype(np.float64)
    if view == "original":
        y = np.subtract(y, np.float32(8), dtype=np.float32)
        return np.stack((x.astype(np.float64), y.astype(np.float64)), axis=2), visibility
    angle = math.radians(int(view.removeprefix("canvas_")))
    c, s = math.cos(angle), math.sin(angle)
    dx, dy = x.astype(np.float64) - 736., y.astype(np.float64) - 736.
    sx, sy = 640. + c * dx + s * dy, 360. - s * dx + c * dy
    return np.stack((sx, sy), axis=2), visibility


def parse_labels(raw):
    points, complete = [], []
    counts = Counter()
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        q = list(map(float, line.split()))
        check(len(q) == 11 and all(math.isfinite(v) for v in q), "source_label_layout_and_finiteness")
        check(q[0] == 0 and q[7] in (0, 2) and q[10] in (0, 2), "source_class_and_visibility")
        pair = np.array([[q[5] * 1280., q[6] * 720.], [q[8] * 1280., q[9] * 720.]], dtype=np.float64)
        known = int(q[7] == 2) + int(q[10] == 2)
        counts[known] += 1
        for offset in (5, 8):
            check(q[offset + 2] != 0 or q[offset:offset + 2] == [0., 0.], "unknown_reference_coordinates_zero")
        if known == 2:
            complete.append(len(points))
        points.append(pair)
    return points, complete, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, run = args.repo.resolve(), args.run.resolve()
    folder = root / "docs/thesis/evidence/orientation-failure-r147"
    results_path, protocol_path = folder / "results.json", folder / "protocol.json"
    results, protocol, private, seal = map(read, (results_path, protocol_path, args.private, args.seal))
    previous = read(root / "docs/thesis/evidence/orientation-sensitivity-r146/results.json")
    receipt, plan, traces = map(read, (run / "receipt.json", run / "plan.json", run / "traces.json"))
    predictions = read(run / "predictions.json.gz")["images"]
    for name, value in seal["files_sha256"].items():
        check(digest(root / name) == value, "preanalysis_source_or_protocol_binding")
    check(digest(protocol_path) == results["protocol_sha256"], "analysis_protocol_binding")
    check(digest(root / "scripts/analyze_orientation_failure_r147.py") == results["analysis_source_sha256"], "analyzer_source_binding")
    check(digest(args.private) == results["private_detail_sha256"], "private_ledger_binding")
    check(digest(run / "receipt.json") == results["r146_authentication"]["receipt_sha256"], "execution_receipt_binding")
    check(digest(root / "docs/thesis/evidence/orientation-sensitivity-r146/results.json") == results["r146_results_sha256"], "previous_results_binding")
    check(digest(args.roles) == results["r146_authentication"]["role_manifest_sha256"], "source_role_binding")
    check(receipt["status"] == "complete" and receipt["actual_model_forwards"] == 49
          and receipt["study_forwards"] == 48 and receipt["model_state_unchanged"] is True, "recorded_original_execution_scope")
    expected_files = set(receipt["output_inventory"]) | {"receipt.json"}
    check({p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file()} == expected_files, "original_execution_inventory_unchanged")
    for relative, metadata in receipt["output_inventory"].items():
        item = run / relative
        check(item.stat().st_size == metadata["bytes"] and digest(item) == metadata["sha256"], "execution_file_bytes_authenticated")
    capsule = root / "docs/thesis/evidence/detector-holdout-r144/inputs.zip"
    check(digest(capsule) == results["panel"]["capsule_sha256"], "source_capsule_binding")
    roles = read(args.roles)
    fit = [r for r in roles["records"] if r["role"] == "detector_fit"]
    rank = lambda r: (hashlib.sha256(("r146-orientation-panel-v1\0" + r["id"]).encode()).hexdigest(), r["id"])
    selected = []
    for family in ("new", "old", "frame"):
        selected += sorted([r for r in fit if r["id"].split("_")[0] == family and not r["empty"] and r["corner_counts"]["2"] >= 10], key=rank)[:2]
    selected += sorted([r for r in fit if r["empty"] and r["id"].startswith("new_")], key=rank)[:2]
    check(sorted(r["id"] for r in selected) == [r["id"] for r in plan["panel"]], "source_only_panel_reconstructed")
    check(plan["views"] == list(VIEWS), "complete_fixed_view_set")
    public_lookup = {r["panel_label"]: r for r in results["anonymous_photographs"]}
    private_lookup = {r["panel_label"]: r for r in private["photographs"]}
    prior_lookup = {r["panel_label"]: r for r in previous["anonymous_photographs"]}
    trace_lookup = {(r["image_id"], r["view"]): r for r in traces[1:]}
    recomputed = {}
    max_saved_error_difference = 0.
    minimum_radius_boundary_margin = math.inf
    source_totals = Counter()
    with zipfile.ZipFile(capsule) as z:
        check(len(z.namelist()) == len(set(z.namelist())), "capsule_has_unique_members")
        for record in plan["panel"]:
            identity, label = record["id"], record["panel_label"]
            raw = z.read(record["label_relative_path"])
            check(len(raw) == record["label_bytes"] and hashlib.sha256(raw).hexdigest() == record["label_sha256"], "source_label_bytes")
            gold, complete, counts = parse_labels(raw)
            source_totals.update(counts)
            check(len(gold) == record["front_count"] and all(counts[k] == record["corner_counts"][str(k)] for k in range(3)), "source_label_census")
            check(private_lookup[label]["image_id"] == identity, "private_anonymous_mapping")
            check(public_lookup[label]["fronts"] == len(gold) and public_lookup[label]["empty"] == (len(gold) == 0), "public_source_denominator")
            targets = np.array([gold[j] for j in complete], dtype=np.float64).reshape(len(complete), 2, 2)
            for view in VIEWS:
                frame, trace = predictions[identity][view], trace_lookup[identity, view]
                with np.load(run / frame["dense_arrays_file"], allow_pickle=False) as payload:
                    check(set(payload.files) == set(HEADS), "complete_dense_head_set")
                    for head in HEADS:
                        arr = payload[head]
                        shape = (1, 11, 19320 if view == "original" else 44436)
                        check(arr.shape == shape and arr.dtype == np.float32 and np.isfinite(arr).all(), "dense_shape_type_finiteness")
                        check(hashlib.sha256(arr.tobytes()).hexdigest() == trace["heads"][head]["decoded_sha256"], "dense_numeric_digest")
                        xy, point_scores = original_points(arr, view)
                        scores = arr[0, 4]
                        n = len(scores)
                        support = ((xy[:, :, 0] >= 0) & (xy[:, :, 0] < 1280) & (xy[:, :, 1] >= 0) & (xy[:, :, 1] < 720)).all(axis=1)
                        obj, pts = scores > .25, (point_scores >= .5).all(axis=1)
                        native = np.isin(np.arange(n), frame[head]["native_anchor_ids"])
                        final = np.isin(np.arange(n), frame[head]["final_anchor_ids"])
                        gates = dict(geometry=support, object=support & obj, points=support & pts,
                                     joint=support & obj & pts, native=support & obj & pts & native,
                                     final=support & obj & pts & final)
                        check(np.all(~final | native) and np.all(~native | obj), "retained_stages_are_fixed_subsets")
                        for ids_key, rows_key in (("native_anchor_ids", "native_predictions"), ("final_anchor_ids", "predictions")):
                            raw_xy = arr[0, 5:].T.reshape(n, 2, 3).copy()
                            if view == "original": raw_xy[:, :, 1] -= np.float32(8)
                            ids, rows = frame[head][ids_key], frame[head][rows_key]
                            check(len(ids) == len(rows) == len(set(ids)), "recorded_anchor_identity_uniqueness")
                            check(all(raw_xy[a].tolist() == row["keypoints"] and float(scores[a]) == row["confidence"] for a, row in zip(ids, rows)), "dense_retained_record_identity")
                        # Full R x N x 2 endpoint-distance tensor, independent geometry path.
                        offsets = xy[None, :, :, :] - targets[:, None, :, :]
                        errors = np.sqrt(np.square(offsets).sum(axis=3))
                        worst = errors.max(axis=2) if len(complete) else np.empty((0, n))
                        for radius in (5, 10):
                            rkey = str(radius)
                            public_row = public_lookup[label]["views"][view][head][rkey]
                            detail = private_lookup[label]["views"][view][head][rkey]
                            if len(complete) and support.any():
                                minimum_radius_boundary_margin = min(minimum_radius_boundary_margin, float(np.abs(worst[:, support] - radius).min()))
                            geometry = (worst <= radius)
                            available = {}
                            metrics = {}
                            for name in MASKS:
                                graph = geometry & gates[name][None, :]
                                rows, cols = np.nonzero(graph)
                                sparse = csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(len(complete), n))
                                matching = maximum_bipartite_matching(sparse, perm_type="column")
                                cardinality = int((matching >= 0).sum())
                                row_degree = np.asarray(sparse.sum(axis=1)).ravel()
                                col_degree = np.asarray(sparse.sum(axis=0)).ravel()
                                available[name] = set(complete[i] for i in np.flatnonzero(row_degree))
                                observed = dict(complete_reference_pairs=len(complete), matched_complete_pairs=cardinality,
                                    missing_complete_pairs=len(complete) - cardinality,
                                    coverage=cardinality/len(complete) if complete else None,
                                    references_with_any_candidate=int((row_degree > 0).sum()),
                                    availability_minus_matching=int((row_degree > 0).sum()) - cardinality,
                                    eligible_anchor_pairs=int(gates[name].sum()), graph_edges=len(rows),
                                    anchors_with_multiple_reference_edges=int((col_degree > 1).sum()),
                                    references_with_multiple_anchor_edges=int((row_degree > 1).sum()))
                                metrics[name] = observed
                                for key, val in observed.items():
                                    compare(public_row["masks"][name][key], val, "independent_gate_snapshot_fields")
                                md = detail["masks"][name]
                                check(md["references_with_any_candidate"] == sorted(available[name]), "private_reference_availability")
                                check(set(md["candidate_anchor_ids_by_reference"]) == set(map(str, complete)), "private_graph_reference_inventory")
                                for j, gi in enumerate(complete):
                                    check(sorted(md["candidate_anchor_ids_by_reference"][str(gi)]) == np.flatnonzero(graph[j]).tolist(), "private_graph_edges_reconstructed")
                                saved = md["matches"]
                                check(len(saved) == cardinality and len({m["gold_index"] for m in saved}) == len(saved)
                                      and len({m["anchor"] for m in saved}) == len(saved), "private_matching_is_unique_and_maximum")
                                for m in saved:
                                    j, a = complete.index(m["gold_index"]), m["anchor"]
                                    check(bool(graph[j, a]), "private_matched_edge_is_valid")
                                    discrepancy = float(np.max(np.abs(np.asarray(m["endpoint_errors_px"]) - errors[j, a])))
                                    max_saved_error_difference = max(max_saved_error_difference, discrepancy)
                                    check(discrepancy < 1e-9 and m["object_score"] == float(scores[a]) and m["point_scores"] == point_scores[a].tolist(), "private_matching_numeric_records")
                                if name in ("native", "final"):
                                    prior = prior_lookup[label]["views"][view][head][name]["pairs"][rkey]
                                    check(cardinality == prior["matched_complete_pairs"] and observed["eligible_anchor_pairs"] == prior["eligible_output_pairs"], "native_final_reproduce_r146")
                            by_category = {c: [] for c in CATEGORIES}
                            for gi in complete:
                                status = (gi in available["geometry"], gi in available["object"], gi in available["points"], gi in available["joint"])
                                mapping = {(False, False, False, False): "geometry_absent", (True, False, False, False): "neither_gate_available",
                                           (True, True, False, False): "object_gate_only", (True, False, True, False): "point_gate_only",
                                           (True, True, True, False): "gates_on_different_anchors", (True, True, True, True): "joint_available"}
                                check(status in mapping, "valid_gate_availability_state")
                                by_category[mapping[status]].append(gi)
                            check(by_category == detail["reference_support_categories"], "private_reference_support_categories")
                            category_counts = {k: len(v) for k,v in by_category.items()}
                            check(category_counts == public_row["reference_support_categories"] and sum(category_counts.values()) == len(complete), "public_reference_category_partition")
                            recomputed[label, view, head, rkey] = {"masks": metrics, "reference_support_categories": category_counts}
                print(json.dumps({"checked_photo": label, "view": view}), flush=True)
    check(source_totals == Counter({2:136, 1:6, 0:4}), "fixed_complete_source_census")
    for view in VIEWS:
        for head in HEADS:
            for radius in ("5", "10"):
                result = results["controls"][view][head][radius]
                pieces = [recomputed[label, view, head, radius] for label in public_lookup]
                for name in MASKS:
                    ms = [q["masks"][name] for q in pieces]
                    for key in ms[0]:
                        if key != "coverage":
                            compare(result["masks"][name][key], sum(q[key] for q in ms), "pooled_gate_fields")
                    compare(result["masks"][name]["pooled_coverage"], sum(q["matched_complete_pairs"] for q in ms)/136, "pooled_gate_coverage")
                    rates = [q["coverage"] for q in ms if q["complete_reference_pairs"]]
                    compare(result["masks"][name]["unweighted_mean_occupied_photo_coverage"], sum(rates)/6, "equal_photo_gate_coverage")
                check(result["reference_support_categories"] == {c:sum(q["reference_support_categories"][c] for q in pieces) for c in CATEGORIES}, "pooled_support_categories")
    public_text = results_path.read_text()
    check(all('"'+r['id']+'"' not in public_text for r in plan['panel']), "public_results_omit_source_ids")
    check(not any(name == "torch" or name.startswith("ultralytics") or name == "cv2" or name.startswith("PIL") for name in sys.modules), "no_model_or_image_runtime_imported")
    audit = dict(schema="r147-independent-cached-audit-v1", status="passed",
        audit_source_sha256=digest(__file__), public_results_sha256=digest(results_path), private_results_sha256=digest(args.private),
        protocol_sha256=digest(protocol_path), preanalysis_seal_sha256=digest(args.seal), r146_receipt_sha256=digest(run/'receipt.json'),
        method="Independent original-label parser, direct coordinate channels and closed-form inverse rotation, NumPy Euclidean distances, SciPy sparse Hopcroft-Karp maximum matching; no repository scoring imports.",
        runtime=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy_version),
        scope=dict(source_F_label_files_read=8, dense_head_arrays_recomputed=96, gate_radius_snapshots=1152,
                   native_final_radius_checks=384, new_model_forwards=0, model_deserializations=0, source_images_read=0, DEV_scoring=0,C_scoring=0),
        source_census=dict(fronts=146,complete_pairs=136,one_known=6,zero_known=4),
        maximum_endpoint_error_reconstruction_difference_px=max_saved_error_difference,
        minimum_endpoint_radius_decision_margin_px=minimum_radius_boundary_margin,
        assertions=sum(CHECKS.values()), checks=dict(sorted(CHECKS.items())),
        limits=["Original execution scope/state are authenticated receipts, not an independent rerun.",
                "Native candidate selection and suppression IDs are authenticated and consumed as fixed subsets, not independently re-executed.",
                "Maximum cardinality and every saved matching edge are verified. Tied optimum ownership is not a physical identity guarantee.",
                "Geometry-only coverage is reference-aware capacity, not a deployable recovery or confidence threshold.",
                "Audit counts are software checks, not independent scenes or a generalization estimate."])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(audit,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"status":"passed","assertions":audit['assertions'],"snapshots":1152,"max_error_px":max_saved_error_difference,"min_boundary_margin_px":minimum_radius_boundary_margin}))


if __name__ == "__main__":
    main()

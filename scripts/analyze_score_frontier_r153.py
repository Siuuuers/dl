#!/usr/bin/env python3
"""Enumerate a declared scalar-cutoff feasibility family from saved R150 arrays.

This is a separate, post hoc diagnostic. It neither calibrates nor selects an
application cutoff, and does not modify the fixed-cutoff R150/R151 comparisons.
Public outputs contain aggregates; identities and geometry stay in --private.
No model, image decoder, training framework or detector runtime is imported.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import platform
import sys

import numpy as np

from analyze_orientation_return_r151 import (
    ROOT, authenticate, canonical, checked, digest, immutable, mapped_dense,
    need, read, verify_mapped,
)
from census_detector_holdout_r144 import _geometry_reason, _score, _snapshot
from pose_scoring import _box_iou

PROTOCOL = ROOT / "docs/thesis/evidence/score-frontier-r153/protocol.json"
PROTOCOL_SHA = "c88018a32866d6ae3180ec2d8f2dcec1beb8e033dc7bd2acc5863eadcaf6d60b"
NATIVE_SOURCE_SHA = "386cd0e3e38fddef5d434fbcfd58264bedfa37295534e9a2b7174a3436d4db62"
ROLES = ("reference", "candidate")
GROUP_FRONTS = {"all30": 910, "dominant": 60, "other29": 850}
SCORER_KEYS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp")


def suppression_reference():
    """Execute the actual frozen primary suppression function, without imports
    from its training-oriented containing module. Its sole executed import is
    pose_scoring._box_iou; the unused one2many branch is never evaluated.
    """
    path = ROOT / "scripts/run_one2one_background_r94.py"
    frozen = read(checked(PROTOCOL, PROTOCOL_SHA))
    checked(path, frozen["inputs"]["source_files_sha256"][str(path.relative_to(ROOT))])
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fixed_suppression"]
    need(len(nodes) == 1, "Existing suppression function inventory differs")
    module = ast.Module(body=nodes, type_ignores=[])
    scope = {}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope["fixed_suppression"]


def verify_native_source(path):
    """Bind the native end2end filter to the authenticated R150 runtime bytes.

    The fixed 300-row input makes max_det=300 nonbinding. classes=None removes
    the optional class mask. There is no native geometric NMS in this branch.
    Reading source bytes is sufficient; importing the runtime is unnecessary.
    """
    checked(path, NATIVE_SOURCE_SHA)
    tree = ast.parse(Path(path).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "non_max_suppression")
    branch = next(n for n in function.body if isinstance(n, ast.If)
                  and ast.unparse(n.test) == "prediction.shape[-1] == 6 or end2end")
    rendered = ast.unparse(branch)
    for fragment in ("mask = pred[:, 4] > conf_thres", "if classes is not None:",
                     "idx = mask.nonzero(as_tuple=False).view(-1)[:max_det]",
                     "output.append(pred[idx].float())", "keepi.append(idx)",
                     "return (output, keepi) if return_idxs else output"):
        need(fragment in rendered, "Native end2end scalar-filter semantics differ")
    return {"package": "ultralytics", "version": "8.4.182", "path": "ultralytics/utils/nms.py",
            "sha256": NATIVE_SOURCE_SHA, "end2end_branch_verified": True,
            "native_geometric_suppression": False, "max_det": 300,
            "cutoff_numeric_domain": "effective FP32 cutoff in [0,1]; strict score > cutoff"}


def native_at(pool, cutoff):
    """The verified native end2end branch, with a nonbinding max_det=300."""
    need(0 <= cutoff <= 1 and float(np.float32(cutoff)) == cutoff, "Cutoff must be exactly represented in FP32")
    return [row for row in pool if row["prediction"]["confidence"] > cutoff]


def direct_at(gold, pool, cutoff, suppress):
    native = native_at(pool, cutoff)
    predictions, receipt = suppress([row["prediction"] for row in native], "one2one")
    selected = [native[i] for i in receipt["retained_native_prediction_indices"]]
    need(predictions == [row["prediction"] for row in selected], "Suppression retained-row mapping differs")
    return selected, _score(gold, predictions, 1280, 720)


def prefix_labels(gold, selected):
    """Independent incremental ownership/classification, checked against the
    established full scorer at every attainable per-photo prefix boundary.
    """
    need([r["prediction"]["confidence"] for r in selected]
         == sorted((r["prediction"]["confidence"] for r in selected), reverse=True),
         "Final records are not in stable descending-score order")
    remaining, matched, result = set(range(len(gold))), set(), []
    for row in selected:
        prediction = row["prediction"]
        overlaps = [_box_iou(prediction["bbox_xyxy"], g["bbox_xyxy"]) for g in gold]
        invalid = _geometry_reason(prediction, 1280, 720)
        need(invalid in (None, "nonpositive_box_area"), "Unanticipated invalid geometry")
        if invalid:
            need(all(x == 0 for x in overlaps), "Invalid geometry has nonzero reference overlap")
        choices = [i for i in remaining if overlaps[i] >= .5] if invalid is None else []
        owner = min(choices, key=lambda i: (-overlaps[i], i)) if choices else None
        if owner is not None:
            remaining.remove(owner)
            matched.add(owner)
            kind = "matched"
        else:
            kind = "duplicate_extra" if any(overlaps[i] >= .5 for i in matched) else "other_extra"
        result.append({"anchor": row["anchor"], "score": prediction["confidence"],
                       "classification": kind, "reference_index": owner,
                       "invalid_geometry": invalid, "prediction": prediction})
    return result


def prefix_signature(gold_count, labels, cutoff):
    rows = [r for r in labels if r["score"] > cutoff]
    counts = Counter(r["classification"] for r in rows)
    tp = counts["matched"]
    return {"anchors": [r["anchor"] for r in rows],
            "metrics": {"gold_count": gold_count, "prediction_count": len(rows), "tp": tp,
                        "fn": gold_count - tp, "fp": len(rows) - tp,
                        "duplicate_fp": counts["duplicate_extra"], "other_fp": counts["other_extra"]},
            "owners": {r["reference_index"]: r["anchor"] for r in rows if r["reference_index"] is not None},
            "duplicate_anchors": [r["anchor"] for r in rows if r["classification"] == "duplicate_extra"],
            "other_extra_anchors": [r["anchor"] for r in rows if r["classification"] == "other_extra"],
            "invalid_anchors": [r["anchor"] for r in rows if r["invalid_geometry"] is not None]}


def direct_signature(selected, score):
    anchors = [r["anchor"] for r in selected]
    return {"anchors": anchors, "metrics": {k: score[k] for k in SCORER_KEYS},
            "owners": {p["gold_index"]: anchors[p["prediction_index"]] for p in score["matches"]},
            "duplicate_anchors": [anchors[i] for i in score["duplicate_prediction_indices"]],
            "other_extra_anchors": [anchors[i] for i in score["other_fp_prediction_indices"]],
            "invalid_anchors": [anchors[i] for i in score["invalid_prediction_reasons"]]}


def validate_prefixes(gold, pool, labels, suppress):
    boundaries = {r["score"] for r in labels}
    cutoffs = {0.0, .25, 1.0} | boundaries
    # Checking both the exact tie boundary and its immediately lower FP32 value
    # makes strict > semantics explicit, including the last admitted score group.
    cutoffs |= {float(np.nextafter(np.float32(s), np.float32(-np.inf))) for s in boundaries if s > 0}
    receipts = []
    for cutoff in sorted(cutoffs, reverse=True):
        direct, score = direct_at(gold, pool, cutoff, suppress)
        actual = direct_signature(direct, score)
        expected = prefix_signature(len(gold), labels, cutoff)
        need(actual == expected, "Direct suppression/scorer and prefix signatures disagree")
        receipts.append({"cutoff": cutoff, "signature_sha256": hashlib.sha256(canonical(actual)).hexdigest(),
                         "outputs": len(direct)})
    return receipts


def mapped_pool(array, frame, gold):
    boxes, scores, points, valid = mapped_dense(array, "one2one")
    verified = verify_mapped(boxes, scores, points, frame["one2one"], frame, "one2one")
    valid_ids = frame["primary_pool_anchor_ids"]
    invalid_ids = frame["primary_pool_invalid_anchor_ids"]
    anchors = valid_ids + invalid_ids
    need(len(anchors) == len(set(anchors)) == 300 and all(type(a) is int and 0 <= a < 19320 for a in anchors),
         "Top300 membership differs")
    need(all(valid[a] for a in valid_ids) and all(not valid[a] for a in invalid_ids), "Top300 validity split differs")
    pool = [{"anchor": a, "prediction": {"class_id": 0, "bbox_xyxy": boxes[a].tolist(),
             "confidence": float(scores[a]), "keypoints": points[a].tolist()}} for a in anchors]
    need(all(0 <= r["prediction"]["confidence"] <= 1 for r in pool), "Score outside probability domain")
    for row in pool[len(valid_ids):]:
        box = row["prediction"]["bbox_xyxy"]
        need(_geometry_reason(row["prediction"], 1280, 720) == "nonpositive_box_area",
             "Missing invalid interleaving cannot be justified for this geometry")
        need(all(_box_iou(box, other["prediction"]["bbox_xyxy"]) == 0
                 and _box_iou(other["prediction"]["bbox_xyxy"], box) == 0 for other in pool)
             and all(_box_iou(box, g["bbox_xyxy"]) == 0 for g in gold),
             "Invalid interleaving can affect suppression or ownership")
    return pool, verified, len(invalid_ids)


def empty_counts(fronts):
    return {"fronts": fronts, "matched": 0, "misses": fronts, "outputs": 0,
            "total_extras": 0, "duplicate_extras": 0, "other_extras": 0, "invalid_extras": 0}


def add_label(counts, row):
    counts["outputs"] += 1
    if row["classification"] == "matched":
        counts["matched"] += 1
        counts["misses"] -= 1
    else:
        counts["total_extras"] += 1
        counts["duplicate_extras" if row["classification"] == "duplicate_extra" else "other_extras"] += 1
    counts["invalid_extras"] += row["invalid_geometry"] is not None


def interval(lower, upper, upper_closed=False):
    return {"lower": lower, "lower_closed": True, "upper": upper, "upper_closed": upper_closed}


def contains(span, cutoff):
    return span["lower"] <= cutoff and (cutoff < span["upper"] or (span["upper_closed"] and cutoff == span["upper"]))


def frontier(photo_rows, role):
    events = defaultdict(list)
    for photo in photo_rows:
        for row in photo["arms"][role]["positive_score_labels"]:
            events[row["score"]].append((photo["subgroup"], row))
    scores = sorted(events, reverse=True)
    counts = {g: empty_counts(n) for g, n in GROUP_FRONTS.items()}
    states = [{"cutoff": interval(scores[0] if scores else 0.0, 1.0, True),
               "counts": {g: dict(c) for g, c in counts.items()}}]
    for i, score in enumerate(scores):
        before = {g: dict(c) for g, c in counts.items()}
        for subgroup, label in events[score]:
            add_label(counts["all30"], label)
            add_label(counts[subgroup], label)
        for group in counts:
            need(counts[group]["misses"] <= before[group]["misses"]
                 and counts[group]["total_extras"] >= before[group]["total_extras"], "Monotonicity failed")
        states.append({"cutoff": interval(scores[i + 1] if i + 1 < len(scores) else 0.0, score),
                       "counts": {g: dict(c) for g, c in counts.items()}})
    need(all(states[i]["cutoff"]["lower"] == states[i + 1]["cutoff"]["upper"] for i in range(len(states) - 1)),
         "Frontier intervals do not partition the cutoff domain")
    return states, {"distinct_positive_output_scores": len(scores),
                    "positive_outputs": sum(len(x) for x in events.values()),
                    "score_groups_with_multiple_outputs": sum(len(x) > 1 for x in events.values()),
                    "largest_equal_score_group": max(map(len, events.values()), default=0)}


def feasible(states, group, target):
    def qualifies(state):
        c = state["counts"][group]
        return (c["misses"] <= target["misses"] and c["total_extras"] <= target["total_extras"]
                and (c["misses"] < target["misses"] or c["total_extras"] < target["total_extras"]))

    blocks, current = [], []
    for state in states:
        if qualifies(state):
            current.append(state)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    ranges = []
    for block in blocks:
        counts = [s["counts"][group] for s in block]
        ranges.append({"cutoff": interval(block[-1]["cutoff"]["lower"], block[0]["cutoff"]["upper"],
                                          block[0]["cutoff"]["upper_closed"]),
                       "aggregate_states": len(block),
                       "misses_range": [min(c["misses"] for c in counts), max(c["misses"] for c in counts)],
                       "extras_range": [min(c["total_extras"] for c in counts), max(c["total_extras"] for c in counts)],
                       "highest_cutoff_state": block[0], "lowest_cutoff_state": block[-1]})
    return {"comparator": target, "joint_improvement_attainable": bool(blocks),
            "feasible_aggregate_states": sum(map(len, blocks)), "cutoff_intervals": ranges}


def pareto_counts(states, group):
    pairs = sorted({(s["counts"][group]["misses"], s["counts"][group]["total_extras"]) for s in states})
    result, lowest_fp = [], float("inf")
    for fn, fp in pairs:
        if fp < lowest_fp:
            result.append({"misses": fn, "total_extras": fp})
            lowest_fp = fp
    return result


def run(args):
    protocol = read(checked(PROTOCOL, PROTOCOL_SHA))
    for rel, sha in protocol["inputs"]["source_files_sha256"].items():
        checked(ROOT / rel, sha)
    native_receipt = verify_native_source(args.native_nms_source)
    _, compact, records, gold, exports, traces, old_rows, authentication = authenticate(args)
    need(authentication["archive_sha256"] == protocol["inputs"]["archive_sha256"], "R153 archive binding differs")
    suppress = suppression_reference()
    rows, mapped_count, invalid_count, prefix_checks = [], 0, 0, 0
    for number, record in enumerate(records, 1):
        image = record["id"]
        subgroup = "dominant" if record["image_sha256"] == protocol["cohort"]["dominant_image_sha256"] else "other29"
        need(old_rows[image]["subgroup"] == subgroup, "Fixed subgroup differs")
        item = {"image_id": image, "subgroup": subgroup, "fronts": len(gold[image]), "arms": {}}
        for role in ROLES:
            frame = exports[role]["images"][image]
            branch = frame["one2one"]
            path = args.return_dir / "work/exports" / role / ("full-decoder-" + image + ".npz")
            with np.load(path, allow_pickle=False) as arrays:
                array = arrays["one2one"]
            need(array.shape == (1, 11, 19320) and array.dtype == np.float32 and np.isfinite(array).all()
                 and hashlib.sha256(array.tobytes()).hexdigest() == traces[role][image]["heads"]["one2one"]["decoded_sha256"],
                 "Saved primary decoder differs")
            pool, verified, invalid = mapped_pool(array, frame, gold[image])
            mapped_count += verified
            invalid_count += invalid
            native025 = native_at(pool, .25)
            need([r["anchor"] for r in native025 if _geometry_reason(r["prediction"], 1280, 720) is None]
                 == [a for a, p in zip(branch["native_anchor_ids"], branch["native_predictions"])
                     if _geometry_reason(p, 1280, 720) is None], "Exact .25 native valid-anchor order differs")
            selected025, _ = direct_at(gold[image], pool, .25, suppress)
            need([r["anchor"] for r in selected025] == branch["final_anchor_ids"]
                 and [r["prediction"] for r in selected025] == branch["predictions"], "Exact .25 final outputs differ")
            snapshot025 = _snapshot(image, gold[image], [r["prediction"] for r in selected025],
                                   [f"{role}/one2one/A{r['anchor']}" for r in selected025], 1280, 720)
            need(canonical(snapshot025) == canonical(old_rows[image]["snapshots"][role]["one2one"]),
                 "Exact .25 score, reference owners or ordered endpoint errors differ")
            selected0, _ = direct_at(gold[image], pool, 0.0, suppress)
            labels = prefix_labels(gold[image], selected0)
            checks = validate_prefixes(gold[image], pool, labels, suppress)
            prefix_checks += len(checks)
            item["arms"][role] = {"top300_anchors_reconstructed_valid_then_invalid": [r["anchor"] for r in pool],
                                  "invalid_top300_count": invalid, "positive_score_labels": labels,
                                  "fixed025_snapshot": snapshot025, "boundary_validation": checks}
        rows.append(item)
        print(f"verified photograph {number}/30; direct prefix checks {prefix_checks}", flush=True)
    need(len(rows) == 30 and sum(r["fronts"] for r in rows) == 910
         and sum(r["subgroup"] == "dominant" for r in rows) == 1, "Cohort census differs")
    all_frontiers, summary = {}, {}
    for role in ROLES:
        states, tie_counts = frontier(rows, role)
        fixed025 = next(s for s in states if contains(s["cutoff"], .25))
        need(sum(contains(s["cutoff"], .25) for s in states) == 1, "Fixed cutoff interval is not unique")
        for group, counts in fixed025["counts"].items():
            expected = (compact["evaluation"]["controls"][role]["one2one"]["metrics"] if group == "all30"
                        else compact["subgroups"][group]["counts"][role]["one2one"])
            keys = ("gold_count", "fn", "fp") if group == "all30" else ("fronts", "misses", "total_extras")
            need((counts["fronts"], counts["misses"], counts["total_extras"])
                 == tuple(expected[k] for k in keys), "Fixed .25 aggregate replay differs")
        comparisons = {}
        for name in ("contemporary_primary_fixed025", "historical_R144_primary_fixed025"):
            comparisons[name] = {g: feasible(states, g, target) for g, target in protocol["targets"][name].items()}
        summary[role] = {"frontier_states": len(states), "ties": tie_counts,
                         "fixed025": fixed025, "feasibility": comparisons,
                         "pareto_count_states": {g: pareto_counts(states, g) for g in GROUP_FRONTS}}
        all_frontiers[role] = states
    need(not summary["candidate"]["feasibility"]["contemporary_primary_fixed025"]["other29"]["joint_improvement_attainable"],
         "Predeclared other29 monotonicity obstruction disagrees with frontier")
    need(not any(name in sys.modules for name in ("torch", "ultralytics", "cv2", "PIL")), "Unexpected model/image runtime import")
    full = {"schema": "score-frontier-r153-complete-aggregate-frontier-v1", "protocol_sha256": PROTOCOL_SHA,
            "cutoff_domain": "FP32 values in [0,1]; the lower bound is included and the upper bound is excluded unless marked closed",
            "frontiers": all_frontiers}
    immutable(args.output / "full-frontier.json.gz", full)
    public = {"schema": "score-frontier-r153-results-v1", "status": "complete", "date": protocol["date"],
              "protocol_sha256": PROTOCOL_SHA, "authentication": authentication,
              "source_sha256": {str(Path(__file__).relative_to(ROOT)): digest(__file__)},
              "native_source": native_receipt, "execution": {**protocol["execution"],
                  "primary_dense_arrays_authenticated": 60, "mapped_rows_exactly_verified": mapped_count,
                  "exact_fixed025_full_snapshots": 60, "direct_prefix_boundary_checks": prefix_checks,
                  "invalid_top300_records_preserved": invalid_count,
                  "python": platform.python_version(), "numpy": np.__version__},
              "full_frontier": {"file": "full-frontier.json.gz", "sha256": digest(args.output / "full-frontier.json.gz")},
              "results": summary, "predeclared_other29_obstruction_verified": True,
              "prefix_argument": protocol["prefix_proof"],
              "limits": {**protocol["interpretation"],
                  "invalid_interleaving": protocol["policy_family"]["tie_order"],
                  "cutoff_rounding": "Intervals apply to the effective FP32 cutoff. Convert a user decimal to FP32 before interpreting a boundary; no within-score-tie operating point exists.",
                  "pool": "Only the authenticated original native top300 candidates are eligible; the full decoder supplies their numeric rows without expanding the policy family.",
                  "corners": protocol["outputs"]["corners"]}}
    immutable(args.private, {"schema": "score-frontier-r153-private-ledger-v1", "public": public, "per_image": rows})
    immutable(args.output / "results.json", public)
    print("R153 aggregate frontier and private ledger complete; no cutoff selected or deployed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--return-dir", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--native-nms-source", type=Path, required=True,
                        help="Unimported ultralytics 8.4.182 utils/nms.py with the recorded runtime SHA")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    args = parser.parse_args()
    need(not args.private.resolve().is_relative_to(ROOT.resolve()), "Private identity ledger must stay outside the repository")
    run(args)


if __name__ == "__main__":
    main()

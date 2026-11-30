#!/usr/bin/env python3
"""Two bounded R94 diagnostics from committed evidence; no model execution."""
from __future__ import annotations

from collections import Counter
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_head_fusion_r93 import (  # noqa: E402
    ONE, MANY, associate, box, evaluate, key, need, parse_pose_labels,
    recipes, rid, total_add, _box_iou,
)

PROTOCOL_SHA = "1432e8b5af2f58ca30a8dc3957073f3987da267aadff015307f6db1ec3739ca7"
OLD_MEAN = "paired_box_average050"
CANDIDATE = "corner_corroborated_box_average050"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def save(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    Path(path).write_bytes(gzip.compress(raw, mtime=0) if str(path).endswith(".gz") else raw)


def corroborated_pairs(one, many):
    edges = []
    for i, o in enumerate(one):
        for j, m in enumerate(many):
            overlap = float(_box_iou(box(o), box(m)))
            if overlap <= .50:
                continue
            slots, distances = [], []
            for slot, (a, b) in enumerate(zip(o["prediction"]["keypoints"], m["prediction"]["keypoints"])):
                if a[2] >= .50 and b[2] >= .50:
                    need(all(math.isfinite(v) for v in (*a, *b)), "Nonfinite accepted corner")
                    slots.append(slot)
                    distances.append(math.hypot(a[0] - b[0], a[1] - b[1]))
            reason = ("no_jointly_accepted_corner" if not slots else
                      "corner_disagreement" if max(distances) > 5. else "eligible")
            edges.append({"one2one_index": i, "one2many_index": j,
                          "one2one_anchor": o["anchor"], "one2many_anchor": m["anchor"],
                          "pair_iou": overlap, "joint_corner_slots": slots,
                          "joint_corner_distances_px": distances,
                          "maximum_joint_corner_distance_px": max(distances) if distances else None,
                          "status": reason})
    eligible = [row for row in edges if row["status"] == "eligible"]
    eligible.sort(key=lambda e: (-len(e["joint_corner_slots"]),
                                e["maximum_joint_corner_distance_px"], -e["pair_iou"],
                                e["one2one_anchor"], e["one2many_anchor"]))
    used_o, used_m, chosen = set(), set(), []
    for row in eligible:
        i, j = row["one2one_index"], row["one2many_index"]
        if i in used_o or j in used_m:
            row["status"] = "partner_consumed"
            continue
        used_o.add(i)
        used_m.add(j)
        row["status"] = "selected"
        chosen.append(row)
    states = []
    for i, row in enumerate(one):
        options = [e for e in edges if e["one2one_index"] == i]
        if i in used_o:
            state = "selected_pair"
        elif not options:
            state = "no_box_partner"
        elif all(e["status"] == "no_jointly_accepted_corner" for e in options):
            state = "no_jointly_accepted_corner"
        elif any(e["status"] == "partner_consumed" for e in options):
            state = "partner_consumed"
        else:
            state = "corner_disagreement"
        states.append({"row": key(row), "status": state})
    return chosen, edges, states


def average(one, many, pairs):
    result = copy.deepcopy(one)
    for pair in pairs:
        i, j = pair["one2one_index"], pair["one2many_index"]
        result[i]["prediction"]["bbox_xyxy"] = [(a + b) / 2. for a, b in zip(box(one[i]), box(many[j]))]
        result[i]["source_rows"].append(key(many[j]))
        result[i]["box_averaged"] = True
    need(len(result) == len(one), "Prediction count changed")
    for new, old in zip(result, one):
        need(key(new) == key(old), "One-to-one identity or order changed")
        for field in ("confidence", "keypoints", "class_id"):
            need(new["prediction"][field] == old["prediction"][field], f"Changed {field}")
    return result


def scalar_audit(protocol, training):
    rows = []
    max_error = 0.
    step = protocol["background_scalar_diagnostic"]["finite_difference_step"]
    for p in protocol["background_scalar_diagnostic"]["p_values"]:
        z = math.log(p / (1. - p))
        bce = -math.log1p(-p)
        g2 = p ** 2 * (p + 2. * (1. - p) * bce)
        g1 = p * (p + (1. - p) * bce)
        values = {"bce": (bce, p), "qfl_background_gamma2": (p*p*bce, g2),
                  "background_half_bce_qfl": ((1. + p*p)*bce/2., (p + g2)/2.),
                  "background_gamma1": (p*bce, g1)}
        checks = {}
        for name, (loss, gradient) in values.items():
            def at(value):
                probability = 1. / (1. + math.exp(-value))
                base = math.log1p(math.exp(value))
                return {"bce": base, "qfl_background_gamma2": probability**2*base,
                        "background_half_bce_qfl": (1. + probability**2)*base/2.,
                        "background_gamma1": probability*base}[name]
            numerical = (at(z + step) - at(z - step)) / (2.*step)
            error = abs(numerical - gradient)
            max_error = max(max_error, error)
            checks[name] = {"loss": loss, "logit_derivative": gradient,
                            "finite_difference_logit_derivative": numerical, "absolute_error": error}
        rows.append({"p": p, "values": checks})
    need(max_error < protocol["background_scalar_diagnostic"]["finite_difference_absolute_tolerance"],
         "Scalar derivative check failed")
    foreground = []
    fixture = protocol["background_scalar_diagnostic"]["foreground_preservation_cases"]
    for p in fixture["p"]:
        for q in fixture["q"]:
            bce = -q*math.log(p) - (1. - q)*math.log1p(-p)
            unchanged = (p-q)**2*bce
            def candidate(is_foreground):
                return unchanged if is_foreground else p*(-math.log1p(-p))
            need(candidate(True) == unchanged, "Foreground loss changed")
            foreground.append({"p": p, "q": q, "native_foreground": True,
                               "qfl_loss": unchanged, "candidate_loss": candidate(True)})
    budgets = {}
    for name, graph in training["graphs"].items():
        direct = graph["direct_logits"]["one2one"]
        by = direct["direct_logit_budgets"]
        total = by["background"]["mixture_downward_logit_sum"]
        low = sum(by[k]["mixture_downward_logit_sum"] for k in
                  ("background_score_0_0.001", "background_score_0.001_0.01", "background_score_0.01_0.1"))
        empty = by["background_empty_image"]["mixture_downward_logit_sum"]
        need(abs(low/total - direct["score_below_0_1_share_of_background_mixture_downward_sum"]) < 1e-12,
             "Saved low-score share does not recompute")
        need(abs(empty/total - direct["empty_image_share_of_background_mixture_downward_sum"]) < 1e-12,
             "Saved empty-image share does not recompute")
        budgets[name] = {"low_score_below_0_1_share": low/total, "empty_image_share": empty/total,
                         "background_downward_derivative_multiplier": direct["background_downward_derivative_multiplier"]}
    return {"scope": "Unnormalized scalar math and recomputation of already saved R93 aggregate budgets; no new native gradients.",
            "rows": rows, "maximum_finite_difference_absolute_error": max_error,
            "foreground_preservation_fixtures": foreground,
            "foreground_q_zero_fixture_preserved": all(r["qfl_loss"] == r["candidate_loss"] for r in foreground if r["q"] == 0.),
            "saved_r93_one2one_budgets": budgets}


def main():
    need(sha(HERE / "preregistration.json") == PROTOCOL_SHA, "Frozen protocol changed")
    protocol = read(HERE / "preregistration.json")
    for path, expected in protocol["input_sha256"].items():
        need(sha(ROOT / path) == expected, f"Input changed: {path}")
    old = read(ROOT / "docs/thesis/evidence/head-fusion-r93/cases.json.gz")
    r92 = read(ROOT / "docs/thesis/evidence/one2one-r92/cases.json.gz")
    training = read(ROOT / "docs/thesis/evidence/training-batch-r93/audit.json")
    variants = (ONE, OLD_MEAN, CANDIDATE)
    refs = protocol["reference_directories"]
    totals = {ref: {v: Counter() for v in variants} for ref in refs}
    evaluations = {ref: {v: {"images": {}, "matched": [], "missed": []} for v in variants} for ref in refs}
    strata = {ref: {str(k): Counter() for k in (0, 1, 2)} for ref in refs}
    operations, edge_counts, row_counts = [], Counter(), Counter()
    control_checks = 0
    for operation in old["operations"]:
        image = operation["image"]
        one, many = operation["variants"][ONE], operation["variants"][MANY]
        previous_pairs, _ = associate(one, many)
        need(previous_pairs == operation["pairs"], "Historical association does not replay exactly")
        previous_recipes, _ = recipes(one, many, previous_pairs)
        need(previous_recipes[OLD_MEAN] == operation["variants"][OLD_MEAN], "Historical averaging changed")
        pairs, edges, states = corroborated_pairs(one, many)
        candidate = average(one, many, pairs)
        choices = {ONE: one, OLD_MEAN: operation["variants"][OLD_MEAN], CANDIDATE: candidate}
        edge_counts.update(e["status"] for e in edges)
        row_counts.update(r["status"] for r in states)
        operations.append({"image": image, "pairs": pairs, "edges": edges, "one2one_row_states": states})
        for ref, directory in refs.items():
            gold = parse_pose_labels((ROOT / directory / f"{image}.txt").read_text(), 1280, 720, image)
            for variant, rows in choices.items():
                ev = evaluate(image, gold, rows)
                if variant in (ONE, OLD_MEAN):
                    need(ev == old["evaluations"][ref][variant]["images"][image], "Control evaluation changed")
                    control_checks += 1
                total_add(totals[ref][variant], ev)
                target = evaluations[ref][variant]
                target["images"][image] = ev
                target["matched"].extend(ev["matched"])
                target["missed"].extend(ev["missed"])
            baseline = evaluations[ref][ONE]["images"][image]
            by_row = {v["row"]: reference for reference, v in baseline["matches"].items()}
            for state in states:
                reference = by_row.get(state["row"])
                if reference:
                    index = int(reference.rsplit("R", 1)[1]) - 1
                    known = sum(k[2] == 2 for k in gold[index]["keypoints"])
                    strata[ref][str(known)][state["status"]] += 1
    changes, protections = {}, {}
    for ref in refs:
        base = set(evaluations[ref][ONE]["matched"])
        changes[ref], protections[ref] = {}, {}
        lost_by_old_mean = base - set(evaluations[ref][OLD_MEAN]["matched"])
        useful = [r["evaluation_reference"] for r in r92[ref]["matched_background"]]
        recoveries = [r["reference"] for r in r92[ref]["original_recoveries"]]
        for variant in variants:
            matched = set(evaluations[ref][variant]["matched"])
            changes[ref][variant] = {"gained_fronts": sorted(matched-base), "lost_fronts": sorted(base-matched)}
            protections[ref][variant] = {
                "useful_native_background": [{"reference": r, "matched": r in matched} for r in useful],
                "original_six_recoveries": [{"reference": r, "matched": r in matched} for r in recoveries],
                "fronts_lost_by_historical_mean": [{"reference": r, "matched": r in matched} for r in sorted(lost_by_old_mean)],
            }
    need(control_checks == 80, "Unexpected number of control evaluations")
    scalar = scalar_audit(protocol, training)
    summary = {"schema": "r94-next-hypotheses-audit-v1", "preregistration_sha256": PROTOCOL_SHA,
               "audit_script_sha256": sha(__file__), "bound_input_files_verified": len(protocol["input_sha256"]),
               "new_model_forwards": 0, "new_parameter_backward_calls": 0, "new_optimizer_updates": 0,
               "original_raw_return_archive_revalidated": False,
               "exact_control_image_evaluations": control_checks, "images": len(operations),
               "edge_status_counts": edge_counts, "one2one_row_status_counts": row_counts,
               "baseline_matched_fronts_by_known_corner_count_and_pair_status": strata,
               "totals": totals, "changes": changes, "protections": protections,
               "scalar_maximum_finite_difference_absolute_error": scalar["maximum_finite_difference_absolute_error"],
               "scope": protocol["scope"], "stop_rule": protocol["stop_rule"]}
    save(HERE / "scalar-background.json", scalar)
    save(HERE / "cases.json.gz", {"operations": operations, "evaluations": evaluations})
    save(HERE / "summary.json", summary)
    print(json.dumps({"totals": totals, "edge_status_counts": edge_counts,
                      "one2one_row_status_counts": row_counts,
                      "strata": strata, "changes": changes,
                      "exact_control_image_evaluations": control_checks,
                      "maximum_scalar_error": scalar["maximum_finite_difference_absolute_error"]}, indent=2))


if __name__ == "__main__":
    main()

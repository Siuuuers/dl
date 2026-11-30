#!/usr/bin/env python3
"""Replay three preregistered head-fusion recipes from verified PR165 caches.

No model calls, optimizer updates, threshold search or reference-conditioned
runtime decisions. Geometry-only pairing is an explicit adaptation, not WBF.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

from analyze_qfl_cache_r91 import verify_return, nms_indices
from analyze_qfl_assignment_r90 import prediction
from analyze_one2one_cases_r92 import iou_matrix, maximum_cardinality
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from run_corner_average_r58 import score_image_counting_clipped

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/thesis/evidence/head-fusion-r93"
PREREG_SHA = "e2b402d16be18527348368401562f5cc530862fde8d8674c0aed67a1c4074c42"
OLD = ROOT / "docs/thesis/evidence/qfl-assignment-r91"
OLD_CASE_SHA = "cea5f3953614166d8f8cc7018c369624f7d8dec887af8d38b38edcc6a6a1c02b"
OLD_SELECTION_SHA = "71f55c89e63a3ede146f5c38c0e09d0eb896c5d6268b1cd628ad19c2c0bb742c"
ONE = "one2one_postclip_050"
MANY = "one2many_existing_050"
RECIPES = ("score_union_nms050", "one2one_priority_union050", "paired_box_average050")
METRICS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp",
           "visible_endpoints", "returned_endpoints")


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def save(path, value):
    raw = encoded(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def rid(image, index):
    return f"{image}/R{index + 1:03d}"


def key(row):
    return f"{row['head']}/{row['anchor']}"


def order(row):
    return (-row["prediction"]["confidence"], 0 if row["head"] == "one2one" else 1, row["anchor"])


def box(row):
    return row["prediction"]["bbox_xyxy"]


def make_row(matrix, head, anchor):
    return {"head": head, "anchor": int(anchor), "source_rows": [f"{head}/{anchor}"],
            "box_averaged": False, "prediction": prediction(matrix, anchor)}


def suppress(rows, initial=()):
    kept = list(initial)
    rejected = []
    for row in rows:
        suppressor = next((other for other in kept if _box_iou(box(row), box(other)) > .50), None)
        if suppressor is None:
            kept.append(row)
        else:
            rejected.append({"row": key(row), "suppressor": key(suppressor),
                             "pair_iou": _box_iou(box(row), box(suppressor))})
    return kept, rejected


def associate(one, many):
    pairs = [(float(_box_iou(box(o), box(m))), i, j)
             for i, o in enumerate(one) for j, m in enumerate(many)]
    eligible = [(v, i, j) for v, i, j in pairs if v > .50]
    eligible.sort(key=lambda x: (-x[0], one[x[1]]["anchor"], many[x[2]]["anchor"]))
    used_o, used_m, chosen = set(), set(), []
    for value, i, j in eligible:
        if i in used_o or j in used_m:
            continue
        used_o.add(i)
        used_m.add(j)
        chosen.append({"one2one_index": i, "one2many_index": j, "pair_iou": value,
                       "one2one_anchor": one[i]["anchor"], "one2many_anchor": many[j]["anchor"]})
    degree_o, degree_m = Counter(i for _, i, _ in eligible), Counter(j for _, _, j in eligible)
    audit = {"eligible_cross_head_pairs": len(eligible), "associated_pairs": len(chosen),
             "one2one_rows": len(one), "one2many_rows": len(many),
             "unpaired_one2one_rows": len(one) - len(chosen),
             "unpaired_one2many_rows": len(many) - len(chosen),
             "one2one_rows_with_multiple_partners": sum(v > 1 for v in degree_o.values()),
             "one2many_rows_with_multiple_partners": sum(v > 1 for v in degree_m.values()),
             "pairs_skipped_due_to_consumed_partner": len(eligible) - len(chosen),
             "equal_eligible_iou_pairs": len(eligible) - len(set(v for v, _, _ in eligible))}
    return chosen, audit


def recipes(one, many, pairs):
    union, union_removed = suppress(sorted([*one, *many], key=order))
    priority, priority_removed = suppress(sorted(many, key=order), initial=one)
    averaged = copy.deepcopy(one)
    for pair in pairs:
        i, j = pair["one2one_index"], pair["one2many_index"]
        averaged[i]["prediction"]["bbox_xyxy"] = ((np.array(box(one[i]), np.float64)
                                                   + np.array(box(many[j]), np.float64)) / 2).tolist()
        averaged[i]["source_rows"].append(key(many[j]))
        averaged[i]["box_averaged"] = True
    need([key(r) for r in priority[:len(one)]] == [key(r) for r in one], "Priority rule removed a primary row")
    need(all(a["prediction"] == b["prediction"] for a, b in zip(priority[:len(one)], one)), "Primary row changed")
    need(len(averaged) == len(one), "Geometry fusion changed output count")
    for a, b in zip(averaged, one):
        need(a["prediction"]["confidence"] == b["prediction"]["confidence"]
             and a["prediction"]["keypoints"] == b["prediction"]["keypoints"],
             "Geometry-only fusion changed confidence or keypoints")
    return {"score_union_nms050": union, "one2one_priority_union050": priority,
            "paired_box_average050": averaged}, {"score_union_nms050": union_removed,
                                                 "one2one_priority_union050": priority_removed}


def independent_selection_check(one, many, pairs, choices):
    """Check scalar greedy operations with a separate vectorized overlap table."""
    rows = [*one, *many]
    boxes = [box(r) for r in rows]
    overlaps = iou_matrix(boxes, boxes)
    scalar = np.array([[_box_iou(a, b) for b in boxes] for a in boxes], dtype=float).reshape(len(rows), len(rows))
    error = float(np.max(np.abs(scalar - overlaps))) if len(rows) else 0.
    need(error < 1e-12, "Vectorized/scalar IoU differs")
    scores = np.array([r["prediction"]["confidence"] for r in rows])
    anchors = np.array([r["anchor"] for r in rows])
    heads = np.array([0] * len(one) + [1] * len(many))
    ordering = np.lexsort((anchors, heads, -scores))

    def vector_keep(indexes):
        blocked = np.zeros(len(rows), dtype=bool)
        selected = []
        for i in indexes:
            if not blocked[i]:
                selected.append(int(i))
                blocked |= overlaps[i] > .5
        return selected

    index_orders = {
        "score_union_nms050": ordering,
        "one2one_priority_union050": np.r_[np.arange(len(one)),
            len(one) + np.lexsort((anchors[len(one):], -scores[len(one):]))],
    }
    for variant, indexes in index_orders.items():
        selected = vector_keep(indexes)
        need([key(rows[i]) for i in selected] == [key(r) for r in choices[variant]],
             "Independent union selection differs: " + variant)
    cross = overlaps[:len(one), len(one):]
    oi, mi = np.where(cross > .5)
    ranked = np.lexsort((anchors[len(one):][mi], anchors[:len(one)][oi], -cross[oi, mi]))
    available_o, available_m, got = np.ones(len(one), bool), np.ones(len(many), bool), []
    for n in ranked:
        i, j = int(oi[n]), int(mi[n])
        if available_o[i] and available_m[j]:
            got.append((i, j))
            available_o[i] = available_m[j] = False
    need(got == [(p["one2one_index"], p["one2many_index"]) for p in pairs], "Independent association differs")
    for i, j in got:
        expected = np.mean(np.array([box(one[i]), box(many[j])], dtype=np.float64), axis=0)
        need(np.array_equal(expected, choices["paired_box_average050"][i]["prediction"]["bbox_xyxy"]),
             "Independent equal-coordinate average differs")
    return {"vectorized_selection_matches": True, "pairing_and_means_match": True,
            "maximum_iou_absolute_difference": error}


def evaluate(image, gold, rows):
    scores = score_image_counting_clipped(gold, [r["prediction"] for r in rows], 1280, 720, .5, .5)
    matches = {rid(image, m["gold_index"]): {"prediction_index": m["prediction_index"],
               "row": key(rows[m["prediction_index"]]), "source_rows": rows[m["prediction_index"]]["source_rows"],
               "box_averaged": rows[m["prediction_index"]]["box_averaged"], "iou": m["iou"]}
               for m in scores["matches"]}
    overlaps = iou_matrix([box(r) for r in rows], [r["bbox_xyxy"] for r in gold])
    bound = maximum_cardinality(overlaps, list(range(len(rows))))
    categories = {}
    for label, indexes in (("matched", [m["prediction_index"] for m in scores["matches"]]),
                           ("duplicate", scores["duplicate_prediction_indices"]),
                           ("other_extra", scores["other_fp_prediction_indices"])):
        categories.update({key(rows[i]): label for i in indexes})
    return {"score": scores, "matches": matches, "matched": sorted(matches),
            "missed": [rid(image, i) for i in scores["unmatched_gold_indices"]],
            "maximum_matching": bound, "row_categories": categories}


def total_add(total, result):
    for name in METRICS:
        total[name] += result["score"][name]
    total["known5"] += sum(e <= 5 for e in result["score"]["endpoint_errors_px"])
    total["known10"] += sum(e <= 10 for e in result["score"]["endpoint_errors_px"])
    total["maximum_matching"] += result["maximum_matching"]["matches"]


def association_diagnostics(image, ref, pairs, one, many, cache, evaluations, gold):
    rows = []
    base_o, base_m = evaluations[ONE], evaluations[MANY]
    owners = {name: {v["row"]: target for target, v in ev["matches"].items()}
              for name, ev in ((ONE, base_o), (MANY, base_m))}
    for p in pairs:
        o, m = one[p["one2one_index"]], many[p["one2many_index"]]
        row = dict(p)
        row["image"] = image
        for short, source, variant in (("one2one", o, ONE), ("one2many", m, MANY)):
            a = source["anchor"]
            prefix = f"{image}/{short}/{ref}/"
            fg = bool(cache[prefix + "foreground"][a])
            row[short + "_native_foreground"] = fg
            row[short + "_native_owner"] = rid(image, int(cache[prefix + "owner"][a])) if fg else None
            row[short + "_evaluation_owner"] = owners[variant].get(key(source))
            row[short + "_evaluation_category"] = evaluations[variant]["row_categories"][key(source)]
        row["both_native_foreground"] = row["one2one_native_foreground"] and row["one2many_native_foreground"]
        row["native_owner_disagreement"] = (row["one2one_native_owner"] != row["one2many_native_owner"]) \
            if row["both_native_foreground"] else None
        row["both_evaluation_matched"] = row["one2one_evaluation_owner"] is not None and row["one2many_evaluation_owner"] is not None
        row["evaluation_owner_disagreement"] = (row["one2one_evaluation_owner"] != row["one2many_evaluation_owner"]) \
            if row["both_evaluation_matched"] else None
        rows.append(row)
    return rows


def analyze(return_dir, output):
    prereg = EVIDENCE / "preregistration.json"
    need(sha(prereg) == PREREG_SHA, "Preregistered recipe changed")
    protocol = read(prereg)
    need(tuple(r["id"] for r in protocol["recipes"]) == RECIPES, "Recipe order changed")
    work = return_dir / "extracted"
    integrity = verify_return(return_dir, work)
    need(sha(OLD / "head-cases.json.gz") == OLD_CASE_SHA
         and sha(OLD / "head-selection.json.gz") == OLD_SELECTION_SHA, "Historical output evidence differs")
    archived = read(OLD / "head-cases.json.gz")
    selections = {(r["checkpoint"], r["image"], r["variant"]): r["anchors"]
                  for r in read(OLD / "head-selection.json.gz")["selected"]}
    plan = read(work / "plan.json")
    images = [r["id"] for r in plan["entries"]]
    need(len(images) == 20, "Expected twenty development photographs")
    specs = read(work / "raw-files.json")
    raw_path = work / specs["qfl"]["filename"]
    need(sha(raw_path) == specs["qfl"]["sha256"], "QFL raw cache changed")
    previous = read(ROOT / "docs/thesis/evidence/one2one-r92/cases.json.gz")
    refs = {ref: {image: parse_pose_labels((work / "dataset/labels" / ref / f"{image}.txt").read_text(),
                                           1280, 720, image) for image in images} for ref in ("r50", "r73")}
    totals = {(ref, variant): Counter() for ref in refs for variant in (ONE, MANY, *RECIPES)}
    cases = {ref: {variant: {"images": {}, "matched": [], "missed": []}
                   for variant in (ONE, MANY, *RECIPES)} for ref in refs}
    association_rows = {ref: [] for ref in refs}
    association_totals = Counter()
    image_operations = []
    grid_checks = []
    independent_checks = []
    score_checks = 0
    union_bounds = {ref: [] for ref in refs}
    with np.load(raw_path, allow_pickle=False) as cache:
        for image in images:
            prefix_o, prefix_m = f"{image}/one2one/", f"{image}/one2many/"
            matrices = {h: cache[f"{image}/{h}/original_predictions"] for h in ("one2one", "one2many")}
            need(np.array_equal(cache[prefix_o + "anchor_centers"], cache[prefix_m + "anchor_centers"])
                 and np.array_equal(cache[prefix_o + "strides"], cache[prefix_m + "strides"]), "Head grids differ")
            one = [make_row(matrices["one2one"], "one2one", a) for a in selections["qfl", image, ONE]]
            many = [make_row(matrices["one2many"], "one2many", a) for a in selections["qfl", image, MANY]]
            need(all(r["prediction"]["confidence"] > .25 for r in [*one, *many]), "Input below declared cutoff")
            for pool in (one, many):
                need(nms_indices([r["prediction"] for r in pool], .5) == list(range(len(pool))), "Input is not already filtered")
            pairs, assoc = associate(one, many)
            association_totals.update(assoc)
            choices, removed = recipes(one, many, pairs)
            independent_checks.append({"image": image, **independent_selection_check(one, many, pairs, choices)})
            choices = {ONE: one, MANY: many, **choices}
            cross_scores = [r["prediction"]["confidence"] for r in [*one, *many]]
            operations = {"image": image, "association": assoc, "pairs": pairs,
                          "cross_head_equal_scores": len(cross_scores) - len(set(cross_scores)),
                          "removed": removed, "variants": {k: v for k, v in choices.items()}}
            image_operations.append(operations)
            for ref, by_image in refs.items():
                gold = by_image[image]
                evaluated = {variant: evaluate(image, gold, rows) for variant, rows in choices.items()}
                for variant in (ONE, MANY):
                    old = archived[f"qfl/{variant}/{ref}"]["images"][image]
                    need(evaluated[variant]["score"] == old["score"], "Baseline score replay differs")
                    need([r["anchor"] for r in choices[variant]] == old["anchors"], "Baseline identities differ")
                    score_checks += 1
                for variant, ev in evaluated.items():
                    total_add(totals[ref, variant], ev)
                    target = cases[ref][variant]
                    target["images"][image] = ev
                    target["matched"].extend(ev["matched"])
                    target["missed"].extend(ev["missed"])
                association_rows[ref].extend(association_diagnostics(image, ref, pairs, one, many, cache, evaluated, gold))
                union = [*one, *many]
                ov = iou_matrix([box(r) for r in union], [r["bbox_xyxy"] for r in gold])
                bound = maximum_cardinality(ov, list(range(len(union))))
                union_bounds[ref].append({"image": image, **bound})
                fg_o = cache[prefix_o + ref + "/foreground"]
                fg_m = cache[prefix_m + ref + "/foreground"]
                both = fg_o & fg_m
                grid_checks.append({"image": image, "reference": ref, "anchors": len(fg_o),
                    "identical_grid_centers_and_strides": True,
                    "both_heads_foreground_same_anchor": int(both.sum()),
                    "different_native_owners_at_same_foreground_anchor": int((cache[prefix_o + ref + "/owner"][both]
                                                                             != cache[prefix_m + ref + "/owner"][both]).sum()),
                    "selected_anchor_intersection": len(set(r["anchor"] for r in one) & set(r["anchor"] for r in many))})
    output_rows = []
    complementarity, changes, protections, association_summary = {}, {}, {}, {}
    geometry_overlap_pairs = []
    for op in image_operations:
        rows = op["variants"]["paired_box_average050"]
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                value = _box_iou(box(a), box(b))
                if value > .5:
                    geometry_overlap_pairs.append({"image": op["image"], "left": key(a), "right": key(b), "iou": value})
    for ref in refs:
        oset, mset = set(cases[ref][ONE]["matched"]), set(cases[ref][MANY]["matched"])
        complementarity[ref] = {"common_matches": len(oset & mset), "union_of_matched_fronts": len(oset | mset),
            "one2one_only": sorted(oset - mset), "one2many_only": sorted(mset - oset),
            "both_miss": sorted(set(cases[ref][ONE]["missed"]) & set(cases[ref][MANY]["missed"])),
            "union_pool_maximum_matches": sum(r["matches"] for r in union_bounds[ref]),
            "interpretation": "Reference-conditioned complementarity and maximum matching are diagnostic bounds, not runtime recipes or measured fusion accuracy."}
        six = sorted(x["reference"] for x in previous[ref]["original_recoveries"])
        bg = previous[ref]["matched_background"]
        changes[ref], protections[ref] = {}, {}
        for variant in (ONE, MANY, *RECIPES):
            matched = set(cases[ref][variant]["matched"])
            row = {"reference": ref, "variant": variant, **totals[ref, variant]}
            output_rows.append(row)
            gains, losses = sorted(matched - oset), sorted(oset - matched)
            rematched = []
            retained, unchanged = 0, 0
            for op in image_operations:
                image = op["image"]
                baseline_rows = {key(r): r for r in op["variants"][ONE]}
                candidate_rows = {key(r): r for r in op["variants"][variant]}
                retained += len(baseline_rows.keys() & candidate_rows.keys())
                unchanged += sum(candidate_rows[k]["prediction"] == r["prediction"] for k, r in baseline_rows.items() if k in candidate_rows)
                before = cases[ref][ONE]["images"][image]["matches"]
                after = cases[ref][variant]["images"][image]["matches"]
                for target in sorted(before.keys() & after.keys()):
                    if before[target]["row"] != after[target]["row"]:
                        rematched.append({"reference": target, "before": before[target], "after": after[target]})
            changes[ref][variant] = {"gained": gains, "lost": losses, "rematched_fronts": rematched,
                "baseline_one2one_rows_retained": retained, "baseline_one2one_rows_exactly_unchanged": unchanged,
                "fresh_matched_fronts_retained": len(matched & oset)}
            source_categories = Counter()
            for op in image_operations:
                for candidate in op["variants"][variant]:
                    category = cases[ref][variant]["images"][op["image"]]["row_categories"][key(candidate)]
                    source_categories[candidate["head"] + "/" + category] += 1
            changes[ref][variant]["source_category_counts"] = dict(source_categories)
            protections[ref][variant] = {"original_six_recoveries": [{"reference": t, "matched": t in matched} for t in six],
                "useful_background": [{"reference": x["evaluation_reference"], "baseline_anchor": x["anchor"],
                    "mixture_direct_effect": x["mixture_direct_effect"], "matched": x["evaluation_reference"] in matched,
                    "candidate_match": cases[ref][variant]["images"][x["image"]]["matches"].get(x["evaluation_reference"])} for x in bg]}
        rows = association_rows[ref]
        association_summary[ref] = {"associated_pairs": len(rows),
            "both_native_foreground": sum(r["both_native_foreground"] for r in rows),
            "different_native_owners": sum(r["native_owner_disagreement"] is True for r in rows),
            "both_evaluation_matched": sum(r["both_evaluation_matched"] for r in rows),
            "different_evaluation_owners": sum(r["evaluation_owner_disagreement"] is True for r in rows),
            "evaluation_category_pairs": dict(Counter(r["one2one_evaluation_category"] + "/" + r["one2many_evaluation_category"] for r in rows))}
    failure_examples = {ref: [] for ref in refs}
    by_image_operations = {op["image"]: op for op in image_operations}
    for ref in refs:
        for target in changes[ref]["paired_box_average050"]["lost"]:
            image, label = target.split("/")
            gold = refs[ref][image][int(label[1:]) - 1]
            op = by_image_operations[image]
            old_match = cases[ref][ONE]["images"][image]["matches"][target]
            source = next(r for r in op["variants"][ONE] if key(r) == old_match["row"])
            fused = next(r for r in op["variants"]["paired_box_average050"] if key(r) == old_match["row"])
            peer = next(r for r in op["variants"][MANY] if key(r) in fused["source_rows"])
            failure_examples[ref].append({"type": "averaged_box_loses_eligibility", "reference": target,
                "gold_box": gold["bbox_xyxy"], "one2one": source, "one2many": peer, "fused": fused,
                "one2one_reference_iou": _box_iou(box(source), gold["bbox_xyxy"]),
                "one2many_reference_iou": _box_iou(box(peer), gold["bbox_xyxy"]),
                "averaged_reference_iou": _box_iou(box(fused), gold["bbox_xyxy"]),
                "source_pair_iou": _box_iou(box(source), box(peer))})
        priorities = [("score_union_nms050", ONE, changes[ref]["score_union_nms050"]["lost"]),
                      ("one2one_priority_union050", MANY,
                       sorted(set(complementarity[ref]["one2many_only"])
                              - set(changes[ref]["one2one_priority_union050"]["gained"])))]
        for variant, source_variant, targets in priorities:
            for target in targets:
                image, label = target.split("/")
                gold = refs[ref][image][int(label[1:]) - 1]
                op = by_image_operations[image]
                old_match = cases[ref][source_variant]["images"][image]["matches"][target]
                removal = next(r for r in op["removed"][variant] if r["row"] == old_match["row"])
                all_sources = [*op["variants"][ONE], *op["variants"][MANY]]
                rejected = next(r for r in all_sources if key(r) == removal["row"])
                suppressor = next(r for r in all_sources if key(r) == removal["suppressor"])
                failure_examples[ref].append({"type": "eligible_front_blocked_by_fusion_suppression",
                    "variant": variant, "reference": target, "gold_box": gold["bbox_xyxy"],
                    "rejected": rejected, "suppressor": suppressor, "pair_iou": removal["pair_iou"],
                    "rejected_reference_iou": _box_iou(box(rejected), gold["bbox_xyxy"]),
                    "suppressor_reference_iou": _box_iou(box(suppressor), gold["bbox_xyxy"])})
    summary = {"schema": "head-fusion-r93-summary-v1", "status": "completed",
        "scope": "Three preregistered reference-free fusion recipes from saved current-checkpoint original-view heads. No new model inference or training.",
        "preregistration_sha256": PREREG_SHA, "integrity": integrity,
        "script_sha256": sha(Path(__file__)), "baseline_image_scores_exactly_replayed": score_checks,
        "candidate_image_scores_computed": 20 * 2 * len(RECIPES), "new_model_forwards": 0, "new_optimizer_updates": 0,
        "independent_replay": {"images": len(independent_checks),
            "all_vectorized_selections_pairings_and_means_match": all(r["vectorized_selection_matches"] and r["pairing_and_means_match"] for r in independent_checks),
            "maximum_iou_absolute_difference": max(r["maximum_iou_absolute_difference"] for r in independent_checks),
            "every_official_match_count_equals_maximum": all(ev["score"]["tp"] == ev["maximum_matching"]["matches"]
                for by_variant in cases.values() for value in by_variant.values() for ev in value["images"].values())},
        "rows": output_rows, "complementarity": complementarity, "association": dict(association_totals),
        "association_diagnostics": association_summary, "changes": changes, "protections": protections,
        "failure_examples": failure_examples,
        "grid_audit": {"entries": len(grid_checks), "all_identical_grids": all(r["identical_grid_centers_and_strides"] for r in grid_checks),
            "same_anchor_foreground_in_both_heads": sum(r["both_heads_foreground_same_anchor"] for r in grid_checks),
            "same_anchor_different_foreground_owners": sum(r["different_native_owners_at_same_foreground_anchor"] for r in grid_checks),
            "selected_anchor_intersection_once_per_image": sum(r["selected_anchor_intersection"] for r in grid_checks if r["reference"] == "r73")},
        "geometry_average_postfusion_overlap_pairs_above050": geometry_overlap_pairs,
        "input_evidence_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (
            OLD / "head-cases.json.gz", OLD / "head-selection.json.gz", ROOT / "docs/thesis/evidence/one2one-r92/cases.json.gz")},
        "interpretation": "Head scores share a checkpoint and are not independent probabilities. The equal box average retains primary confidence and keypoints, and changes geometry only. Pair IoU is an association heuristic, not proof of cassette identity. Maximum matching is diagnostic only. Report individual front changes and useful-background protections, with corners secondary. No new default or independent-capture generalization claim."}
    detail = {"protocol": protocol, "source_integrity": integrity, "operations": image_operations,
              "evaluations": cases, "association_diagnostics": association_rows, "grid_checks": grid_checks,
              "independent_selection_checks": independent_checks,
              "union_pool_matching_bounds": union_bounds}
    output.mkdir(parents=True, exist_ok=True)
    save(output / "summary.json", summary)
    save(output / "cases.json.gz", detail)
    with (output / "matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    save(output / "inventory.json", {"schema": "head-fusion-r93-inventory-v1", "files": {
        name: {"bytes": (output / name).stat().st_size, "sha256": sha(output / name)}
        for name in ("summary.json", "cases.json.gz", "matrix.csv")}, "preregistration_sha256": PREREG_SHA,
        "script_sha256": sha(Path(__file__))})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    result = analyze(args.return_dir.resolve(), args.output.resolve())
    print(json.dumps({"status": result["status"], "rows": result["rows"],
                      "complementarity": result["complementarity"], "association": result["association"],
                      "association_diagnostics": result["association_diagnostics"],
                      "new_model_forwards": 0, "new_optimizer_updates": 0}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit the current QFL one-to-one residuals from verified PR165 predictions.

No model loads, inference, training, threshold search, or annotation changes.
The native assignment flags are reference-conditioned diagnostic information,
not a runtime background filter. All output categories are freshly matched.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from analyze_qfl_cache_r91 import verify_return
from analyze_qfl_assignment_r90 import prediction
from analyze_corner_suppression_r69 import corner_agreement, known_corners
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from run_corner_average_r58 import score_image_counting_clipped

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "docs/thesis/evidence/qfl-assignment-r91"
PRIOR_COMMIT = "cc02b675268354f5276d321c699fc5526b904c15"
PRIOR_HASHES = {
    "head-cases.json.gz": "cea5f3953614166d8f8cc7018c369624f7d8dec887af8d38b38edcc6a6a1c02b",
    "head-selection.json.gz": "71f55c89e63a3ede146f5c38c0e09d0eb896c5d6268b1cd628ad19c2c0bb742c",
    "head-matrix.csv": "945f0f1006b0fa1f0f59d8e9361a29882daa444e6f163304db48a8b9e4f8beb7",
}
FINAL = "one2one_postclip_050"
PRE = "one2one_top300"
COUNTS = ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if Path(path).suffix == ".gz" else data)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def iou_matrix(boxes, targets):
    """Float64 ordinary IoU, checked against the scalar official scorer below."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 4)
    start = np.maximum(boxes[:, None, :2], targets[None, :, :2])
    end = np.minimum(boxes[:, None, 2:], targets[None, :, 2:])
    inter = np.maximum(end - start, 0).prod(axis=2)
    areas = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    gt_areas = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(axis=1)
    union = areas[:, None] + gt_areas[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def maximum_cardinality(overlaps, anchors):
    """Bipartite augmenting paths; each prediction and reference used at most once."""
    owner = {}
    neighbors = {int(a): np.flatnonzero(overlaps[a] >= .50).tolist() for a in anchors}

    def augment(a, seen):
        for gi in neighbors[a]:
            if gi in seen:
                continue
            seen.add(gi)
            if gi not in owner or augment(owner[gi], seen):
                owner[gi] = a
                return True
        return False

    for a in anchors:
        augment(int(a), set())
    require(len(set(owner.values())) == len(owner), "Maximum matching reused a prediction")
    return {"matches": len(owner), "assignment": {str(g): a for g, a in sorted(owner.items())},
            "references_with_eligible_candidate": int((overlaps[anchors] >= .50).any(axis=0).sum()) if len(anchors) else 0,
            "multiply_eligible_candidates": sum(len(v) > 1 for v in neighbors.values())}


def suppress(matrix, anchors, threshold=.50):
    kept, removed = [], []
    for a in anchors:
        suppressor = next((b for b in kept if _box_iou(matrix[a, :4].tolist(), matrix[b, :4].tolist()) > threshold), None)
        if suppressor is None:
            kept.append(a)
        else:
            removed.append({"anchor": a, "suppressor": suppressor,
                            "pair_iou": _box_iou(matrix[a, :4].tolist(), matrix[suppressor, :4].tolist())})
    return kept, removed


def crossover():
    lo, hi = .5, .99
    for _ in range(90):
        p = (lo + hi) / 2
        if p * p - 2 * p * (1 - p) * np.log1p(-p) > 1:
            hi = p
        else:
            lo = p
    return (lo + hi) / 2


def scalar_terms(logit, q, foreground):
    p = float(np.exp(-np.logaddexp(0., -float(logit))))
    bce = float(np.logaddexp(0., float(logit)) - q * float(logit))
    residual = p - q
    gq = residual ** 3 + 2 * residual * p * (1 - p) * bce
    gm = gq if foreground else (gq + residual) / 2
    return {"p_float64": p, "qfl_logit_derivative_unscaled": gq,
            "mixture_logit_derivative_unscaled": gm,
            "mixture_direct_effect": "unchanged_foreground" if foreground else
                "stronger_downward" if gm > gq else "weaker_downward" if gm < gq else "equal",
            "qfl_score_direction": "up" if gq < 0 else "down" if gq > 0 else "zero"}


def rid(image, gi):
    return f"{image}/R{gi + 1:03d}"


def describe_anchor(a, image, ref, cache, gold, overlaps, observations, cfq):
    common = f"{image}/one2one/"
    prefix = common + ref + "/"
    matrix = cache[common + "original_predictions"]
    fg = bool(cache[prefix + "foreground"][a])
    owner = int(cache[prefix + "owner"][a])
    q = float(cache[prefix + "q"][a])
    result = {"anchor": int(a), "native_foreground": fg, "native_owner": rid(image, owner) if fg else None,
              "native_owner_index": owner if fg else None, "p": float(matrix[a, 4]), "q": q,
              "fixed_owner_box_quality_q": float(cfq[a]),
              "prediction": prediction(matrix, a),
              "stride": float(cache[common + "strides"][a]),
              "owner_components": None,
              **scalar_terms(float(cache[common + "logits"][a]), q, fg)}
    if gold:
        nearest = int(np.argmax(overlaps[a]))
        result["greatest_overlap"] = {"reference": rid(image, nearest), "reference_index": nearest,
            "ordinary_iou": float(overlaps[a, nearest]),
            "known_corners": sum(p[2] == 2 for p in gold[nearest]["keypoints"]),
            "known_corner_outcomes": known_corners(gold[nearest], result["prediction"])}
    else:
        result["greatest_overlap"] = None
    if fg:
        pair = np.flatnonzero((cache[prefix + "pair_gt"] == owner) & (cache[prefix + "pair_anchor"] == a))
        require(len(pair) == 1, "Assigned one-to-one anchor lacks exactly one quality pair")
        i = int(pair[0])
        result["owner_components"] = {
            "ordinary_iou_original": float(overlaps[a, owner]),
            "known_corners": sum(p[2] == 2 for p in gold[owner]["keypoints"]),
            "ciou_clamped_input": float(cache[prefix + "pair_ciou"][i]),
            "oks_known_only": float(cache[prefix + "pair_oks"][i]),
            "mixed_quality": float(cache[prefix + "pair_quality"][i]),
            "alignment": float(cache[prefix + "pair_alignment"][i]),
            "known_corner_outcomes": known_corners(gold[owner], result["prediction"]),
        }
    scale = observations[image, ref]["native_class_gain"] / observations[image, ref]["normalizer"]
    result["native_image_scale"] = scale
    result["qfl_logit_derivative_normalized"] = result["qfl_logit_derivative_unscaled"] * scale
    result["mixture_logit_derivative_normalized"] = result["mixture_logit_derivative_unscaled"] * scale
    return result


def category_counts(rows):
    c = Counter()
    for r in rows:
        c["outputs"] += 1
        c["foreground" if r["native_foreground"] else "background"] += 1
        c["q_above025"] += r["q"] > .25
        c[r["mixture_direct_effect"]] += 1
    return dict(c)


def analyze(return_dir):
    work = return_dir / "extracted"
    verified = verify_return(return_dir, work)
    for path, expected in PRIOR_HASHES.items():
        require(digest(PRIOR / path) == expected, "Prior published evidence changed: " + path)
    prior = read(PRIOR / "head-cases.json.gz")
    selections = {(x["checkpoint"], x["image"], x["variant"]): x["anchors"]
                  for x in read(PRIOR / "head-selection.json.gz")["selected"]}
    expected_rows = list(csv.DictReader(io.StringIO((PRIOR / "head-matrix.csv").read_text())))
    raw_specs = read(work / "raw-files.json")
    plan = read(work / "plan.json")
    images = [x["id"] for x in plan["entries"]]
    obs = {(x["image_id"], x["reference"]): x for x in read(work / "images.json")
           if x["checkpoint"] == "qfl" and x["branch"] == "one2one"}
    old_roles = read(work / "miss-recovery-roles.json.gz")
    six = sorted({x["reference_id"].split("/", 1)[1] for x in old_roles
                  if x["reference"] == "r50" and x["six_recovery_case"]})
    require(len(six) == 6, "Original six recovery identities changed")
    references = {ref: {image: parse_pose_labels((work / "dataset/labels" / ref / (image + ".txt")).read_text(),
                                                 1280, 720, image) for image in images} for ref in ("r50", "r73")}
    cache = np.load(work / raw_specs["qfl"]["filename"], allow_pickle=False)
    native = np.load(work / raw_specs["native"]["filename"], allow_pickle=False)
    details = {r: {"misses": [], "other_extras": [], "duplicates": [], "matched_background": [],
                   "suppressed": [], "images": [], "original_recoveries": []} for r in references}
    totals = {r: Counter() for r in references}
    assignments = {r: Counter() for r in references}
    assignment_checks, selection_checks, score_checks = [], [], []
    max_iou_error = 0.

    for image in images:
        common = image + "/one2one/"
        matrix = cache[common + "original_predictions"]
        p = cache[common + "native_probabilities"]
        require(matrix.shape == (19320, 11) and p.shape == (19320,), "Raw shape changed")
        require(np.array_equal(matrix[:, 4], p), "Selected score column differs")
        require(np.isfinite(matrix).all(), "Nonfinite decoded prediction")
        ordered = np.lexsort((np.arange(len(p)), -p))
        pre = [int(a) for a in ordered[:300] if p[a] > np.float32(.25)]
        require(int((p > .25).sum()) < 300 and len({float(p[a]) for a in pre}) == len(pre),
                "Cap or score ties require native top-k replay")
        final, removals = suppress(matrix, pre)
        require(pre == selections["qfl", image, PRE] and final == selections["qfl", image, FINAL],
                "Selection differs from R91")
        selection_checks.append({"image": image, "before": len(pre), "after": len(final),
                                 "removed": len(removals), "cap_reached": False, "above_cutoff_ties": 0})

        for ref, by_image in references.items():
            gold = by_image[image]
            prefix = common + ref + "/"
            fg, q, owners = (cache[prefix + name] for name in ("foreground", "q", "owner"))
            require(np.array_equal(owners == -1, ~fg) and np.all(q[~fg] == 0), "Assignment masks differ")
            per_owner = np.bincount(owners[fg], minlength=len(gold))
            assignments[ref].update(int(x) for x in per_owner)
            require(np.all(per_owner == 1), "Final one-to-one owner does not have exactly one positive")
            record = obs[image, ref]
            require(record["assigner_parameters"] == {"alpha": .5, "beta": 6., "eps": 1e-9,
                    "num_classes": 1, "stride": [8., 16., 32.], "topk": 7, "topk2": 1}, "Assigner changed")
            pg, pa, quality, alignment, ciou, oks = (cache[prefix + n] for n in
                ("pair_gt", "pair_anchor", "pair_quality", "pair_alignment", "pair_ciou", "pair_oks"))
            known = (cache[prefix + "gt_points"][..., 2] > 0).sum(axis=1)
            mix = np.where(known[pg] > 0, (ciou + oks) / 2, ciou)
            require(np.allclose(mix, quality, atol=3e-7, rtol=3e-6), "Native mixed quality differs")
            independently_aligned = p[pa].astype(np.float64) ** .5 * quality.astype(np.float64) ** 6
            require(np.allclose(independently_aligned, alignment, atol=3e-7, rtol=3e-6), "Native alignment differs")
            reconstructed = np.zeros_like(q)
            cfq = np.zeros(len(q), dtype=np.float64)
            for gi in range(len(gold)):
                ix = np.flatnonzero((pg == gi) & fg[pa] & (owners[pa] == gi))
                require(len(ix) == 1, "One-to-one positive quality pair missing")
                k = int(ix[0]); a = int(pa[k])
                reconstructed[a] = alignment[k] * quality[k] / (alignment[k] + record["assigner_parameters"]["eps"])
                ca = float(p[a]) ** .5 * float(ciou[k]) ** 6
                cfq[a] = ca * float(ciou[k]) / (ca + record["assigner_parameters"]["eps"])
            require(np.allclose(reconstructed, q, atol=3e-7, rtol=3e-6), "One-to-one normalized q differs")
            assignment_checks.append({"image": image, "reference": ref, "positive_owners": len(gold),
                                      "max_q_abs_error": float(np.abs(q - reconstructed).max())})
            overlaps = iou_matrix(matrix[:, :4], [g["bbox_xyxy"] for g in gold])
            raw_possible = np.flatnonzero((overlaps >= .5).any(axis=1)).tolist()
            bounds = {"all_raw_without_score_gate": maximum_cardinality(overlaps, raw_possible),
                      "above_cutoff_before_suppression": maximum_cardinality(overlaps, pre),
                      "after_suppression": maximum_cardinality(overlaps, final)}
            for a in pre:
                for gi, g in enumerate(gold):
                    delta = abs(float(overlaps[a, gi]) - _box_iou(matrix[a, :4].tolist(), g["bbox_xyxy"]))
                    max_iou_error = max(max_iou_error, delta)
                    require(delta <= 2e-15, "Vectorized ordinary IoU differs")
            scores = {}
            for role, variant, source in (("qfl", PRE, cache), ("qfl", FINAL, cache),
                     ("qfl", "one2many_existing_050", cache), ("native", "one2many_existing_070", native)):
                aa = selections[role, image, variant]
                branch = "one2one" if "one2one" in variant else "one2many"
                rows = [prediction(source[image + "/" + branch + "/original_predictions"], a) for a in aa]
                s = score_image_counting_clipped(gold, rows, 1280, 720, .5, .5)
                require(s == prior[f"{role}/{variant}/{ref}"]["images"][image]["score"],
                        "Fresh score differs from published R91 case")
                scores[role, variant] = s
                score_checks.append((role, variant, ref, image))
            score = scores["qfl", FINAL]; before = scores["qfl", PRE]
            require(bounds["after_suppression"]["matches"] == score["tp"] and
                    bounds["above_cutoff_before_suppression"]["matches"] == before["tp"],
                    "Maximum-cardinality and official matching differ")
            totals[ref].update({key: score[key] for key in COUNTS})
            match_for_gt = {m["gold_index"]: final[m["prediction_index"]] for m in score["matches"]}
            final_category = {a: "matched" if a in match_for_gt.values() else
                              "duplicate" if i in score["duplicate_prediction_indices"] else "other_extra"
                              for i, a in enumerate(final)}

            def describe(a):
                value = describe_anchor(a, image, ref, cache, gold, overlaps, obs, cfq)
                value.update(selected_before_suppression=a in pre,
                             selected_after_suppression=a in final,
                             final_category=final_category.get(a))
                return value

            for category, key in (("other_extras", "other_fp_prediction_indices"),
                                  ("duplicates", "duplicate_prediction_indices")):
                for i in score[key]:
                    a = final[i]
                    row = {"image": image, **describe(a)}
                    if category == "duplicates":
                        gi = max(match_for_gt, key=lambda g: (overlaps[a, g], -g))
                        require(overlaps[a, gi] >= .50, "Duplicate has no eligible matched front")
                        winner = match_for_gt[gi]
                        row.update(evaluation_reference=rid(image, gi), evaluation_winner=describe(winner),
                                   pair_iou=float(iou_matrix(matrix[[a], :4], matrix[[winner], :4])[0, 0]),
                                   corner_agreement=corner_agreement(prediction(matrix, a), prediction(matrix, winner)))
                        remaining = [b for b in final if b != winner]
                        deleted = score_image_counting_clipped(gold, [prediction(matrix, b) for b in remaining], 1280, 720, .5, .5)
                        row["winner_deleted_only_counterfactual"] = {
                            "front_still_matched": gi not in deleted["unmatched_gold_indices"],
                            "former_duplicate_now_matches": any(remaining[m["prediction_index"]] == a and m["gold_index"] == gi for m in deleted["matches"]),
                            "fn": deleted["fn"], "duplicate_fp": deleted["duplicate_fp"], "other_fp": deleted["other_fp"],
                            "scope": "Diagnostic deletion of one selected row, not a runtime rule or score-change forecast."}
                    details[ref][category].append(row)

            for gi, a in match_for_gt.items():
                if not fg[a]:
                    remaining = [b for b in final if b != a]
                    deleted = score_image_counting_clipped(gold, [prediction(matrix, b) for b in remaining], 1280, 720, .5, .5)
                    details[ref]["matched_background"].append({"image": image, "evaluation_reference": rid(image, gi),
                        "known_corners": sum(p[2] == 2 for p in gold[gi]["keypoints"]), **describe(a),
                        "single_output_deletion_front_still_matched": gi not in deleted["unmatched_gold_indices"]})

            for removal in removals:
                details[ref]["suppressed"].append({"image": image, **removal,
                    "candidate": describe(removal["anchor"]), "suppressor_record": describe(removal["suppressor"]),
                    "corner_agreement": corner_agreement(prediction(matrix, removal["anchor"]), prediction(matrix, removal["suppressor"]))})

            for gi in score["unmatched_gold_indices"]:
                eligible = np.flatnonzero(overlaps[:, gi] >= .50)
                eligible_hi = [int(a) for a in eligible if p[a] > .25]
                kept_eligible = [a for a in final if overlaps[a, gi] >= .50]
                require(not kept_eligible, "Miss has a retained eligible candidate, investigate matching conflict")
                kind = "suppression" if eligible_hi else "confidence" if len(eligible) else "geometry"
                best = int(eligible[np.argmax(p[eligible])]) if len(eligible) else None
                own = int(np.flatnonzero(owners == gi)[0])
                removal_rows = [r for r in removals if r["anchor"] in eligible_hi]
                require(kind != "suppression" or len(removal_rows) == len(eligible_hi), "Missing suppressor")
                details[ref]["misses"].append({"image": image, "reference": rid(image, gi), "reference_index": gi,
                    "target": gold[gi], "known_corners": sum(p[2] == 2 for p in gold[gi]["keypoints"]),
                    "mechanism": kind, "raw_eligible_candidates": len(eligible),
                    "above_cutoff_eligible_candidates": len(eligible_hi), "maximum_raw_iou": float(overlaps[:, gi].max()),
                    "already_missed_before_suppression": gi in before["unmatched_gold_indices"],
                    "sole_assigned_positive": describe(own),
                    "highest_score_eligible": describe(best) if best is not None else None,
                    "highest_iou_candidate": describe(int(np.argmax(overlaps[:, gi]))),
                    "suppression_pairs": removal_rows})
            for reference_id in six:
                if not reference_id.startswith(image + "/"):
                    continue
                gi = int(reference_id.rsplit("R", 1)[1]) - 1
                a = match_for_gt.get(gi)
                details[ref]["original_recoveries"].append({"reference": reference_id, "matched": a is not None,
                    "current_match": describe(a) if a is not None else None})
            details[ref]["images"].append({"image": image, "counts": {key: score[key] for key in COUNTS},
                "bounds": bounds, "anchors_before": pre, "anchors_after": final,
                "assigned_positive_count_per_owner": per_owner.tolist()})
    cache.close(); native.close()

    summaries = {}
    for ref, records in details.items():
        expected = next(r for r in expected_rows if r["checkpoint"] == "qfl" and r["variant"] == FINAL and r["reference"] == ref)
        require(all(totals[ref][k] == int(expected[k]) for k in COUNTS), "Total count differs")
        current = set(prior[f"qfl/{FINAL}/{ref}"]["matched"])
        changes = []
        for role, variant in (("qfl", "one2many_existing_050"), ("native", "one2many_existing_070")):
            previous = set(prior[f"{role}/{variant}/{ref}"]["matched"])
            changes.append({"baseline": role + "/" + variant,
                            "gains": sorted(current - previous), "losses": sorted(previous - current)})
        misses = records["misses"]
        low = [r for r in misses if r["mechanism"] == "confidence"]
        summaries[ref] = {
            "counts": dict(totals[ref]),
            "miss_mechanisms": dict(Counter(r["mechanism"] for r in misses)),
            "miss_known_corners": dict(Counter(str(r["known_corners"]) for r in misses)),
            "low_score_miss_detail": {
                "fronts": len(low),
                "assigned_positive_iou_at_least050": sum(r["sole_assigned_positive"]["owner_components"]["ordinary_iou_original"] >= .5 for r in low),
                "assigned_positive_q_above025": sum(r["sole_assigned_positive"]["q"] > .25 for r in low),
                "assigned_positive_p_below_q": sum(r["sole_assigned_positive"]["p"] < r["sole_assigned_positive"]["q"] for r in low),
                "highest_eligible_is_assigned_positive": sum(r["highest_score_eligible"]["anchor"] == r["sole_assigned_positive"]["anchor"] for r in low),
                "highest_eligible_is_background": sum(not r["highest_score_eligible"]["native_foreground"] for r in low),
                "assigned_ineligible_ids": [r["reference"] for r in low if r["sole_assigned_positive"]["owner_components"]["ordinary_iou_original"] < .5],
            },
            "other_extras": category_counts(records["other_extras"]),
            "duplicates": category_counts(records["duplicates"]),
            "matched_background": category_counts(records["matched_background"]),
            "matched_background_stronger_with_surviving_replacement": sum(r["mixture_direct_effect"] == "stronger_downward" and r["single_output_deletion_front_still_matched"] for r in records["matched_background"]),
            "matched_background_stronger_without_surviving_replacement": sum(r["mixture_direct_effect"] == "stronger_downward" and not r["single_output_deletion_front_still_matched"] for r in records["matched_background"]),
            "assigned_positive_count_per_owner_distribution": dict(assignments[ref]),
            "candidate_bound_totals": {name: sum(r["bounds"][name]["matches"] for r in records["images"]) for name in ("all_raw_without_score_gate", "above_cutoff_before_suppression", "after_suppression")},
            "multiply_eligible_retained_candidates": sum(r["bounds"]["after_suppression"]["multiply_eligible_candidates"] for r in records["images"]),
            "original_six_recoveries_retained": sum(r["matched"] for r in records["original_recoveries"]),
            "changes": changes,
        }
    require(summaries["r73"]["miss_mechanisms"] == {"confidence": 18, "suppression": 1, "geometry": 2}, "Unexpected corrected-reference miss decomposition")
    require(summaries["r73"]["other_extras"].get("background") == 24 and summaries["r73"]["other_extras"].get("foreground") == 3,
            "Unexpected corrected-reference extra assignment split")
    source_paths = sorted({Path(m.__file__).resolve() for m in list(sys.modules.values())
        if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == ROOT / "scripts"})
    source_hashes = {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
    source_hashes[str(Path(__file__).resolve().relative_to(ROOT))] = digest(__file__)
    summary = {"schema": "cassette-one2one-cases-r92-v1", "status": "completed",
        "prior_commit": PRIOR_COMMIT, "prior_evidence_sha256": PRIOR_HASHES,
        "package_verification": verified, "raw_files": raw_specs,
        "source_sha256": source_hashes,
        "reference_labels_sha256": {ref: {image: digest(work / "dataset/labels" / ref / (image + ".txt")) for image in images} for ref in references},
        "protocol": {"checkpoint": "qfl", "branch": "one2one", "cutoff_strict": .25,
                     "selection_cap": 300, "suppression_iou_strict": .50, "matching_iou_inclusive": .50,
                     "coordinates": "Original-view decoded coordinates from the PR165 raw cache. No reflected corners.",
                     "background_mixture": "0.5 BCE + 0.5 QFL on native background assignments only.",
                     "one2one_assignment": {"topk": 7, "topk2": 1, "alpha": .5, "beta": 6.}},
        "references": summaries, "derivative_crossover": crossover(),
        "checks": {"fresh_scores_compared_exactly": len(score_checks), "selected_image_pools": len(selection_checks),
                   "cap_and_tie_checks": selection_checks, "assignment_reconstructions": assignment_checks,
                   "vectorized_iou_max_abs_error": max_iou_error,
                   "all_after_and_before_matching_bounds_equal_official": True},
        "new_model_forwards": 0, "optimizer_updates": 0, "new_thresholds_tested": 0,
        "limits": ["Current reference-conditioned assignments do not reconstruct historical training targets.",
                   "Assignment flags require reference labels and cannot be used as a runtime discard-background filter.",
                   "All-raw matching is an existence bound, not an achievable learned recall claim.",
                   "Unscaled and per-image-normalized logit derivatives are not parameter-gradient norms.",
                   "Diagnostic single-row deletion is not a deployed filter or a forecast that a changed loss will delete that row.",
                   "Box-quality counterfactual targets keep owners fixed and do not rerun native assignment or change outputs.",
                   "No native Torch inference, top-k or backward pass is repeated. All data are repeatedly inspected development photographs."]}
    return summary, details


def markdown(summary, details):
    r = summary["references"]["r73"]
    lines = ["# Current QFL one-to-one residual-case audit", "",
        "The fixed current recipe uses strict confidence above 0.25, one-class top-300 selection, and postclip suppression for mutual box IoU above 0.50. The saved scores have no above-cutoff ties and never reach the cap. All coordinates and corners come from the original view.", "",
        "This new audit reuses the verified PR165 cache, replays the relevant R91 selection and evaluation records, and traces actual one-to-one assignments. It makes no model calls, changes no labels, and searches no new thresholds.", "",
        "## Counts and candidate bounds", "",
        "| Reference | Fronts | Misses | Duplicates | Other extras | All-raw matching bound | Above-cutoff bound | Final matches |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ref in ("r50", "r73"):
        s = summary["references"][ref]; c = s["counts"]; b = s["candidate_bound_totals"]
        lines.append(f"| {ref} | {c['gold_count']} | {c['fn']} | {c['duplicate_fp']} | {c['other_fp']} | {b['all_raw_without_score_gate']} | {b['above_cutoff_before_suppression']} | {b['after_suppression']} |")
    lines += ["", "The all-raw bound includes below-cutoff predictions and describes existing geometry only. Both above-cutoff and final maximum-cardinality bounds agree with fresh official matching. Changing evaluation matching cannot recover another front from the final pool.", "",
        "Under r73, the 21 misses comprise 18 confidence-limited fronts, two fronts without any raw box reaching matching IoU 0.50, and one front removed by suppression. The r50 reference has sixteen confidence-limited and two geometry-limited misses, with no suppression loss.", "",
        "## One-to-one assignment is a different population", "",
        "The 27 final other extras contain **24 background and three foreground assignments**. All three foreground targets exceed 0.25. The sole duplicate is foreground. Among 637 useful matches, 619 are foreground and eighteen are background. The old one-to-many 19-background/22-foreground extra split does not transfer.", "",
        "Every r73 front has exactly one foreground anchor after native assignment, as does every r50 front. The recorded constructor has topk=7 and topk2=1, with alpha=0.5 and beta=6. Rank decay among final same-owner secondary positives therefore has no secondary positive to act on in this branch.", "",
        "The background-only equal BCE/QFL mixture strengthens downward direct logit pressure on 23 of 24 background other extras and weakens it on one. It strengthens pressure on twelve of eighteen background matches and weakens it on six. Eleven of those twelve stronger-pressure matches have no surviving replacement in the current final pool if that row alone is deleted. The twelfth is the duplicate pair detailed below. These are local derivatives and fixed-row counterfactuals, not predictions of trained recognition.", "",
        "Native foreground/background flags here require reference labels. They are unavailable as a runtime rule for discarding background predictions.", "",
        "## Missed fronts and their currently assigned positive", "",
        "All eighteen confidence-limited misses have a sole assigned positive with q>0.25 and p<q. Four assigned boxes fail matching IoU despite another raw eligible box existing. Fourteen assigned boxes are themselves eligible. The highest-score eligible candidate is the assigned positive in ten cases and background in eight.", "",
        "| r73 front | Mechanism | Known corners | Highest eligible score | Assigned p | Assigned q | Assigned box IoU |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in details["r73"]["misses"]:
        a = row["sole_assigned_positive"]; best = row["highest_score_eligible"]
        best_p = f"{best['p']:.8f}" if best else "none"
        lines.append(f"| {row['reference']} | {row['mechanism']} | {row['known_corners']} | {best_p} | {a['p']:.6f} | {a['q']:.6f} | {a['owner_components']['ordinary_iou_original']:.6f} |")
    lines += ["", "The one suppression loss is new_000009/R056. Its eligible assigned anchor is suppressed by a higher-score background output. The detailed ledger preserves both predictions, their overlap and their corner-acceptance conditions.", "",
        "## Residual duplicate and fresh rematching", ""]
    d = details["r73"]["duplicates"][0]
    w = d["evaluation_winner"]
    lines += [f"The duplicate concerns **{d['evaluation_reference']}**. Assigned foreground anchor {d['anchor']} has p={d['p']:.6f}, q={d['q']:.6f}. The higher-score evaluation winner, anchor {w['anchor']}, is background with p={w['p']:.6f}. Their mutual box IoU is {d['pair_iou']:.6f}, below the fixed 0.50 suppression threshold. Both accepted corner pairs are unavailable, so the existing two-corner agreement rule cannot qualify the pair.", "",
        "If the background winner alone is deleted from the fixed final pool, the former duplicate becomes the useful match and the front remains detected. A loss change could alter both scores and boxes, so this establishes a protection relationship rather than a trained prediction. A rule that deletes a stale duplicate label could instead remove the trained positive.", "",
        "## Three foreground other extras", "",
        "All three have one known corner and actual owner equal to their greatest-overlap reference. Each currently has p<q, so its direct QFL term pushes upward despite inadequate original-view box overlap.", "",
        "| Owner | Anchor | p | q | Original box IoU | Input clamped CIoU | Known-only OKS | Fixed-owner box q |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a in details["r73"]["other_extras"]:
        if a["native_foreground"]:
            c = a["owner_components"]
            lines.append(f"| {a['native_owner']} | {a['anchor']} | {a['p']:.6f} | {a['q']:.6f} | {c['ordinary_iou_original']:.6f} | {c['ciou_clamped_input']:.6f} | {c['oks_known_only']:.6f} | {a['fixed_owner_box_quality_q']:.6f} |")
    lines += ["", "All three box-quality counterfactual targets remain above 0.25. The one-to-many result where nine of eleven unwanted targets fell below 0.25 therefore does not transfer to these one-to-one residuals. This calculation retains owners and changes no assignment or output.", "",
        "## Gains, losses and recoveries to protect", ""]
    for change in r["changes"]:
        lines += [f"Against `{change['baseline']}`:", "", "- Gains: " + ", ".join(change["gains"]) + ".",
                  "- Losses: " + ", ".join(change["losses"]) + ".", ""]
    lines += ["These identity differences are the same under r50 and r73. Only two original QFL recovery fronts remain matched in this recipe: new_000010/R014 and new_000089/R043. The other four, new_000008/R001, new_000010/R030, new_000010/R032 and new_000011/R059, are currently missed. The ledger retains all six instead of claiming the original recoveries survive the head change.", "",
        "## Evidence and reproduction", "",
        "- [summary.json](summary.json): source and data hashes, independent replay checks, assignment distributions, group counts, bounds and gain/loss identities.",
        "- [cases.json.gz](cases.json.gz): every miss, extra, duplicate, matched-background protection case, removed-output pair and original-recovery state under both references.",
        "- [inventory.json](inventory.json): hashes of generated deliverables.", "",
        "```bash", "python scripts/analyze_one2one_cases_r92.py \\",
        "  --return-dir /absolute/path/to/PR165_RETURN_DIR \\",
        "  --output /absolute/path/to/new-one2one-audit", "```", "",
        "The return directory contains the eight wrapped ZIPs, manifest, verification, reconstructed archive and extracted/ directory described in the [R91 instructions](../qfl-assignment-r91/README.md). NumPy and the existing repository helpers suffice. No checkpoint weights, Torch installation, new photographs or GPU are required.", "",
        "The next mechanism test should use actual native training-mode batches, keep assignment-conditioned direct effects separate from parameter gradients, and retain both the low-score positives and the useful background matches as protection cases. This cached audit does not select a new runtime filter or establish trained improvement.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.return_dir.resolve(), args.output.resolve()
    require(out != root and not out.is_relative_to(root), "Keep generated evidence outside the input return")
    summary, cases = analyze(root)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {"summary.json": encoded(summary), "cases.json.gz": gzip.compress(encoded(cases), mtime=0),
               "README.md": markdown(summary, cases).encode()}
    for name, data in outputs.items():
        (out / name).write_bytes(data)
    inventory = {"schema": "cassette-one2one-r92-inventory-v1", "files": {
        name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in outputs.items()}}
    (out / "inventory.json").write_bytes(encoded(inventory))
    print(json.dumps({"status": "completed", "references": summary["references"], "checks": {
        "fresh_scores": summary["checks"]["fresh_scores_compared_exactly"],
        "max_iou_error": summary["checks"]["vectorized_iou_max_abs_error"]}}, indent=2))


if __name__ == "__main__":
    main()

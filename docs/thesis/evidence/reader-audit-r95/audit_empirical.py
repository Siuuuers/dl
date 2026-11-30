#!/usr/bin/env python3
"""Check compact manuscript measurements against saved evidence, without models.

Run from any directory. This audit reads historical files without rewriting them
and writes only empirical-claims.json beside this script. No third-party package
is required. It independently recomputes selected case counts, IoUs, derivatives
and identity differences; it does not replay native inference or assignment.
"""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import io
import json
import math
import pathlib
import re
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[4]
OUT = pathlib.Path(__file__).with_name("empirical-claims.json")
INPUTS = {}
CHECKS = []
E = "docs/thesis/evidence/"


def raw(path):
    data = (ROOT / path).read_bytes()
    INPUTS[path] = hashlib.sha256(data).hexdigest()
    return data


def js(path):
    data = raw(path)
    return json.loads(gzip.decompress(data) if path.endswith(".gz") else data)


def rows(path):
    return list(csv.DictReader(io.StringIO(raw(path).decode())))


def check(name, actual, expected, source, scope="saved evidence, no new model execution"):
    ok = actual == expected
    CHECKS.append({"claim": name, "status": "pass" if ok else "FAIL",
                   "observed": actual, "expected": expected,
                   "source": source, "evidence_scope": scope})
    assert ok, f"{name}: {actual!r} != {expected!r}"


def close(actual, expected, tolerance=1e-12):
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance), (actual, expected)


def iou(a, b):
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: max(0.0, x[2] - x[0]) * max(0.0, x[3] - x[1])
    union = area(a) + area(b) - overlap
    return overlap / union if union else 0.0


def table_metrics(m):
    d, p = m["detection"], m["pairs"]
    assert d["fp"] == d["duplicate_fp"] + d["other_fp"]
    return [d["fn"], d["duplicate_fp"], d["other_fp"], p["within5"],
            p["eligible"], p["within10"], p["eligible"]]


def select(data, **criteria):
    found = [r for r in data if all(r[k] == v for k, v in criteria.items())]
    assert len(found) == 1, criteria
    return found[0]


def totals(evaluation):
    result = collections.Counter()
    for im in evaluation["images"].values():
        kinds = collections.Counter(im["row_categories"].values())
        assert kinds["matched"] == len(im["matched"])
        counts = {"gold_count":len(im["matched"]) + len(im["missed"]),
                  "tp":len(im["matched"]), "fn":len(im["missed"]),
                  "fp":kinds["duplicate"] + kinds["other_extra"],
                  "duplicate_fp":kinds["duplicate"], "other_fp":kinds["other_extra"],
                  "prediction_count":len(im["row_categories"])}
        assert all(im["score"][k] == v for k,v in counts.items())
        result.update(counts)
    return dict(result)


def main():
    manuscript = raw("docs/thesis/report.md").decode()
    raw("docs/thesis/report-source-map.md")
    raw("docs/thesis/editorial-reduction-r94.md")
    tables = []
    for block in manuscript.split("\n\n"):
        lines = [line for line in block.splitlines() if line.startswith("|")]
        if len(lines) >= 3:
            tables.append([[int(x) for x in re.findall(r"\d+", "|".join(line.split("|")[2:]))]
                           for line in lines[2:]])
    assert len(tables) == 6

    plan = js(E + "training-label-comparison/plan.json")
    augmentation = js(E + "augmentation-audit/plan.json")
    r50 = js("data/reviews/fronts-2026-11-27-r50/manifest.json")["counts"]
    r73 = js("data/reviews/fronts-2026-11-29-r73/manifest.json")["expected_counts"]
    supplied = plan["counts"]["original_labels"]["train"]
    expected = [[supplied[k] for k in ("images", "objects", "known_corners")],
                augmentation["counts"][:3],
                [r50[k] for k in ("images", "objects", "locatable_corners")],
                [r73[k] for k in ("images", "fronts", "known_corners")]]
    check("Table 1: all twelve numeric cells", tables[0], expected,
          "training-label-comparison/plan.json counts.original_labels.train; augmentation-audit/plan.json counts; r50/r73 manifests",
          "inventory comparison; not independent physical re-annotation")

    fresh = js(E + "original-baseline/fresh/summary.json")
    main_result = fresh["measurement"]["references"]["r50"]
    check("Table 2: supplied, adapted single view, adapted averaging", tables[1],
          [table_metrics(main_result[arm]) for arm in ("original", "trained", "proposed")],
          "original-baseline/fresh/summary.json measurement.references.r50",
          "prior common-runtime inference measurement; current audit checks saved counts")

    qfl_csv = rows(E + "quality-focal-return/metrics.csv")
    native = select(qfl_csv, reference="r50", role="reference", view="two_view")
    qfl = select(qfl_csv, reference="r50", role="candidate", view="two_view")
    qnums = lambda r: [int(r[k]) for k in ("missed", "duplicates", "other_extras", "within5", "eligible_pairs", "within10", "eligible_pairs")]
    labels = js(E + "training-label-return/measurement-replayed.json")
    check("Table 3: loss and label paired comparisons", tables[2],
          [qnums(native), qnums(qfl)] + [table_metrics(labels["references"]["r50"][a]["two_view"])
                                       for a in ("original_labels", "reviewed_labels")],
          "quality-focal-return/metrics.csv r50/two_view; training-label-return/measurement-replayed.json references.r50",
          "saved paired outcomes and prior independently replayed label measurement")

    heads = rows(E + "qfl-assignment-r91/head-matrix.csv")
    selectors = [("native", "one2many_existing_070"), ("native", "one2many_existing_050"),
                 ("qfl", "one2many_existing_070"), ("qfl", "one2many_existing_050"),
                 ("qfl", "one2one_top300"), ("qfl", "one2one_postclip_050")]
    hrows = [select(heads, reference="r73", checkpoint=a, variant=v) for a, v in selectors]
    check("Table 4: all head/filter counts", tables[3],
          [[int(r[k]) for k in ("fn", "duplicate_fp", "other_fp")] for r in hrows],
          "qfl-assignment-r91/head-matrix.csv reference=r73; six named selectors in audit script")

    fusion_matrix = rows(E + "head-fusion-r93/matrix.csv")
    variants = ["one2one_postclip_050", "score_union_nms050", "one2one_priority_union050", "paired_box_average050"]
    frows = [select(fusion_matrix, reference="r73", variant=v) for v in variants]
    check("Table 5: original fixed fusion comparison", tables[4],
          [[int(r[k]) for k in ("fn", "duplicate_fp", "other_fp")] for r in frows],
          "head-fusion-r93/matrix.csv reference=r73")

    sensitivity = js(E + "annotation-reference/summary.json")
    expected = []
    for ref in ("supplied664", "frozen666", "r50"):
        a, b = [select(sensitivity["matrix"], reference=ref, method=m) for m in ("original", "proposed")]
        assert a["eligible_pairs"] == b["eligible_pairs"]
        expected.append([a["missed"], b["missed"], a["extras"], b["extras"], a["within5"], b["within5"], a["eligible_pairs"]])
    for ref in ("supplied664", "frozen666", "r50"):
        a, b = [labels["references"][ref][arm]["two_view"] for arm in ("original_labels", "reviewed_labels")]
        assert a["pairs"]["eligible"] == b["pairs"]["eligible"]
        expected.append([a["detection"]["fn"], b["detection"]["fn"], a["detection"]["fp"], b["detection"]["fp"],
                         a["pairs"]["within5"], b["pairs"]["within5"], a["pairs"]["eligible"]])
    check("Table 6: six adverse-reference rows", tables[5], expected,
          "annotation-reference/summary.json matrix; training-label-return/measurement-replayed.json references",
          "rescoring saved predictions under different annotation definitions; not six independent datasets")

    coverage = {}
    for arm in ("original", "proposed"):
        d, p = main_result[arm]["detection"], main_result[arm]["pairs"]
        complete_detected = p["eligible"] - p["missed_box"]
        coverage[arm] = [complete_detected, d["tp"] - complete_detected, d["gold_count"] - p["eligible"]]
    check("Main benchmark complete and partial coverage", coverage,
          {"original": [580, 40, 71], "proposed": [583, 53, 71]},
          "original-baseline/fresh/summary.json detection.tp minus (pairs.eligible minus pairs.missed_box)",
          "arithmetic recomputed from saved measurement; all 71 partial fronts remain in detection denominator")
    detection = js(E + "detection-errors/summary.json")
    drow = select(detection["matrix"], reference="r50", method="proposed")
    empty = [r for r in drow["per_image"] if r["reference_empty"]]
    check("Three unannotated-empty evaluation images have no outputs", [len(empty), sum(r["prediction_count"] for r in empty)],
          [3, 0], "detection-errors/summary.json matrix[r50,proposed].per_image",
          "prior cached detection audit; absence of annotation is the recorded empty-image definition")

    paired = js(E + "quality-focal-return/paired-cases.json")["r50"]
    qcases = js(E + "qfl-case-audit-r87/misses-and-recoveries.json")["cases"]
    recovered = [c for c in qcases if c["outcome"] == "recovered"]
    check("QFL six partial recoveries, no losses, 34 net extra outputs including 13 net duplicates",
          [len(paired["detection_gains"]), len(paired["detection_losses"]),
           int(qfl["extras"]) - int(native["extras"]), int(qfl["duplicates"]) - int(native["duplicates"]),
           all(c["known_corners"] < 2 for c in paired["detection_gains"])],
          [6, 0, 34, 13, True], "quality-focal-return/paired-cases.json r50 and metrics.csv",
          "net output-count differences do not establish individual output persistence across separately trained models")
    for c in recovered:
        support = c["models"]["native"]["pools"]["saved_low_floor_native_outputs"]
        best = support["highest_scored_eligible_output"]
        assert support["eligible_box_count"] > 0 and best["iou"] >= 0.5 and best["confidence"] <= 0.25
    check("Every QFL recovery already has saved subcutoff native support",
          [len(recovered), all(c["models"]["native"]["saved_support_category"] == "eligible_saved_box_only_below_operating_cutoff" for c in recovered)],
          [6, True], "qfl-case-audit-r87/misses-and-recoveries.json cases[outcome=recovered]",
          "saved low-floor native outputs have already passed native NMS; not raw pre-NMS proposals")
    separation = js(E + "qfl-output-review-r87/score-separation.json")
    cond = max(separation["evaluated_conditions"], key=lambda c: c["threshold"])
    check("Largest preserving cutoff removes six extras", [cond["removed_extras"], cond["six_recoveries_preserved"],
          cond["all_baseline_matches_and_original_match_identities_preserved"]], [6, True, True],
          "qfl-output-review-r87/score-separation.json evaluated_conditions at float64 predecessor of limiting score",
          "exact cached support bound, not a new threshold sweep or a training result")

    one = js(E + "one2one-r92/summary.json")["references"]["r73"]
    cases = js(E + "one2one-r92/cases.json.gz")["r73"]
    summed = {k: sum(im["counts"][k] for im in cases["images"]) for k in one["counts"]}
    check("Current one-to-one counts recounted across all 20 images", summed, one["counts"],
          "one2one-r92/cases.json.gz r73.images[].counts versus summary.references.r73.counts")
    derived_mechanisms = ["geometry" if c["raw_eligible_candidates"] == 0 else
                          "confidence" if c["above_cutoff_eligible_candidates"] == 0 else
                          "suppression" for c in cases["misses"]]
    assert derived_mechanisms == [c["mechanism"] for c in cases["misses"]]
    mechanisms = dict(collections.Counter(derived_mechanisms))
    corners = dict(collections.Counter(str(c["known_corners"]) for c in cases["misses"]))
    check("Residual miss mechanisms and visibility", [mechanisms, corners],
          [{"confidence": 18, "geometry": 2, "suppression": 1}, {"0": 5, "1": 16}],
          "one2one-r92/cases.json.gz r73.misses; categories derived from raw-eligible and above-cutoff candidate counts")
    low = [c for c in cases["misses"] if c["mechanism"] == "confidence"]
    ineligible = []
    for c in low:
        positive = c["sole_assigned_positive"]
        assert positive["native_foreground"] and positive["q"] > 0.25 and positive["q"] > positive["p"]
        assert c["raw_eligible_candidates"] > 0 and c["above_cutoff_eligible_candidates"] == 0
        if iou(positive["prediction"]["bbox_xyxy"], c["target"]["bbox_xyxy"]) < 0.5:
            ineligible.append(c["reference"])
    check("Eighteen confidence misses: assigned quality above score/cutoff; four assigned boxes ineligible",
          [len(low), sorted(ineligible)], [18, sorted(one["low_score_miss_detail"]["assigned_ineligible_ids"])],
          "one2one-r92/cases.json.gz r73.misses[].sole_assigned_positive and target; box IoUs recomputed",
          "native assignment values inherited from saved diagnostic; ordinary evaluation IoUs recomputed independently")
    assignment_counts = [v for im in cases["images"] for v in im["assigned_positive_count_per_owner"]]
    check("All 658 diagnostic target owners receive one positive", dict(collections.Counter(assignment_counts)), {1: 658},
          "one2one-r92/cases.json.gz r73.images[].assigned_positive_count_per_owner",
          "assignment census, not recognition recall")
    extras = cases["other_extras"]
    fg = [c for c in extras if c["native_foreground"]]
    bg = [c for c in extras if not c["native_foreground"]]
    useful = cases["matched_background"]
    assert len({c["evaluation_reference"] for c in useful}) == len(useful)
    assert all(c["final_category"] == "matched" and c["q"] == 0 for c in useful)
    check("Other extras contain 3 foreground/24 background; 18 valid matches are background",
          [len(fg), len(bg), len(useful), all(not c["native_foreground"] for c in useful)], [3, 24, 18, True],
          "one2one-r92/cases.json.gz r73.other_extras and matched_background")
    check("Foreground extras belong to one-corner targets with insufficient box overlap",
          [sorted(round(c["owner_components"]["ordinary_iou_original"], 4) for c in fg),
           all(c["owner_components"]["known_corners"] == 1 and c["q"] > 0.25 for c in fg)],
          [[0.4016, 0.4800, 0.4935], True], "one2one-r92/cases.json.gz r73.other_extras[foreground]")
    stronger = []
    derivative_error = 0.0
    for group in (bg, useful):
        n = 0
        for c in group:
            p = c["p_float64"]
            dq = p ** 3 + 2 * p ** 2 * (1 - p) * -math.log1p(-p)
            dm = 0.5 * (dq + p)
            derivative_error = max(derivative_error, abs(dq - c["qfl_logit_derivative_unscaled"]),
                                   abs(dm - c["mixture_logit_derivative_unscaled"]))
            n += dm > dq
        stronger.append(n)
    assert derivative_error < 1e-12
    check("Half-mixture stronger downward pressure: 23 unwanted and 12 useful background outputs", stronger, [23, 12],
          "one2one-r92/cases.json.gz saved p; BCE/QFL logit derivatives independently recomputed",
          "fixed-logit derivative comparison; not parameter updates or predicted training performance")
    duplicate = cases["duplicates"][0]
    du_iou = iou(duplicate["prediction"]["bbox_xyxy"], duplicate["evaluation_winner"]["prediction"]["bbox_xyxy"])
    close(du_iou, duplicate["pair_iou"])
    check("Remaining duplicate foreground, winner background, pair below suppression, replacement survives",
          [duplicate["native_foreground"], duplicate["q"] > 0,
           duplicate["evaluation_winner"]["native_foreground"], round(du_iou, 4),
           duplicate["winner_deleted_only_counterfactual"]["former_duplicate_now_matches"]],
          [True, True, False, 0.4416, True], "one2one-r92/cases.json.gz r73.duplicates[0]",
          "IoU recomputed; deletion rematch inherited from saved diagnostic and is not an inference rule")

    fusion = js(E + "head-fusion-r93/summary.json")
    fc = js(E + "head-fusion-r93/cases.json.gz")
    ev = fc["evaluations"]["r73"]
    for variant, row in zip(variants, frows):
        observed = totals(ev[variant])
        assert observed == {k: int(row[k]) for k in observed}
    check("Fusion table independently summed from per-image case scores", len(variants), 4,
          "head-fusion-r93/cases.json.gz evaluations.r73.*.images[].score versus matrix.csv")
    m1, mm = set(ev["one2one_postclip_050"]["matched"]), set(ev["one2many_existing_050"]["matched"])
    bound = sum(c["matches"] for c in fc["union_pool_matching_bounds"]["r73"])
    check("Head complementarity and prepared-pool bound", [len(m1 & mm), len(mm - m1), len(m1 - mm), len(m1 | mm), bound, 658-bound],
          [633, 6, 4, 643, 643, 15], "head-fusion-r93/cases.json.gz matched identities and per-image union_pool_matching_bounds",
          "set operations and bound totals recomputed; bound uses reference labels and is not a deployable recipe")
    changes = {}
    for variant in variants[1:]:
        m = set(ev[variant]["matched"])
        changes[variant] = {"gained": sorted(m-m1), "lost": sorted(m1-m)}
        assert changes[variant]["gained"] == fusion["changes"]["r73"][variant]["gained"]
        assert changes[variant]["lost"] == fusion["changes"]["r73"][variant]["lost"]
    check("Fusion identity changes: score union 6/1, priority union 5/0, average 0/2",
          {v: [len(c["gained"]), len(c["lost"])] for v,c in changes.items()},
          {"score_union_nms050": [6,1], "one2one_priority_union050": [5,0], "paired_box_average050": [0,2]},
          "head-fusion-r93/cases.json.gz matched sets; gained/lost identities recomputed")
    failures = [c for c in fusion["failure_examples"]["r73"] if c["type"] == "averaged_box_loses_eligibility"]
    failed_geometry = []
    for c in failures:
        a, b, gold = c["one2one"]["prediction"]["bbox_xyxy"], c["one2many"]["prediction"]["bbox_xyxy"], c["gold_box"]
        mean = [(x+y)/2 for x,y in zip(a,b)]
        close(iou(mean, gold), c["averaged_reference_iou"])
        assert iou(a,gold) >= 0.5 and iou(b,gold) < 0.5 and iou(mean,gold) < 0.5
        diag = [r for r in fc["association_diagnostics"]["r73"] if r["image"] == c["reference"].split('/')[0]
                and r["one2one_anchor"] == c["one2one"]["anchor"] and r["one2many_anchor"] == c["one2many"]["anchor"]]
        assert len(diag) == 1 and diag[0]["one2one_evaluation_category"] == "matched" and diag[0]["one2many_evaluation_category"] == "other_extra"
        failed_geometry.append({"reference": c["reference"], "one2one_iou": iou(a,gold), "one2many_iou": iou(b,gold), "mean_iou": iou(mean,gold)})
    check("Both averaging losses pair a valid primary box with an other extra and cross below IoU 0.50",
          len(failed_geometry), 2, "head-fusion-r93/summary.json failure_examples.r73 plus association case ledger; means/IoUs recomputed")
    for variant in variants[1:]:
        assert all(c["evaluation_reference"] in set(ev[variant]["matched"]) for c in useful)
    check("All three fusion candidates retain all 18 useful background front identities", [3, len(useful)], [3,18],
          "one2one-r92/cases.json.gz matched_background against head-fusion-r93/cases.json.gz candidate matched sets")

    guarded = js(E + "next-hypotheses-r94/summary.json")
    gc = js(E + "next-hypotheses-r94/cases.json.gz")["evaluations"]["r73"]
    gv = "corner_corroborated_box_average050"
    gt = totals(gc[gv])
    gm = set(gc[gv]["matched"])
    check("Guarded average: 22/1/28, zero gains, one loss", [gt["fn"],gt["duplicate_fp"],gt["other_fp"],len(gm-m1),sorted(m1-gm)],
          [22,1,28,0,["new_000009/R051"]], "next-hypotheses-r94/cases.json.gz per-image score sums and matched sets",
          "cached follow-up on reused development images; original raw return archive was not revalidated in R94")
    assert all(gt[k] == guarded["totals"]["r73"][gv][k] for k in gt)

    branch = {}
    for seed, rev in ((46,76),(47,77)):
        data = js(E + f"branch-schedule-r{rev}-return/independent-outcome-summary.json")
        a,b = [select(data["rows"],reference="r73",view="two_view",arm=v) for v in ("native_decay","constant_many")]
        branch[str(seed)] = {"misses":[a["misses"],b["misses"]], "duplicates":[a["duplicates"],b["duplicates"]], "within5":[a["pair5"],b["pair5"]]}
    check("Branch-weight pair directions reverse on corrected r73 reference", branch,
          {"46":{"misses":[18,16],"duplicates":[15,12],"within5":[573,570]},
           "47":{"misses":[15,16],"duplicates":[14,11],"within5":[571,573]}},
          "branch-schedule-r76/r77-return/independent-outcome-summary.json rows[r73,two_view]",
          "prior independent outcome replays; current audit compares exact retained rows")
    strength = js(E + "classification-gain-r89/cross-seed-comparison.json")
    strength_pairs = select(strength["within_pair_effects"],reference="r73",view="two_view")["pairs"]
    observed = {seed:{"misses":[d["control"]["fn"],d["candidate"]["fn"]],
                       "duplicates":[d["control"]["duplicate_fp"],d["candidate"]["duplicate_fp"]]}
                for seed,d in strength_pairs.items()}
    check("Classification-strength miss effects reverse, duplicate counts stay equal", observed,
          {"46":{"misses":[18,17],"duplicates":[13,13]},"47":{"misses":[15,16],"duplicates":[14,14]}},
          "classification-gain-r89/cross-seed-comparison.json within_pair_effects[r73,two_view]",
          "two paired trials; seed 46 L4 and seed 47 T4 confound between-pair seed and GPU effects")

    gradient = js(E + "training-batch-r93/audit.json")
    check("Frozen training diagnostic has four graphs and zero optimizer updates",
          [len(gradient["graphs"]),gradient["returned_execution_receipts"]["model_forwards"],gradient["returned_execution_receipts"]["optimizer_updates"],gradient["training_result"]],
          [4,4,0,False], "training-batch-r93/audit.json graphs and returned_execution_receipts",
          "producer execution receipts; R93 independently checked saved arrays/arithmetic, not native execution or installed checkpoint bytes")
    check("One-to-one classification has no direct shared-feature route in all saved graphs",
          all(g["parameter_gram"]["one2one_classification_shared_route_absent_in_saved_connectivity"] for g in gradient["graphs"].values()), True,
          "training-batch-r93/audit.json graphs.*.parameter_gram",
          "saved connectivity and Gram evidence only; global clipping and future optimizer effects are not excluded")
    check("Expanded training inventory agrees with prior label-byte audit", augmentation["counts"], gradient["batches"]["label_census"],
          "augmentation-audit/plan.json counts versus training-batch-r93/audit.json batches.label_census")

    result = {"schema":"reader-empirical-claims-audit-r95-v1", "audit_date":"2026-11-30",
              "baseline_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              "status":"passed", "tables_verified":6,"checks_passed":len(CHECKS),
              "current_execution":{"model_forwards":0,"parameter_backwards":0,"optimizer_updates":0,
                                   "native_assignment_replays":0,"raw_return_archives_revalidated":0},
              "scope":"Exact current-table comparison against saved primary project evidence, plus independent case recounts, set operations, box IoUs and scalar derivatives. This is neither a new model result nor a substitute for a held-out capture evaluation.",
              "inputs_sha256":dict(sorted(INPUTS.items())),
              "audit_script_sha256":hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
              "checks":CHECKS,"averaging_loss_geometry":failed_geometry,
              "maximum_absolute_recomputed_scalar_derivative_error":derivative_error,
              "precision_findings":[
                  {"section":"7.6", "finding":"Both reported miss reversals are supported on r73. Under r50 the second pair has no miss change, so name the corrected reference when discussing a strict reversal."},
                  {"section":"9", "finding":"Both unions add five matches net. Score union gains six identities and loses one; priority union gains five and loses none. Use net wording when summarizing both."}],
              "provenance_limits":[
                  "Historical trained checkpoints, native kernels, original loader traversal and state restoration were not rerun by this audit.",
                  "Prior independent replay is explicitly identified where available; a prior receipt is not relabelled as a new R95 execution.",
                  "Current saved outputs and annotations are development evidence. Their numerical consistency does not establish annotation truth, independent-test generalization, temporal tracking or physical robotic accuracy.",
                  "Only these decisive claims and the six table rows were checked; unrelated historical experiment prose is not certified by this compact ledger." ]}
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"tables_verified":6,"checks_passed":len(CHECKS),"output":str(OUT)},ensure_ascii=False))


if __name__ == "__main__":
    main()

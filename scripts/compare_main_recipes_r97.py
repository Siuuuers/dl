#!/usr/bin/env python3
"""Compare frozen complete recipes under four saved annotation references.

Only saved predictions and annotations are used. This script does not load a
model, call Torch, train, change labels, or change an application default.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
from run_corner_average_r58 import report
from run_original_comparison_r59 import measure
from run_training_label_comparison_r61 import read_references
from run_one2one_background_r95 import references_and_sources

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = "docs/thesis/evidence/main-recipes-r97"
BASE_ARCHIVE = "docs/thesis/evidence/original-baseline/fresh/baomai-original-comparison-r59-results.zip"
BASE_SHA = "aae05d14298afad0263197fe4ab7e0e753f63445d9d3503dc1b006030e16c516"
QFL_CACHE = OUTPUT + "/qfl-selected-predictions.json.gz"
QFL_CACHE_SHA = "cbe12a33ca603607300882ce34af7a2c9e2809986afec7f110cc773b84c5c15a"
QFL_ARCHIVE_SHA = "83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966"
QFL_RAW_SHA = "48d60490140d2f89ec5800d58c54827c83d3c7f898dcc38cfeef371b67735cc4"
QFL_MODEL_SHA = "8760602df814f47685dde25a2e389a554f623a7280473c90d5e94a0f30fe519f"
HEAD_CASES = "docs/thesis/evidence/qfl-assignment-r91/head-cases.json.gz"
HEAD_SELECTION = "docs/thesis/evidence/qfl-assignment-r91/head-selection.json.gz"
HEAD_MATRIX = "docs/thesis/evidence/qfl-assignment-r91/head-matrix.csv"
OLD_SENSITIVITY = "docs/thesis/evidence/annotation-reference/summary.json"
ARMS = {"original": "supplied", "trained": "adapted", "proposed": "adapted_average"}
REFERENCE_ORDER = ("supplied664", "frozen666", "r50", "r73")


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def source_bytes(relative):
    path = ROOT / relative
    # Sparse checkouts may omit an existing tracked evidence artifact.
    return path.read_bytes() if path.is_file() else subprocess.check_output(
        ["git", "show", "HEAD:" + relative], cwd=ROOT)


def json_bytes(data, compressed=False):
    return json.loads(gzip.decompress(data) if compressed else data)


def source_json(relative):
    return json_bytes(source_bytes(relative), relative.endswith(".gz"))


def verify_raw_cache(path, selected):
    """Optional full source-coordinate replay; no Torch or model is needed."""
    import numpy as np
    from analyze_qfl_assignment_r90 import prediction
    from analyze_qfl_cache_r91 import nms_indices
    need(digest(path.read_bytes()) == QFL_RAW_SHA, "QFL raw NPZ hash differs")
    with np.load(path, allow_pickle=False) as raw:
        for image, saved in sorted(selected["images"].items()):
            prefix = image + "/one2one/"
            matrix, probabilities = raw[prefix + "original_predictions"], raw[prefix + "native_probabilities"]
            ordered = np.lexsort((np.arange(len(probabilities)), -probabilities))
            above = [int(i) for i in ordered[:300] if probabilities[i] > np.float32(.25)]
            need(int((probabilities > np.float32(.25)).sum()) < 300, "Top-300 cap reached")
            need(len(set(float(probabilities[i]) for i in above)) == len(above), "Above-cutoff score tie")
            rows = [prediction(matrix, i) for i in above]
            kept = [above[i] for i in nms_indices(rows, .50)]
            need(kept == saved["anchors"], "QFL selection differs: " + image)
            need([prediction(matrix, i) for i in kept] == saved["predictions"], "QFL coordinates differ: " + image)


def counts(row):
    d, p = row["detection"], row["pairs"]
    return {"fronts": d["gold_count"], "outputs": d["prediction_count"], "matched": d["tp"],
            "missed": d["fn"], "duplicates": d["duplicate_fp"], "other_extras": d["other_fp"],
            "total_extras": d["fp"], "complete_pairs": p["eligible"], "within5": p["within5"], "within10": p["within10"]}


def proportions(row):
    c = counts(row)
    def fraction(numerator, denominator):
        return {"numerator": numerator, "denominator": denominator, "percent": 100 * numerator / denominator}
    return {"missed_fronts": fraction(c["missed"], c["fronts"]),
            "matched_fronts": fraction(c["matched"], c["fronts"]),
            "duplicate_outputs": fraction(c["duplicates"], c["outputs"]),
            "other_extra_outputs": fraction(c["other_extras"], c["outputs"]),
            "all_extra_outputs": fraction(c["total_extras"], c["outputs"]),
            "five_pixel_complete_pairs": fraction(c["within5"], c["complete_pairs"]),
            "ten_pixel_complete_pairs": fraction(c["within10"], c["complete_pairs"])}


def case_changes(before, after):
    need([(r["image"], r["reference_index"]) for r in before] ==
         [(r["image"], r["reference_index"]) for r in after], "Reference identity order differs")
    result = {}
    for field in ("detected", "within5", "within10"):
        gained, lost = [], []
        for a, b in zip(before, after):
            identity = a["image"] + "/R" + str(a["reference_index"] + 1).zfill(3)
            if not a[field] and b[field]:
                gained.append(identity)
            if a[field] and not b[field]:
                lost.append(identity)
        result[field] = {"gained": len(gained), "lost": len(lost), "gained_ids": gained, "lost_ids": lost}
    return result


def compute(raw_path=None):
    original_manifest = source_json("data/manifest.json")
    refs, references = read_references(ROOT, original_manifest["records"])
    current, current_sources = references_and_sources(ROOT)
    refs["r73"], references["r73"] = current["r73"], current_sources["r73"]
    photos = {r["id"]: r["image_sha256"] for r in original_manifest["records"] if r["split"] == "val"}

    archive_bytes = source_bytes(BASE_ARCHIVE)
    need(digest(archive_bytes) == BASE_SHA, "Original comparison archive changed")
    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        need(archive.testzip() is None, "Original archive CRC failed")
        original = json.loads(archive.read("summary.json"))
        native_bytes = archive.read("native-predictions.json.gz")
        native = json_bytes(native_bytes, True)
        old_cases = json_bytes(archive.read("cases.json.gz"), True)
        old_per_image = json_bytes(archive.read("per-image.json.gz"), True)
    need(original["contract"]["original_image_manifest_sha256"] == digest(source_bytes("data/manifest.json")),
         "Original photograph manifest differs")
    benchmark, records = measure(refs, native)
    for ref in ("r50", "frozen666"):
        need(benchmark["references"][ref] == original["measurement"]["references"][ref], "Saved full measurement replay failed: " + ref)
        need(records["cases"][ref] == old_cases[ref] and records["per-image"][ref] == old_per_image[ref],
             "Saved per-front or per-image replay failed: " + ref)
    sensitivity = source_json(OLD_SENSITIVITY)
    for row in sensitivity["matrix"]:
        a = counts(benchmark["references"][row["reference"]][row["method"]])
        mapping = {"extras": "total_extras", "eligible_pairs": "complete_pairs"}
        for field in ("fronts", "outputs", "matched", "missed", "duplicates", "extras", "eligible_pairs", "within5", "within10"):
            need(row[field] == a[mapping.get(field, field)], "Historical adverse comparison differs: " + field)
        need(row["complete_pair_missed_boxes"] == benchmark["references"][row["reference"]][row["method"]]["pairs"]["missed_box"],
             "Historical complete-pair missed boxes differ")

    selected_bytes = source_bytes(QFL_CACHE)
    need(digest(selected_bytes) == QFL_CACHE_SHA, "Selected QFL cache differs")
    selected = json_bytes(selected_bytes, True)
    qs = selected["source"]
    need(qs["archive_sha256"] == QFL_ARCHIVE_SHA and qs["raw_npz"]["sha256"] == QFL_RAW_SHA
         and qs["checkpoint_sha256"] == QFL_MODEL_SHA, "QFL source identity differs")
    need({i: r["image_sha256"] for i, r in selected["images"].items()} == photos, "QFL photograph identity differs")
    need(sum(len(r["predictions"]) for r in selected["images"].values()) == 665, "QFL output inventory differs")
    need(digest(source_bytes(HEAD_SELECTION)) == qs["selection_sha256"], "Historical selection bytes differ")
    selection = {r["image"]: r["anchors"] for r in source_json(HEAD_SELECTION)["selected"]
                 if r["checkpoint"] == "qfl" and r["variant"] == "one2one_postclip_050"}
    need(selection == {i: r["anchors"] for i, r in selected["images"].items()}, "Selected anchor identities differ")
    if raw_path:
        verify_raw_cache(raw_path, selected)
    qfl_predictions = {i: r["predictions"] for i, r in selected["images"].items()}
    cached_cases = source_json(HEAD_CASES)
    matrix = list(csv.DictReader(io.StringIO(source_bytes(HEAD_MATRIX).decode())))
    qfl_measurements, qfl_scores, qfl_cases = {}, {}, {}
    for ref in REFERENCE_ORDER:
        m, scores, cases = report(refs[ref], qfl_predictions)
        m["detection"].pop("endpoint_errors_px", None)
        qfl_measurements[ref], qfl_scores[ref], qfl_cases[ref] = m, scores, cases
        if ref in ("r50", "r73"):
            historical = cached_cases["qfl/one2one_postclip_050/" + ref]
            for image, score in scores.items():
                need(score == historical["images"][image]["score"], "QFL saved image score replay failed: " + ref + "/" + image)
            need(sorted(r["image"] + "/R" + str(r["reference_index"] + 1).zfill(3) for r in cases if r["detected"]) == sorted(historical["matched"]),
                 "QFL matched-front identities differ")
            row = next(r for r in matrix if r["checkpoint"] == "qfl" and r["variant"] == "one2one_postclip_050" and r["reference"] == ref)
            for field in ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp", "visible_endpoints", "returned_endpoints"):
                need(m["detection"][field] == int(row[field]), "QFL matrix replay failed: " + field)
            errors = [e for s in scores.values() for e in s["endpoint_errors_px"]]
            need(sum(e <= 5 for e in errors) == int(row["known5"]) and sum(e <= 10 for e in errors) == int(row["known10"]),
                 "QFL known-corner replay failed")

    measurements, all_cases, all_images, changes, percentages, reductions = {}, {}, {}, {}, {}, {}
    for ref in REFERENCE_ORDER:
        measurements[ref] = {name: benchmark["references"][ref][old] for old, name in ARMS.items()}
        measurements[ref]["qfl_one2one"] = qfl_measurements[ref]
        all_cases[ref] = {name: records["cases"][ref][old] for old, name in ARMS.items()}
        all_cases[ref]["qfl_one2one"] = qfl_cases[ref]
        all_images[ref] = {name: records["per-image"][ref][old] for old, name in ARMS.items()}
        all_images[ref]["qfl_one2one"] = qfl_scores[ref]
        changes[ref] = {a + "_to_" + b: case_changes(all_cases[ref][a], all_cases[ref][b]) for a, b in
                        (("supplied", "adapted"), ("supplied", "qfl_one2one"), ("adapted", "qfl_one2one"), ("adapted", "adapted_average"))}
        percentages[ref] = {arm: proportions(row) for arm, row in measurements[ref].items()}
        reductions[ref] = {}
        for arm, row in measurements[ref].items():
            before, after = counts(measurements[ref]["supplied"]), counts(row)
            reductions[ref][arm] = {field: {"baseline_count": before[field], "method_count": after[field],
                "reduction_count": before[field] - after[field], "relative_reduction_percent":
                100 * (before[field] - after[field]) / before[field]} for field in ("missed", "duplicates", "other_extras", "total_extras")}
    cases_payload = {"schema": "main-recipes-r97-cases-v1", "per_front": all_cases, "per_image": all_images,
                     "changes": changes, "qfl_selected_anchor_ids": selection}
    cases_bytes = gzip.compress(encoded(cases_payload), mtime=0)
    dependencies = ["scripts/" + name + ".py" for name in ("compare_main_recipes_r97", "run_original_comparison_r59",
        "run_corner_average_r58", "run_flip_inference_r56", "predict_pose_folder", "pose_scoring", "evaluate_pose",
        "audit_reflection_return", "run_training_label_comparison_r61", "run_one2one_background_r95",
        "analyze_qfl_assignment_r90", "analyze_qfl_cache_r91")]
    summary = {"schema": "main-recipes-r97-comparison-v1", "status": "passed", "new_model_forwards": 0,
        "new_training_or_optimizer_updates": 0, "labels_modified": False, "automatic_promotion": False,
        "primary_reference": "r73", "sensitivity_references": ["supplied664", "frozen666", "r50"],
        "photographs": photos, "references": references, "measurements": measurements, "percentages": percentages,
        "relative_error_count_reduction_vs_supplied": reductions, "changes": changes,
        "verification": {"r50_and_frozen666_full_measurements_per_image_and_per_front_replayed": True,
            "historical_adverse_benchmark_rows_replayed": len(sensitivity["matrix"]),
            "qfl_r50_and_r73_all_per_image_scores_and_matrix_replayed": True,
            "same_frozen_prediction_bytes_used_for_all_references": True,
            "same_twenty_image_hashes": True, "all_complete_pair_outcomes_scored_from_coordinates": True},
        "sources": {"original_comparison": {"path": BASE_ARCHIVE, "sha256": BASE_SHA,
            "native_prediction_member_sha256": digest(native_bytes), "source": original["contract"]["source"],
            "models": {"supplied": original["contract"]["original_model_sha256"], "adapted": original["contract"]["trained_model_sha256"]},
            "runtime": original["runtime"], "output_protocol": original["contract"]["protocol"]},
            "qfl": {**qs, "selected_cache_path": QFL_CACHE, "selected_cache_sha256": QFL_CACHE_SHA,
                "output_protocol": {"head": "one2one", "views": ["original"], "native_selection": "top300; no ordinary NMS",
                    "confidence_strictly_greater_than": .25, "postclip_suppression_iou_strictly_greater_than": .50,
                    "matching_iou_at_least": .50, "corner_confidence_at_least": .50,
                    "cap_effect_or_above_cutoff_score_ties": False, "reflection_tested": False}},
            "existing_evidence_sha256": {p: digest(source_bytes(p)) for p in (HEAD_CASES, HEAD_SELECTION, HEAD_MATRIX, OLD_SENSITIVITY)},
            "executed_dependency_sha256": {p: digest(source_bytes(p)) for p in dependencies}},
        "cases_file": {"path": OUTPUT + "/cases.json.gz", "sha256": digest(cases_bytes), "bytes": len(cases_bytes)},
        "interpretation": [
            "Complete-recipe comparison across saved runs, not a common-runtime retraining or a causal estimate of QFL alone.",
            "Original and adapted predictions share the R59 CPU runtime; QFL has a different saved CPU Torch/Python runtime and output head/filter.",
            "Reference changes only rescore the same twenty development photographs; they are not independent validation datasets.",
            "Adapted averaging changes corners only. It has not been applied to the QFL one-to-one candidate.",
            "Misses, duplicate extras and other extras are primary; complete-pair corner outcomes are secondary. Equal miss totals can conceal different physical fronts.",
            "QFL reduces extras but has six more misses than supplied predictions on each older reference. The current-reference improvement is not universal.",
            "This evidence changes no deployed model or application default and does not establish physical robot positioning accuracy."]}
    return summary, cases_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / OUTPUT)
    parser.add_argument("--check", action="store_true", help="Verify that existing evidence exactly reproduces without rewriting it")
    parser.add_argument("--verify-qfl-raw", type=Path, help="Optionally re-extract and verify every selected record from the original assignment-qfl.npz")
    args = parser.parse_args()
    summary, cases_bytes = compute(args.verify_qfl_raw)
    outputs = {"summary.json": encoded(summary), "cases.json.gz": cases_bytes}
    if args.check:
        for name, data in outputs.items():
            need((args.output / name).read_bytes() == data, "Existing evidence differs: " + name)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, data in outputs.items():
            (args.output / name).write_bytes(data)
    for ref in REFERENCE_ORDER:
        print(ref, {arm: (r["detection"]["fn"], r["detection"]["duplicate_fp"], r["detection"]["other_fp"])
                    for arm, r in summary["measurements"][ref].items()})
    print("Verified saved complete recipes and all four references; zero new model forwards.")


if __name__ == "__main__":
    main()

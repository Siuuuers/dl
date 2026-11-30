#!/usr/bin/env python3
"""Describe photograph concentration using fixed published detection outputs.

Run from any directory. Writes only beside this script.
Standard library only. No model calls, tuning, inference or training.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[4]
METRICS = ("misses", "duplicate_extras", "other_extras")
ALL_METRICS = (*METRICS, "total_extras")
FIELD = {"misses": "fn", "duplicate_extras": "duplicate_fp", "other_extras": "other_fp"}
INPUTS = {}
ASSERTIONS = Counter()


def require(condition, name):
    if not condition:
        raise AssertionError(name)
    ASSERTIONS[name] += 1


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(path):
    path = Path(path)
    data = path.read_bytes()
    name = str(path.relative_to(ROOT))
    INPUTS[name] = {"sha256": digest(data), "bytes": len(data)}
    return data


def read_json(path):
    data = read_bytes(path)
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def member(archive, archive_path, name):
    data = archive.read(name)
    decoded = gzip.decompress(data) if name.endswith(".gz") else data
    INPUTS[str(archive_path.relative_to(ROOT)) + "::" + name] = {
        "sha256_stored_member": digest(data),
        "sha256_decompressed": digest(decoded),
        "bytes_stored_member": len(data),
        "bytes_decompressed": len(decoded),
    }
    return json.loads(decoded)


def counts(score):
    result = {metric: int(score[field]) for metric, field in FIELD.items()}
    result["total_extras"] = result["duplicate_extras"] + result["other_extras"]
    return result


def label_rows(reference, photographs, expected_hashes=None):
    result = {}
    folder = ROOT / "data/reviews" / reference / "labels"
    for photo in photographs:
        data = read_bytes(folder / (photo + ".txt"))
        if expected_hashes:
            require(digest(data) == expected_hashes[photo]["sha256"], "r50_label_hash_matches_archive")
        rows = []
        for line in data.decode().splitlines():
            if not line.strip():
                continue
            values = [float(value) for value in line.split()]
            require(len(values) == 11, "label_has_one_class_box_and_two_corners")
            category, x, y, width, height = values[:5]
            rows.append({
                "class_id": int(category),
                "bbox_xyxy": [(x-width/2)*1280, (y-height/2)*720,
                              (x+width/2)*1280, (y+height/2)*720],
            })
        result[photo] = rows
    return result


def iou(first, second):
    if first[2] <= first[0] or first[3] <= first[1]:
        return 0.0
    intersection = max(0.0, min(first[2], second[2])-max(first[0], second[0])) * max(
        0.0, min(first[3], second[3])-max(first[1], second[1]))
    if not intersection:
        return 0.0
    area_a = (first[2]-first[0])*(first[3]-first[1])
    area_b = (second[2]-second[0])*(second[3]-second[1])
    return intersection / (area_a + area_b - intersection)


def replay_geometry(gold, predictions):
    """Fresh matching on already selected main-benchmark predictions."""
    overlaps = [[iou(p["bbox_xyxy"], g["bbox_xyxy"]) for g in gold] for p in predictions]
    remaining = set(range(len(gold)))
    pairs = []
    for pi in sorted(range(len(predictions)), key=lambda n: (-predictions[n]["confidence"], n)):
        require(predictions[pi]["confidence"] > 0.25, "main_saved_prediction_above_fixed_cutoff")
        eligible = [gi for gi in remaining if
                    predictions[pi]["class_id"] == gold[gi]["class_id"] and overlaps[pi][gi] >= 0.5]
        if eligible:
            gi = min(eligible, key=lambda n: (-overlaps[pi][n], n))
            remaining.remove(gi)
            pairs.append((pi, gi))
    matched_predictions = {pi for pi, _ in pairs}
    matched_gold = {gi for _, gi in pairs}
    extras = set(range(len(predictions))) - matched_predictions
    duplicates = {pi for pi in extras if any(
        predictions[pi]["class_id"] == gold[gi]["class_id"] and overlaps[pi][gi] >= 0.5
        for gi in matched_gold)}
    return {
        "pairs": pairs,
        "missed": remaining,
        "duplicates": duplicates,
        "other_extras": extras - duplicates,
    }


def reconcile_score(photo, score, label_count, anchors=None):
    gold = {int(pair["gold_index"]) for pair in score["matches"]}
    predicted = {int(pair["prediction_index"]) for pair in score["matches"]}
    missed = set(score["unmatched_gold_indices"])
    duplicates = set(score["duplicate_prediction_indices"])
    others = set(score["other_fp_prediction_indices"])
    extra = set(score["unmatched_prediction_indices"])
    require(len(gold) == len(predicted) == len(score["matches"]), "one_to_one_saved_matches")
    require(not gold & missed and gold | missed == set(range(label_count)), "reference_partition")
    require(not duplicates & others and duplicates | others == extra, "extra_partition")
    require(not predicted & extra and predicted | extra == set(range(score["prediction_count"])),
            "prediction_partition")
    require(score["gold_count"] == label_count, "saved_reference_count_matches_fixed_labels")
    require(score["tp"] == len(gold), "saved_tp_reconstructed")
    require(score["fn"] == len(missed), "saved_misses_reconstructed")
    require(score["duplicate_fp"] == len(duplicates), "saved_duplicates_reconstructed")
    require(score["other_fp"] == len(others), "saved_other_extras_reconstructed")
    require(score["fp"] == len(extra), "saved_total_extras_reconstructed")
    if anchors is not None:
        require(len(anchors) == score["prediction_count"], "head_anchor_count_matches_predictions")
    return {
        "reference_count": label_count,
        "counts": counts(score),
        "matched_front_ids": sorted(f"{photo}/R{gi+1:03d}" for gi in gold),
        "missed_front_ids": sorted(f"{photo}/R{gi+1:03d}" for gi in missed),
        "duplicate_prediction_indices": sorted(duplicates),
        "other_extra_prediction_indices": sorted(others),
        **({"duplicate_anchor_ids": [anchors[n] for n in sorted(duplicates)],
            "other_extra_anchor_ids": [anchors[n] for n in sorted(others)]}
           if anchors is not None else {}),
    }


def classify_vector(delta):
    values = [delta[name] for name in METRICS]
    if all(value == 0 for value in values):
        return "identical"
    if all(value <= 0 for value in values):
        return "candidate_dominates"
    if all(value >= 0 for value in values):
        return "control_dominates"
    return "trade_off"


def aggregate(records, side):
    return {metric: sum(row[side]["counts"][metric] for row in records)
            for metric in ALL_METRICS}


def analyse_group(records):
    control, candidate = aggregate(records, "control"), aggregate(records, "candidate")
    delta = {metric: candidate[metric]-control[metric] for metric in ALL_METRICS}
    per_metric = {}
    for metric in ALL_METRICS:
        values = [row["difference"][metric] for row in records]
        best = min(values, default=0)
        worst = max(values, default=0)
        per_metric[metric] = {
            "win": sum(value < 0 for value in values),
            "tie": sum(value == 0 for value in values),
            "loss": sum(value > 0 for value in values),
            "gross_reductions": sum(-value for value in values if value < 0),
            "gross_increases": sum(value for value in values if value > 0),
            "largest_reduction": max(0, -best),
            "largest_reduction_photos": [row["photograph"] for row in records
                                         if best < 0 and row["difference"][metric] == best],
            "largest_increase": max(0, worst),
            "largest_increase_photos": [row["photograph"] for row in records
                                        if worst > 0 and row["difference"][metric] == worst],
        }
    # Omit one photograph from this stated group, without changing any output.
    leave_one_out = []
    for omitted in records:
        remaining = [row for row in records if row["photograph"] != omitted["photograph"]]
        remaining_control = aggregate(remaining, "control")
        remaining_candidate = aggregate(remaining, "candidate")
        difference = {metric: remaining_candidate[metric]-remaining_control[metric]
                      for metric in ALL_METRICS}
        require(all(difference[m] == delta[m]-omitted["difference"][m] for m in ALL_METRICS),
                "leave_one_photo_out_sum_identity")
        leave_one_out.append({"omitted_photograph": omitted["photograph"],
                              "remaining_photographs": len(remaining),
                              "difference": difference,
                              "vector_outcome": classify_vector(difference)})
    ranges = {}
    for metric in ALL_METRICS:
        values = [row["difference"][metric] for row in leave_one_out]
        minimum, maximum = min(values), max(values)
        ranges[metric] = {
            "minimum": minimum, "maximum": maximum,
            "minimum_when_omitting": [row["omitted_photograph"] for row in leave_one_out
                                      if row["difference"][metric] == minimum],
            "maximum_when_omitting": [row["omitted_photograph"] for row in leave_one_out
                                      if row["difference"][metric] == maximum],
        }
    gained = sorted(front for row in records for front in row["gained_front_ids"])
    lost = sorted(front for row in records for front in row["lost_front_ids"])
    require(delta["misses"] == len(lost)-len(gained), "aggregate_miss_delta_equals_lost_minus_gained")
    return {
        "photographs": len(records),
        "photograph_ids": [row["photograph"] for row in records],
        "reference_fronts": sum(row["reference_count"] for row in records),
        "control": control, "candidate": candidate, "difference": delta,
        "metric_win_tie_loss_and_contributions": per_metric,
        "vector_outcomes": dict(Counter(row["vector_outcome"] for row in records)),
        "paired_detection": {"gained": len(gained), "lost": len(lost),
                             "gained_front_ids": gained, "lost_front_ids": lost},
        "leave_one_photograph_out": {
            "interpretation": "Descriptive deletion sensitivity within this group, not a confidence interval or retraining.",
            "ranges": ranges,
            "vector_outcomes": dict(Counter(row["vector_outcome"] for row in leave_one_out)),
            "deletions": leave_one_out,
        },
    }


def comparison(spec, controls, candidates):
    require(set(controls) == set(candidates), "comparison_photograph_ids_equal")
    rows = []
    for photo in sorted(controls):
        control, candidate = controls[photo], candidates[photo]
        require(control["reference_count"] == candidate["reference_count"], "paired_reference_count_equal")
        before, after = set(control["matched_front_ids"]), set(candidate["matched_front_ids"])
        delta = {metric: candidate["counts"][metric]-control["counts"][metric]
                 for metric in ALL_METRICS}
        gained, lost = sorted(after-before), sorted(before-after)
        require(delta["misses"] == len(lost)-len(gained), "per_photo_miss_delta_equals_lost_minus_gained")
        rows.append({
            "photograph": photo,
            "empty": control["reference_count"] == 0,
            "reference_count": control["reference_count"],
            "control": control, "candidate": candidate, "difference": delta,
            "vector_outcome": classify_vector(delta),
            "gained_front_ids": gained, "lost_front_ids": lost,
        })
    groups = {
        "all_20": analyse_group(rows),
        "nonempty_17": analyse_group([row for row in rows if not row["empty"]]),
        "empty_3": analyse_group([row for row in rows if row["empty"]]),
    }
    require([groups[key]["photographs"] for key in groups] == [20, 17, 3],
            "exact_20_17_3_photograph_split")
    for side in ("control", "candidate"):
        require({m: groups["all_20"][side][m] for m in METRICS} == spec["expected_"+side],
                "exact_published_"+spec["id"]+"_"+side)
    return {"comparison": spec["id"], "reference": spec["reference"],
            "control_name": spec["control"], "candidate_name": spec["candidate"],
            "groups": groups}, rows


def write_readme(summary):
    lines = [
        "# Photograph concentration diagnostic",
        "",
        "This exploratory audit asks whether the fixed published changes are spread across the twenty development photographs. It uses saved outputs and the existing annotation references. No model was run or retrained, and no threshold, label or recipe was selected by these results.",
        "",
        "The protocol was written before deriving the per-photograph comparisons. Published aggregate results and input schemas were already known. This is not a confirmatory preregistered study.",
        "",
        "## Method",
        "",
        "The main benchmark is freshly rematched from its saved final boxes against the fixed 654-front labels, with exact prediction/reference identities checked against the saved ledger. The later head comparisons reconstruct counts and identities from the published 658-front head ledgers. They do not independently regenerate head outputs. Every count is checked against the relevant published aggregate, and every input byte stream is hashed in summary.json.",
        "",
        "Differences are candidate minus control, so negative counts are improvements. The primary vector is (misses, duplicate extras, other extras). Total extras include duplicates. A photograph-level win or loss below refers to one stated metric. Joint vector classifications preserve opposing changes without assigning an exchange rate.",
        "",
        "All comparisons include 20 photographs: 17 with annotated fronts and 3 empty. Empty photographs are also reported separately. These photographs are not established independent capture sessions. Fronts within them are not treated as independent observations.",
        "",
        "## Fixed comparisons",
        "",
        "| Comparison | Control vector | Candidate vector | Difference vector | Paired gained / lost fronts |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in summary["comparisons"]:
        group = item["groups"]["all_20"]
        vector = lambda key: "/".join(str(group[key][m]) for m in METRICS)
        pair = group["paired_detection"]
        lines.append(f"| {item['comparison']} | {vector('control')} | {vector('candidate')} | {vector('difference')} | {pair['gained']} / {pair['lost']} |")
    lines += ["", "## Distribution across nonempty photographs", "",
              "Win/tie/loss counts use the 17 nonempty photographs. The three empty photographs are not included in these counts.", "",
              "| Comparison | Metric | Win / tie / loss | Largest single-photo reduction | Gross reductions / increases |",
              "| --- | --- | --- | --- | --- |"]
    for item in summary["comparisons"]:
        group = item["groups"]["nonempty_17"]
        for metric in METRICS:
            value = group["metric_win_tie_loss_and_contributions"][metric]
            names = ", ".join(value["largest_reduction_photos"]) or "none"
            lines.append(f"| {item['comparison']} | {metric} | {value['win']} / {value['tie']} / {value['loss']} | {value['largest_reduction']} ({names}) | {value['gross_reductions']} / {value['gross_increases']} |")
    lines += ["", "## Leave-one-photograph-out sensitivity", "",
              "These ranges omit each of the 20 photographs in turn from the same fixed results. They are descriptive deletion ranges, not confidence intervals, significance tests or retraining. Negative differences favour the candidate. The nonempty and empty groups have their own separately labelled deletion results in summary.json.", "",
              "| Comparison | Miss difference range | Duplicate difference range | Other-extra difference range |",
              "| --- | --- | --- | --- |"]
    for item in summary["comparisons"]:
        ranges = item["groups"]["all_20"]["leave_one_photograph_out"]["ranges"]
        cells = [f"{ranges[m]['minimum']} to {ranges[m]['maximum']}" for m in METRICS]
        lines.append("| " + item["comparison"] + " | " + " | ".join(cells) + " |")
    lines += ["", "## Empty photographs", ""]
    for item in summary["comparisons"]:
        group = item["groups"]["empty_3"]
        lines.append(f"- {item['comparison']}: control {group['control']}, candidate {group['candidate']}, vector outcomes {group['vector_outcomes']}.")
    lines += ["", "## Scope and reproduction", "",
              "The observations describe this reused development collection and the already published selections. They do not establish performance on new captures or deployments. Net zero misses can conceal different gained and lost front identities, which are retained in per-photo.json and summary.json.",
              "",
              "Run python docs/thesis/evidence/photo-concentration-r95/audit.py from the repository. It writes summary.json, per-photo.json and this README in its own directory. It requires only the Python standard library. The protocol, input hashes, assertion counts, exact per-photo vectors and all omitted-photo results are retained for review.",
              "",
              "No thesis table, bibliography, notebook, recognition default or publication state is changed by this audit.",
              ""]
    (HERE / "README.md").write_text("\n".join(lines))


def main():
    protocol = read_json(HERE / "protocol.json")
    read_bytes(Path(__file__).resolve())
    archive_path = ROOT / "docs/thesis/evidence/original-baseline/fresh/baomai-original-comparison-r59-results.zip"
    with zipfile.ZipFile(io.BytesIO(read_bytes(archive_path))) as archive:
        saved_summary = member(archive, archive_path, "summary.json")
        per_image = member(archive, archive_path, "per-image.json.gz")
        cases = member(archive, archive_path, "cases.json.gz")
        predictions = member(archive, archive_path, "predictions.json.gz")
    photos = sorted(per_image["r50"]["original"])
    gold50 = label_rows("fronts-2026-11-27-r50", photos,
                       saved_summary["contract"]["reference_contract"]["r50"]["labels"])
    main_arms = {}
    for arm in ("original", "proposed"):
        main_arms[arm] = {}
        for photo in photos:
            score = per_image["r50"][arm][photo]
            reconstructed = reconcile_score(photo, score, len(gold50[photo]))
            fresh = replay_geometry(gold50[photo], predictions[arm][photo])
            require(fresh["pairs"] == [(m["prediction_index"], m["gold_index"])
                                      for m in score["matches"]], "main_fresh_geometry_exact_matched_pairs")
            for key, saved_key in (("missed", "unmatched_gold_indices"),
                                   ("duplicates", "duplicate_prediction_indices"),
                                   ("other_extras", "other_fp_prediction_indices")):
                require(fresh[key] == set(score[saved_key]), "main_fresh_geometry_exact_"+key)
            case_rows = [row for row in cases["r50"][arm] if row["image"] == photo]
            require(len(case_rows) == len(gold50[photo]), "main_case_reference_count")
            case_matched = {f"{photo}/R{row['reference_index']+1:03d}" for row in case_rows if row["detected"]}
            require(case_matched == set(reconstructed["matched_front_ids"]), "main_case_matches_reconcile")
            main_arms[arm][photo] = reconstructed
        published = saved_summary["measurement"]["references"]["r50"][arm]["detection"]
        require({m: sum(row["counts"][m] for row in main_arms[arm].values()) for m in ALL_METRICS}
                == counts(published), "main_archive_aggregate_replay")
    head_path = ROOT / "docs/thesis/evidence/qfl-assignment-r91/head-cases.json.gz"
    head_cases = read_json(head_path)
    matrix_path = ROOT / "docs/thesis/evidence/qfl-assignment-r91/head-matrix.csv"
    matrix = list(csv.DictReader(io.StringIO(read_bytes(matrix_path).decode())))
    gold73 = label_rows("fronts-2026-11-29-r73", photos)
    head_keys = ("native/one2many_existing_070/r73", "qfl/one2many_existing_050/r73",
                 "qfl/one2one_postclip_050/r73")
    heads = {}
    for key in head_keys:
        saved = head_cases[key]
        require(sorted(saved["images"]) == photos, "head_same_20_photographs")
        heads[key] = {}
        for photo in photos:
            record = saved["images"][photo]
            heads[key][photo] = reconcile_score(photo, record["score"], len(gold73[photo]), record["anchors"])
        matched = {front for row in heads[key].values() for front in row["matched_front_ids"]}
        missed = {front for row in heads[key].values() for front in row["missed_front_ids"]}
        require(matched == set(saved["matched"]), "head_global_matched_id_replay")
        require(missed == set(saved["missed"]), "head_global_missed_id_replay")
        checkpoint, variant, reference = key.split("/")
        published = next(row for row in matrix if row["checkpoint"] == checkpoint
                         and row["variant"] == variant and row["reference"] == reference)
        require({m: sum(row["counts"][m] for row in heads[key].values()) for m in METRICS}
                == {m: int(published[FIELD[m]]) for m in METRICS}, "head_published_matrix_replay")
    specs = protocol["fixed_comparisons"]
    arms = [
        (main_arms["original"], main_arms["proposed"]),
        (heads[head_keys[0]], heads[head_keys[2]]),
        (heads[head_keys[1]], heads[head_keys[2]]),
    ]
    comparisons, per_photo = [], {}
    for spec, (control, candidate) in zip(specs, arms):
        result, rows = comparison(spec, control, candidate)
        comparisons.append(result)
        per_photo[spec["id"]] = rows
    main_group = comparisons[0]["groups"]["nonempty_17"]
    checks = {
        "main_miss_reduction_has_multiple_contributing_photographs":
            main_group["metric_win_tie_loss_and_contributions"]["misses"]["win"] > 1,
        "main_other_extra_reduction_has_multiple_contributing_photographs":
            main_group["metric_win_tie_loss_and_contributions"]["other_extras"]["win"] > 1,
        "main_miss_reduction_survives_each_single_photo_deletion":
            comparisons[0]["groups"]["all_20"]["leave_one_photograph_out"]["ranges"]["misses"]["maximum"] < 0,
        "main_other_extra_reduction_survives_each_single_photo_deletion":
            comparisons[0]["groups"]["all_20"]["leave_one_photograph_out"]["ranges"]["other_extras"]["maximum"] < 0,
    }
    for item in comparisons[1:]:
        checks[item["comparison"]+"_other_extra_reduction_survives_each_single_photo_deletion"] = (
            item["groups"]["all_20"]["leave_one_photograph_out"]["ranges"]["other_extras"]["maximum"] < 0)
    summary = {
        "schema_version": 1, "audit_id": protocol["audit_id"], "status": "passed",
        "analysis_type": "Exploratory descriptive robustness diagnostic",
        "difference_direction": "candidate minus control, lower errors are better",
        "primary_vector": list(METRICS), "total_extras_includes_duplicates": True,
        "model_calls": 0, "optimizer_updates": 0, "threshold_changes": 0,
        "reference_changes": 0, "deployment_claim": False,
        "independent_capture_sessions_established": False,
        "protocol_hypotheses_descriptive_checks": checks,
        "verification": {
            "main_benchmark": "Fresh geometry matching from saved predictions plus count, identity and published-total reconciliation",
            "head_comparisons": "Saved evaluation-ledger count/identity reconstruction and published-total reconciliation, no regenerated head geometry",
            "assertions": dict(sorted(ASSERTIONS.items())),
        },
        "inputs": dict(sorted(INPUTS.items())),
        "comparisons": comparisons,
        "limits": protocol["interpretation_limits"],
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    (HERE / "per-photo.json").write_text(json.dumps({
        "audit_id": protocol["audit_id"], "difference_direction": summary["difference_direction"],
        "reference_id_convention": "Photograph plus one-based Rxxx index within its named reference. Do not equate R50 and R73 indices across references.",
        "comparisons": per_photo,
    }, indent=2, sort_keys=True)+"\n")
    write_readme(summary)
    print(json.dumps({
        "status": summary["status"], "comparisons": len(comparisons),
        "assertions_passed": sum(ASSERTIONS.values()), "hypothesis_checks": checks,
    }, indent=2))


if __name__ == "__main__":
    main()

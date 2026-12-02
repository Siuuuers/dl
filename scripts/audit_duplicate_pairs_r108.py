#!/usr/bin/env python3
"""Describe every R104 primary duplicate-owner pair and retained-pair overlap.

This standalone saved-record audit changes no predictions, labels or thresholds.
Freeze the retrospective protocol first, then run with the same immutable inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path


ROLES = ("reference", "candidate")
HEAD = "one2one"
BASE_INPUTS = {
    "return/evaluation/details.json.gz": "1d07bb3aec86c9b4e39730fcbf4a3f9fb563b24a8036100a14e9a37cf5d5acac",
    "return/evaluation/summary.json": "94add1259a806f81939fca7ba1e29c115a9cac49073e707f38fee5e8fb3e2226",
    "return/references/r102/manifest.json": "d3d5c1b57cda17f6d39564c2d86daef6c8432f1bfd7e8d093c4813294a093d00",
    "repo/docs/thesis/evidence/initialization-return-r105/cases-extra-ledger.json": "f6845ec23636e4d444f3b629febf0afd25b0ce143160521f4a480fc3391057d0",
}
ZERO_WORK = {name: 0 for name in (
    "model_loads", "model_forwards", "model_backwards", "optimizer_updates",
    "recognition_evaluations", "new_suppression_candidates", "threshold_sweeps",
    "prediction_changes", "annotation_changes",
)}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def bound_inputs(repo, returned):
    paths = {}
    for logical, expected in BASE_INPUTS.items():
        area, relative = logical.split("/", 1)
        path = (repo if area == "repo" else returned) / relative
        need(sha(path) == expected, "Input hash differs: " + logical)
        paths[logical] = path
    manifest = read(returned / "references/r102/manifest.json")
    need(len(manifest["files"]) == 20, "Expected 20 fixed reference images")
    for image, record in manifest["files"].items():
        logical = "return/references/r102/" + record["path"]
        path = returned / "references/r102" / record["path"]
        need(sha(path) == record["sha256"], "Reference hash differs: " + image)
        paths[logical] = path
    return paths, {name: {"bytes": path.stat().st_size, "sha256": sha(path)}
                   for name, path in sorted(paths.items())}


def parse_labels(path):
    result = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = [float(value) for value in line.split()]
        need(len(row) == 11 and all(map(math.isfinite, row)), "Invalid fixed label row")
        cx, cy, width, height = row[1:5]
        result.append({"class_id": int(row[0]),
            "bbox_xyxy": [(cx - width / 2) * 1280, (cy - height / 2) * 720,
                          (cx + width / 2) * 1280, (cy + height / 2) * 720],
            "keypoints": [[row[5] * 1280, row[6] * 720, int(row[7])],
                          [row[8] * 1280, row[9] * 720, int(row[10])]]})
    return result


def box_iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(
        0., min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    area_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.


def decimal_overlap(a, b):
    """High-precision cross-check, not an independently implemented audit."""
    with localcontext() as context:
        context.prec = 60
        a, b = [Decimal.from_float(float(x)) for x in a], [Decimal.from_float(float(x)) for x in b]
        zero = Decimal(0)
        x = max(zero, min(a[2], b[2]) - max(a[0], b[0]))
        y = max(zero, min(a[3], b[3]) - max(a[1], b[1]))
        inter = x * y
        area_a = max(zero, a[2] - a[0]) * max(zero, a[3] - a[1])
        area_b = max(zero, b[2] - b[0]) * max(zero, b[3] - b[1])
        union = area_a + area_b - inter
        return (float(inter / union) if union > 0 else 0.,
                union > 0 and 2 * inter > union)


def accepted(point):
    return all(map(math.isfinite, point)) and 0 <= point[0] <= 1280 and 0 <= point[1] <= 720 and point[2] >= .50


def extra_bin(value):
    if value == 0:
        return "zero"
    if value < .10:
        return "above_0_below_0.10"
    if value < .25:
        return "0.10_inclusive_to_0.25_exclusive"
    if value < .50:
        return "0.25_inclusive_to_0.50_exclusive"
    return "at_least_0.50"


def freeze(repo, returned, out):
    _, inputs = bound_inputs(repo, returned)
    destination = out / "duplicate-pairs-protocol.json"
    need(not destination.exists(), "Existing protocol preserved; run it instead of refreezing")
    out.mkdir(parents=True, exist_ok=True)
    save(destination, {
        "schema": "r108-duplicate-pairs-retrospective-protocol-v1",
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_full_cohort_descriptive_audit",
        "prior_inspection": "The two supplied-model duplicate-owner pair IoUs and corner distances and the extra ledger were already inspected. This is a retrospective protocol, not preregistration or independent validation.",
        "question": "Why can formal duplicate outputs survive the current additional box suppression, and what do the other extras' existing overlap descriptors establish?",
        "cohort": {"roles": list(ROLES), "head": HEAD, "reference": "r102", "images": 20,
                   "fronts": 658, "all_formal_duplicate_owner_pairs": True,
                   "all_same_class_retained_pairs_within_each_image": True,
                   "all_other_extras_in_both_primary_arms": True},
        "existing_rules": {"score_strictly_greater_than": .25,
            "formal_duplicate_reference_iou_at_least": .50,
            "current_nms_pair_iou_strictly_greater_than": .50,
            "historical_corner_filter_pair_iou_strictly_greater_than": .60,
            "historical_corner_confidence_at_least": .50,
            "historical_both_corresponding_corner_distances_at_most_px": 5},
        "method": [
            "Verify immutable return files, all 20 R102 label files and the frozen R105 extra ledger.",
            "Read retained predictions and saved matching; do not rerun recognition or choose new matches.",
            "Enumerate every unordered retained same-class pair within each image and verify IoU <= 0.50 using float64 and 60-digit Decimal arithmetic.",
            "For every formal duplicate and each recorded owner, verify the duplicate/reference overlap, locate that reference's saved matched prediction, and report their mutual box IoU and both corresponding corner distances/confidences.",
            "Recompute all existing other-extra maximum-reference overlaps and duplicate-owner sets without changing assignments; report fixed descriptive overlap bins, full identities and invalid-area status.",
            "Do not test a new one-corner filter, changed overlap threshold, output ranking or other intervention."],
        "numerical_comparison_absolute_tolerance": 1e-12,
        "interpretation": ["A formal duplicate is defined relative to a reference; NMS compares prediction pairs.",
            "Predicted corner confidence and agreement do not certify physical ownership or unknown-corner coordinates.",
            "Maximum reference overlap does not classify an extra as verified background.",
            "No new capture-session generalization, trained improvement or suppression improvement is measured."],
        "runner_sha256": sha(__file__), "inputs": inputs, "execution_budget": ZERO_WORK})
    print("Frozen retrospective duplicate-pair protocol")


def execute(repo, returned, out):
    protocol_path = out / "duplicate-pairs-protocol.json"
    protocol = read(protocol_path)
    need(protocol["runner_sha256"] == sha(__file__), "Runner differs from frozen protocol")
    paths, inputs = bound_inputs(repo, returned)
    need(inputs == protocol["inputs"], "Bound inputs differ")
    details = read(returned / "evaluation/details.json.gz")
    ledger = read(repo / "docs/thesis/evidence/initialization-return-r105/cases-extra-ledger.json")
    manifest = read(returned / "references/r102/manifest.json")
    gold = {image: parse_labels(returned / "references/r102" / item["path"])
            for image, item in manifest["files"].items()}
    need(sum(map(len, gold.values())) == 658, "Reference population changed")
    result = {"schema": "r108-duplicate-pairs-results-v1", "status": "completed",
        "protocol_sha256": sha(protocol_path), "runner_sha256": sha(__file__),
        "reference": "r102", "development_only": True, "by_role": {}, **ZERO_WORK}
    max_decimal_error = max_overlap_error = 0.
    checked_pairs = checked_extra_reference_overlaps = 0
    for role in ROLES:
        predictions = details["predictions"][role][HEAD]
        anchors = details["final_anchor_ids"][role][HEAD]
        saved = details["references"]["r102"][role][HEAD]
        cases = {case["reference_id"]: case for case in saved["cases"]}
        need(len(cases) == 658 and set(predictions) == set(gold), "Incomplete cohort")
        matched = {(case["image"], case["prediction_index"]) for case in cases.values() if case["detected"]}
        pairs_by_image = []
        for image in sorted(predictions):
            records = predictions[image]
            need(len(records) == len(anchors[image]), "Anchor/record length differs")
            need(all(p["confidence"] > .25 for p in records), "Retained score violates cutoff")
            maximum, maximum_pair, count = 0., None, 0
            for first, second in itertools.combinations(range(len(records)), 2):
                a, b = records[first], records[second]
                if a["class_id"] != b["class_id"]:
                    continue
                value = box_iou(a["bbox_xyxy"], b["bbox_xyxy"])
                high_precision, strictly_above = decimal_overlap(a["bbox_xyxy"], b["bbox_xyxy"])
                max_decimal_error = max(max_decimal_error, abs(value - high_precision))
                need(value <= .50 and not strictly_above, "Retained pair exceeds current NMS overlap")
                if maximum_pair is None or value > maximum:
                    maximum = value
                    maximum_pair = {"first_prediction_index": first, "first_anchor": anchors[image][first],
                                    "second_prediction_index": second, "second_anchor": anchors[image][second]}
                count += 1
            checked_pairs += count
            pairs_by_image.append({"image": image, "retained_predictions": len(records),
                "same_class_unordered_pairs": count, "maximum_pair_iou": maximum if count else None,
                "maximum_pair": maximum_pair, "pairs_strictly_above_0.50": 0})
        selected_ledger = [x for x in ledger if x["role"] == role and x["head"] == HEAD]
        need(len(selected_ledger) == len(saved["unmatched"]), "Unmatched population differs")
        duplicate_pairs, other_extras = [], []
        recorded_duplicates = {(x["image"], x["prediction_index"]): x for x in saved["duplicate_owners"]}
        for extra in selected_ledger:
            image, index = extra["image"], extra["prediction_index"]
            pred = predictions[image][index]
            need(pred == extra["prediction"] and anchors[image][index] == extra["anchor"], "Extra identity differs")
            need((image, index) not in matched, "Extra is already a saved matched prediction")
            overlaps = [box_iou(pred["bbox_xyxy"], ref["bbox_xyxy"]) if pred["class_id"] == ref["class_id"] else 0.
                        for ref in gold[image]]
            checked_extra_reference_overlaps += len(overlaps)
            highest = max(overlaps, default=0.)
            max_overlap_error = max(max_overlap_error, abs(highest - extra["maximum_reference_iou"]))
            owners = [f"{image}/R{row + 1:03d}" for row, value in enumerate(overlaps)
                      if value >= .50 and cases[f"{image}/R{row + 1:03d}"]["detected"]]
            need(owners == extra["duplicate_owners"], "Formal duplicate owners differ")
            if extra["category"] == "other":
                need(not owners, "Other extra has a duplicate owner")
                other_extras.append({**extra, "maximum_reference_iou_recomputed": highest,
                    "overlap_bin": extra_bin(highest)})
                continue
            need(extra["category"] == "duplicate" and owners, "Unknown extra category")
            need(recorded_duplicates[(image, index)]["matched_reference_owners"] == owners, "Saved owners differ")
            for owner in owners:
                case = cases[owner]
                owner_index = case["prediction_index"]
                owner_pred = predictions[image][owner_index]
                ref_index = case["reference_index"]
                slots = [{"slot": slot, "duplicate_point": a, "matched_point": b,
                    "distance_px": math.hypot(a[0] - b[0], a[1] - b[1]),
                    "duplicate_accepted_under_existing_corner_rule": accepted(a),
                    "matched_accepted_under_existing_corner_rule": accepted(b),
                    "both_accepted_under_existing_corner_rule": accepted(a) and accepted(b),
                    "reference_point": gold[image][ref_index]["keypoints"][slot]}
                    for slot, (a, b) in enumerate(zip(pred["keypoints"], owner_pred["keypoints"]))]
                mutual = box_iou(pred["bbox_xyxy"], owner_pred["bbox_xyxy"])
                duplicate_pairs.append({"image": image, "reference_id": owner,
                    "reference": gold[image][ref_index], "duplicate_prediction_index": index,
                    "duplicate_anchor": extra["anchor"], "duplicate_prediction": pred,
                    "matched_prediction_index": owner_index, "matched_anchor": case["anchor"],
                    "matched_prediction": owner_pred,
                    "duplicate_reference_iou": overlaps[ref_index],
                    "matched_reference_iou": box_iou(owner_pred["bbox_xyxy"], gold[image][ref_index]["bbox_xyxy"]),
                    "mutual_prediction_iou": mutual, "corners": slots,
                    "current_nms_strict_overlap_condition": mutual > .50,
                    "historical_corner_rule_strict_overlap_condition": mutual > .60,
                    "historical_corner_rule_both_slots_accepted": all(s["both_accepted_under_existing_corner_rule"] for s in slots),
                    "historical_corner_rule_both_distances_at_most_5px": all(s["distance_px"] <= 5 for s in slots)})
        need(len(recorded_duplicates) == sum(x["category"] == "duplicate" for x in selected_ledger), "Duplicate count differs")
        result["by_role"][role] = {"initializer": "supplied cassette" if role == "reference" else "generic pose",
            "retained_predictions": sum(map(len, predictions.values())),
            "matched_fronts": len(matched), "missed_fronts": 658 - len(matched),
            "duplicate_outputs": len(recorded_duplicates), "duplicate_owner_pairs": duplicate_pairs,
            "other_extra_count": len(other_extras),
            "other_extra_overlap_bins": dict(sorted(Counter(x["overlap_bin"] for x in other_extras).items())),
            "other_extra_nonpositive_area": sum(x["invalid_nonpositive_area"] for x in other_extras),
            "other_extras": other_extras, "retained_pair_audit": pairs_by_image,
            "same_class_retained_pair_count": sum(x["same_class_unordered_pairs"] for x in pairs_by_image),
            "all_retained_same_class_pair_ious_at_most_0.50": True,
            "old_corner_rule_requiring_iou_above_0.60_cannot_act": True}
    tolerance = protocol["numerical_comparison_absolute_tolerance"]
    need(max_decimal_error <= tolerance and max_overlap_error <= tolerance, "Arithmetic check exceeds fixed tolerance")
    need(bound_inputs(repo, returned)[1] == inputs, "Input bytes changed during audit")
    save(out / "duplicate-pairs-results.json", result)
    note = make_note(result)
    (out / "duplicate-pairs-note.md").write_text(note)
    save(out / "duplicate-pairs-validation.json", {
        "schema": "r108-duplicate-pairs-validation-v1", "status": "passed",
        "protocol_sha256": sha(protocol_path), "runner_sha256": sha(__file__),
        "inputs_verified": len(paths), "all_inputs_byte_unchanged": True,
        "same_class_retained_pair_float64_decimal_comparisons": checked_pairs,
        "maximum_float64_decimal_iou_difference": max_decimal_error,
        "other_and_duplicate_extra_reference_overlap_comparisons": checked_extra_reference_overlaps,
        "maximum_recomputed_vs_frozen_ledger_overlap_difference": max_overlap_error,
        "absolute_tolerance": tolerance,
        "all_saved_duplicate_owner_sets_and_extra_records_agree": True,
        "all_saved_matched_reference_identities_preserved": True,
        "arithmetic_review_limit": "The Decimal comparison is a second numerical representation in this runner, not an independent reviewer implementation. Saved matching is validated and used, not rerun.",
        "outputs": {name: sha(out / name) for name in ["duplicate-pairs-results.json", "duplicate-pairs-note.md"]},
        **ZERO_WORK})
    print(json.dumps({role: {key: result["by_role"][role][key] for key in
        ("retained_predictions", "duplicate_outputs", "other_extra_count", "same_class_retained_pair_count", "other_extra_overlap_bins")}
        for role in ROLES}, indent=2))


def make_note(result):
    ref, generic = (result["by_role"][role] for role in ROLES)
    rows = []
    for pair in ref["duplicate_owner_pairs"]:
        slots = pair["corners"]
        rows.append(f"| {pair['reference_id']} | A{pair['duplicate_anchor']} / A{pair['matched_anchor']} | {pair['duplicate_reference_iou']:.6f} | {pair['mutual_prediction_iou']:.6f} | {slots[0]['distance_px']:.3f} / {slots[1]['distance_px']:.3f} |")
    return """# R108: why two formal duplicates survive current suppression

This is a retrospective description of the unchanged R104 primary outputs on all 20 R102 development photographs. The two supplied duplicate pairs had already been inspected before the [protocol](duplicate-pairs-protocol.json) was frozen. It is not an independent test, a threshold search, a new recognition evaluation or a candidate filter.

## Different comparisons explain the surviving pairs

A formal duplicate is an unmatched output whose box overlaps an already matched reference by at least 0.50. Current additional NMS instead compares prediction boxes with one another and suppresses only above 0.50. Those predicates can disagree.

| Reference owner | Duplicate / matched anchor | Duplicate-to-reference IoU | Prediction-pair IoU | Left / right point distances, px |
| --- | --- | ---: | ---: | ---: |
""" + "\n".join(rows) + f"""

The R049 pair agrees closely at its confident right corner, and the R041 pair at its confident left corner. The other points have low confidence and disagree substantially. Both references contain only one known corner. Agreement at the known side does not validate the opposite box extent, hidden point or physical ownership. These measurements therefore do not justify a new one-corner removal rule.

The supplied arm contains **{ref['duplicate_outputs']} formal duplicate outputs**; the generic arm contains **{generic['duplicate_outputs']}**. Both former owner references remain detected by the generic model. This audit includes the empty generic duplicate set rather than selecting only the supplied examples. It does not erase that initializer's worse miss and other-extra totals.

## The existing corner filter cannot act at this stage

Across the supplied arm's **{ref['retained_predictions']}** retained outputs and the generic arm's **{generic['retained_predictions']}**, the audit checks **{ref['same_class_retained_pair_count']}** and **{generic['same_class_retained_pair_count']}** unordered same-class pairs respectively, within each image. Every retained pair has IoU at most 0.50. Per-image denominators and maximum-overlap pair identities are retained in the [results](duplicate-pairs-results.json).

The historical R69 rule requires mutual prediction IoU strictly above 0.60, as well as two accepted corresponding corners. Appending it after the present 0.50 hard suppression is structurally inactive. The two remaining duplicates also fail its two-corner requirement. Replacing the existing suppression or lowering a threshold would be a different, untested intervention here.

## Other unmatched outputs remain a separate group

The supplied model's 26 other extras comprise 9 with zero reference overlap, 3 with overlap above zero but below 0.10, 2 from 0.10 to below 0.25, and 12 from 0.25 to below 0.50. All have positive area. Maximum reference overlap is a geometric descriptor; it does not certify background, a missed annotation or a particular object's physical ownership.

The generic model's 30 other extras and its two nonpositive-area outputs are also retained in the complete ledger. The already completed R105 validity check is a separate result, not silently applied here. All duplicate/other-extra identities, scores, boxes, reference owners, point confidences and point distances are available in the results.

## Verification and limits

The standalone runner binds the returned details and summary, the R102 manifest and all 20 labels, and the earlier extra ledger by SHA-256. It verifies source bytes before and after execution, every recorded extra and duplicate-owner set, and all retained-pair overlaps. A 60-digit Decimal calculation cross-checks those pair IoUs; this is an arithmetic check in the same runner, not a separate independent implementation. The [validation record](duplicate-pairs-validation.json) reports actual denominators and maximum numerical differences.

There are zero model loads, forwards, backwards, optimizer updates, recognition evaluations, annotation changes and prediction changes. No original-image figure was created because verified local original pixels were not available for this bounded audit. Coordinate records alone do not establish visual material ownership.

Reproduce after recovering the immutable PR181 return:

```bash
python3 -B scripts/audit_duplicate_pairs_r108.py \\
  --return-root /path/to/verified-pr181-return \\
  --output docs/thesis/evidence/prior-methods-r108
```

The committed retrospective protocol is already frozen. `--freeze` is for creating that protocol in a new empty output directory before the full descriptive calculation; it refuses to overwrite an existing protocol. No default model or inference rule changes.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    if args.freeze:
        freeze(repository, args.return_root.resolve(), args.output.resolve())
    else:
        execute(repository, args.return_root.resolve(), args.output.resolve())

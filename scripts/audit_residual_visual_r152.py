#!/usr/bin/env python3
"""Independently check R152 joins, aggregate counts, source bindings and privacy.

This does not import the preparer or aggregator, review pixels semantically,
change judgments, or estimate agreement. Source decoding only checks RGB hashes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/thesis/evidence/residual-visual-r152"
BOUND = {
    "protocol.json": "ca90c7b91252e6ac65ed92051ba331410abb5bb095d2b103913af0e1e2a163d1",
    "input-receipt.json": "07c91860b09d34280a7ae7d424ae74dcf86ab44f657dffe748ce4d301b8752c4",
    "case-manifest.json": "cca33a35a8547a294ad855063d8befd826ab9e63bb4bc427bbe7f0a5d8537017",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def equal(actual, expected, subject):
    if actual != expected:
        raise ValueError(subject + " differs")


def counts(values):
    return dict(sorted(Counter(values).items()))


def rows(document):
    return document["records"] if "records" in document else document["cases"]


def category(row, case):
    if "category" in row:
        return row["category"]
    return row["extra_region_support" if case["kind"] == "zero_overlap_extra" else "lost_reference_support"]


def write_new(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        equal(path.read_bytes(), raw, "Existing audit output")
    else:
        path.write_bytes(raw)


def run(args):
    if args.private_output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Private audit details must stay outside Git")
    for filename in ("protocol.json", "input-receipt.json"):
        equal(digest(EVIDENCE / filename), BOUND[filename], filename)
    equal(digest(args.private_root / "case-manifest.json"), BOUND["case-manifest.json"], "Frozen manifest")
    protocol, input_receipt = read(EVIDENCE / "protocol.json"), read(EVIDENCE / "input-receipt.json")
    manifest = read(args.private_root / "case-manifest.json")
    result, combined = read(args.results), read(args.private_root / "combined-review.json")
    bindings = result["bindings"]
    equal(bindings["protocol_sha256"], BOUND["protocol.json"], "Public protocol binding")
    equal(bindings["input_receipt_sha256"], BOUND["input-receipt.json"], "Public input receipt")
    equal(bindings["aggregator_sha256"], digest(ROOT / "scripts/aggregate_residual_visual_r152.py"), "Aggregator binding")
    equal(bindings["private_combined_ledger_sha256"], digest(args.private_root / "combined-review.json"), "Combined ledger binding")
    equal(combined["input_sha256"], bindings["input_artifact_sha256"], "Private input bindings")
    for filename, expected in bindings["input_artifact_sha256"].items():
        equal(digest(args.private_root / filename), expected, "Bound private input")
    selected = read(args.private_root / "selection-before-pixels.json")
    equal(selected["cases"], [{k: v for k, v in row.items() if k != "crop_bounds"} for row in manifest["cases"]], "Pre-pixel case selection")
    equal(selected["sources"], manifest["sources"], "Pre-pixel source selection")

    cases = {row["case_id"]: row for row in manifest["cases"]}
    equal(len(cases), len(manifest["cases"]), "Unique manifest records")
    equal(len(cases), 140, "Record denominator")
    primary, cross = {}, {}
    reviewer_counts, reviewer_categories = {}, {}
    for filename, reviewer in (("review-root-half.json", "root"), ("review-secondary-half.json", "secondary")):
        doc = read(args.private_root / filename)
        equal(doc["protocol_sha256"], BOUND["protocol.json"], "Primary protocol binding")
        reviewer_counts[reviewer] = len(rows(doc))
        reviewer_categories[reviewer] = counts(category(row, cases[row["case_id"]]) for row in rows(doc))
        for row in rows(doc):
            identity = row["case_id"]
            if identity in primary:
                raise ValueError("Duplicate primary review")
            primary[identity] = (reviewer, row)
        equal(combined["primary_review_metadata"][filename], {k: v for k, v in doc.items() if k not in ("records", "cases")}, "Primary metadata preservation")
    equal(set(primary), set(cases), "Full primary coverage")
    equal(reviewer_counts, {"root": 72, "secondary": 68}, "Primary assignments")
    for filename, reviewer in (("review-root-cross.json", "root"), ("review-secondary-cross.json", "secondary")):
        doc = read(args.private_root / filename)
        for row in rows(doc):
            identity = row["case_id"]
            if identity in cross or primary[identity][0] == reviewer:
                raise ValueError("Repeated or same-reviewer cross review")
            cross[identity] = (reviewer, row)
        equal(combined["cross_review_metadata"][filename], {k: v for k, v in doc.items() if k not in ("records", "cases")}, "Cross metadata preservation")
    equal(len(cross), 10, "Cross review denominator")
    joined = {row["case"]["case_id"]: row for row in combined["cases"]}
    equal(len(joined), len(combined["cases"]), "Unique combined records")
    equal(set(joined), set(cases), "Complete combined records")
    for identity, case in cases.items():
        joined_row, (reviewer, original) = joined[identity], primary[identity]
        equal(joined_row["case"], case, "Frozen geometry preservation")
        equal(original["context_id"], case["context_id"], "Primary source association")
        material = original.get("material_descriptors", [original.get("material")])
        expected_primary = {"reviewer": reviewer, "category": category(original, case), "material_descriptors": material, "original_record": original}
        equal(joined_row["primary"], expected_primary, "Original primary record preservation")
        equal(joined_row["final_disposition"], category(original, case), "Initial category preservation")
        rubric = "extra_region_support" if case["kind"] == "zero_overlap_extra" else "lost_reference_support"
        if category(original, case) not in protocol["review_fields"][rubric]:
            raise ValueError("Category outside the frozen rubric")
        expected_cross = []
        if identity in cross:
            who, row = cross[identity]
            equal(row["context_id"], case["context_id"], "Cross source association")
            expected_cross = [{"reviewer": who, "category": category(row, case), "material_descriptors": row.get("material_descriptors", [row.get("material")]), "original_record": row}]
        equal(joined_row["cross_reviews"], expected_cross, "Cross review preservation")

    extra_ids = [i for i, c in cases.items() if c["kind"] == "zero_overlap_extra"]
    lost_ids = [i for i, c in cases.items() if c["kind"] == "lost_reference"]
    disposition = {i: category(primary[i][1], c) for i, c in cases.items()}
    nonfront = {"clear_non_front_material_in_selected_region", "nearby_visible_front_but_selected_box_on_other_material"}
    def extra_summary(ids):
        categories = counts(disposition[i] for i in ids)
        return {"reviewed_records": len(ids), "judged_non_front_material": sum(disposition[i] in nonfront for i in ids), "possible_reference_omission": sum(disposition[i] == "identifiable_visible_front_possible_reference_omission" for i in ids), "unresolved_selected_regions": sum(disposition[i] == "unresolved" for i in ids), "descriptive_original_subcategories": categories}
    equal(len(extra_ids), 121, "Extra denominator")
    equal(len(lost_ids), 19, "Lost denominator")
    equal(result["extra_region_support"]["all"], extra_summary(extra_ids), "All-extra summary")
    for arm, total in (("reference", 39), ("candidate", 82)):
        arm_ids = [i for i in extra_ids if cases[i]["role"] == arm]
        equal(len(arm_ids), total, "Arm denominator")
        equal(result["extra_region_support"]["by_arm"][arm], extra_summary(arm_ids), "Arm summary")
    equal(result["lost_reference_support"]["initial_categories"], counts(disposition[i] for i in lost_ids), "Lost-reference categories")
    equal(sum(disposition[i] in {"supported_identifiable_visible_front", "visible_front_with_uncertain_reference_boundaries"} for i in lost_ids), 19, "Supported identity count")
    unresolved = [i for i in extra_ids if disposition[i] == "unresolved"]
    equal(len(unresolved), 2, "Conservative uncertainty count")
    equal(result["extra_region_support"]["unresolved_source_photographs"], len({cases[i]["context_id"] for i in unresolved}), "Unresolved source count")
    differences = Counter((cases[i]["kind"], disposition[i], category(row, cases[i])) for i, (_, row) in cross.items() if disposition[i] != category(row, cases[i]))
    equal(result["review_method"]["retained_category_differences"], [{"kind": k, "primary_category": p, "cross_category": c, "records": n} for (k, p, c), n in sorted(differences.items())], "Retained cross differences")
    equal(result["review_method"]["cross_review_records"], len(cross), "Reported cross denominator")
    equal(result["review_method"]["cross_review_extra_records"], len(set(cross) & set(extra_ids)), "Cross extra count")
    equal(result["review_method"]["cross_review_lost_reference_records"], len(set(cross) & set(lost_ids)), "Cross lost count")
    for reviewer in reviewer_counts:
        equal(result["review_method"]["primary_assignments"][reviewer], {"records": reviewer_counts[reviewer], "descriptive_initial_categories": reviewer_categories[reviewer]}, "Reviewer category counts")
    density = Counter(c["context_id"] for c in cases.values())
    expected_cohort = {"reviewed_records": 140, "extra_records": 121, "lost_reference_records": 19, "source_photographs": len(density), "records_are_not_unique_physical_regions": True, "records_per_photograph_histogram": {str(k): v for k, v in sorted(Counter(density.values()).items())}, "maximum_records_from_one_photograph": max(density.values()), "photographs_with_reference_extras": len({cases[i]["context_id"] for i in extra_ids if cases[i]["role"] == "reference"}), "photographs_with_candidate_extras": len({cases[i]["context_id"] for i in extra_ids if cases[i]["role"] == "candidate"}), "photographs_with_lost_references": len({cases[i]["context_id"] for i in lost_ids})}
    equal(result["cohort"], expected_cohort, "Source distribution and cohort counts")

    source_by_context = {s["context_id"]: s for s in manifest["sources"]}
    source_bindings = {s["context_id"]: s for s in manifest["source_bindings"]}
    equal(len(source_by_context), 26, "Source denominator")
    equal(set(source_by_context), set(density), "Source coverage")
    equal(set(source_bindings), set(density), "Binding coverage")
    equal(combined["source_bindings"], manifest["source_bindings"], "Combined source bindings")
    for context, source in source_by_context.items():
        r, b = source["record"], source_bindings[context]
        equal(b, {"context_id": context, "encoded_sha256": r["image_sha256"], "decoded_rgb_sha256": r["decoded_rgb_sha256"], "label_sha256": r["label_sha256"], "bytes": r["image_bytes"], "width": r["width"], "height": r["height"]}, "Original source binding")
        path = args.private_root / "images" / r["image_file"]
        equal(digest(path), r["image_sha256"], "Encoded original image")
        equal(path.stat().st_size, r["image_bytes"], "Original image byte count")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            equal(rgb.size, (r["width"], r["height"]), "Original image dimensions")
            pixels = b"r144-decoded-rgb-v1\0" + struct.pack(">II", *rgb.size) + rgb.tobytes()
        equal(hashlib.sha256(pixels).hexdigest(), r["decoded_rgb_sha256"], "Decoded RGB")
        equal(digest(args.labels_root / r["label_relative_path"]), r["label_sha256"], "Original source labels")
    equal(hashlib.sha256(canonical(manifest["source_bindings"])).hexdigest(), input_receipt["source_binding_digest"], "Source binding inventory")
    history = read(args.private_root / "prior-policy/lookup.json")
    equal(combined["prior_policy"], history, "Bound historical lookup")
    equal(result["prior_policy"]["authority_basis_counts"], counts(note["basis"] for note in history["topic_notes"]), "Authority basis counts")
    equal(result["prior_policy"]["topic_notes"], len(history["topic_notes"]), "Historical topic count")
    for source in history["sources"]:
        equal(set(source["case_ids"]), {i for i, c in cases.items() if c["context_id"] == source["context_id"]}, "Historical case coverage")
    renders = list(manifest["renders"])
    for name in ("receipt.json", "receipt-root-addendum.json"):
        renders.extend(read(args.private_root / "detail-review" / name)["renders"])
    equal(len(renders), 69, "Unmodified render denominator")
    for render in renders:
        equal(digest(args.private_root / render["path"]), render["sha256"], "Unmodified scientific render")

    public_text = args.results.read_text()
    tokens = {c[k] for c in cases.values() for k in ("case_id", "context_id", "image_id")}
    tokens.update(s["record"][k] for s in manifest["sources"] for k in ("image_file", "label_file"))
    if any(token in public_text for token in tokens) or re.search(r"\b(?:V\d{3}|S\d{2}|(?:new|old)_\d{6}|frame_\d+)\b", public_text):
        raise ValueError("Private identifier in public JSON")
    forbidden = {"bbox", "bbox_xyxy", "selected_bbox", "crop_bounds", "keypoints", "anchor", "image_id", "case_id", "context_id", "gold_index", "prediction_index", "original_record"}
    def inspect(value):
        if isinstance(value, dict):
            if forbidden.intersection(value):
                raise ValueError("Private geometry or identity field in public JSON")
            for child in value.values():
                inspect(child)
        elif isinstance(value, list):
            if value and all(isinstance(x, (float, int)) and not isinstance(x, bool) for x in value):
                raise ValueError("Unexpected numeric array in public aggregate")
            for child in value:
                inspect(child)
        elif isinstance(value, float):
            raise ValueError("Unexpected floating coordinate in aggregate-only results")
    inspect(result)
    private = {"schema": "r152-private-aggregation-audit-v1", "unresolved_case_ids": sorted(unresolved), "cross_review_case_ids": sorted(cross), "category_difference_case_ids": sorted(i for i, (_, row) in cross.items() if disposition[i] != category(row, cases[i]))}
    write_new(args.private_output, private)
    receipt = {"schema": "r152-independent-aggregation-audit-v1", "status": "passed", "date": protocol["date"], "timezone": protocol["timezone"], "bindings": {"protocol_sha256": BOUND["protocol.json"], "input_receipt_sha256": BOUND["input-receipt.json"], "results_sha256": digest(args.results), "aggregator_sha256": bindings["aggregator_sha256"], "private_combined_ledger_sha256": bindings["private_combined_ledger_sha256"], "audit_script_sha256": digest(__file__), "private_audit_sha256": digest(args.private_output)}, "independent_checks": {"primary_records": 140, "extra_records": 121, "lost_reference_records": 19, "source_photographs": 26, "cross_review_records": 10, "retained_category_differences": sum(differences.values()), "conservative_unresolved_extra_records": 2, "encoded_original_hashes": 26, "decoded_rgb_hashes": 26, "label_hashes": 26, "unchanged_scientific_renders": 69, "pre_pixel_selection_preserved": True, "full_primary_records_and_categories_preserved": True, "cross_records_preserved_without_voting": True, "reported_aggregate_counts_reconstructed": True, "no_private_identifiers_or_geometry_in_public_json": True}, "scope": {"production_modules_imported": 0, "new_semantic_reviews": 0, "labels_changed": 0, "model_calls": 0, "independent_human_review": False}, "limitations": ["Checks provenance, joins and aggregation of saved assistant judgments, not their semantic truth.", "Hash equality does not independently establish review chronology, blindness or annotation authority.", "Outcome-selected records do not estimate annotation-error prevalence or independent-observation counts."]}
    write_new(args.output, receipt)
    print(json.dumps({"status": receipt["status"], "primary_records": 140, "unresolved_extra_records": 2, "source_bindings": 26}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", required=True, type=Path)
    parser.add_argument("--labels-root", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--private-output", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

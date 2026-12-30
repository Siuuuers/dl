#!/usr/bin/env python3
"""Authenticate and aggregate the completed, private R152 assistant reviews.

This joins saved judgments; it does not infer semantics from scores or pixels.
Initial judgments remain the reported disposition. Cross-review differences
and uncertainty are preserved, without a majority-vote label release. Source
images are decoded only to recheck their recorded RGB hashes. No model runs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import struct

from PIL import Image, __version__ as PIL_VERSION


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/thesis/evidence/residual-visual-r152"
PROTOCOL_SHA = "ca90c7b91252e6ac65ed92051ba331410abb5bb095d2b103913af0e1e2a163d1"
INPUT_RECEIPT_SHA = "07c91860b09d34280a7ae7d424ae74dcf86ab44f657dffe748ce4d301b8752c4"
INPUTS = {
    "case-manifest.json": "cca33a35a8547a294ad855063d8befd826ab9e63bb4bc427bbe7f0a5d8537017",
    "selection-before-pixels.json": "37cf86972c8c2e73473d91f773318257537d6af74d7a3f8b8cb46ae9b184a51b",
    "review-root-half.json": "dda17abdf2353772168ae267e42777d0cf8b90c2e73a63a1beace328992e4034",
    "review-secondary-half.json": "fe950f3706f954457f609c3caa9bc2c8c27ac7a729e72a3c14c23e74df0159dc",
    "review-root-cross.json": "0001d93344135b67440ee6b626a95cd578de07a2a24d819cf68b6867daf51ff6",
    "review-secondary-cross.json": "e24a3e939ccb0abb1760b578a25690c524b9a5bb8f2637ce53f1d3198a9b8144",
    "raw-observations-secondary-half.json": "9da387dd18975f2f559f7d31435f8be5b007cc5dc95e63a940d72dcfe5fd0550",
    "cross-review-secondary-raw.json": "94ab22bf7222dfbcf4c05758bfc92bf7078385a25fc84afd6dc4c43ad467c08d",
    "prior-policy/lookup.json": "f2bff2681c4202681222aaf7e013958d8999d3b9de7518b22c54fe78d70a0ba9",
    "prior-policy/lookup.md": "e4fb6e2ce2416f7b448a8817940b762304d56e1436a5c0b4a445cb0fff6339c4",
    "detail-review/receipt.json": "8f5100a30eaad563c888fef21f123da580e746c5a368e77f185c6f1c598c1000",
    "detail-review/receipt-root-addendum.json": "364fec2c759e985673fb745de04dfa094e7e6332138bbb861cdf3e470334759c",
}
NON_FRONT = {
    "clear_non_front_material_in_selected_region",
    "nearby_visible_front_but_selected_box_on_other_material",
}
SUPPORTED = {
    "supported_identifiable_visible_front",
    "visible_front_with_uncertain_reference_boundaries",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def checked(path, expected, size=None):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), "Bound input is missing or a symlink")
    raw = path.read_bytes()
    need(sha(raw) == expected and (size is None or len(raw) == size), "Bound input bytes differ")
    return raw


def member(root, relative):
    relative = PurePosixPath(relative)
    need(not relative.is_absolute() and ".." not in relative.parts, "Unsafe member path")
    return root / str(relative)


def immutable(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(not path.is_symlink() and path.read_bytes() == raw, "Existing different output preserved")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def records(review):
    rows = review.get("records", review.get("cases"))
    need(isinstance(rows, list), "Review record list missing")
    return rows


def normalize(row, case, reviewer, protocol):
    need(row["case_id"] == case["case_id"] and row["context_id"] == case["context_id"],
         "Review does not bind its selected source context")
    field = "extra_region_support" if case["kind"] == "zero_overlap_extra" else "lost_reference_support"
    category = row.get("category", row.get(field))
    need(category in protocol["review_fields"][field], "Review category outside frozen rubric")
    materials = row.get("material_descriptors", [row.get("material")])
    need(materials and all(x in protocol["review_fields"]["material_descriptors"] for x in materials),
         "Material descriptor outside frozen rubric")
    observation = row.get("selected_region_observation", row.get("observation"))
    need(isinstance(observation, str) and observation.strip(), "Pixel observation missing")
    return {"reviewer": reviewer, "category": category, "material_descriptors": materials,
            "original_record": row}


def category_counts(rows):
    return dict(sorted(Counter(r["primary"]["category"] for r in rows).items()))


def extra_summary(rows):
    counts = category_counts(rows)
    return {"reviewed_records": len(rows),
            "judged_non_front_material": sum(counts.get(x, 0) for x in NON_FRONT),
            "possible_reference_omission": counts.get("identifiable_visible_front_possible_reference_omission", 0),
            "unresolved_selected_regions": counts.get("unresolved", 0),
            "descriptive_original_subcategories": counts}


def aggregate(args):
    need(not args.private.resolve().is_relative_to(ROOT.resolve()), "Private ledger must stay outside Git")
    need(not args.private_root.resolve().is_relative_to(ROOT.resolve()), "Private inputs must stay outside Git")
    protocol = json.loads(checked(EVIDENCE / "protocol.json", PROTOCOL_SHA))
    receipt = json.loads(checked(EVIDENCE / "input-receipt.json", INPUT_RECEIPT_SHA))
    documents = {}
    for name, expected in INPUTS.items():
        raw = checked(member(args.private_root, name), expected)
        if name.endswith(".json"):
            documents[name] = json.loads(raw)
    manifest, selected = documents["case-manifest.json"], documents["selection-before-pixels.json"]
    for x in (manifest, selected, receipt):
        need(x["protocol_sha256"] == PROTOCOL_SHA, "Protocol binding differs")
    need(receipt["private_case_manifest_sha256"] == INPUTS["case-manifest.json"], "Input receipt differs")
    need(selected["sources"] == manifest["sources"] and selected["kind_counts"] == manifest["kind_counts"],
         "Source selection changed after pixel inspection")
    need([{k: v for k, v in c.items() if k != "crop_bounds"} for c in manifest["cases"]] == selected["cases"],
         "Case selection or geometry changed after pixel inspection")
    cases = {c["case_id"]: c for c in manifest["cases"]}
    need(len(cases) == len(manifest["cases"]) == 140, "Incomplete or repeated selected cases")
    kinds = Counter((c["kind"], c["role"]) for c in cases.values())
    need(kinds == {("zero_overlap_extra", "reference"): 39,
                   ("zero_overlap_extra", "candidate"): 82,
                   ("lost_reference", "reference_identity"): 19}, "Cohort denominators differ")

    source_by_context = {s["context_id"]: s for s in manifest["sources"]}
    bindings = {s["context_id"]: s for s in manifest["source_bindings"]}
    need(len(source_by_context) == len(bindings) == 26 and source_by_context.keys() == bindings.keys(),
         "Source-context inventory differs")
    need({c["context_id"] for c in cases.values()} == set(bindings), "Selected source coverage differs")
    for context, source in source_by_context.items():
        record, binding = source["record"], bindings[context]
        need(binding["encoded_sha256"] == record["image_sha256"]
             and binding["decoded_rgb_sha256"] == record["decoded_rgb_sha256"]
             and binding["label_sha256"] == record["label_sha256"], "Source binding differs")
        path = member(args.private_root / "images", record["image_file"])
        checked(path, record["image_sha256"], record["image_bytes"])
        with Image.open(path) as original:
            rgb = original.convert("RGB")
            need(rgb.size == (record["width"], record["height"]), "Source image dimensions differ")
            pixels = b"r144-decoded-rgb-v1\0" + struct.pack(">II", *rgb.size) + rgb.tobytes()
        need(sha(pixels) == record["decoded_rgb_sha256"], "Source RGB pixels differ")
        checked(member(args.labels_root, record["label_relative_path"]),
                record["label_sha256"], record["label_bytes"])
    need(sha(canonical(manifest["source_bindings"])) == receipt["source_binding_digest"],
         "Source binding inventory differs")
    renders = list(manifest["renders"])
    need(len(renders) == 49 and sha(canonical(renders)) == receipt["render_inventory_sha256"],
         "Initial render inventory differs")
    for name in ("detail-review/receipt.json", "detail-review/receipt-root-addendum.json"):
        detail = documents[name]
        need(detail["case_manifest_sha256"] == INPUTS["case-manifest.json"]
             and detail["label_changes"] == detail["model_calls"] == 0, "Detail render binding differs")
        renders.extend(detail["renders"])
    need(len(renders) == 69, "Render count differs")
    for render in renders:
        checked(member(args.private_root, render["path"]), render["sha256"], render["bytes"])

    primary, primary_by_reviewer = {}, {}
    for name, reviewer, expected_count in (("review-root-half.json", "root", 72),
                                            ("review-secondary-half.json", "secondary", 68)):
        review = documents[name]
        need(review["protocol_sha256"] == PROTOCOL_SHA and len(records(review)) == expected_count,
             "Primary review coverage differs")
        primary_by_reviewer[reviewer] = []
        for row in records(review):
            identity = row["case_id"]
            need(identity in cases and identity not in primary, "Repeated or unexpected primary review")
            normalized = normalize(row, cases[identity], reviewer, protocol)
            primary[identity] = normalized
            primary_by_reviewer[reviewer].append(identity)
    need(primary.keys() == cases.keys(), "Some selected cases have no primary review")
    crosses = defaultdict(list)
    for name, reviewer, expected_count in (("review-root-cross.json", "root", 3),
                                            ("review-secondary-cross.json", "secondary", 7)):
        rows = records(documents[name])
        need(len(rows) == expected_count and len({r["case_id"] for r in rows}) == expected_count,
             "Cross-review coverage differs")
        for row in rows:
            identity = row["case_id"]
            need(identity in cases and primary[identity]["reviewer"] != reviewer and not crosses[identity],
                 "Cross-review is repeated or has the same primary reviewer")
            crosses[identity].append(normalize(row, cases[identity], reviewer, protocol))
    need(len(crosses) == 10, "Cross-review inventory differs")
    history = documents["prior-policy/lookup.json"]
    need(history["r152_case_manifest_sha256"] == INPUTS["case-manifest.json"]
         and history["source_context_count"] == 26 and history["case_record_count"] == 140,
         "Prior-policy index binding differs")
    historical = {s["context_id"]: s for s in history["sources"]}
    need(historical.keys() == source_by_context.keys(), "Prior-policy source coverage differs")
    for context, source in source_by_context.items():
        h = historical[context]
        need(h["image_sha256"] == source["record"]["image_sha256"]
             and h["label_sha256"] == source["record"]["label_sha256"]
             and h["frozen_label_source_bytes_reverified"] is True
             and set(h["case_ids"]) == {c["case_id"] for c in cases.values() if c["context_id"] == context},
             "Prior-policy source or case binding differs")
    joined = [{"case": case, "primary": primary[identity], "cross_reviews": crosses[identity],
               "final_disposition": primary[identity]["category"],
               "disposition_rule": "Preserve initial judgment and uncertainty; record differences without voting.",
               "history_topic_ids": historical[case["context_id"]]["topic_note_ids"]}
              for identity, case in sorted(cases.items())]
    extras = [r for r in joined if r["case"]["kind"] == "zero_overlap_extra"]
    lost = [r for r in joined if r["case"]["kind"] == "lost_reference"]
    by_arm = {role: extra_summary([r for r in extras if r["case"]["role"] == role])
              for role in ("reference", "candidate")}
    lost_counts = category_counts(lost)
    need(sum(lost_counts.get(k, 0) for k in SUPPORTED) == 19, "Lost-reference identity support changed")
    need(sum(r["final_disposition"] == "unresolved" for r in extras) == 2,
         "Conservative unresolved-region count differs")
    differences = Counter((r["case"]["kind"], r["primary"]["category"], c["category"])
                          for r in joined for c in r["cross_reviews"]
                          if r["primary"]["category"] != c["category"])
    density = Counter(c["context_id"] for c in cases.values())
    script_sha = sha(Path(__file__).read_bytes())
    private = {"schema": "r152-private-combined-review-v1", "protocol_sha256": PROTOCOL_SHA,
               "input_sha256": INPUTS, "aggregator_sha256": script_sha,
               "source_bindings": manifest["source_bindings"],
               "prior_policy": history, "cases": joined,
               "primary_review_metadata": {name: {k: v for k, v in documents[name].items()
                                                   if k not in ("records", "cases")}
                                           for name in ("review-root-half.json", "review-secondary-half.json")},
               "cross_review_metadata": {name: {k: v for k, v in documents[name].items()
                                                 if k not in ("records", "cases")}
                                         for name in ("review-root-cross.json", "review-secondary-cross.json")}}
    private_bytes = encoded(private)
    result = {
        "schema": "r152-semantic-review-results-v1", "status": "complete-selected-cohort-review",
        "date": protocol["date"], "timezone": protocol["timezone"],
        "bindings": {"protocol_sha256": PROTOCOL_SHA, "input_receipt_sha256": INPUT_RECEIPT_SHA,
                     "input_artifact_sha256": INPUTS, "aggregator_sha256": script_sha,
                     "private_combined_ledger_sha256": sha(private_bytes)},
        "cohort": {"reviewed_records": 140, "extra_records": 121, "lost_reference_records": 19,
                   "source_photographs": 26, "records_are_not_unique_physical_regions": True,
                   "records_per_photograph_histogram": dict(sorted(Counter(density.values()).items())),
                   "maximum_records_from_one_photograph": max(density.values()),
                   "photographs_with_reference_extras": len({r["case"]["context_id"] for r in extras
                                                               if r["case"]["role"] == "reference"}),
                   "photographs_with_candidate_extras": len({r["case"]["context_id"] for r in extras
                                                               if r["case"]["role"] == "candidate"}),
                   "photographs_with_lost_references": len({r["case"]["context_id"] for r in lost})},
        "extra_region_support": {"by_arm": by_arm, "all": extra_summary(extras),
                                 "unresolved_source_photographs": len({r["case"]["context_id"] for r in extras
                                                                       if r["final_disposition"] == "unresolved"})},
        "lost_reference_support": {"reviewed_records": 19, "supported_identity_total": 19,
                                   "initial_categories": lost_counts, "unsupported_identity": 0,
                                   "unresolved_identity": 0, "new_or_relocalized_corners": 0},
        "review_method": {
            "primary_assignments": {reviewer: {"records": len(ids),
                                                 "descriptive_initial_categories": category_counts(
                                                     [r for r in joined if r["primary"]["reviewer"] == reviewer])}
                                    for reviewer, ids in primary_by_reviewer.items()},
            "context_raw_overlay_sequence": True,
            "non_front_proximity_subcategories_combined_for_arm_comparison": True,
            "proximity_caveat": "Root used nearby for a separate front anywhere in the crop; secondary reserved it for direct adjacency. The two subcategories are reviewer-dependent descriptions, not comparable error mechanisms.",
            "initial_categories_preserved": True,
            "cross_review_records": 10,
            "cross_review_extra_records": sum(bool(r["cross_reviews"]) for r in extras),
            "cross_review_lost_reference_records": sum(bool(r["cross_reviews"]) for r in lost),
            "retained_category_differences": [{"kind": k, "primary_category": p, "cross_category": c, "records": n}
                                               for (k, p, c), n in sorted(differences.items())],
            "cross_review_independence_exception_records": 1,
            "independence_exception": "For one clipped-rim case, the second reviewer's raw observation and first paired inspection preceded the root uncertainty message, but the message arrived before the final full-image revisit and category save.",
            "independent_human_review": False, "inter_annotator_agreement_estimated": False,
        },
        "prior_policy": {"source_contexts_bound": 26, "topic_notes": len(history["topic_notes"]),
                         "authority_basis_counts": dict(sorted(Counter(n["basis"] for n in history["topic_notes"]).items())),
                         "annotation_authority_not_inferred_from_byte_preservation": True,
                         "historical_pending_status_not_reopened_if_superseded": True},
        "validation": {"complete_unique_primary_coverage": True, "initial_selection_unchanged": True,
                       "encoded_image_hashes_rechecked": 26, "decoded_rgb_hashes_rechecked": 26,
                       "source_label_hashes_rechecked": 26, "initial_render_hashes_rechecked": 49,
                       "additional_detail_render_hashes_rechecked": 20,
                       "source_binding_digest": receipt["source_binding_digest"]},
        "execution": {"detector_forwards": 0, "model_loads": 0, "training_updates": 0,
                      "source_label_changes": 0, "geometry_changes": 0, "negative_examples_released": 0,
                      "thresholds_selected": 0, "models_promoted": 0},
        "runtime": {"python": platform.python_version(), "Pillow": PIL_VERSION},
        "limitations": [
            "Post hoc, outcome-selected assistant review of reused developmental photographs; not blind human annotation.",
            "Multiple records can revisit the same source material. Sources from related footage are not independent recordings.",
            "No population annotation-error prevalence or completeness claim follows from this selected cohort.",
            "All original evaluation labels and metrics remain unchanged, including both unresolved selected regions.",
            "Supported identity does not certify precise visible extent or hidden corners.",
            "No hard-negative supervision, additional application output group or inference change is released.",
        ],
    }
    public_bytes = encoded(result)
    private_tokens = {c[k] for c in cases.values() for k in ("case_id", "context_id", "image_id")}
    private_tokens |= {s["record"][k] for s in manifest["sources"] for k in ("image_file", "label_file")}
    need(not any(token.encode() in public_bytes for token in private_tokens), "Private identity leaked into public output")
    immutable(args.private, private_bytes)
    immutable(args.output / "results.json", public_bytes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", required=True, type=Path)
    parser.add_argument("--labels-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--private", required=True, type=Path)
    result = aggregate(parser.parse_args())
    print(json.dumps({"status": result["status"], "reviewed_records": result["cohort"]["reviewed_records"],
                      "non_front_extra_records": result["extra_region_support"]["all"]["judged_non_front_material"],
                      "unresolved_extra_records": result["extra_region_support"]["all"]["unresolved_selected_regions"],
                      "supported_lost_identities": result["lost_reference_support"]["supported_identity_total"]}))


if __name__ == "__main__":
    main()

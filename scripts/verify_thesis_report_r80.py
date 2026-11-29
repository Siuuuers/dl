#!/usr/bin/env python3
"""Validate the current-cohort augmentation addition and final FYP report.

Reuse the unchanged R79 document/XML/render checks. Rehash the complete inherited
scientific inventory and bind the new cached analysis to its independent receipt.
This adapter does not repeat transformations, model inference or training.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re

from verify_thesis_report_r79 import (
    binding, chapter, check, read, references, sha, tables, verify_document,
)


PREVIOUS_RECEIPT_SHA256 = "62c906cf5fd428b33b7968d75813bc0bb31f17402f092a7e591e2fe35bf80ba5"
NEW_REVIEW_TOPICS = {
    "current137_cached_exposure_scope",
    "current137_counts_and_denominators",
    "rotation_label_ambiguity_and_limits",
}
COHORT_SCALARS = (
    "source_fronts", "image_presentations", "object_presentations", "retained",
    "removed", "removed_zero_clipped_box_area", "removed_positive_clipped_box_area",
    "retained_clipped", "empty_image_presentations", "source_unavailable_corners_restored",
)


def verify_history(args):
    base = args.repo / "docs/thesis"
    prior = read(args.previous_validation)
    check(sha(args.previous_validation) == PREVIOUS_RECEIPT_SHA256,
          "The immutable R79 validation receipt changed")
    check(prior["status"] == "passed" and prior["evidence_sha256"],
          "A passed R79 scientific inventory is required")
    check(sha(args.previous_source) == prior["report_source_sha256"],
          "R79 manuscript snapshot differs from its receipt")
    check((prior["tables"], prior["numbered_major_equations"],
           len(prior["bibliography_reference_numbers"])) == (17, 6, 31),
          "Unexpected predecessor document inventory")
    for relative, expected in prior["evidence_sha256"].items():
        check(sha(base / relative) == expected, "Inherited scientific evidence changed: " + relative)
    helper = args.repo / "scripts/verify_thesis_report_r79.py"
    check(sha(helper) == prior["validator_sha256"], "R79 document-validation helper changed")
    ancestor_path = base / prior["previous_validation"]
    ancestor = read(ancestor_path)
    check(sha(ancestor_path) == prior["previous_validation_sha256"] and ancestor["status"] == "passed",
          "R79 to R78 provenance link differs")
    check(all(prior["evidence_sha256"].get(k) == v for k, v in ancestor["evidence_sha256"].items()),
          "R79 does not preserve the preceding scientific inventory")
    return prior, {
        "receipt": binding(args.previous_validation, base),
        "source_snapshot": binding(args.previous_source, base),
        "repository_evidence_files_rehashed": len(prior["evidence_sha256"]),
        "immediate_ancestor_receipt": binding(ancestor_path, base),
        "document_helper": binding(helper, base),
        "historical_document_artifacts_reopened": False,
        "historical_raw_archives_revalidated": False,
        "historical_experiments_reexecuted": False,
    }


def verify_cohort(args):
    folder = args.cohort_evidence
    summary, producer = read(folder / "summary.json"), read(folder / "validation.json")
    independent = read(folder / "independent-validation.json")
    protocol = read(folder / "protocol.json")
    check(summary["schema"] == "current-cohort-cached-augmentation-r80-result-v1" and
          summary["status"] == "complete" and producer["status"] == "passed",
          "Current-cohort producer evidence is incomplete")
    check(independent["schema"] == "current-cohort-augmentation-r80-independent-v1" and
          independent["status"] == "passed", "Independent current-cohort audit did not pass")
    required_checks = {
        "all_11352_cached_row_values", "all_137_cached_image_and_label_identities",
        "all_137_controls", "all_137_current_label_files", "all_411_image_draws",
        "all_group_distributions", "all_review_cases", "full_recipe_identity",
        "historical_142_based_seeds_preserved", "native_filter_outcomes_independently_recomputed",
        "r76_r77_identical_cohorts", "r77_recipe_changes_seed_only", "source_commit_driver_protocol_bytes",
    }
    check(required_checks <= set(independent["checks"]) and
          all(independent["checks"][k] is True for k in required_checks),
          "Independent audit coverage is incomplete")
    check(not independent["producer_imported"] and
          all(independent[k] == 0 for k in ("fresh_transform_calls", "model_forwards", "optimizer_updates")),
          "Independent audit execution scope differs")
    expected_outputs = {"summary.json", "details.json.gz", "results.md", "validation.json", "protocol.json"}
    check(set(independent["outputs_sha256"]) == expected_outputs,
          "Independent audit must bind every producer artifact")
    for name, expected in independent["outputs_sha256"].items():
        check(sha(folder / name) == expected, "Independently audited output changed: " + name)
    check(independent["inputs_sha256"], "Independent audit has no source bindings")
    for name, expected in independent["inputs_sha256"].items():
        check(sha(args.repo / name) == expected, "Independent audit input changed: " + name)
    check(sha(folder / "verify-independent.py") == independent["verifier_sha256"],
          "Independent cohort verifier changed")
    check(set(producer["files"]) == {"summary.json", "details.json.gz", "results.md"},
          "Producer inventory is not exhaustive")
    for name, desc in producer["files"].items():
        path = folder / name
        check(path.stat().st_size == desc["bytes"] and sha(path) == desc["sha256"],
              "Producer artifact changed: " + name)
    source = summary["source"]
    check(source == producer["source"] and source["clean_checkout"] and
          re.fullmatch(r"[0-9a-f]{40}", source["commit"]), "Producer source identity differs")
    check(source["driver_sha256"] == sha(args.repo / "scripts/audit_current_augmentation_r80.py"),
          "Producer driver changed")
    check(source["protocol_sha256"] == sha(folder / "protocol.json") and
          summary["protocol"] == protocol, "Executed protocol differs")
    check(source["inputs_sha256"] == protocol["inputs_sha256"], "Protocol/source inputs differ")
    for name, expected in source["inputs_sha256"].items():
        check(sha(args.repo / name) == expected == independent["inputs_sha256"].get(name),
              "Producer and independent source bindings differ: " + name)
    check(all(protocol[k] == 0 for k in ("fresh_transform_calls", "model_forwards", "optimizer_updates")) and
          not any(protocol[k] for k in ("annotation_edits", "historical_training_rng_reproduced",
                                       "model_accuracy_measured", "envelope_ratio_measures_physical_material")),
          "Cached analysis must not claim new transformations, training or physical material measurement")
    counts = summary["counts"]
    for key in (*COHORT_SCALARS, "known_corner_transitions", "empty_images_remain_empty"):
        check(independent["counts"][key] == counts[key], "Independent cohort count differs: " + key)
    current = protocol["current_source_counts"]
    check(len(summary["current_training_entries"]) == current["photographs"] == 137 and
          counts["source_fronts"] == current["fronts"] == 3784,
          "Current training cohort differs")
    check(counts["image_presentations"] == 3 * current["photographs"] and
          counts["object_presentations"] == 3 * counts["source_fronts"],
          "Expected exactly three preserved diagnostic presentations per source")
    check(counts["retained"] + counts["removed"] == counts["object_presentations"] and
          counts["removed_zero_clipped_box_area"] + counts["removed_positive_clipped_box_area"] == counts["removed"],
          "Retained/removed partitions differ")
    check(counts["source_unavailable_corners_restored"] == 0 and counts["empty_images_remain_empty"] and
          counts["empty_image_presentations"] == 3 * current["empty_photographs"],
          "Corner availability or empty-scene invariants differ")
    cases = {str(row["source_known_corners"]): row for row in counts["review_cases"]}
    check(set(cases) == {"0", "1", "2"}, "Geometry review cases do not cover all corner groups")
    for group in ("0", "1", "2"):
        observed = counts["by_source_known_corners"][group]["envelope_area_ratio"]
        audited = independent["counts"]["by_source_known_corners"][group]["envelope_area_ratio"]
        for key in ("median", "maximum"):
            check(math.isclose(observed[key], audited[key], rel_tol=1e-9, abs_tol=2e-9),
                  "Independent enclosure geometry differs: " + group + "/" + key)
        case = cases[group]
        check(case["retained"] and not case["box_clipped"] and
              case["geometry"]["envelope_area_ratio"] == observed["maximum"],
              "The stated maximum must occur in a retained, unclipped presentation")
    return summary, {
        "status": "completed_cached_analysis_independently_verified",
        "summary": binding(folder / "summary.json"),
        "producer_receipt": binding(folder / "validation.json"),
        "independent_receipt": binding(folder / "independent-validation.json"),
        "independent_verifier": binding(folder / "verify-independent.py"),
        "source": source, "counts": counts,
        "fresh_transform_calls": 0, "model_forwards": 0, "optimizer_updates": 0,
        "scope": "Exact current training cohort selected from three previously executed diagnostic draws. "
                 "Both receipts and every input/output dependency are rebound. The document gate does not repeat the calculation.",
    }


def numeric(value):
    """Match the same integer with or without ordinary thousands separators."""
    words = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
             6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
    variants = [str(value), re.escape(f"{value:,}")]
    if value in words:
        variants.append(words[value])
    return r"(?<![\w,])(?:" + "|".join(variants) + r")(?![\w,])"


def verify_manuscript(args, summary):
    text, previous = args.source.read_text(), args.previous_source.read_text()
    current_tables, old_tables = tables(text), tables(previous)
    check(current_tables == old_tables and len(current_tables) == 17,
          "All 17 historical table bodies must remain byte-identical and in order")
    equations = re.findall(r"\$\$[\s\S]*?\$\$", text)
    check(equations == re.findall(r"\$\$[\s\S]*?\$\$", previous) and len(equations) == 6,
          "The six historical editable equations changed")
    check(list(map(int, re.findall(r"^Table (\d+)\.", text, re.M))) == list(range(1, 18)),
          "Table numbering differs")
    refs, old_refs = references(text), references(previous)
    check(len(old_refs) == 31 and all(refs.get(k) == v for k, v in old_refs.items()),
          "The 31 historical bibliography entries changed")
    check(sorted(refs) == list(range(1, 33)) and "Kalra" in refs[32] and
          "towards rotation invariance in object detection" in refs[32].lower(),
          "Expected the rotation-annotation paper as reference 32")
    bibliography = read(args.repo / "docs/thesis/bibliography-fyp-i.json")["entries"]
    check(refs == {r["reference_number"]: r["ieee_entry"] for r in bibliography},
          "Manuscript and bibliography catalog differ")
    first = list(dict.fromkeys(map(int, re.findall(r"\[(\d+)\]", text.split("## 10 References\n", 1)[0]))))
    check(first == list(range(1, 33)), "IEEE first-citation order differs")
    requirements = (args.repo / "docs/thesis/requirements.md").read_text()
    check(";" not in text and ";" not in requirements, "Semicolons are forbidden")
    visible = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    check(not re.search(r"github|PR\s*#?\d+|\br\d{2}\b", visible, re.I),
          "Internal project identifiers belong outside the manuscript")
    check(not re.search(r"^#+ .*acknowledg", text, re.M | re.I), "Acknowledgements should be omitted")
    headings = re.findall(r"^#{2,3} (\d+(?:\.\d+)*) (.+)$", text, re.M)
    check(len({n for n, _ in headings}) == len(headings), "Duplicate decimal heading")
    check(150 <= len(chapter(text, 1).split()) <= 300, "Abstract must contain 150–300 words")
    figs = list(map(int, re.findall(r"^Figure (\d+)\.", text, re.M)))
    check(figs == [1], "The inherited figure inventory changed")
    found = re.search(r"(?ms)^### 7\.14 [^\n]+\n(.*?)(?=^#{2,3} |\Z)", text)
    check(found is not None, "Completed current-cohort result section 7.14 is missing")
    section = re.sub(r"\s+", " ", found.group(1))
    c = summary["counts"]
    transitions = c["known_corner_transitions"]
    claims = {
        "current_photographs": (137, r"(?:training )?photographs"),
        "image_presentations": (c["image_presentations"], r"(?:transformed |image )*(?:views|presentations)"),
        "object_presentations": (c["object_presentations"], r"(?:source-front |front |object )*presentations"),
        "retained_clipped": (c["retained_clipped"], r"(?:retained |clipped )*(?:boxes|rectangles)"),
        "complete_to_incomplete": (transitions["2->0"] + transitions["2->1"],
                                   r"retained source-complete presentations"),
        "complete_to_one_known": (transitions["2->1"], r"with one known corner"),
        "complete_to_zero_known": (transitions["2->0"], r"with neither"),
        "empty_image_presentations": (c["empty_image_presentations"], r"empty-image presentations"),
    }
    for name, (number, phrase) in claims.items():
        check(re.search(numeric(number) + r"[ -]+" + phrase, section, re.I),
              "Current-cohort source claim missing or inconsistent: " + name)
    check(re.search(r"(?:retains|retained)\s+" + numeric(c["retained"]) + r"\s+front presentations", section, re.I),
          "Retained-presentation claim differs")
    check(re.search(r"(?:removed|removes|removal of)\s+" + numeric(c["removed"]), section, re.I) or
          re.search(numeric(c["removed"]) + r"\s+(?:presentations|fronts)[^.!?]{0,35}\bremoved", section, re.I),
          "Removed-presentation claim differs")
    check(re.search(numeric(c["removed_zero_clipped_box_area"]) + r"[^.!?]{0,75}\bzero\b", section, re.I),
          "Zero-area removal claim differs")
    check(re.search(numeric(c["removed_positive_clipped_box_area"]) + r"[^.!?]{0,75}\b(?:slivers|positive)\b", section, re.I),
          "Positive-area removal claim differs")
    check(re.search(r"\b(?:cached|recorded|reusing)\b", section, re.I) and "142" in section and
          re.search(r"\b(?:three|3)\b", section), "Cached predecessor/sample scope is missing")
    median_text = re.search(
        r"median ratio of enclosing-box area to transformed source-rectangle area is "
        r"(\d+\.\d{3}), (\d+\.\d{3}) and (\d+\.\d{3}) for zero, one and two known corners respectively", section)
    maximum_text = re.search(r"corresponding maxima are (\d+\.\d{3}), (\d+\.\d{3}) and (\d+\.\d{3})", section)
    check(median_text is not None and maximum_text is not None, "Enclosure ratio claims or group order are missing")
    geometry_claims = {}
    for key, found in (("median", median_text), ("maximum", maximum_text)):
        expected = tuple(f"{c['by_source_known_corners'][group]['envelope_area_ratio'][key]:.3f}"
                         for group in ("0", "1", "2"))
        check(found.groups() == expected, "Rounded enclosure ratio claim differs: " + key)
        geometry_claims[key] = list(expected)
    check("Before clipping" in section and "retained, unclipped presentation" in section and
          "rectangle geometry, not visible cassette material or recognition accuracy" in section,
          "Enclosure ratio scope is incomplete")
    return {
        "source_tables": current_tables, "references": refs, "first_citations": first,
        "headings": headings, "figures": len(figs), "abstract_words": len(chapter(text, 1).split()),
        "whitespace_words": len(text.split()), "source_sha256": sha(args.source),
        "cohort_claims": {name: value for name, (value, _) in claims.items()},
        "geometry_claims": geometry_claims,
    }


def verify_new_review(args):
    review = read(args.technical_review)
    check(review["report_source_sha256"] == sha(args.source), "Technical review source changed")
    check(NEW_REVIEW_TOPICS <= set(review["checks"]), "Current-cohort technical review is incomplete")
    check(all(review["checks"][key]["status"] in {"pass", "passed"} for key in NEW_REVIEW_TOPICS),
          "Current-cohort technical review has an unresolved issue")
    required = {os.path.relpath(args.cohort_evidence / name, args.repo)
                for name in ("summary.json", "independent-validation.json", "protocol.json")}
    check(required <= set(review["inputs_sha256"]), "Technical review does not bind current-cohort evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    for name in ("source", "previous-validation", "previous-source", "cohort-evidence", "docx", "pdf",
                 "qa-dir", "headings-manifest", "page-map", "equation-review", "technical-review", "output"):
        parser.add_argument("--" + name, type=Path)
    for name in ("expected-source", "expected-docx", "expected-pdf"):
        parser.add_argument("--" + name)
    parser.add_argument("--page-review", type=Path, action="append", default=[])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    base = args.repo / "docs/thesis"
    defaults = {
        "source": base / "report.md", "previous_validation": base / "history/report-validation-r79.json",
        "previous_source": base / "history/report-r79.md", "cohort_evidence": base / "evidence/current-augmentation-r80",
        "technical_review": base / "evidence/report-r80/technical-review.json",
        "output": base / "report-validation-fyp-i.json",
    }
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    # Retain the existing mechanism-review topic in the generic document gate.
    args.mechanism_receipt = base / "evidence/occlusion-intrusion-r79/validation.json"
    prior, history = verify_history(args)
    summary, cohort = verify_cohort(args)
    manuscript = verify_manuscript(args, summary)
    if args.prepare_only:
        print(json.dumps({"status": "preflight_passed", "source_sha256": manuscript["source_sha256"],
                          "historical_bindings_rehashed": len(prior["evidence_sha256"]),
                          "tables": 17, "equations": 6, "references": 32,
                          "cached_cohort_status": cohort["status"],
                          "final_document_validation_performed": False, "output_written": False}, indent=2))
        return
    verify_new_review(args)
    document = verify_document(args, manuscript)
    evidence = dict(prior["evidence_sha256"])
    extras = [args.previous_validation, args.previous_source, Path(__file__), args.equation_review,
              args.technical_review, args.repo / "scripts/audit_current_augmentation_r80.py",
              base / "research-current-augmentation-r80.md"]
    extras.extend(p for folder in (args.cohort_evidence, args.technical_review.parent)
                  for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for path in sorted(set(extras)):
        relative, expected = os.path.relpath(path, base), sha(path)
        check(relative not in evidence or evidence[relative] == expected,
              "Inherited binding would be overwritten: " + relative)
        evidence[relative] = expected
    result = {
        "schema": "fyp-i-report-validation-v22", "status": "passed",
        "validated_at": datetime.now(timezone.utc).isoformat(), "timezone": "UTC",
        "title": read(args.headings_manifest)["title"], "audience": prior["audience"],
        "report_source_sha256": document["source_sha256"], "docx_filename": args.docx.name,
        "docx_sha256": document["docx"]["sha256"], "docx_bytes": document["docx"]["bytes"],
        "rendered_pdf_sha256": document["pdf"]["sha256"], "rendered_pdf_bytes": document["pdf"]["bytes"],
        "validator_sha256": sha(Path(__file__)),
        "document_helper_sha256": sha(args.repo / "scripts/verify_thesis_report_r79.py"),
        "source_builder_sha256": sha(args.repo / "scripts/build_thesis_docx_r56.py"),
        "bibliography_sha256": sha(base / "bibliography-fyp-i.json"),
        "requirements_sha256": sha(base / "requirements.md"),
        "pages": document["pages"], "abstract_words": manuscript["abstract_words"],
        "complete_markdown_whitespace_words": manuscript["whitespace_words"],
        "decimal_headings_in_contents": len(manuscript["headings"]),
        "first_citation_numbers": manuscript["first_citations"],
        "bibliography_reference_numbers": sorted(manuscript["references"]),
        "numbered_major_equations": 6, "equation_layout_rows": 6, "figures": manuscript["figures"],
        "tables": 17, "acknowledgements_included": False,
        "heading_page_map": document["heading_page_map"], "document_validation": document,
        "previous_validation": os.path.relpath(args.previous_validation, base),
        "previous_validation_sha256": sha(args.previous_validation),
        "previous_evidence_files_rechecked": len(prior["evidence_sha256"]),
        "historical_evidence": history, "cached_current_training_exposure": cohort,
        "current_source_numeric_bindings": {"counts": manuscript["cohort_claims"],
                                            "enclosure_ratios": manuscript["geometry_claims"]},
        "editorial_revision": {"prior_tables_preserved": 17, "prior_equations_preserved": 6,
                               "prior_bibliography_entries_preserved": 31, "new_reference_numbers": [32]},
        "evidence_sha256": evidence, "fresh_transform_calls": 0, "model_forwards": 0, "optimizer_updates": 0,
        "limits": ["Historical scientific files are rehashed. Historical raw archives and model runs are not repeated.",
                   "The current-cohort analysis retains old diagnostic draws and seeds. It does not reconstruct historical training.",
                   "Rectangle-envelope measurements do not measure physical material or recognition improvement.",
                   "Native Word XML and reviewed PDF/PNG pages do not constitute a Microsoft Word device test."],
    }
    check(sha(args.source) == args.expected_source and sha(args.docx) == args.expected_docx and
          sha(args.pdf) == args.expected_pdf, "Final document artifacts changed during validation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "passed", "receipt": str(args.output), "receipt_sha256": sha(args.output),
                      "pages": document["pages"], "tables": 17, "equations": 6, "references": 32,
                      "historical_bindings_preserved": len(prior["evidence_sha256"]),
                      "total_evidence_bindings": len(evidence)}, indent=2))


if __name__ == "__main__":
    main()

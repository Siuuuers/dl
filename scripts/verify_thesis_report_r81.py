#!/usr/bin/env python3
"""Bind the spatial-enhancement revision to R80 and its final scientific receipts.

The unchanged R79 helper verifies native Word, rendered contents/equations/tables
and actual page reviews. This adapter preserves inherited evidence and checks the
new analysis, without repeating model inference or historical experiments.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

from verify_thesis_report_r79 import (
    binding, chapter, check, read, references, sha, table_cells, tables, verify_document,
)


PREVIOUS_RECEIPT_SHA256 = "a47454dd59bcc87a48b57db0e2016a98609f3f66e26942a72a4c22700a25ed01"
PREVIOUS_SOURCE_SHA256 = "bdfd1e1f7190735e507720ca41e3888ed69d077596b90ead7d62ad7e61005e92"
PROBE_SOURCE_COMMIT = "f67e638fb26a7df240e733ab276b432d11fb5617"
PROBE_DRIVER_SHA256 = "25910597c5d078ed985a53737fa02e462bc4e8d24376b5bbbb1965ae50e3d99e"
CHECKPOINTS = ("r76_native_decay", "r76_constant_many", "r77_native_decay", "r77_constant_many")
TREATMENTS = ("identity", "global_curve", "local_curve")
NEW_REVIEW_TOPICS = {
    "moving_camera_and_spatial_scope", "spatial_brightness_denominators",
    "bounded_curve_and_recipe_confounding", "local_enhancement_results_and_controls",
}


def subsection(text, number):
    found = re.search(r"(?ms)^### " + re.escape(number) + r" [^\n]+\n(.*?)(?=^#{2,3} |\Z)", text)
    check(found is not None, "Missing subsection " + number)
    return found.group(1).strip()


def verify_history(args):
    base = args.repo / "docs/thesis"
    prior = read(args.previous_validation)
    check(sha(args.previous_validation) == PREVIOUS_RECEIPT_SHA256 and prior["status"] == "passed",
          "Immutable R80 validation receipt differs")
    check(sha(args.previous_source) == prior["report_source_sha256"] == PREVIOUS_SOURCE_SHA256,
          "Immutable R80 source snapshot differs")
    check((prior["tables"], prior["numbered_major_equations"],
           len(prior["bibliography_reference_numbers"])) == (17, 6, 32),
          "Unexpected R80 document inventory")
    check(len(prior["evidence_sha256"]) == 621, "Unexpected R80 scientific inventory")
    for relative, expected in prior["evidence_sha256"].items():
        check(sha(base / relative) == expected, "Inherited scientific evidence changed: " + relative)
    predecessor = args.repo / "scripts/verify_thesis_report_r80.py"
    helper = args.repo / "scripts/verify_thesis_report_r79.py"
    check(sha(predecessor) == prior["validator_sha256"] and
          sha(helper) == prior["document_helper_sha256"], "Historical validation code changed")
    ancestor_path = base / prior["previous_validation"]
    ancestor = read(ancestor_path)
    check(sha(ancestor_path) == prior["previous_validation_sha256"] and ancestor["status"] == "passed",
          "R80 to R79 receipt link differs")
    check(all(prior["evidence_sha256"].get(k) == v for k, v in ancestor["evidence_sha256"].items()),
          "R80 does not preserve its preceding scientific inventory")
    return prior, {"receipt": binding(args.previous_validation, base),
                   "source_snapshot": binding(args.previous_source, base),
                   "repository_evidence_files_rehashed": len(prior["evidence_sha256"]),
                   "immediate_ancestor_receipt": binding(ancestor_path, base),
                   "predecessor_validator": binding(predecessor, base),
                   "document_helper": binding(helper, base),
                   "historical_experiments_reexecuted": False,
                   "historical_raw_archives_revalidated": False}


def verify_manuscript(args):
    text, previous = args.source.read_text(), args.previous_source.read_text()
    current_tables, old_tables = tables(text), tables(previous)
    check(len(old_tables) == 17 and len(current_tables) in {17, 18}, "Unexpected table inventory")
    mapping, cursor = {}, 0
    for old_number, old_table in enumerate(old_tables, 1):
        candidates = [i for i in range(cursor, len(current_tables)) if current_tables[i] == old_table]
        check(candidates, "Historical table body changed or reordered: " + str(old_number))
        cursor = candidates[0] + 1
        mapping[old_number] = cursor
    new_numbers = sorted(set(range(1, len(current_tables) + 1)) - set(mapping.values()))
    equations = re.findall(r"\$\$[\s\S]*?\$\$", text)
    check(equations == re.findall(r"\$\$[\s\S]*?\$\$", previous) and len(equations) == 6,
          "The six historical equations changed")
    check(subsection(text, "7.14") == subsection(previous, "7.14"),
          "Completed current-training-cohort subsection 7.14 changed")
    check(list(map(int, re.findall(r"^Table (\d+)\.", text, re.M))) == list(range(1, len(current_tables) + 1)),
          "Table numbering differs")
    refs, old_refs = references(text), references(previous)
    check(len(old_refs) == 32 and all(refs.get(k) == v for k, v in old_refs.items()),
          "The 32 historical bibliography entries changed")
    check(sorted(refs) == list(range(1, 35)) and "LIME" in refs[33] and
          "zero-reference deep curve estimation" in refs[34].lower(),
          "Expected LIME and Zero-DCE as references 33 and 34")
    catalog = read(args.repo / "docs/thesis/bibliography-fyp-i.json")["entries"]
    check(refs == {entry["reference_number"]: entry["ieee_entry"] for entry in catalog},
          "Manuscript and bibliography catalog differ")
    first = list(dict.fromkeys(map(int, re.findall(r"\[(\d+)\]", text.split("## 10 References\n", 1)[0]))))
    check(first == list(range(1, 35)), "IEEE first-citation order differs")
    requirements = (args.repo / "docs/thesis/requirements.md").read_text()
    check(";" not in text and ";" not in requirements, "Semicolons are forbidden")
    visible = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    check(not re.search(r"github|PR\s*#?\d+|\br\d{2}\b", visible, re.I),
          "Internal identifiers belong outside the manuscript")
    check(not re.search(r"^#+ .*acknowledg", text, re.M | re.I), "Acknowledgements should be omitted")
    headings = re.findall(r"^#{2,3} (\d+(?:\.\d+)*) (.+)$", text, re.M)
    check(len(headings) == len({number for number, _ in headings}) == 40,
          "Expected 40 unique decimal headings")
    check(150 <= len(chapter(text, 1).split()) <= 300, "Abstract must contain 150–300 words")
    figures = list(map(int, re.findall(r"^Figure (\d+)\.", text, re.M)))
    check(figures == [1], "The inherited figure inventory changed")
    return {"source_tables": current_tables, "references": refs, "first_citations": first,
            "headings": headings, "figures": len(figures), "table_map": mapping,
            "new_table_numbers": new_numbers, "abstract_words": len(chapter(text, 1).split()),
            "whitespace_words": len(text.split()), "source_sha256": sha(args.source),
            "new_section": subsection(text, "7.15")}


def verify_spatial_evidence(args):
    folder = args.spatial_evidence
    summary, protocol = read(folder / "summary.json"), read(folder / "protocol.json")
    receipt, outputs = read(folder / "preservation.json"), read(folder / "output-hashes.json")
    check(summary["schema"] == "local-spatial-brightness-r81-exploratory-result-v1" and
          summary["status"] == "complete" and receipt["schema"] == "spatial-brightness-r81-preservation-v1" and
          receipt["status"] == "passed", "Spatial brightness evidence is incomplete")
    check(receipt["original_output_hash_manifest_verified"] and receipt["contact_sheet_visually_reviewed"],
          "Spatial evidence preservation or contact-sheet review is incomplete")
    check(len(outputs) == 10 and set(receipt["machine_artifacts_copied_unchanged_sha256"]) ==
          set(outputs) | {"output-hashes.json"}, "Spatial output inventory differs")
    for name, expected in receipt["machine_artifacts_copied_unchanged_sha256"].items():
        check(sha(folder / name) == expected, "Preserved spatial artifact changed: " + name)
    for name, expected in outputs.items():
        check(receipt["machine_artifacts_copied_unchanged_sha256"][name] == expected,
              "Spatial output/preservation binding differs: " + name)
    check(sha(folder / "findings.md") == receipt["findings_preserved_sha256"], "Spatial findings changed")
    check(sha(args.repo / receipt["driver_path"]) == receipt["driver_sha256"] == summary["script_sha256"],
          "Spatial audit source changed")
    for name, expected in summary["inputs_sha256"].items():
        check(sha(args.repo / name) == expected, "Spatial source dependency changed: " + name)
    check(len(summary["images"]) == summary["validation"]["images"] == 20 and
          sum(image["fronts"] for image in summary["images"]) == summary["validation"]["fronts"] == 658,
          "Spatial photograph/reference inventory differs")
    for row in summary["images"]:
        check(row["width"] == 1280 and row["height"] == 720 and
              sha(args.repo / row["label_path"]) == row["label_sha256"], "Spatial label identity differs")
    check(protocol["model_forwards"] == protocol["optimizer_updates"] == protocol["annotation_changes"] ==
          summary["validation"]["model_forwards"] == summary["validation"]["optimizer_updates"] ==
          receipt["model_forwards"] == receipt["annotation_changes"] == 0,
          "Spatial description must retain its cached-outcome scope")
    check(summary["validation"]["cached_runs"] == 4 and summary["validation"]["cached_per_image_miss_counts_verified"],
          "Spatial cached-outcome membership differs")
    return summary, {"summary": binding(folder / "summary.json"), "protocol": binding(folder / "protocol.json"),
                     "preservation": binding(folder / "preservation.json"),
                     "scope": "Preserved descriptive pixel measurements joined to four existing identity outcomes. "
                              "The document gate rehashes source/output evidence, without repeating the pixel calculation.",
                     "model_forwards": 0, "optimizer_updates": 0}


def numeric(value):
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
             "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
             "nineteen", "twenty")
    spellings = [str(value)]
    if 0 <= value < len(words):
        spellings.append(words[value])
    elif value == 24:
        spellings.append("twenty-four")
    return r"(?<![\w,])(?:" + "|".join(map(re.escape, spellings)) + r")(?!\w|,\d)"


def verify_spatial_claims(manuscript, spatial):
    section = re.sub(r"\s+", " ", manuscript["new_section"])
    comparisons = spatial["bottom_minus_top_by_photo"]
    whole, union = comparisons["all_pixels"], comparisons["reference_rectangle_union"]
    paired = spatial["target_brightness_paired_by_photo_and_known_corners"]
    bands = spatial["target_strata"]["all"]["by_center_band"]
    complete = spatial["target_strata"]["2"]["by_center_band"]
    bottom = complete["bottom"]
    checkpoints = spatial["validation"]["cached_runs"]
    n_photos = spatial["validation"]["images"]
    check(whole["bottom_minus_top"]["n"] == n_photos and whole["missing_photos"] == 0,
          "Whole-photo spatial denominator differs")
    check(union["bottom_darker"] == union["bottom_minus_top"]["n"] and
          union["bottom_minus_top"]["n"] + union["missing_photos"] == n_photos,
          "Reference-union eligibility or all-eligible direction differs")
    check(sum(bands[name]["any_run_missed"] for name in ("top", "middle", "bottom")) ==
          spatial["unique_ever_missed"], "Distinct ever-missed location counts do not partition the union")
    check(bottom["any_run_missed"] == bottom["all_four_runs_missed"] == bottom["missed_presentations"] == 0 and
          len(bottom["misses_by_run"]) == checkpoints and not any(bottom["misses_by_run"].values()),
          "A complete lower-third reference was missed by a cached checkpoint")
    check(all(bottom["reference_region_brightness_median"]["median"] <
              complete[name]["reference_region_brightness_median"]["median"] for name in ("top", "middle")),
          "Lower complete-front brightness characterization differs")
    expressions = {
        "whole_bottom_darker": r"whole lower third is below the upper third in " +
            numeric(whole["bottom_darker"]) + r" of the " + numeric(n_photos) + r" photographs",
        "reference_union_bottom_darker": r"lower value in all " + numeric(union["bottom_darker"]) +
            r" photographs with reference pixels in both outer thirds",
        "complete_paired_direction": numeric(paired["2"]["bottom_darker"]) + r" of " +
            numeric(paired["2"]["bottom_minus_top"]["n"]) + r" eligible photographs for complete fronts",
        "one_corner_paired_direction": numeric(paired["1"]["bottom_darker"]) + r" of only " +
            numeric(paired["1"]["bottom_minus_top"]["n"]) + r" for one-corner fronts",
        "distinct_ever_missed": numeric(spatial["unique_ever_missed"]) +
            r" distinct fronts are missed by at least one of the " + numeric(checkpoints) + r" unchanged checkpoints",
        "ever_missed_locations": numeric(bands["top"]["any_run_missed"]) + r" in the upper third, " +
            numeric(bands["middle"]["any_run_missed"]) + r" in the middle and " +
            numeric(bands["bottom"]["any_run_missed"]) + r" in the lower third",
        "all_complete_bottom_detected": r"All " + numeric(bottom["fronts"]) +
            r" complete fronts centred in the lower third are detected by all " + numeric(checkpoints) + r" checkpoints",
    }
    for name, expression in expressions.items():
        check(re.search(expression, section, re.I), "Spatial manuscript claim missing or inconsistent: " + name)
    median = f"{union['bottom_minus_top']['median']:.2f}"
    signed_median = re.escape(median).replace(r"\-", "[-−]")
    if median.startswith("-"):
        signed_median = "[-−]" + re.escape(median[1:])
    check(re.search(r"median of these within-photograph differences is " + signed_median +
                    r" units on the stored zero-to-255 scale", section), "Rounded reference-union difference differs")
    check("Reference rectangles are not material masks" in section and
          "holding corner availability constant" in section and
          "does not establish a common lighting cause" in section,
          "Spatial material-mask, grouping or causal scope is missing")
    return {"whole_photo_comparison": {"eligible": n_photos, "bottom_darker": whole["bottom_darker"]},
            "reference_rectangle_union": {"eligible": union["bottom_minus_top"]["n"],
                                          "bottom_darker": union["bottom_darker"],
                                          "unavailable": union["missing_photos"], "rounded_median_difference": median},
            "within_photo_same_corner_groups": {
                group: {"eligible": paired[group]["bottom_minus_top"]["n"], "bottom_darker": paired[group]["bottom_darker"]}
                for group in ("2", "1")},
            "ever_missed_distinct_fronts": spatial["unique_ever_missed"],
            "ever_missed_by_center_band": {name: bands[name]["any_run_missed"] for name in ("top", "middle", "bottom")},
            "complete_lower_third_fronts": bottom["fronts"], "complete_lower_third_misses": 0,
            "cached_checkpoints": checkpoints}


def verify_intervention(args, manuscript, spatial):
    protocol, prepared = verify_probe_preparation(args, spatial)
    folder = args.probe_evidence
    summary, source = read(folder / "summary.json"), read(folder / "source.json")
    independent = read(folder / "independent-validation.json")
    archived = read(folder / "archive-receipt.json")
    gates, calls = read(folder / "baseline-gates.json"), read(folder / "calls.json")
    check(independent["schema"] == "spatial-value-probe-r81-independent-return-v1" and
          independent["status"] == "passed", "Independent enhancement-return replay is incomplete")
    check(summary["schema"] == "spatial-value-probe-r81-result-v1" and
          summary["status"] in {"completed", "blocked_identity"}, "Enhancement return is incomplete")
    allowed = summary["status"] == "completed"
    check(independent["checkpoint_loads"] == independent["model_forwards_in_this_verification"] ==
          independent["optimizer_updates"] == 0 and not independent["methods"]["r81_measure_used"] and
          not independent["methods"]["r81_producer_imported"] and independent["methods"]["unchanged_r78_gate_and_measure_used"],
          "Independent replay method/scope differs")
    checks = independent["checks"]
    check(checks["all_unchanged_r78_gates"] == allowed and checks["archive_inventory_crc_and_all_inputs"] == "passed" and
          checks["source_files"] == 99 and checks["notebook_cells_and_logs_bound"] == 4 and
          checks["independent_pixel_arrays"] == checks["full_photometry_receipts"] == 60,
          "Independent source, pixel, gate or notebook coverage differs")
    if allowed:
        check(checks["outcome_comparisons"] == 96 and checks["case_states_compared"] == 63408 and
              checks["nonidentity_case_change_groups"] == 64 and checks["all_detection_and_5_10px_case_changes"] == "passed",
              "Independent outcome/case-change coverage is incomplete")
    check(summary["interpretation_allowed"] == independent["interpretation_allowed"] == allowed and
          summary["fresh_inference"] and not summary["training"] and not summary["automatic_promotion"] and
          summary["development_only"] and summary["treatments"] == list(TREATMENTS),
          "Enhancement interpretation or execution scope differs")
    check(source["commit"] == independent["source_commit"] == archived["source_commit"] == PROBE_SOURCE_COMMIT and
          source["driver_sha256"] == PROBE_DRIVER_SHA256, "Executed source pin differs")
    check(source["files_sha256"] == independent["source_files_sha256"] == prepared["source_files_sha256"],
          "Executed and independently reviewed source inventories differ")
    check(read(folder / "protocol.json") == protocol, "Executed enhancement protocol differs")
    check(sha(folder / "verify-independent.py") == independent["verifier_sha256"],
          "Independent return verifier changed")
    for name, expected in independent["outputs_sha256"].items():
        check(sha(folder / name) == expected, "Independently checked return artifact changed: " + name)
    required_outputs = {"summary.json", "source.json", "protocol.json", "runtime.json", "photometry.json",
                        "calls.json", "baseline-gates.json", "native-predictions.json.gz", "replay-details.json.gz"}
    check(required_outputs <= set(independent["outputs_sha256"]), "Independent output bindings are incomplete")
    check(independent["input_path_base"] == "archive_member" and independent["source_path_base"] == "repository_root" and
          independent["output_path_base"] == independent["archive_path_base"] == "return_evidence_directory",
          "Unknown independent hash path base")
    archive_path = folder / independent["archive_file"]
    check(sha(archive_path) == independent["archive_sha256"] == archived["archive"]["sha256"],
          "Completed enhancement archive changed")
    inventory = read(folder / "inventory.json")
    with ZipFile(archive_path) as archive:
        check(set(archive.namelist()) == set(inventory) | {"inventory.json"} and
              json.loads(archive.read("inventory.json")) == inventory, "Archive inventory differs")
        for name, desc in inventory.items():
            data = archive.read(name)
            check(len(data) == desc["bytes"] and hashlib.sha256(data).hexdigest() == desc["sha256"],
                  "Archive member changed: " + name)
        input_names = {name for name in inventory if name.startswith("inputs/")}
        check(set(independent["input_files_sha256"]) == input_names, "Independent input coverage is incomplete")
        for name, expected in independent["input_files_sha256"].items():
            check(inventory[name]["sha256"] == expected, "Independent archive-input binding differs: " + name)
        for name, expected in source["files_sha256"].items():
            check(inventory["source/" + name]["sha256"] == expected, "Archived executed source differs: " + name)
    for name, desc in archived["producer_members"].items():
        check(sha(folder / name) == desc["sha256"] and (folder / name).stat().st_size == desc["bytes"],
              "Copied producer member differs: " + name)
    check(gates == independent["identity_gates"] and set(gates) == set(CHECKPOINTS) and
          all(g["passed"] for g in gates.values()) == allowed,
          "Identity-gate disposition differs")
    for key, gate in gates.items():
        check(gate["tolerances"] == protocol["identity_tolerances"], "Identity tolerance changed: " + key)
        if gate["passed"]:
            check(not gate["failures"] and all(gate["maximum_drift"][name] <= limit
                  for name, limit in gate["tolerances"].items()), "Passed identity gate exceeds its tolerance")
    images = sorted(row["image"] for row in spatial["images"])
    check(independent["original_images_sha256"] == {row["image"]: row["sha256"] for row in spatial["images"]},
          "Independent return used different original photographs")
    controls = [[key, "identity", view, name] for key in CHECKPOINTS for name in images for view in ("original", "reflected")]
    treatments = [[key, treatment, view, name] for key in CHECKPOINTS for treatment in TREATMENTS[1:]
                  for name in images for view in ("original", "reflected")]
    check(calls == controls + (treatments if allowed else []) and summary["inference_calls"] == len(calls),
          "Actual call sequence differs from all-controls-first protocol")
    check(independent["inference_calls"] == {"total": len(calls), "controls": 160,
          "treatments": 320 if allowed else 0, "all_controls_first": True}, "Independent call accounting differs")
    expected_models = {key: protocol["returns"][key.split("_", 1)[0]]["models"][key.split("_", 1)[1]] for key in CHECKPOINTS}
    check(summary["model_sha256"] == expected_models, "Executed checkpoint identities differ")
    notebook = verify_notebook_execution(args, source, independent, allowed, len(calls))
    if allowed:
        check(set(summary["measurement"]) == set(CHECKPOINTS), "Completed checkpoint score coverage differs")
        for measurement in summary["measurement"].values():
            check(set(measurement["references"]) == set(protocol["references"]["counts"]), "Scored reference coverage differs")
            for arms in measurement["references"].values():
                check(set(arms) == set(TREATMENTS) and all(set(outputs) == {"original", "two_view"}
                      for outputs in arms.values()), "Scored treatment/output coverage differs")
        rows = bind_primary_table(manuscript, summary)
        numeric_claims = verify_completed_claims(args, manuscript, rows, independent, spatial)
    else:
        check(not summary["measurement"] and not independent["primary_two_view_rows"] and
              not manuscript["new_table_numbers"], "Blocked inference must not produce a treatment result table")
        check(re.search(r"identity.{0,30}(?:failed|did not pass)", manuscript["new_section"], re.I) and
              re.search(r"(?:no treatment|treatments were not|treatment inference did not)", manuscript["new_section"], re.I),
              "Blocked study must explicitly deny treatment interpretation")
        rows = []
        numeric_claims = {"completed_treatment_inference": False, "treatment_calls": 0}
    return {"status": summary["status"], "interpretation_allowed": allowed,
            "summary": binding(folder / "summary.json"), "independent_receipt": binding(folder / "independent-validation.json"),
            "archive": binding(archive_path), "source_files_sha256": source["files_sha256"],
            "inference_calls": independent["inference_calls"], "primary_table_rows": rows,
            "source_numeric_bindings": numeric_claims,
            "notebook_execution": notebook, "model_inference_repeated_by_document_validator": False}


def verify_notebook_execution(args, source, independent, allowed, calls):
    folder = args.probe_evidence
    receipt = read(folder / "notebook-execution.json")
    original_path = args.repo / "notebooks/baomai_spatial_value_probe_r81.ipynb"
    executed_path = folder / "executed-notebook.ipynb"
    check(receipt["schema"] == "spatial-value-probe-r81-notebook-execution-v1" and receipt["status"] == "passed" and
          receipt["source_notebook_code_unchanged"] and receipt["unchanged_code_cells_executed"] == 4,
          "All four actual unchanged notebook cells must pass")
    check(receipt["source_commit"] == source["commit"] and receipt["driver_sha256"] == source["driver_sha256"] and
          receipt["archive"]["sha256"] == independent["archive_sha256"] and receipt["inference_calls"] == calls and
          receipt["interpretation_allowed"] == allowed and not receipt["training"], "Notebook execution scope differs")
    check(sha(original_path) == receipt["notebook_sha256"] and sha(executed_path) == receipt["executed_notebook_sha256"] and
          sha(folder / "execution.log") == receipt["combined_log_sha256"], "Notebook execution artifacts changed")
    original, executed = read(original_path), read(executed_path)
    code_cells = [i for i, cell in enumerate(original["cells"]) if cell["cell_type"] == "code"]
    check(len(code_cells) == len(receipt["cells"]) == 4, "Actual notebook cell coverage differs")
    for count, (index, record) in enumerate(zip(code_cells, receipt["cells"]), 1):
        before, after = original["cells"][index], executed["cells"][index]
        code = "".join(before["source"]) if isinstance(before["source"], list) else before["source"]
        check(before["source"] == after["source"] and record["cell_index"] == index and record["status"] == "passed" and
              after["execution_count"] == record["execution_count"] == count and
              hashlib.sha256(code.encode()).hexdigest() == record["code_sha256"] and
              all(output.get("output_type") != "error" for output in after["outputs"]),
              "Actual notebook cell failed or changed")
    return {"receipt": binding(folder / "notebook-execution.json"), "notebook": binding(original_path),
            "executed_copy": binding(executed_path), "actual_code_cells_passed": 4}


def verify_probe_preparation(args, spatial):
    folder = args.repo / "docs/thesis/evidence/spatial-value-probe-r81"
    protocol = read(folder / "protocol.json")
    focused = read(folder / "prepublication-validation.json")
    independent = read(folder / "independent-source-validation.json")
    check(protocol["schema"] == "spatial-value-probe-r81-protocol-v1" and
          protocol["treatments"] == list(TREATMENTS) and protocol["identity_treatment"] == "identity" and
          protocol["views"] == ["original", "reflected"] and protocol["image_geometry"] == [1280, 720],
          "Fixed enhancement treatment/view/geometry contract differs")
    check(protocol["parameters"] == {
        "alpha": 0.5, "gaussian_sigma_x_px": 32.0, "gaussian_sigma_y_px": 32.0,
        "gaussian_kernel": [193, 193], "gaussian_border": "BORDER_REFLECT_101",
        "mask_low": 0.25, "mask_high": 0.75, "mask": "u=clip((0.75-L)/0.5,0,1); m=3*u**2-2*u**3"},
        "Fixed enhancement parameters differ")
    check(protocol["inference_calls"] == {"identity": 160, "nonidentity": 320, "total_if_gate_passes": 480} and
          not protocol["training"] and not protocol["automatic_promotion"] and protocol["development_only"] and
          not protocol["transform"]["annotation_access"] and not protocol["transform"]["image_geometry_changed"],
          "Enhancement execution scope differs")
    inherited = read(args.repo / "docs/thesis/evidence/intensity-probe-r78/protocol.json")
    for key in ("inference", "scoring", "references", "identity_tolerances", "identity_gate", "packages", "inference_source_sha256"):
        check(protocol[key] == inherited[key], "Inherited enhancement setting changed: " + key)
    check(focused["schema"] == "spatial-value-probe-r81-prepublication-validation-v1" and
          focused["status"] == "passed" and not focused["fresh_inference"] and not focused["training"],
          "Focused transform/source validation failed")
    check(independent["schema"] == "spatial-value-probe-r81-independent-source-validation-v1" and
          independent["status"] == "passed" and independent["checkpoint_loads"] ==
          independent["model_forwards"] == independent["optimizer_updates"] == 0,
          "Independent source review must retain its non-inference scope")
    check(sha(folder / "verify-independent-source.py") == independent["verifier_sha256"] and
          sha(folder / "prepublication-validation.json") == independent["focused_validation_sha256"] and
          sha(folder / "protocol.json") == independent["protocol_sha256"], "Prepared source receipts changed")
    check(sha(args.repo / "scripts/run_spatial_value_probe_r81.py") == independent["driver_sha256"] ==
          PROBE_DRIVER_SHA256, "Published enhancement driver changed")
    for name, expected in independent["source_files_sha256"].items():
        check(sha(args.repo / name) == expected, "Prepared enhancement dependency changed: " + name)
    check(independent["checks"]["global_local_strength_confound_recorded"] is True and
          independent["checks"]["all_twenty_independent_gaussian_and_quantized_pixel_checks"] == "passed" and
          independent["checks"]["independent_control_and_treatment_call_plan"] ==
          {"controls": 160, "treatments_after_pass_only": 320}, "Prepared independent coverage differs")
    images = {row["image"]: row for row in spatial["images"]}
    check(set(independent["images"]) == set(images), "Prepared enhancement photograph membership differs")
    for name, row in independent["images"].items():
        check(row["original_sha256"] == images[name]["sha256"] and
              set(row["independent_pixel_hashes"]) == set(TREATMENTS), "Prepared original/pixel coverage differs")
    return protocol, independent


def bind_primary_table(manuscript, summary):
    check(manuscript["new_table_numbers"] == [16] and len(manuscript["source_tables"]) == 18,
          "Completed intervention requires one new Table 16")
    table = table_cells(manuscript["source_tables"][15])
    check(table[0] == ["Seed and schedule", "Treatment", "Misses", "Extras", "Duplicates", "Other extras",
                       "Within 5 pixels", "Within 10 pixels"] and len(table) == 13,
          "Expected all twelve primary treatment rows and joint outcome columns")
    models = {"46, native decay": "r76_native_decay", "46, constant": "r76_constant_many",
              "47, native decay": "r77_native_decay", "47, constant": "r77_constant_many"}
    treatments = {"Identity": "identity", "Global curve": "global_curve", "Local curve": "local_curve"}
    bound, seen = [], set()
    for row in table[1:]:
        check(len(row) == 8 and row[0] in models and row[1] in treatments, "Ambiguous treatment table identity")
        key, treatment = models[row[0]], treatments[row[1]]
        check((key, treatment) not in seen, "Repeated primary enhancement row")
        seen.add((key, treatment))
        result = summary["measurement"][key]["references"]["r73"][treatment]["two_view"]
        detection, pairs = result["detection"], result["pairs"]
        expected = [detection["fn"], detection["fp"], detection["duplicate_fp"],
                    detection["fp"] - detection["duplicate_fp"], pairs["within5"], pairs["within10"]]
        check([int(value) for value in row[2:]] == expected, "Primary enhancement table differs: " + str((key, treatment)))
        check(pairs["eligible"] == 583 and detection["tp"] + detection["fn"] == 658,
              "Primary enhancement denominators differ")
        bound.append({"checkpoint": key, "treatment": treatment, "reference": "r73", "output": "two_view",
                      "misses": expected[0], "extras": expected[1], "duplicates": expected[2], "other_extras": expected[3],
                      "pair5": expected[4], "pair10": expected[5], "pair_denominator": pairs["eligible"]})
    check(seen == {(key, treatment) for key in CHECKPOINTS for treatment in TREATMENTS},
          "Primary enhancement table is not exhaustive")
    return bound


def verify_completed_claims(args, manuscript, bound_rows, independent, spatial):
    rows = independent["primary_two_view_rows"]
    mapped = {(row["checkpoint"], row["treatment"]): row for row in rows}
    check(len(rows) == len(mapped) == 12 and set(mapped) == {(key, treatment) for key in CHECKPOINTS for treatment in TREATMENTS},
          "Independent primary row membership differs")
    fields = {"misses": "fn", "extras": "fp", "duplicates": "duplicate_fp", "other_extras": "other_fp",
              "pair5": "pair_within5", "pair10": "pair_within10", "pair_denominator": "pair_eligible"}
    for bound in bound_rows:
        row = mapped[bound["checkpoint"], bound["treatment"]]
        check(row["reference"] == "r73" and row["output"] == "two_view" and row["fronts"] == 658 and
              all(bound[name] == row[source_name] for name, source_name in fields.items()),
              "Primary source table differs from independent replay")
    section = re.sub(r"\s+", " ", manuscript["new_section"])
    for phrase in ("strength 0.5 throughout", "193-by-193-pixel kernel", "standard deviation 32 pixels",
                   "normalized brightness values 0.25 and 0.75", "Original image coordinates are preserved",
                   "All 160 unchanged-image control calls preserve the archived discrete decisions",
                   "continuous differences within the fixed numeric tolerances", "followed by 320 treatment calls"):
        check(phrase in section, "Intervention method or control claim differs: " + phrase)
    changed = independent["primary_detection_changes"]
    native = changed["r76_native_decay"]["local_curve"]
    constant = changed["r76_constant_many"]["local_curve"]
    check(len(native["gained"]) == 2 and not native["lost"] and not native["gained_by_known_corners"]["2"] and
          set(native["gained"]) == set(native["gained_by_known_corners"]["0"] + native["gained_by_known_corners"]["1"]),
          "First local native checkpoint partial-front gains differ")
    check(len(constant["gained"]) == 1 and len(constant["lost"]) == 2 and
          all(not changed[key]["local_curve"][direction] for key in CHECKPOINTS[2:] for direction in ("gained", "lost")),
          "Other local detected-front transitions differ")
    first_before, first_after = mapped["r76_native_decay", "identity"], mapped["r76_native_decay", "local_curve"]
    check("recovers two partial fronts without a new miss for the first native-schedule checkpoint" in section and
          "constant-weight checkpoint gains one front and loses two" in section and
          "Neither second-seed checkpoint changes its detected-front set under the local curve" in section,
          "Local detected-front prose is incomplete")
    transitions = (("extras rise", "fp"), ("duplicates", "duplicate_fp"), ("five-pixel successes fall", "pair_within5"))
    for label, key in transitions:
        check(re.search(re.escape(label) + r" from " + numeric(first_before[key]) + r" to " + numeric(first_after[key]), section),
              "First local checkpoint tradeoff claim differs: " + label)
    pair5_losses = sum(mapped[key, "local_curve"]["pair_within5"] < mapped[key, "identity"]["pair_within5"] for key in CHECKPOINTS)
    extra_increases = sum(mapped[key, "local_curve"]["fp"] > mapped[key, "identity"]["fp"] for key in CHECKPOINTS)
    check(pair5_losses == extra_increases == 3 and all(mapped[key, "local_curve"]["pair_within10"] == 583 for key in CHECKPOINTS) and
          "All four local treatments retain 583 ten-pixel successes, but three lose five-pixel successes and three increase extras" in section,
          "Local across-checkpoint outcome summary differs")
    decision = independent["decision"]
    check(decision["recommend_identity"] and all(value is False for values in decision["joint_improvement_by_checkpoint"].values()
          for value in values.values()) and set(decision["joint_improvement_by_checkpoint"]) == set(TREATMENTS[1:]) and
          all(set(values) == set(CHECKPOINTS) for values in decision["joint_improvement_by_checkpoint"].values()),
          "Independent joint decision differs")
    losses = decision["complete_front_losses"]
    common = set.intersection(*(set(losses["global_curve"][key]) for key in CHECKPOINTS))
    check(len(common) == 1 and all(set(losses["global_curve"][key]) == common and not losses["local_curve"][key]
          for key in CHECKPOINTS), "Shared complete-front loss/preservation differs")
    common_id = next(iter(common))
    image, reference = common_id.split("/R")
    record = next(row for row in spatial["images"] if row["image"] == image)
    target = list(map(float, (args.repo / record["label_path"]).read_text().splitlines()[int(reference) - 1].split()))
    width, height = target[3] * record["width"], target[4] * record["height"]
    check(sum(value > 0 for value in target[7::3]) == 2 and 0 < min(width, height) <= 16,
          "The shared lost reference is not a thin complete front")
    check(all(mapped[key, "identity"]["pair_within10"] == 583 and
              mapped[key, "global_curve"]["pair_within10"] == mapped[key, "global_curve"]["pair_returned"] == 582
              for key in CHECKPOINTS), "Global ten-pixel/returned-pair denominator differs")
    check("global curve loses the same thin complete front in every checkpoint" in section and
          "reducing ten-pixel success from 583 to 582" in section and "local curve retains that front in all four" in section,
          "Shared complete-front prose differs")
    photo = independent["photometry_summary"]
    check(all(photo[treatment]["hard_clipping_applied_any"] is False for treatment in TREATMENTS) and
          "absence of hard clipping" in section, "No-clipping claim differs")
    coverage = photo["local_curve"]["changed_pixel_fraction"]
    low, median = f"{100 * coverage['minimum']:.2f}", f"{100 * coverage['quantiles']['0.5']:.2f}"
    check(coverage["maximum"] < 1 and f"{100 * coverage['maximum']:.2f}" == "100.00" and
          f"local treatment changes between {low}% and almost 100% of image pixels, with a median of {median}%" in section,
          "Local changed-pixel coverage or rounding differs")
    source = args.source.read_text()
    check("There is no repeated joint improvement" in section and
          "These fixed settings do not justify selecting either treatment, and the original image values are retained" in section and
          "without isolating spatial placement from strength" in source,
          "Fixed-recipe scope or evidence-based retention decision is missing")
    return {"local_detected_front_changes": {key: changed[key]["local_curve"] for key in CHECKPOINTS},
            "local_checkpoints_losing_five_pixel_successes": pair5_losses,
            "local_checkpoints_increasing_extras": extra_increases, "local_ten_pixel_successes_per_checkpoint": 583,
            "global_shared_complete_loss": {"id": common_id, "source_width_px": width, "source_height_px": height,
                                            "identity_pair10": 583, "global_pair10": 582, "local_pair10": 583},
            "local_changed_pixel_fraction": coverage, "rounded_percentage_minimum": low, "rounded_percentage_median": median,
            "independent_decision": decision, "hard_output_clipping_applied": False}


def verify_review(args):
    review = read(args.technical_review)
    inherited = read(args.repo / "docs/thesis/evidence/report-r80/technical-review.json")
    required = set(inherited["checks"]) | NEW_REVIEW_TOPICS
    check(review["status"] in {"pass", "passed"} and review["report_source_sha256"] == sha(args.source),
          "R81 technical review is not bound to the final manuscript")
    check(not review["material_corrections_remaining"] and required <= set(review["checks"]) and
          all(review["checks"][topic]["status"] in {"pass", "passed"} for topic in required),
          "R81 technical review has incomplete or failing topics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    for name in ("source", "previous-validation", "previous-source", "spatial-evidence", "probe-evidence",
                 "docx", "pdf", "qa-dir", "headings-manifest", "page-map", "equation-review", "technical-review", "output"):
        parser.add_argument("--" + name, type=Path)
    for name in ("expected-source", "expected-docx", "expected-pdf"):
        parser.add_argument("--" + name)
    parser.add_argument("--page-review", type=Path, action="append", default=[])
    parser.add_argument("--history-only", action="store_true")
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    base = args.repo / "docs/thesis"
    defaults = {"source": base / "report.md", "previous_validation": base / "history/report-validation-r80.json",
                "previous_source": base / "history/report-r80.md", "spatial_evidence": base / "evidence/spatial-brightness-r81",
                "probe_evidence": base / "evidence/spatial-value-probe-r81-return",
                "technical_review": base / "evidence/report-r81/technical-review.json",
                "output": base / "report-validation-fyp-i.json"}
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    args.mechanism_receipt = base / "evidence/occlusion-intrusion-r79/validation.json"
    prior, history = verify_history(args)
    if args.history_only:
        print(json.dumps({"status": "history_only_passed", "historical_bindings_rehashed": len(prior["evidence_sha256"]),
                          "current_source_or_document_validated": False, "output_written": False}, indent=2))
        return
    manuscript = verify_manuscript(args)
    if args.structure_only:
        print(json.dumps({"status": "structure_only_passed", "source_sha256": manuscript["source_sha256"],
                          "tables": len(manuscript["source_tables"]), "prior_table_map": manuscript["table_map"],
                          "new_tables": manuscript["new_table_numbers"], "equations": 6, "references": 34, "headings": 40,
                          "new_scientific_claims_or_document_validated": False, "output_written": False}, indent=2))
        return
    spatial, spatial_check = verify_spatial_evidence(args)
    spatial_claims = verify_spatial_claims(manuscript, spatial)
    intervention = verify_intervention(args, manuscript, spatial)
    if args.prepare_only:
        print(json.dumps({"status": "preflight_passed", "source_sha256": manuscript["source_sha256"],
                          "historical_bindings_rehashed": len(prior["evidence_sha256"]),
                          "tables": len(manuscript["source_tables"]), "equations": 6, "references": 34,
                          "final_document_validation_performed": False, "output_written": False}, indent=2))
        return
    verify_review(args)
    document = verify_document(args, manuscript)
    evidence = dict(prior["evidence_sha256"])
    extras = [args.previous_validation, args.previous_source, Path(__file__), args.equation_review,
              args.technical_review, args.repo / "scripts/audit_spatial_brightness_r81.py",
              args.repo / "notebooks/baomai_spatial_value_probe_r81.ipynb", base / "research-local-enhancement-r81.md"]
    extras.extend(args.repo / name for name in intervention["source_files_sha256"])
    for folder in (args.spatial_evidence, args.probe_evidence, base / "evidence/spatial-value-probe-r81",
                   args.technical_review.parent):
        extras.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for path in sorted(set(extras)):
        relative, expected = os.path.relpath(path, base), sha(path)
        check(relative not in evidence or evidence[relative] == expected,
              "Inherited binding would be overwritten: " + relative)
        evidence[relative] = expected
    result = {"schema": "fyp-i-report-validation-v23", "status": "passed",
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
              "tables": len(manuscript["source_tables"]), "acknowledgements_included": False,
              "heading_page_map": document["heading_page_map"], "document_validation": document,
              "previous_validation": os.path.relpath(args.previous_validation, base),
              "previous_validation_sha256": sha(args.previous_validation),
              "previous_evidence_files_rechecked": len(prior["evidence_sha256"]),
              "historical_evidence": history, "spatial_brightness": spatial_check,
              "spatial_source_numeric_bindings": spatial_claims,
              "spatial_enhancement": intervention,
              "editorial_revision": {"prior_tables_preserved": 17, "prior_table_number_map": manuscript["table_map"],
                                     "new_table_numbers": manuscript["new_table_numbers"], "prior_equations_preserved": 6,
                                     "prior_bibliography_entries_preserved": 32, "new_reference_numbers": [33, 34]},
              "evidence_sha256": evidence, "validator_model_forwards": 0, "validator_optimizer_updates": 0,
              "limits": ["Historical scientific files are rehashed, without repeating historical model runs or raw archives.",
                         "Spatial rectangle regions are geometry masks rather than physical-material segmentation.",
                         "Global/local recipes differ in aggregate enhancement strength as well as spatial selection.",
                         "Native Word XML and reviewed PDF/PNG pages do not constitute a Microsoft Word device test."]}
    check(sha(args.source) == args.expected_source and sha(args.docx) == args.expected_docx and
          sha(args.pdf) == args.expected_pdf, "Final artifacts changed during validation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "passed", "receipt": str(args.output), "receipt_sha256": sha(args.output),
                      "pages": document["pages"], "tables": len(manuscript["source_tables"]), "equations": 6,
                      "references": 34, "historical_bindings_preserved": len(prior["evidence_sha256"]),
                      "total_evidence_bindings": len(evidence)}, indent=2))


if __name__ == "__main__":
    main()

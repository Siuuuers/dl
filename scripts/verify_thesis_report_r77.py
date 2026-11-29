#!/usr/bin/env python3
"""Validate the R76 result report and the prepared-only R77 replication.

This standalone document validator preserves the R76 validation receipt and all
421 of its scientific file bindings. It does not import the previous validator,
rerun historical experiments, or claim to reopen missing historical artifacts.
The explicit R76 result archive is checked against its current independent
receipts. Final mode additionally needs the rendered document and all-page QA.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import zipfile

import fitz
from lxml import etree
from PIL import Image


PRIOR_RECEIPT_SHA256 = "bdfb49a2529038add1a47bf29aa967df4c94803a48f6620de5fb5a53136c3436"
R76_SOURCE = "0d1987eabac059ae740fa4bb0ccc3dd0a0cdbbed"
R76_RETURN = "31cad55b89772ac4ca4ad46e63b0c1655b6ce022"
R76_ARCHIVE = "fa9a376ff42a457b1c3d7147f2c1a90dbce9e9e3585234c53bd95aed3cf1581d"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
      "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def read(path):
    return json.loads(Path(path).read_bytes())


def binding(path, base=None):
    path = Path(path).resolve()
    return {"path": os.path.relpath(path, base) if base else str(path),
            "bytes": path.stat().st_size, "sha256": sha(path)}


def tables(text):
    return [m.group(0).strip() for m in
            re.finditer(r"(?m)^\|[^\n]*\n(?:\|[^\n]*(?:\n|$))+", text)]


def table_cells(table):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in table.splitlines()]
    check(all(re.fullmatch(r":?-+:?", cell) for cell in rows[1]), "Invalid table separator")
    return rows[:1] + rows[2:]


def references(text):
    section = text.split("## 10 References\n", 1)[1].split("## 11 Appendices", 1)[0]
    return {int(number): entry.strip() for number, entry in
            re.findall(r"^\[(\d+)\] (.+)$", section, re.M)}


def chapter(text, number):
    return re.search(rf"(?ms)^## {number} [^\n]+\n(.*?)(?=^## \d+ |\Z)", text).group(1)


def verify_history(args):
    base = args.repo / "docs/thesis"
    prior = read(args.previous_validation)
    check(sha(args.previous_validation) == PRIOR_RECEIPT_SHA256, "Previous validation receipt changed")
    check(prior["status"] == "passed" and len(prior["evidence_sha256"]) == 421,
          "Expected the completed R76 validation and 421 historical bindings")
    check(sha(args.previous_source) == prior["report_source_sha256"], "Previous source snapshot changed")
    for relative, expected in prior["evidence_sha256"].items():
        check(sha(base / relative) == expected, f"Historical evidence changed: {relative}")
    ancestor_path = base / prior["previous_validation"]
    ancestor = read(ancestor_path)
    check(sha(ancestor_path) == prior["previous_validation_sha256"], "R73 receipt link changed")
    check(ancestor["status"] == "passed" and len(ancestor["evidence_sha256"]) == 335,
          "Expected 335 inherited R73 bindings")
    check(all(prior["evidence_sha256"].get(k) == v for k, v in ancestor["evidence_sha256"].items()),
          "R73 evidence is not preserved transitively")
    result = {"receipt": binding(args.previous_validation, base),
              "source_snapshot": binding(args.previous_source, base),
              "repository_evidence_files_rehashed": 421,
              "inherited_r73_evidence_files_preserved": 335,
              "previous_docx_sha256": prior["docx_sha256"],
              "previous_pdf_sha256": prior["rendered_pdf_sha256"],
              "previous_document_pages": prior["pages"],
              "historical_document_artifacts_reopened": False,
              "historical_raw_archives_revalidated": False,
              "historical_experiments_reexecuted": False,
              "scope": "Current repository bytes and the preserved validation chain were rechecked. "
                       "Previous DOCX/PDF and old external archive results are provenance from that receipt, "
                       "not fresh document inspection or repeated experiments."}
    return prior, result


def verify_r76(args):
    folder = args.return_evidence
    outcome = read(folder / "independent-outcome-validation.json")
    independent = read(folder / "independent-outcome-summary.json")
    cases = read(folder / "independent-case-interpretation.json")
    contract = read(folder / "independent-execution-contract.json")
    acquisition = read(folder / "acquisition.json")
    descriptor = read(folder / "archive-receipt.json")
    check(args.r76_archive is not None, "Supply --r76-archive for the current result-byte checks")
    check(sha(args.r76_archive) == descriptor["sha256"] == contract["evidence_sha256"] == R76_ARCHIVE,
          "R76 result archive identity mismatch")
    check(args.r76_archive.stat().st_size == descriptor["bytes"], "R76 archive size mismatch")
    acquired = [row for row in acquisition["files"] if row["sha256"] == R76_ARCHIVE]
    check(len(acquired) == 1 and descriptor["relative_path"] == acquired[0]["path"],
          "Archive location differs from the immutable return acquisition")
    check(acquisition["commit"] == descriptor["return_commit"] == contract["return_commit"] == R76_RETURN,
          "R76 return commit mismatch")
    check(outcome["status"] == independent["status"] == cases["status"] == contract["status"] == "passed",
          "R76 independent receipts must pass")
    check(outcome["source_commit"] == independent["source_commit"] == contract["source_commit"] == R76_SOURCE,
          "R76 source pin mismatch")
    check(outcome["model_forwards"] == outcome["optimizer_updates"] == 0,
          "The independent outcome audit must not claim model execution")
    check(not outcome["repository_implementations_imported"] and not outcome["torch_or_ultralytics_imported"],
          "Independent scoring implementation scope changed")
    check(outcome["checks"]["reference_output_comparisons"] == 16 and
          outcome["checks"]["reference_case_rows"] == 10568, "R76 independent comparison coverage changed")
    check(outcome["verifier_sha256"] == sha(folder / "verify-outcomes-independent.py"), "Outcome verifier changed")
    check(cases["script_sha256"] == sha(folder / "analyze-cases-independent.py"), "Case analyzer changed")
    check(contract["auditor_script_sha256"] == sha(folder / "verify-execution-contract-independent.py"),
          "Contract auditor changed")
    output_names = {"summary.json": "independent-outcome-summary.json",
                    "primary-changed-cases.json": "independent-primary-changed-cases.json",
                    "reconstructed-reference-cases.json.gz": "independent-reference-cases.json.gz"}
    for name, expected in outcome["outputs_sha256"].items():
        check(sha(folder / output_names[name]) == expected, f"Independent replay output changed: {name}")
    with zipfile.ZipFile(args.r76_archive) as archive:
        names = archive.namelist()
        inventory = json.loads(archive.read("inventory.json"))
        check(len(names) == len(set(names)) == descriptor["members"] == 139, "R76 member coverage mismatch")
        check(set(names) == set(inventory) | {"inventory.json"}, "R76 inventory is not exhaustive")
        payloads = {name: archive.read(name) for name in names}
    for name, identity in inventory.items():
        check(len(payloads[name]) == identity["bytes"] and digest(payloads[name]) == identity["sha256"],
              f"R76 archive member changed: {name}")
        local = folder / name
        if local.is_file():
            check(local.read_bytes() == payloads[name], f"Copied return evidence changed: {name}")
    check((folder / "inventory.json").read_bytes() == payloads["inventory.json"], "Copied inventory changed")
    source = json.loads(payloads["source.json"])
    plan = json.loads(payloads["plan.json"])
    summary = json.loads(payloads["summary.json"])
    check(source["commit"] == R76_SOURCE and len(source["files_sha256"]) == 118, "R76 source closure mismatch")
    for relative, expected in source["files_sha256"].items():
        check(digest(payloads["source/" + relative]) == expected, f"Frozen source changed: {relative}")
        check(contract["source_bindings"][relative]["sha256"] == expected, f"Contract source mismatch: {relative}")
    check(summary["source_sha256"] == contract["source_manifest_sha256"] == digest(payloads["source.json"]),
          "Summary/source binding mismatch")
    check(summary["plan_sha256"] == contract["plan_sha256"] == digest(payloads["plan.json"]),
          "Summary/plan binding mismatch")
    check(summary["status"] == "completed" and summary["training"] is True and summary["fresh_inference"] is True,
          "R76 is not a completed training and inference result")
    check(summary["development_only"] and not summary["automatic_promotion"], "R76 selection scope changed")
    check(plan["protocol"] == json.loads(payloads["source/docs/thesis/evidence/branch-schedule-r76/protocol.json"]),
          "Executed and frozen protocols differ")
    check(digest(payloads["source/docs/thesis/evidence/branch-schedule-r76/protocol.json"]) ==
          sha(args.repo / "docs/thesis/evidence/branch-schedule-r76/protocol.json"), "Repository R76 protocol changed")
    for arm in ["native_decay", "constant_many"]:
        check(summary["model_sha256"][arm] == contract["models"][arm]["sha256"], "Checkpoint identity mismatch")
        observed = contract["observed_arm_contracts"][arm]
        check([observed[k] for k in ["epochs_completed", "batches", "images", "steps"]] == [30, 1050, 4110, 78],
              "Completed training budget mismatch")
    check(contract["total_consumed_schedule_records_verified"] == 2104, "Schedule audit coverage mismatch")
    for old_path, expected in outcome["inputs_sha256"].items():
        matches = sorted([name for name in names if old_path.endswith("/" + name)], key=len, reverse=True)
        actual = digest(payloads[matches[0]]) if matches else sha(args.r76_archive)
        check(actual == expected, f"Independent scorer input binding mismatch: {old_path}")
    with zipfile.ZipFile(io.BytesIO(payloads["inputs/training-labels-pr158.zip"])) as labels:
        for identity, record in outcome["reference_files"].items():
            path = record["path"]
            data = labels.read(path.split("::", 1)[1]) if "::" in path else payloads[path]
            check(digest(data) == record["sha256"], f"Scoring reference changed: {identity}")
    local_case_inputs = {"primary-changed-cases.json": "independent-primary-changed-cases.json",
                         "receipt.json": "independent-outcome-validation.json",
                         "reconstructed-reference-cases.json.gz": "independent-reference-cases.json.gz",
                         "summary.json": "independent-outcome-summary.json",
                         "verify_branch_schedule_r76_outcomes.py": "verify-outcomes-independent.py"}
    for old_path, expected in cases["inputs_sha256"].items():
        if "/r76-independent-outcomes/" in old_path or Path(old_path).name == "verify_branch_schedule_r76_outcomes.py":
            actual = sha(folder / local_case_inputs[Path(old_path).name])
        else:
            matches = sorted([name for name in names if old_path.endswith("/" + name)], key=len, reverse=True)
            check(bool(matches), f"Unknown case-analysis input: {old_path}")
            actual = digest(payloads[matches[0]])
        check(actual == expected, f"Case interpretation input changed: {old_path}")
    check(len(independent["rows"]) == 16, "Expected all four references, both arms and both outputs")
    for row in independent["rows"]:
        measured = summary["measurement"]["references"][row["reference"]][row["arm"]][row["view"]]
        expected = {"misses": measured["detection"]["fn"], "extras": measured["detection"]["fp"],
                    "duplicates": measured["detection"]["duplicate_fp"], "matches": measured["detection"]["tp"],
                    "fronts": measured["detection"]["gold_count"], "pair5": measured["pairs"]["within5"],
                    "pair10": measured["pairs"]["within10"], "pair_denominator": measured["pairs"]["eligible"]}
        check(all(row[key] == value for key, value in expected.items()), "Independent and producer rows differ")
    primary = [row for row in independent["rows"] if row["reference"] == "r73"]
    result = {"archive": binding(args.r76_archive), "archive_member_bytes_reverified": 139,
              "frozen_source_files_reverified": 118, "reference_label_files_reverified": 80,
              "source_commit": R76_SOURCE, "return_commit": R76_RETURN,
              "independent_outcome_receipt": binding(folder / "independent-outcome-validation.json"),
              "independent_contract_receipt": binding(folder / "independent-execution-contract.json"),
              "case_interpretation": binding(folder / "independent-case-interpretation.json"),
              "primary_rows": primary, "all_reference_rows": independent["rows"],
              "paired_detection_changes": independent["detection_changes"],
              "paired_complete_pair_changes": independent["paired_complete_pair_changes"],
              "numerical_outcomes_recomputed_by_this_document_validator": False,
              "scope": "Current result archive/source/reference bytes and independent receipt dependencies "
                       "were rechecked. Numerical reconstruction remains the separate passed outcome audit. "
                       "Training and inference were not executed by this validator."}
    return independent, result


def verify_replication(args):
    protocol = read(args.replication_protocol)
    review = read(args.replication_review)
    independent_path = args.replication_protocol.parent / "independent-contract-review.json"
    independent = read(independent_path)
    publication_path = args.replication_protocol.parent / "published-notebook-validation.json"
    publication = read(publication_path)
    notebook = read(args.replication_notebook)
    check(protocol["schema"] == "branch-schedule-r77-protocol-v1", "Unexpected replication protocol")
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    check(len(cells) == 4 and all(cell.get("execution_count") is None and not cell.get("outputs") for cell in cells),
          "The prepared replication notebook must have four unexecuted code cells")
    check(args.expected_replication_source and re.fullmatch(r"[0-9a-f]{40}", args.expected_replication_source),
          "Supply the immutable --expected-replication-source")
    assignments = {}
    for node in ast.walk(ast.parse("".join(cells[0]["source"]))):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = node.value.value
    check(assignments.get("SOURCE_COMMIT") == args.expected_replication_source, "Replication notebook source pin mismatch")
    check(assignments.get("DRIVER_SHA256") == sha(args.repo / "scripts/run_branch_schedule_r77.py"),
          "Replication notebook driver hash mismatch")
    for index, cell in enumerate(cells, 1):
        compile("".join(cell["source"]), f"prepared-r77-cell-{index}", "exec")
    metadata = notebook["metadata"]
    check(metadata["status"] == "prepared-not-executed" and metadata["training_seed"] == 47 and
          metadata["guard_fixture_seed"] == 46 and metadata["results_available"] is False,
          "Prepared notebook execution/seed metadata differs")
    check(protocol.get("development_only") is True and protocol.get("automatic_promotion") is False,
          "Replication development/promotion scope changed")
    check(protocol["recipe_settings"]["seed"] == 47, "Replication must use predeclared seed 47")
    check(review["status"] == "passed-non-tensor-checks" and
          independent["status"] == "passed-non-tensor-independent-review", "Replication source review did not pass")
    for receipt in [review, independent]:
        check(receipt["experiment_status"] == "prepared-not-executed", "Replication experiment status changed")
        for field in ["training_executed", "fresh_inference_executed", "native_tensor_guard_executed", "results_available"]:
            check(receipt[field] is False, f"Prepared replication must disclose {field}=false")
        check(receipt["protocol_sha256"] == sha(args.replication_protocol), "Replication protocol review binding differs")
        check(receipt["driver_sha256"] == assignments["DRIVER_SHA256"], "Replication driver review binding differs")
        check(len(receipt["source_files_sha256"]) == 100, "Replication reviewed source closure differs")
        for relative, expected in receipt["source_files_sha256"].items():
            check(sha(args.repo / relative) == expected, f"Replication reviewed source changed: {relative}")
    check(not independent["issues"], "Replication independent review has open issues")
    check(sha(args.replication_protocol.parent / "verify-contract-independent.py") ==
          independent["review_script"]["sha256"], "Replication independent reviewer script changed")
    check(publication["status"] == "passed" and publication["experiment_status"] == "prepared-not-executed",
          "Published notebook validation did not pass")
    for field in ["training_executed", "fresh_inference_executed", "native_tensor_guard_executed", "results_available"]:
        check(publication[field] is False, f"Published replication must disclose {field}=false")
    check(publication["source_commit"] == publication["source_identity"]["commit"] == args.expected_replication_source,
          "Published notebook source identity differs")
    check(publication["notebook_sha256"] == sha(args.replication_notebook), "Published notebook bytes changed")
    check(publication["prepublication_receipt_sha256"] == sha(args.replication_review) and
          publication["independent_review_sha256"] == sha(independent_path), "Published review provenance changed")
    check(publication["protocol_sha256"] == sha(args.replication_protocol), "Published protocol identity differs")
    published_files = publication["source_identity"]["files_sha256"]
    check(len(published_files) == 123 and
          all(published_files.get(k) == v for k, v in review["source_files_sha256"].items()),
          "Published source closure does not preserve the reviewed code")
    for relative, expected in published_files.items():
        check(sha(args.repo / relative) == expected, f"Published replication working source differs: {relative}")
        payload = subprocess.check_output(["git", "show", args.expected_replication_source + ":" + relative], cwd=args.repo)
        check(digest(payload) == expected, f"Published replication source differs: {relative}")
    check(not args.replication_protocol.parent.joinpath("summary.json").exists(),
          "Prepared replication folder unexpectedly contains a result summary")
    return {"status": "prepared_only", "source_commit": args.expected_replication_source,
            "protocol": binding(args.replication_protocol), "notebook": binding(args.replication_notebook),
            "prepublication_review": binding(args.replication_review),
            "published_notebook_review": binding(publication_path),
            "independent_contract_review": binding(independent_path), "code_cells": len(cells),
            "published_source_files_reverified": len(published_files),
            "notebook_code_cells_executed": 0, "GPU_training_executed": False,
            "native_tensor_guard_executed": False,
            "recognition_results_available": False,
            "scope": "An unexecuted second paired-seed protocol. Its current implementation review is "
                     "distinct from a completed native CPU guard or GPU experiment."}


def verify_manuscript(args, prior, independent):
    text = args.source.read_text()
    old_text = args.previous_source.read_text()
    requirements = (args.repo / "docs/thesis/requirements.md").read_text()
    prior_tables, current_tables = tables(old_text), tables(text)
    check(len(prior_tables) == 13 and len(current_tables) == 14, "Expected 13 preserved and 14 final tables")
    mapping = {number: number if number <= 11 else number + 1 for number in range(1, 14)}
    for old_number, new_number in mapping.items():
        check(prior_tables[old_number - 1] == current_tables[new_number - 1],
              f"Preserved table body changed: {old_number} to {new_number}")
    check(re.findall(r"\$\$[\s\S]*?\$\$", old_text) == re.findall(r"\$\$[\s\S]*?\$\$", text),
          "The six preserved source equations changed")
    check(len(re.findall(r"\$\$[\s\S]*?\$\$", text)) == 6, "Expected six displayed equations")
    rows = table_cells(current_tables[11])
    expected_order = [("native_decay", "original"), ("native_decay", "two_view"),
                      ("constant_many", "original"), ("constant_many", "two_view")]
    check(len(rows) == 5, "Table 12 must have four result rows")
    for actual, key in zip(rows[1:], expected_order):
        record = next(row for row in independent["rows"] if row["reference"] == "r73" and
                      (row["arm"], row["view"]) == key)
        check([int(value) for value in actual[1:]] ==
              [record[k] for k in ["misses", "extras", "duplicates", "pair5", "pair10"]],
              f"Table 12 differs from the verified result for {key}")
    check(list(map(int, re.findall(r"^Table (\d+)\.", text, re.M))) == list(range(1, 15)),
          "Table captions must be numbered 1 through 14")
    refs = references(text)
    old_refs = references(old_text)
    check(len(refs) == 23 and all(refs.get(k) == v for k, v in old_refs.items()), "Prior bibliography changed")
    bibliography = read(args.repo / "docs/thesis/bibliography-fyp-i.json")["entries"]
    check(refs == {row["reference_number"]: row["ieee_entry"] for row in bibliography},
          "Bibliography source/catalog mismatch")
    check("Bouthillier" in refs[23] and "2021" in refs[23], "Expected the new paired-comparison reference")
    first = list(dict.fromkeys(map(int, re.findall(r"\[(\d+)\]", text.split("## 10 References\n", 1)[0]))))
    check(first == list(range(1, 24)), "IEEE first-citation order is not 1 through 23")
    check(";" not in text and ";" not in requirements, "Semicolons are forbidden in manuscript and requirements")
    visible_text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    check(not re.search(r"github|PR\s*#?\d+|\br\d{2}\b", visible_text, re.I),
          "Project codes/links belong outside the visible manuscript")
    check(not re.search(r"^#+ .*acknowledg", text, re.M | re.I), "Acknowledgements should be omitted")
    headings = re.findall(r"^#{2,3} (\d+(?:\.\d+)*) (.+)$", text, re.M)
    check(len(headings) == 36 and any(number == "7.11" for number, _ in headings), "Expected 36 decimal headings")
    abstract_words = len(chapter(text, 1).split())
    check(150 <= abstract_words <= 300, "Abstract must have 150 to 300 words")
    return {"table_map": mapping, "source_tables": current_tables, "references": refs,
            "first_citations": first, "headings": headings, "abstract_words": abstract_words,
            "whitespace_words": len(text.split()), "source_sha256": sha(args.source)}


def pdf_heading_pages(pdf, headings):
    """Adapt the builder's bold-heading finder without importing its CLI."""
    normalize = lambda value: re.sub(r"[^\w]+", "", value, flags=re.UNICODE).casefold()
    wanted = {normalize(row["search_text"]): row for row in headings}
    titles = {normalize(row["title"]): row for row in headings}
    candidates = {row["id"]: [] for row in headings}
    for page_number, page in enumerate(pdf, 1):
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            spans = [span for line in block["lines"] for span in line["spans"] if span["text"].strip()]
            if not spans or max(span["size"] for span in spans) < 11.8:
                continue
            if not all((span["flags"] & 16) or "bold" in span["font"].lower() for span in spans):
                continue
            text = normalize(" ".join(span["text"] for span in spans))
            found = wanted.get(text) or titles.get(text)
            if found:
                candidates[found["id"]].append(page_number)
    check(all(len(pages) == 1 for pages in candidates.values()), "PDF heading detection incomplete or ambiguous")
    return {name: pages[0] for name, pages in candidates.items()}


def verify_document(args, manuscript):
    for field in ["docx", "pdf", "qa_dir", "headings_manifest", "page_map", "equation_review", "technical_review"]:
        check(getattr(args, field) is not None, f"Final validation requires --{field.replace('_', '-')}")
    source_sha, docx_sha, pdf_sha = sha(args.source), sha(args.docx), sha(args.pdf)
    check(source_sha == args.expected_source and docx_sha == args.expected_docx and pdf_sha == args.expected_pdf,
          "Final source/DOCX/PDF hashes differ from the requested review")
    manifest = read(args.headings_manifest)
    equation = read(args.equation_review)
    editorial = read(args.technical_review)
    check(manifest["source_sha256"] == equation["source_sha256"] == source_sha, "Build/equation source mismatch")
    check(equation["status"] == "passed" and equation["docx_sha256"] == docx_sha and
          equation["rendered_pdf_sha256"] == pdf_sha, "Equation review does not bind the final artifacts")
    check(len(manifest["headings"]) == 36 and manifest["toc_has_page_numbers"], "Final contents manifest incomplete")
    check(equation["structure"]["data_tables"] == 14 and equation["structure"]["equation_layout_rows"] == 6,
          "Equation review has stale document counts")
    required_topics = {"benchmark_and_method_identity", "paired_training_controls", "branch_weight_gradient_scope",
                       "r76_primary_rows_and_denominators", "r76_partial_front_recoveries",
                       "r76_coordinate_transitions", "r76_continuous_error_scope", "r76_reference_sensitivity",
                       "development_and_seed_limits", "r77_prepared_only", "citations_and_source_scope",
                       "preserved_equations_and_tables", "physical_scope_and_units"}
    check(editorial["status"] in {"pass", "passed"} and editorial["report_source_sha256"] == source_sha,
          "Technical review is not for the final source")
    check(not editorial["material_corrections_remaining"] and required_topics <= set(editorial["checks"]),
          "Technical review incomplete")
    check(all(editorial["checks"][topic]["status"] in {"pass", "passed"} for topic in required_topics),
          "Technical review has a failing topic")
    with zipfile.ZipFile(args.docx) as archive:
        check(archive.testzip() is None, "DOCX ZIP integrity failure")
        xml = etree.fromstring(archive.read("word/document.xml"))
        styles = etree.fromstring(archive.read("word/styles.xml"))
    check(len(xml.xpath("//m:oMathPara", namespaces=NS)) == 6, "Expected six editable native equations")
    check(len(xml.xpath("//w:tbl", namespaces=NS)) == 20, "Expected 14 data tables and six equation rows")
    check(len(xml.xpath("//wp:inline", namespaces=NS)) == 1, "Expected one explanatory figure")
    data_tables = [table for table in xml.xpath("//w:body/w:tbl", namespaces=NS)
                   if not table.xpath(".//m:oMath", namespaces=NS)]
    check(len(data_tables) == 14, "Native data table count mismatch")
    for number, (native, source_table) in enumerate(zip(data_tables, manuscript["source_tables"]), 1):
        native_rows = [["".join(cell.xpath(".//w:t/text()", namespaces=NS))
                        for cell in row.xpath("./w:tc", namespaces=NS)]
                       for row in native.xpath("./w:tr", namespaces=NS)]
        check(native_rows == table_cells(source_table), f"Native table {number} differs from source")
    ref_paragraphs = [paragraph for paragraph in xml.xpath("//w:p", namespaces=NS)
                      if re.match(r"^\[\d+\]", "".join(paragraph.xpath(".//w:t/text()", namespaces=NS)))]
    check(len(ref_paragraphs) == 23, "Native bibliography entry count mismatch")
    for number, paragraph in enumerate(ref_paragraphs, 1):
        check(len(paragraph.xpath(".//w:tab", namespaces=NS)) == 1, "Bibliography number tab missing")
        value = "".join(paragraph.xpath(".//w:t/text()", namespaces=NS)).replace("\u200b", "")
        check(value == f"[{number}]" + manuscript["references"][number], "Native bibliography differs from source")
    normal = styles.xpath('//w:style[@w:styleId="Normal"]', namespaces=NS)[0]
    check(normal.xpath("./w:rPr/w:sz/@w:val", namespaces=NS) == ["24"] and
          normal.xpath("./w:rPr/w:rFonts/@w:ascii", namespaces=NS) == ["Times New Roman"] and
          normal.xpath("./w:pPr/w:spacing/@w:line", namespaces=NS) == ["276"], "Body typography changed")
    bibliography_style = styles.xpath('//w:style[@w:styleId="Bibliography"]', namespaces=NS)[0]
    check(bibliography_style.xpath("./w:rPr/w:sz/@w:val", namespaces=NS) == ["20"] and
          bibliography_style.xpath("./w:pPr/w:ind/@w:hanging", namespaces=NS) == ["454"],
          "Bibliography font or hanging indent changed")
    for section in xml.xpath("//w:sectPr", namespaces=NS):
        for side in ["top", "bottom", "left", "right"]:
            check(section.xpath(f"./w:pgMar/@w:{side}", namespaces=NS) == ["1417"],
                  "Expected 25 mm document margins")
    check(not xml.xpath('//w:tr/w:trPr/w:trHeight[@w:hRule="exact"]', namespaces=NS), "Fixed-height table rows risk clipping")
    with fitz.open(args.pdf) as pdf:
        page_count = len(pdf)
        check({(page.rect.width, page.rect.height) for page in pdf} == {(612.0, 792.0)}, "Expected Letter portrait")
        check(all("\ufffd" not in page.get_text() for page in pdf), "PDF contains replacement characters")
        pages = pdf_heading_pages(pdf, manifest["headings"])
        check(pages == read(args.page_map)["pages"], "Final heading pages differ from the supplied page map")
        check(all(row["page"] == pages[row["id"]] for row in manifest["headings"]), "Contents page numbers are stale")
        links = xml.xpath("//w:hyperlink[@w:anchor]", namespaces=NS)
        anchors = [link.get("{" + NS["w"] + "}anchor") for link in links]
        check(len(links) == 36 and set(anchors) == set(pages), "Native contents links mismatch")
        check(set(anchors) <= set(xml.xpath("//w:bookmarkStart/@w:name", namespaces=NS)), "Missing heading bookmark")
        reference_text = "\n".join(pdf[i].get_text() for i in range(pages["hdg_10"] - 1, pages["hdg_11"] - 1))
        check(list(map(int, re.findall(r"\[(\d+)\]", reference_text))) == list(range(1, 24)), "Rendered bibliography incomplete")
        header_checks = []
        for number, column, header in [(1, 1, "Photographs"), (7, 3, "Duplicates"), (12, 3, "Duplicates")]:
            cells = data_tables[number - 1].xpath("./w:tr[1]/w:tc", namespaces=NS)
            check("".join(cells[column].xpath(".//w:t/text()", namespaces=NS)) == header, "Complete native header missing")
            found = [i + 1 for i, page in enumerate(pdf) if f"Table {number}." in page.get_text() and header in page.get_text()]
            check(len(found) == 1, f"Complete rendered header missing for table {number}")
            header_checks.append({"table": number, "header": header, "page": found[0]})
    reviews = args.page_review or sorted(args.qa_dir.glob("visual-pages-*.json"))
    check(bool(reviews), "No current visual page receipts supplied")
    inspected, review_bindings = [], []
    for path in reviews:
        review = read(path)
        check(review["status"] in {"pass", "passed"} and not review.get("issues"), "Visual review has open issues")
        if "artifacts" in review:
            check(review["artifacts"]["pdf"]["sha256"] == pdf_sha and
                  review["artifacts"]["docx"]["sha256"] == docx_sha and
                  review["artifacts"]["report"]["sha256"] == source_sha, "Visual receipt artifact mismatch")
        else:
            check(review.get("pdf_sha256", review.get("pdf", {}).get("sha256")) == pdf_sha, "Visual receipt PDF mismatch")
            for key in ["source_sha256", "report_source_sha256"]:
                check(key not in review or review[key] == source_sha, "Visual receipt source mismatch")
            check("docx_sha256" not in review or review["docx_sha256"] == docx_sha, "Visual receipt DOCX mismatch")
        for item in review["pages"]:
            check(item["status"] in {"pass", "passed"} and not item.get("issues") and item.get("observations"),
                  "Every page needs a passed actual inspection and observations")
            image_path = args.qa_dir / f"page-{item['page']}.png"
            check(sha(image_path) == item["sha256"], "Reviewed PNG changed")
            with Image.open(image_path) as image:
                check(image.format == "PNG" and min(image.size) >= 1000, "Expected full-page native-resolution PNG")
                dimensions = list(image.size)
            inspected.append({**item, "pixel_dimensions": dimensions})
        for item in review.get("supplemental_files", []):
            supplemental_path = Path(item["path"])
            if not supplemental_path.is_absolute():
                supplemental_path = path.parent / supplemental_path
            check(sha(supplemental_path) == item["sha256"], "Supplemental visual-review evidence changed")
            if "pdf_sha256" in item:
                check(item["pdf_sha256"] == pdf_sha, "Supplemental visual-review PDF binding differs")
        review_bindings.append(binding(path))
    check(sorted(row["page"] for row in inspected) == list(range(1, page_count + 1)),
          "Every final page must be inspected exactly once")
    check(len(list(args.qa_dir.glob("page-*.png"))) == page_count, "Unexpected final page-image inventory")
    return {"pages": page_count, "heading_page_map": pages, "header_checks": header_checks,
            "source_sha256": source_sha, "docx": binding(args.docx), "pdf": binding(args.pdf),
            "headings_manifest": binding(args.headings_manifest), "page_map": binding(args.page_map),
            "equation_review": binding(args.equation_review), "technical_review": binding(args.technical_review),
            "visual_review": {"receipts": review_bindings, "pages": sorted(inspected, key=lambda row: row["page"]),
                              "defects_found": 0, "all_final_pages_individually_reviewed": True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    for name in ["source", "previous-validation", "previous-source", "return-evidence", "r76-archive",
                 "replication-protocol", "replication-review", "replication-notebook", "docx", "pdf", "qa-dir",
                 "headings-manifest", "page-map", "equation-review", "technical-review", "output"]:
        parser.add_argument("--" + name, type=Path)
    for name in ["expected-source", "expected-docx", "expected-pdf", "expected-replication-source"]:
        parser.add_argument("--" + name)
    parser.add_argument("--page-review", type=Path, action="append", default=[])
    parser.add_argument("--prepare-only", action="store_true", help="Check evidence and source without writing final document validation")
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    base = args.repo / "docs/thesis"
    defaults = {"source": base / "report.md", "previous_validation": base / "history/report-validation-r76.json",
                "previous_source": base / "history/report-r76.md", "return_evidence": base / "evidence/branch-schedule-r76-return",
                "replication_protocol": base / "evidence/branch-schedule-r77/protocol.json",
                "replication_review": base / "evidence/branch-schedule-r77/prepublication-validation.json",
                "replication_notebook": args.repo / "notebooks/baomai_branch_schedule_r77.ipynb",
                "technical_review": base / "evidence/report-r77/technical-review.json", "output": base / "report-validation-fyp-i.json"}
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    prior, history = verify_history(args)
    independent, current = verify_r76(args)
    replication = verify_replication(args)
    manuscript = verify_manuscript(args, prior, independent)
    if args.prepare_only:
        print(json.dumps({"status": "preflight_passed", "historical_bindings_rehashed": 421,
                          "r76_source": R76_SOURCE, "r77_status": "prepared_only",
                          "source_sha256": manuscript["source_sha256"], "tables": 14, "references": 23,
                          "headings": 36, "equations": 6, "final_document_validation_performed": False,
                          "output_written": False}, indent=2))
        return
    document = verify_document(args, manuscript)
    evidence = dict(prior["evidence_sha256"])
    folders = [args.return_evidence, args.replication_protocol.parent, base / "evidence/report-r77"]
    extra_files = [args.previous_validation, args.previous_source, Path(__file__), args.equation_review,
                   args.replication_notebook, args.technical_review]
    extra_files.extend(args.repo.glob("scripts/*branch_schedule_r77*.py"))
    extra_files.extend(path for folder in folders for path in folder.rglob("*")
                       if path.is_file() and "__pycache__" not in path.parts)
    for path in sorted(set(extra_files)):
        relative, expected = os.path.relpath(path, base), sha(path)
        check(relative not in evidence or evidence[relative] == expected, f"Prior binding would be overwritten: {relative}")
        evidence[relative] = expected
    support = ["requirements.md", "README.md", "report-source-map.md", "bibliography-fyp-i.json",
               "branch-schedule-r76.md", "branch-schedule-r77.md"]
    support_hashes = {name: sha(base / name) for name in support if (base / name).is_file()}
    result = {"schema": "fyp-i-report-validation-v19", "status": "passed",
              "validated_at": datetime.now(timezone.utc).isoformat(), "timezone": "UTC",
              "title": read(args.headings_manifest)["title"], "audience": prior["audience"],
              "report_source_sha256": document["source_sha256"], "docx_filename": args.docx.name,
              "docx_sha256": document["docx"]["sha256"], "docx_bytes": document["docx"]["bytes"],
              "rendered_pdf_sha256": document["pdf"]["sha256"], "rendered_pdf_bytes": document["pdf"]["bytes"],
              "validator_sha256": sha(Path(__file__)), "source_builder_sha256": sha(args.repo / "scripts/build_thesis_docx_r56.py"),
              "bibliography_sha256": sha(base / "bibliography-fyp-i.json"), "requirements_sha256": sha(base / "requirements.md"),
              "support_file_sha256": support_hashes, "pages": document["pages"],
              "abstract_words": manuscript["abstract_words"], "complete_markdown_whitespace_words": manuscript["whitespace_words"],
              "decimal_headings_in_contents": 36, "first_citation_numbers": manuscript["first_citations"],
              "bibliography_reference_numbers": sorted(manuscript["references"]), "numbered_major_equations": 6,
              "equation_layout_rows": 6, "figures": 1, "tables": 14, "acknowledgements_included": False,
              "heading_page_map": document["heading_page_map"], "document_validation": document,
              "validation": {"historical_421_scientific_file_hashes": "unchanged and rechecked",
                             "historical_335_r73_bindings": "preserved transitively",
                             "prior_13_table_bodies": "unchanged with tables 12/13 renumbered 13/14",
                             "prior_six_equations": "unchanged", "prior_22_references": "unchanged",
                             "new_table_12": "four rows match separately verified R76 summary",
                             "current_r76_receipts": "source, reference, archive, summary and receipt dependencies checked",
                             "pending_r77": "unexecuted notebook and prepared-only review bound",
                             "native_word_contents_equations_tables_and_bibliography": "passed",
                             "all_final_page_visual_receipts": "passed", "no_semicolons": "passed"},
              "previous_validation": os.path.relpath(args.previous_validation, base),
              "previous_validation_sha256": sha(args.previous_validation), "previous_evidence_files_rechecked": 421,
              "historical_evidence": history, "current_r76_result": current, "prepared_r77_replication": replication,
              "editorial_revision": {"prior_tables_preserved": 13, "prior_table_number_map": manuscript["table_map"],
                                     "new_table_numbers": [12], "prior_equations_preserved": 6,
                                     "prior_bibliography_entries_preserved": 22, "new_reference_numbers": [23]},
              "evidence_sha256": evidence, "model_forwards": 0, "optimizer_updates": 0,
              "document_runtime": {"python": platform.python_version(), "pymupdf": fitz.VersionBind,
                                   "native_microsoft_word_available": False},
              "limits": ["This validation rechecks current document structure, page review receipts and evidence bytes. It does not rerun any experiment.",
                         "Historical DOCX/PDF and absent old raw archives retain their prior validation provenance only.",
                         "The completed R76 comparison uses one paired seed on reused development photographs. The R77 notebook is unexecuted.",
                         "Native Word XML and rendered PDF/PNG checks do not constitute a Microsoft Word device test."]}
    check(sha(args.source) == args.expected_source and sha(args.docx) == args.expected_docx and sha(args.pdf) == args.expected_pdf,
          "Document artifacts changed during validation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "passed", "receipt": str(args.output), "receipt_sha256": sha(args.output),
                      "pages": document["pages"], "headings": 36, "references": 23, "tables": 14,
                      "equations": 6, "historical_bindings_preserved": 421, "total_evidence_bindings": len(evidence),
                      "r77_status": "prepared_only"}, indent=2))


if __name__ == "__main__":
    main()

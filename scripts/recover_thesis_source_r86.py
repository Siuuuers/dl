#!/usr/bin/env python3
"""Recover the explanatory manuscript from the saved, newer Word report.

Run with CODEX_PRIMARY_RUNTIME_PYTHON. This recovers supplied report content,
not missing experiment archives. It checks every body paragraph, data-table
cell, figure byte and native equation structure before writing the sources.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml import etree

from build_thesis_docx_r56 import compile_equations, math_element, parse_markdown


BASE_COMMIT = "efc690a470b234c0e6acffaa2c7f986b53408dcb"
REPORT_SHA256 = "38040e1268589882bb15fdf172c11906ca6a86adcbbc4155d6da2eb919facab5"
ADDITION = (
    "Increasing this coefficient preserves each fixed score target and its correction direction. "
    "Downward score pressure on an extra does not mean that the output will fall below the detection cutoff. "
    "If its fixed target remains above that cutoff, minimizing this classification term alone still favours a score above the detection cutoff. "
    "Targets and assignments change as the network learns, so this comparison diagnoses the current learning signal "
    "without predicting the outcome of the planned training experiment."
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def clean(text):
    # Word inserts discretionary URL breaks, and the bibliography uses a tab
    # after its number. Neither changes the manuscript's textual content.
    return re.sub(r"\s+", " ", text.replace("\u200b", "").replace("\u00ad", "")).strip()


def signature(node):
    """Namespace-prefix-independent native mathematical structure."""
    return [etree.QName(node).localname,
            {etree.QName(k).localname: v for k, v in node.attrib.items()},
            node.text or "", [signature(child) for child in node]]


def historical(root, relative):
    return subprocess.check_output(["git", "show", BASE_COMMIT + ":" + relative], cwd=root)


def read_blocks(data):
    with tempfile.TemporaryDirectory(prefix="thesis-source-recovery-") as folder:
        path = Path(folder) / "report.md"
        path.write_bytes(data)
        return parse_markdown(path)


def markdown_table(rows, align):
    def line(values):
        return "| " + " | ".join(v.replace("|", r"\|") for v in values) + " |"
    return "\n".join([line(rows[0]), line(align), *[line(row) for row in rows[1:]]])


def source_from_docx(root, path, old_blocks):
    document = Document(path)
    require(len(document.paragraphs) == 315 and len(document.tables) == 27,
            "The saved report's body inventory differs")
    equations = [b for b in old_blocks if b.kind == "equation"]
    figures = [b for b in old_blocks if b.kind == "image"]
    require(len(equations) == 6 and len(figures) == 1, "Inherited equation/figure inventory differs")
    compiled = compile_equations(equations)
    old_align = {tuple(b.data["rows"][0]): b.data["align"] for b in old_blocks if b.kind == "table"}
    fragments, expected, paragraph_records, table_records, equation_records = [], [], [], [], []
    headings, figure_records = [], []
    counters, paragraph_index, table_index, figure_index, equation_index = [0] * 5, 0, 0, 0, 0
    toc_skipped = 0
    for child in document._element.body:
        kind = etree.QName(child).localname
        if kind == "sectPr":
            continue
        if kind == "p":
            paragraph = Paragraph(child, document)
            index = paragraph_index
            paragraph_index += 1
            style, text = paragraph.style.name, clean(paragraph.text)
            if style.startswith("Thesis TOC "):
                toc_skipped += 1
                continue
            drawings = child.xpath(".//w:drawing")
            if drawings:
                require(not text and len(drawings) == 1, "Unexpected image paragraph content")
                block = figures[figure_index]
                image = root / "docs/thesis" / str(block.data)
                relations = child.xpath(".//a:blip/@r:embed")
                require(len(relations) == 1, "Unexpected embedded image relationship")
                image_data = document.part.related_parts[relations[0]].blob
                require(image.read_bytes() == image_data, "Figure differs from the saved report")
                fragments.append(f"![{block.text}]({block.data})")
                expected.append(("image", block.text, block.data))
                figure_records.append({"paragraph_index": index, "source_path": str(block.data),
                                       "sha256": digest(image_data)})
                figure_index += 1
                continue
            require(bool(text), "Unexpected empty body paragraph")
            if style == "Title":
                fragment, block_kind = "# " + text, "title"
            elif style.startswith("Heading "):
                level = int(style.split()[-1])
                counters[level - 1] += 1
                for later in range(level, len(counters)):
                    counters[later] = 0
                number = ".".join(str(value) for value in counters[:level])
                fragment, block_kind = "#" * (level + 1) + " " + number + " " + text, "heading"
                headings.append({"number": number, "level": level, "title": text})
            else:
                require(style in ("Normal", "Bibliography", "Caption"), "Unexpected paragraph style: " + style)
                fragment, block_kind = text, "caption" if style == "Caption" else "paragraph"
            fragments.append(fragment)
            expected.append((block_kind, text, None))
            paragraph_records.append({"paragraph_index": index, "style": style,
                                      "text_sha256": digest(text.encode())})
            if text == "Table of Contents" and block_kind == "heading":
                fragments.append("[RECOVERED_CONTENTS]")
        elif kind == "tbl":
            table = Table(child, document)
            index = table_index
            table_index += 1
            native_math = child.xpath(".//m:oMath")
            if native_math:
                require(len(native_math) == 1, "Unexpected equation count in layout table")
                block = equations[equation_index]
                require(table.cell(0, 2).text == "(" + block.data + ")", "Equation numbering differs")
                reconstructed = math_element("oMath")
                reconstructed.extend(deepcopy(node) for node in compiled[block.text])
                require(signature(native_math[0]) == signature(reconstructed),
                        "Existing LaTeX no longer reproduces native equation " + block.data)
                fragments.append("$$\n" + block.text + " \\tag{" + block.data + "}\n$$")
                expected.append(("equation", block.text, block.data))
                equation_records.append({"table_index": index, "number": block.data,
                                         "latex_sha256": digest(block.text.encode()),
                                         "native_math_structure_sha256": digest(encoded(signature(native_math[0]))),
                                         "native_math_structure_reproduced_exactly": True})
                equation_index += 1
            else:
                rows = [[clean(cell.text) for cell in row.cells] for row in table.rows]
                alignment = old_align.get(tuple(rows[0]), ["---", *["---:"] * (len(rows[0]) - 1)])
                fragments.append(markdown_table(rows, alignment))
                expected.append(("table", "", rows))
                table_records.append({"table_index": index, "rows": len(rows), "columns": len(rows[0]),
                                      "cells": sum(map(len, rows)), "content_sha256": digest(encoded(rows))})
        else:
            raise RuntimeError("Unhandled document body element: " + kind)
    require(equation_index == 6 and figure_index == 1 and toc_skipped == 43,
            "Equation, figure or generated contents count differs")
    toc = ["<!-- DOCX_TOC_START -->"]
    for heading in headings:
        title = heading["number"] + " " + heading["title"]
        anchor = re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")
        toc.append("  " * (heading["level"] - 1) + f"- [{title}](#{anchor})")
    toc.append("<!-- DOCX_TOC_END -->")
    source = ("\n\n".join(fragments).replace("[RECOVERED_CONTENTS]", "\n".join(toc)) + "\n").encode()
    return source, expected, {"document_paragraphs": paragraph_index, "document_tables": table_index,
                              "recovered_text_paragraphs": len(paragraph_records),
                              "generated_contents_entries": toc_skipped, "headings": len(headings),
                              "paragraphs": paragraph_records, "data_tables": table_records,
                              "equations": equation_records, "figures": figure_records}


def verify_recovery(source, expected):
    _, blocks, headings = read_blocks(source)
    actual = [(b.kind, clean(b.text), b.data["rows"] if b.kind == "table" else b.data if b.kind in ("image", "equation") else None)
              for b in blocks]
    wanted = [(kind, clean(text), data) for kind, text, data in expected]
    require(actual == wanted, "Source parsing does not preserve the complete ordered DOCX content")
    return blocks, headings


def bibliography_from_report(old, blocks):
    refs = [b.text for b in blocks if b.kind == "paragraph" and re.match(r"^\[\d+\]\s", b.text)]
    require(len(refs) == 36 and len(old["entries"]) == 34, "Bibliography inventory differs")
    for number, entry in enumerate(old["entries"], 1):
        require(clean(refs[number - 1]) == f"[{number}] " + clean(entry["ieee_entry"]),
                "Inherited bibliography entry differs: " + str(number))
    new = deepcopy(old)
    additions = [
        {"key": "feng2021tood", "type": "conference_paper", "authors": ["C. Feng", "Y. Zhong", "Y. Gao", "M. R. Scott", "W. Huang"],
         "title": "TOOD: Task-Aligned One-Stage Object Detection", "year": 2021,
         "venue": "IEEE/CVF International Conference on Computer Vision (ICCV)", "pages": "3510–3519",
         "doi": "10.1109/ICCV48922.2021.00349", "url": "https://doi.org/10.1109/ICCV48922.2021.00349",
         "supported_claim": "Task-aligned learning combines classification and localization in assignment and continuous score targets.",
         "limitation": "The citation does not establish that doubling classification strength improves cassette recognition."},
        {"key": "zhang2021varifocalnet", "type": "conference_paper", "authors": ["H. Zhang", "Y. Wang", "F. Dayoub", "N. Sünderhauf"],
         "title": "VarifocalNet: An IoU-Aware Dense Object Detector", "year": 2021,
         "venue": "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)", "pages": "8514–8523",
         "url": "https://openaccess.thecvf.com/content/CVPR2021/html/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.html",
         "supported_claim": "Quality-weighted positive classification and downweighting of easier negatives motivate the fixed asymmetric weighting comparison.",
         "limitation": "Substituting the native cassette pose target tests a loss mechanism, not the complete published architecture or a trained accuracy gain."},
    ]
    for number, entry in enumerate(additions, 35):
        entry.update(reference_number=number, ieee_entry=refs[number - 1].split("]", 1)[1].strip(),
                     recovery={"source": "saved report version 24", "docx_sha256": REPORT_SHA256,
                               "metadata_status": "Recovered from the supplied report, not independently reverified in this source-recovery step"})
        new["entries"].append(entry)
    new["schema"] = "cassette-fyp-i-bibliography-v7"
    new["revised_on"] = "2026-11-29"
    require(new["entries"][:34] == old["entries"], "Inherited bibliography metadata changed")
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    require(digest(args.docx.read_bytes()) == REPORT_SHA256, "Unexpected saved report bytes")
    old_source = historical(root, "docs/thesis/report.md")
    old_bibliography_bytes = historical(root, "docs/thesis/bibliography-fyp-i.json")
    _, old_blocks, _ = read_blocks(old_source)
    recovered, expected, inventory = source_from_docx(root, args.docx, old_blocks)
    blocks, _ = verify_recovery(recovered, expected)
    bibliography = bibliography_from_report(json.loads(old_bibliography_bytes), blocks)
    insertion = next(b.text for b in blocks if b.kind == "paragraph" and b.text.startswith("VarifocalNet gives positive predictions"))
    require(recovered.decode().count(insertion) == 1 and "It has not been trained" in insertion,
            "Prepared classification-gain paragraph differs")
    final = recovered.decode().replace(insertion + "\n\n", insertion + "\n\n" + ADDITION + "\n\n").encode()
    _, final_blocks, final_headings = read_blocks(final)
    require(sum(b.text == ADDITION for b in final_blocks) == 1, "Explanatory paragraph was not inserted once")
    final_without_addition = final.decode().replace(ADDITION + "\n\n", "").encode()
    verify_recovery(final_without_addition, expected)
    bibliography_bytes = (json.dumps(bibliography, ensure_ascii=False, indent=2) + "\n").encode()
    require(";" not in final.decode(), "Unexpected manuscript semicolon")
    require(not re.search(r"github\.com|\bPR\d+\b|\br(?:8[1-6]|53)\b", final.decode(), re.I),
            "Unexpected repository link or internal experiment identifier in manuscript")
    table_numbers = [int(re.match(r"Table (\d+)\.", b.text)[1]) for b in final_blocks
                     if b.kind == "caption" and b.text.startswith("Table ")]
    require(table_numbers == list(range(1, 22)), "Data-table captions are not consecutive")
    equation_sources_before = [(b.text, b.data) for b in old_blocks if b.kind == "equation"]
    equation_sources_after = [(b.text, b.data) for b in final_blocks if b.kind == "equation"]
    require(equation_sources_before == equation_sources_after, "Inherited equation source changed")
    report = root / "docs/thesis/report.md"
    bib = root / "docs/thesis/bibliography-fyp-i.json"
    receipt_path = root / "docs/thesis/evidence/report-r86/source-recovery.json"
    receipt = {"schema": "thesis-source-recovery-r86-v1", "status": "passed_semantic_source_recovery",
               "saved_report": {"filename": args.docx.name, "version": 24, "sha256": REPORT_SHA256},
               "previous_repository_source": {"commit": BASE_COMMIT, "report_sha256": digest(old_source),
                                              "bibliography_sha256": digest(old_bibliography_bytes)},
               "scientific_evidence_status": "The completed proposal, corner-rule transfer and score-target findings were recovered from the saved report. Their absent raw return archives were not independently replayed or reverified by this source recovery.",
               "no_new_experiment": {"model_forwards": 0, "optimizer_updates": 0, "recognition_claim_added": False},
               "preservation": {**inventory, "all_ordered_body_content_preserved": True,
                                "all_data_table_cells_preserved": True, "all_six_equation_structures_identical": True,
                                "first_34_bibliography_entries_preserved": True},
               "addition": {"section": "8.2 Further work", "paragraph": ADDITION,
                            "purpose": "Distinguish score correction direction from crossing the fixed inference cutoff, while targets can evolve during training"},
               "source_counts": dict(Counter(b.kind for b in final_blocks)),
               "reference_count": len(bibliography["entries"]), "heading_count": len(final_headings),
               "recovered_report_sha256": digest(recovered), "final_report_sha256": digest(final),
               "bibliography_sha256": digest(bibliography_bytes),
               "visual_validation_status": "Pending the parent workflow's Word rendering and all-page inspection"}
    report.write_bytes(final)
    bib.write_bytes(bibliography_bytes)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_bytes(encoded(receipt))
    print(json.dumps({"report": str(report), "bibliography": str(bib), "receipt": str(receipt_path),
                      "body_text_paragraphs_preserved": inventory["recovered_text_paragraphs"],
                      "added_paragraphs": 1, "data_tables": len(inventory["data_tables"]),
                      "equations": len(inventory["equations"]), "references": len(bibliography["entries"])}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Bind the QFL case investigation to the revised, visually reviewed report.

Checks artifact integrity and preserved data. Does not repeat model inference,
training or the inherited scientific experiments whose return limits remain.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import fitz
from docx import Document

from build_thesis_docx_r56 import load_page_map, pages_from_pdf, parse_markdown


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docx', type=Path, required=True)
    parser.add_argument('--render-dir', type=Path, required=True)
    parser.add_argument('--page-map', type=Path, required=True)
    parser.add_argument('--headings', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    thesis = root / 'docs/thesis'
    evidence = thesis / 'evidence/report-r87'
    source = thesis / 'report.md'
    previous = thesis / 'history/report-r86.md'
    pdf = args.render_dir / (args.docx.stem + '.pdf')
    title, blocks, headings = parse_markdown(source)
    _, old_blocks, old_headings = parse_markdown(previous)
    counts = Counter(b.kind for b in blocks)
    require(counts['table'] == 21 and counts['equation'] == 6 and counts['image'] == 1,
            'Data-table, equation or figure inventory differs')
    for kind in ('table', 'equation', 'image'):
        current = [(b.text, b.data) for b in blocks if b.kind == kind]
        old = [(b.text, b.data) for b in old_blocks if b.kind == kind]
        require(current == old, 'Preceding ' + kind + ' content differs')
    require(len(headings) == len(old_headings) == 43, 'Heading inventory differs')
    text = source.read_text()
    require(';' not in text, 'Report prose must not contain semicolons')
    require('github.com/' not in text, 'Implementation links belong outside the manuscript')
    abstract = text.split('## 1 Abstract\n', 1)[1].split('## 2 Table of Contents', 1)[0]
    words = len(abstract.split())
    require(150 <= words <= 300, 'Abstract is outside its required range')
    references = [int(n) for n in re.findall(r'^\[(\d+)\]', text, flags=re.M)]
    first = []
    for n in re.findall(r'\[(\d+)\]', text.split('## 10 References', 1)[0]):
        if int(n) not in first:
            first.append(int(n))
    require(first == references == list(range(1, 38)), 'Reference order differs')
    bibliography = read(thesis / 'bibliography-fyp-i.json')
    old_bibliography = read(thesis / 'history/bibliography-r86.json')
    require(bibliography['entries'][:36] == old_bibliography['entries'],
            'Historical bibliography entries changed')
    for entry in bibliography['entries']:
        require(f"[{entry['reference_number']}] {entry['ieee_entry']}" in text,
                'Bibliography metadata and manuscript differ')
    document = Document(args.docx)
    require(len(document.tables) == 27, 'Native Word table inventory differs')
    require(len(document.element.body.xpath('.//m:oMath')) == 6, 'Native equations missing')
    mapped = load_page_map(args.page_map, headings)
    actual = pages_from_pdf(pdf, headings)
    require(mapped == actual, 'Contents pagination is not stable')
    manifest = read(args.headings)
    require(manifest['source_sha256'] == sha(source) and manifest['toc_has_page_numbers'],
            'Heading manifest describes another source')
    require({h['id']: h['page'] for h in manifest['headings']} == actual,
            'Heading manifest pagination differs')
    with fitz.open(pdf) as rendered:
        page_count = len(rendered)
    equation = read(evidence / 'equation-layout-validation.json')
    require(equation['status'] == 'passed' and equation['source_sha256'] == sha(source)
            and equation['docx_sha256'] == sha(args.docx)
            and equation['rendered_pdf_sha256'] == sha(pdf), 'Equation receipt differs')
    pages = []
    visual = sorted(evidence.glob('visual-pages-*.json'))
    for path in visual:
        receipt = read(path)
        require(receipt['status'] == 'passed' and not receipt['blocking_defects'],
                'Unresolved visual defect: ' + path.name)
        require(receipt['docx_sha256'] == sha(args.docx) and receipt['pdf_sha256'] == sha(pdf),
                'Visual receipt binds another render: ' + path.name)
        require(receipt['pages_reviewed'] == [p['page'] for p in receipt['pages']],
                'Visual page list and details differ')
        for p in receipt['pages']:
            require(p['individually_opened_full_resolution'], 'Page not inspected individually')
            require(p['png_sha256'] == sha(args.render_dir / f"page-{p['page']}.png"),
                    'Reviewed page bytes differ')
            pages.append(p['page'])
    require(sorted(pages) == list(range(1, page_count + 1)), 'Page review is incomplete')
    case_dir = thesis / 'evidence/qfl-case-audit-r87'
    case = read(case_dir / 'verification.json')
    require(case['status'] == 'passed' and case['inventory_members_verified'] == 509
            and not case['model_execution'], 'Case audit scope or status differs')
    require(case['source_script_sha256'] == sha(root / 'scripts/analyze_qfl_cases_r87.py'),
            'Case script changed after replay')
    for name, expected in case['output_hashes'].items():
        require(sha(case_dir / name) == expected, 'Case output changed: ' + name)
    separation = read(thesis / 'evidence/qfl-output-review-r87/score-separation.json')
    require(separation['status'] == 'passed' and separation['evaluated_threshold_count'] == 2
            and not separation['new_inference'] and not separation['new_training'],
            'Score-bound scope differs')
    safe = separation['evaluated_conditions'][1]
    require(safe['all_matched_prediction_records_unchanged']
            and safe['known_corner_outcomes_unchanged']
            and safe['removed_extras'] == 6 and safe['removed_duplicates'] == 3,
            'Score-bound preservation differs')
    algebra = read(thesis / 'evidence/qfl-gradient-r87/gradient-algebra.json')
    require(algebra['status'] == 'passed' and algebra['model_forwards'] == 0
            and algebra['source_sha256'] == sha(root / 'scripts/probe_qfl_gradient_r87.py'),
            'Algebra receipt scope or source differs')
    prior = read(thesis / 'history/report-validation-r86.json')
    require(prior['report_source_sha256'] == sha(previous), 'Preceding source binding differs')
    delivery_paths = [source, previous, thesis / 'bibliography-fyp-i.json',
                      thesis / 'history/bibliography-r86.json', thesis / 'history/report-validation-r86.json',
                      thesis / 'research-qfl-cases-r87.md', thesis / 'report-source-map.md',
                      thesis / 'requirements.md', Path(__file__),
                      root / 'scripts/build_thesis_docx_r56.py',
                      root / 'scripts/analyze_qfl_cases_r87.py',
                      root / 'scripts/build_qfl_casebook_r87.py',
                      root / 'scripts/probe_qfl_gradient_r87.py']
    for name in ('qfl-case-audit-r87', 'qfl-output-review-r87', 'qfl-gradient-r87', 'report-r87'):
        delivery_paths.extend(p for p in (thesis / 'evidence' / name).rglob('*')
                              if p.is_file() and '__pycache__' not in p.parts)
    result = {
        'schema': 'fyp-i-report-validation-r87-qfl-cases-v1', 'status': 'passed',
        'validated_at': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope': 'QFL cached case evidence, mathematical probe and document integrity. No new trained recognition result.',
        'title': title, 'report_source_sha256': sha(source),
        'docx_filename': args.docx.name, 'docx_sha256': sha(args.docx),
        'docx_bytes': args.docx.stat().st_size, 'rendered_pdf_sha256': sha(pdf),
        'pages': page_count, 'abstract_words': words, 'decimal_headings_in_contents': 43,
        'heading_page_map': actual, 'first_citation_numbers': first,
        'tables': 21, 'numbered_major_equations': 6, 'figures': 1,
        'all_preceding_table_cells_equations_and_figure_preserved': True,
        'all_final_pages_visually_reviewed': True,
        'visual_receipts': [str(p.relative_to(root)) for p in visual],
        'previous_validation': 'history/report-validation-r86.json',
        'previous_validation_sha256': sha(thesis / 'history/report-validation-r86.json'),
        'delivery_files_sha256': {str(p.relative_to(root)): sha(p) for p in sorted(set(delivery_paths))},
        'validator_model_forwards': 0, 'validator_optimizer_updates': 0,
        'limits': [
            'New case and score analysis uses saved post-native-NMS predictions, not raw proposals or training trajectories.',
            'Synthetic derivatives are not observed checkpoint parameter gradients or recognition improvements.',
            'Older R82/R84 missing-return limitations remain as recorded in the preserved preceding validation.',
            'The prepared R85 training templates and their original execution status are unchanged. Results are awaited.',
            'These reused development images are not independent new captures.',
        ],
    }
    (thesis / 'report-validation-fyp-i.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('status', 'pages', 'abstract_words',
          'tables', 'numbered_major_equations', 'all_final_pages_visually_reviewed')}))


if __name__ == '__main__':
    main()

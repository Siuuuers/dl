#!/usr/bin/env python3
"""Bind the recovered manuscript, reviewed final render and delivery receipts.

This checks document integrity and the stated scope of existing receipts. It
does not replay missing experimental returns or execute a model.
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


def require(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docx', type=Path, required=True)
    parser.add_argument('--render-dir', type=Path, required=True)
    parser.add_argument('--page-map', type=Path, required=True)
    parser.add_argument('--headings', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    thesis = root / 'docs/thesis'
    evidence = thesis / 'evidence/report-r86'
    source = thesis / 'report.md'
    pdf = args.render_dir / (args.docx.stem + '.pdf')
    source_hash, docx_hash, pdf_hash = sha(source), sha(args.docx), sha(pdf)
    title, blocks, headings = parse_markdown(source)
    counts = Counter(block.kind for block in blocks)
    require(counts['table'] == 21 and counts['equation'] == 6 and counts['image'] == 1,
            'Unexpected data table, equation or figure inventory')
    require(len(headings) == 43, 'Unexpected heading inventory')
    text = source.read_text()
    abstract = text.split('## 1 Abstract\n', 1)[1].split('## 2 Table of Contents', 1)[0]
    abstract_words = len(abstract.split())
    require(150 <= abstract_words <= 300, 'Abstract length is outside the requirement')
    require(';' not in text, 'The report requires prose without semicolons')
    references = [int(n) for n in re.findall(r'^\[(\d+)\]', text, flags=re.M)]
    first_citations = []
    for number in re.findall(r'\[(\d+)\]', text.split('## 10 References', 1)[0]):
        if int(number) not in first_citations:
            first_citations.append(int(number))
    require(first_citations == references == list(range(1, 37)),
            'Bibliography or first-citation order changed')
    recovery = read(evidence / 'source-recovery.json')
    require(recovery['final_report_sha256'] == source_hash, 'Recovery source hash differs')
    require(recovery['bibliography_sha256'] == sha(thesis / 'bibliography-fyp-i.json'),
            'Recovered bibliography differs')
    require(all(recovery['preservation'][key] for key in (
        'all_data_table_cells_preserved', 'all_ordered_body_content_preserved',
        'all_six_equation_structures_identical')), 'Source recovery did not pass')
    require(sha(thesis / 'history/report-r81.md') ==
            recovery['previous_repository_source']['report_sha256'],
            'Preceding repository source was not preserved')
    document = Document(args.docx)
    require(len(document.tables) == 27, 'Unexpected native Word table inventory')
    require(len(document.element.body.xpath('.//m:oMath')) == 6,
            'Native Word equations are missing')
    mapped = load_page_map(args.page_map, headings)
    actual = pages_from_pdf(pdf, headings)
    require(mapped == actual, 'Contents pages do not match the final PDF')
    manifest = read(args.headings)
    require(manifest['source_sha256'] == source_hash and manifest['toc_has_page_numbers'],
            'Heading manifest does not describe the final source')
    require({h['id']: h['page'] for h in manifest['headings']} == actual,
            'Heading manifest pages differ')
    with fitz.open(pdf) as rendered:
        page_count = len(rendered)
    equation = read(evidence / 'equation-layout-validation.json')
    require(equation['status'] == 'passed' and equation['source_sha256'] == source_hash
            and equation['docx_sha256'] == docx_hash
            and equation['rendered_pdf_sha256'] == pdf_hash,
            'Equation validation does not bind the final artifacts')
    toc = read(evidence / 'toc-layout-validation.json')
    require(toc['status'] == 'passed' and toc['docx_sha256'] == docx_hash
            and toc['pdf_sha256'] == pdf_hash
            and toc['builder_sha256'] == sha(root / 'scripts/build_thesis_docx_r56.py'),
            'TOC layout validation does not bind the final artifacts')
    visual_paths = sorted(evidence.glob('visual-pages-*.json'))
    reviewed = []
    for path in visual_paths:
        receipt = read(path)
        require(receipt['status'] == 'passed' and not receipt['blocking_defects'],
                'Visual review has an unresolved defect: ' + path.name)
        require(receipt['docx_sha256'] == docx_hash and receipt['pdf_sha256'] == pdf_hash,
                'Visual review binds another render: ' + path.name)
        require(receipt['pages_reviewed'] == [p['page'] for p in receipt['pages']],
                'Visual page list differs from its detailed observations')
        for page in receipt['pages']:
            number = page['page']
            require(page['individually_opened_full_resolution'], 'Page was not individually inspected')
            require(page['png_sha256'] == sha(args.render_dir / f'page-{number}.png'),
                    f'Page {number} changed after visual review')
            reviewed.append(number)
    require(sorted(reviewed) == list(range(1, page_count + 1)),
            'Final pages are missing or duplicated in the visual review')
    notebook_path = thesis / 'evidence/classification-gain-r85/notebook-delivery-validation.json'
    notebooks = read(notebook_path)
    require(not notebooks['gpu_training_executed'] and notebooks['new_model_forwards'] == 0,
            'Notebook scope changed unexpectedly')
    for item in notebooks['notebooks']:
        path = root / item['path']
        require(sha(path) == item['sha256'], 'Notebook changed after delivery review')
        cells = [c for c in read(path)['cells'] if c['cell_type'] == 'code']
        require(len(cells) == 4, 'Unexpected notebook code-cell count')
        for index, cell in enumerate(cells, 1):
            compile(''.join(cell['source']), f'{path.name}:cell{index}', 'exec')
            require(cell['execution_count'] is None and not cell['outputs'],
                    'Delivered template must not imply a completed training run')
    audit_path = thesis / 'evidence/handoff-r86/published-state-audit.json'
    audit = read(audit_path)
    require(audit['status'] == 'passed' and audit['model_calls'] == 0,
            'Published-state audit scope differs')
    for path, expected in audit['source_sha256'].items():
        require(sha(root / path) == expected, 'Count-audit source changed: ' + path)
    historical_path = evidence / 'historical-evidence-bindings.json'
    historical = read(historical_path)
    require(historical['status'] == 'historical_bindings_preserved',
            'Historical evidence bindings did not pass')
    require(historical['reference_receipt']['sha256'] ==
            sha(thesis / 'history/report-validation-r81.json'),
            'Historical audit does not bind the preserved validation receipt')
    delivery_paths = [source, thesis / 'bibliography-fyp-i.json', thesis / 'requirements.md',
                      thesis / 'report-source-map.md', thesis / 'research-next-step-r86.md',
                      thesis / 'history/report-r81.md', thesis / 'history/report-validation-r81.json',
                      evidence / 'source-recovery.json', evidence / 'equation-layout-validation.json',
                      evidence / 'toc-layout-validation.json',
                      historical_path, notebook_path, audit_path, *visual_paths,
                      root / 'scripts/build_thesis_docx_r56.py', Path(__file__),
                      root / 'scripts/recover_thesis_source_r86.py',
                      root / 'scripts/audit_thesis_handoff_r86.py',
                      *[root / item['path'] for item in notebooks['notebooks']]]
    result = {
        'schema': 'fyp-i-report-validation-r86-recovery-v1',
        'status': 'passed',
        'validated_at': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'timezone': 'Asia/Hong_Kong',
        'scope': 'Recovered document integrity, final visual layout, receipt bindings and notebook delivery. No new scientific execution.',
        'title': title, 'report_source_sha256': source_hash,
        'docx_filename': args.docx.name, 'docx_sha256': docx_hash,
        'docx_bytes': args.docx.stat().st_size, 'rendered_pdf_sha256': pdf_hash,
        'pages': page_count, 'abstract_words': abstract_words,
        'decimal_headings_in_contents': len(headings), 'heading_page_map': actual,
        'first_citation_numbers': first_citations, 'bibliography_reference_numbers': references,
        'numbered_major_equations': 6, 'equation_layout_rows': 6, 'figures': 1, 'tables': 21,
        'acknowledgements_included': False, 'all_final_pages_visually_reviewed': True,
        'visual_receipts': [str(p.relative_to(root)) for p in visual_paths],
        'source_recovery': 'evidence/report-r86/source-recovery.json',
        'historical_evidence': 'evidence/report-r86/historical-evidence-bindings.json',
        'previous_validation': 'history/report-validation-r81.json',
        'previous_validation_sha256': sha(thesis / 'history/report-validation-r81.json'),
        'delivery_files_sha256': {str(p.relative_to(root)): sha(p) for p in delivery_paths},
        'validator_model_forwards': 0, 'validator_optimizer_updates': 0,
        'limits': [
            'Completed R82/R84 findings are inherited from the saved Word manuscript. Their absent raw returns were not independently replayed.',
            'Historical evidence hashes and available count continuity do not rerun historical training or inference.',
            'Only notebook setup cells were executed. GPU package installation, resource trials, full training and final recognition evaluation remain unexecuted.',
            'Native Word XML and reviewed PDF/PNG pages do not constitute a Microsoft Word device test.'
        ]
    }
    (thesis / 'report-validation-fyp-i.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('status', 'pages', 'abstract_words',
          'decimal_headings_in_contents', 'tables', 'numbered_major_equations',
          'validator_model_forwards', 'validator_optimizer_updates')}))


if __name__ == '__main__':
    main()

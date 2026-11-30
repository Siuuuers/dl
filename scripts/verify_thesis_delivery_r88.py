#!/usr/bin/env python3
"""Bind returned seed-46 evidence to the revised, individually reviewed report.

This validates retained evidence and artifact integrity. It executes no model,
optimizer, experiment replay or inherited scientific experiment.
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


ARCHIVE_SHA = 'd0562da2c2b55135db5a21e72a44749d3b418f02c901ec08e5eab011325ba151'
RETURN_COMMIT = '3a9114dd389d4296109beb7fe3c95af3f4db8b60'
SOURCE_COMMIT = 'efc690a470b234c0e6acffaa2c7f986b53408dcb'
ARMS = ('cls_0p5', 'cls_1p0')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def check_new_evidence(root, thesis):
    audit_dir = thesis / 'evidence/classification-gain-r88'
    audit = read(audit_dir / 'verification.json')
    require(audit['status'] == 'passed' and audit['archive_bytes'] == 3805529
            and audit['archive_sha256'] == ARCHIVE_SHA
            and audit['return_commit'] == RETURN_COMMIT and audit['source_commit'] == SOURCE_COMMIT,
            'Returned seed-46 archive identity differs')
    require(audit['inventory_members_verified'] == 140
            and audit['source_members_verified_against_git'] == 120
            and audit['python_source_files_verified'] == 98
            and audit['training_and_validation_labels_verified_in_nested_return'] == 157,
            'Returned source or label verification scope differs')
    require(audit['measurement_exactly_replayed'] and audit['independently_replayed_metrics']
            and audit['metric_rows_exactly_replayed'] == 16
            and set(audit['detail_groups_exactly_replayed']) == {
                'native-predictions', 'predictions', 'suppression', 'associations', 'per-image', 'cases'},
            'Original replay completeness differs')
    require(audit['model_forwards'] == audit['optimizer_updates'] == 0,
            'Audit scope includes unexpected model execution')
    require(audit['script_sha256'] == sha(root / 'scripts/analyze_classification_gain_r88.py'),
            'Audit script changed after replay')
    for name, expected in audit['output_sha256'].items():
        require(sha(audit_dir / name) == expected, 'Audited output changed: ' + name)
    paired = audit['paired_training']
    require(paired['equal_initial_state_sample_order_augmented_inputs']
            and paired['consumed_configuration_rows_verified_per_arm'] == 1050
            and paired['per_arm_epochs'] == 30 and paired['per_arm_optimizer_steps'] == 78
            and paired['per_arm_presentations'] == 4110
            and not paired['checkpoint_bytes_unwrapped_or_loaded'] and not paired['cpu_guard_rerun'],
            'Paired training receipt interpretation differs')
    summary = read(audit_dir / 'summary.json')
    require(summary['archive_sha256'] == ARCHIVE_SHA and summary['training_seed'] == 46
            and summary['reference_fronts'] == 658 and summary['photographs'] == 20
            and summary['known_individual_corners'] == 1223,
            'Seed-46 primary cohort differs')
    expected_rows = [
        ('cls_0p5', 'original', [18, 50, 13, 570, 582]),
        ('cls_0p5', 'two_view', [18, 50, 13, 572, 583]),
        ('cls_1p0', 'original', [17, 48, 13, 569, 582]),
        ('cls_1p0', 'two_view', [17, 48, 13, 570, 583]),
    ]
    for arm, view, expected in expected_rows:
        row = summary['primary_metrics'][arm][view]
        actual = [row['detection'][k] for k in ('fn', 'fp', 'duplicate_fp')]
        actual += [row['pairs'][k] for k in ('within5', 'within10')]
        require(actual == expected and row['pairs']['eligible'] == 583,
                'Primary seed-46 result differs: ' + arm + '/' + view)
    require(all(row == {'gained': ['new_000008/R007'], 'lost': []}
                for row in summary['detection_changes'].values()), 'Recovered-front identity differs')
    require(summary['reference_known_corner_groups'] == {'0': 18, '1': 57, '2': 583},
            'Partial-front denominators differ')
    all_reference = read(audit_dir / 'all-reference-replay.json')
    for arm in ARMS:
        for view in ('original', 'two_view'):
            diag = all_reference['r73_diagnostics'][arm][view]
            require(diag['invalid_outputs'] == diag['empty_image_outputs'] == 0,
                    'Invalid or empty-scene result differs')
    review_dir = thesis / 'evidence/classification-review-r88'
    review = read(review_dir / 'summary.json')
    require(review['status'] == 'completed' and review['source_archive_sha256'] == ARCHIVE_SHA,
            'Independent review archive identity differs')
    require(review['script_sha256'] == sha(root / 'scripts/review_classification_gain_r88.py')
            and review['protocol_sha256'] == sha(review_dir / 'protocol.json')
            and review['existing_rule_source_sha256'] == sha(root / 'scripts/analyze_corner_suppression_r69.py'),
            'Independent review source or protocol changed')
    require(review['baseline_metric_groups_exactly_reproduced'] == 8
            and review['independently_implemented_selections_equal_existing_rule'] == 120
            and not review['fresh_inference'] and not review['training'] and not review['threshold_search'],
            'Independent review execution scope differs')
    for name, identity in read(review_dir / 'inventory.json')['files'].items():
        path = review_dir / name
        require(path.stat().st_size == identity['bytes'] and sha(path) == identity['sha256'],
                'Independent review output changed: ' + name)
    matrix = review['matrix']
    require(len(matrix) == 24 and len({(r['reference'], r['arm'], r['variant']) for r in matrix}) == 24,
            'Fixed-rule matrix inventory differs')
    qualified = [r for r in matrix if r['variant'] == 'corner_qualified_nms_060']
    require(len(qualified) == 8 and all(not any(r[k] for k in ('lost_match_ids', 'gained_match_ids', 'rematched_ids'))
                                      for r in qualified), 'Fixed-rule match preservation differs')
    changes = read(review_dir / 'target-changes.json')
    require(not any(r['variant'] == 'corner_qualified_nms_060' for r in changes),
            'Corner-qualified selection changes a matched identity or known corner')
    for arm, expected in (('cls_0p5', [18, 44, 11, 572, 583]), ('cls_1p0', [17, 45, 11, 570, 583])):
        row = next(r for r in qualified if r['reference'] == 'r73' and r['arm'] == arm)
        require([row[k] for k in ('misses', 'extras', 'duplicates', 'pair5', 'pair10')] == expected,
                'Fixed-rule primary result differs')
    return {'original_metric_rows': 16, 'original_detail_groups': 6,
            'independent_baseline_metric_groups': 8, 'fixed_rule_matrix_rows': 24,
            'fixed_rule_selections_checked': 120, 'archive_sha256': ARCHIVE_SHA,
            'return_commit': RETURN_COMMIT, 'source_commit': SOURCE_COMMIT,
            'seed46_completed': True, 'seed47_result_included': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docx', type=Path, required=True)
    parser.add_argument('--render-dir', type=Path, required=True)
    parser.add_argument('--page-map', type=Path, required=True)
    parser.add_argument('--headings', type=Path, required=True)
    parser.add_argument('--equation-validation', type=Path,
                        help='Existing equation-check receipt. Defaults to evidence/report-r88/equation-layout-validation.json.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    thesis = root / 'docs/thesis'
    evidence = thesis / 'evidence/report-r88'
    source = thesis / 'report.md'
    previous = thesis / 'history/report-r87.md'
    previous_validation = thesis / 'history/report-validation-r87.json'
    previous_bibliography = thesis / 'history/bibliography-r87.json'
    equation_path = args.equation_validation or evidence / 'equation-layout-validation.json'
    pdf = args.render_dir / (args.docx.stem + '.pdf')
    title, blocks, headings = parse_markdown(source)
    _, old_blocks, old_headings = parse_markdown(previous)
    counts = Counter(block.kind for block in blocks)
    require(counts['table'] == 22 and counts['equation'] == 6 and counts['image'] == 1,
            'Data-table, equation or figure inventory differs')
    tables = [block.data for block in blocks if block.kind == 'table']
    old_tables = [block.data for block in old_blocks if block.kind == 'table']
    require(len(old_tables) == 21 and tables[:19] + tables[20:] == old_tables,
            'A preceding table body changed or the new Table 20 is misplaced')
    for kind in ('equation', 'image'):
        require([(b.text, b.data) for b in blocks if b.kind == kind]
                == [(b.text, b.data) for b in old_blocks if b.kind == kind],
                'Preceding ' + kind + ' content differs')
    heading_keys = ('id', 'number', 'level', 'title', 'search_text')
    require(len(headings) == 44 and len(old_headings) == 43
            and [{k: h[k] for k in heading_keys} for h in headings if h['id'] != 'hdg_7_19']
            == [{k: h[k] for k in heading_keys} for h in old_headings],
            'Heading inventory differs beyond the new Section 7.19')
    text = source.read_text()
    require(';' not in text, 'Report prose must not contain semicolons')
    require('github.com/' not in text, 'Implementation links belong outside the manuscript')
    require([int(n) for n in re.findall(r'^Table (\d+)\.', text, flags=re.M)] == list(range(1, 23)),
            'Table captions are not consecutively numbered')
    abstract = text.split('## 1 Abstract\n', 1)[1].split('## 2 Table of Contents', 1)[0]
    words = len(abstract.split())
    require(150 <= words <= 300, 'Abstract is outside its required range')
    references = [int(n) for n in re.findall(r'^\[(\d+)\]', text, flags=re.M)]
    first = []
    for n in re.findall(r'\[(\d+)\]', text.split('## 10 References', 1)[0]):
        if int(n) not in first:
            first.append(int(n))
    require(first == references == list(range(1, 39)), 'Reference order differs')
    bibliography = read(thesis / 'bibliography-fyp-i.json')
    old_bibliography = read(previous_bibliography)
    require(len(bibliography['entries']) == 38 and len(old_bibliography['entries']) == 37
            and bibliography['entries'][:37] == old_bibliography['entries'],
            'Historical bibliography entries changed')
    for entry in bibliography['entries']:
        require(f"[{entry['reference_number']}] {entry['ieee_entry']}" in text,
                'Bibliography metadata and manuscript differ')
    scientific = check_new_evidence(root, thesis)
    require(tables[19]['rows'] == [
        ['Classification coefficient and output', 'Misses', 'Extras', 'Duplicates', 'Within 5 pixels', 'Within 10 pixels'],
        ['0.5, original', '18', '50', '13', '570', '582'],
        ['0.5, averaged', '18', '50', '13', '572', '583'],
        ['1.0, original', '17', '48', '13', '569', '582'],
        ['1.0, averaged', '17', '48', '13', '570', '583']],
        'Table 20 differs from the independently bound first-pair result')
    document = Document(args.docx)
    require(len(document.tables) == 28, 'Native Word table inventory differs')
    require(len(document.element.body.xpath('.//m:oMath')) == 6, 'Native equations missing')
    require(len(document.inline_shapes) == 1, 'Native Word figure inventory differs')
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
    equation = read(equation_path)
    require(equation['status'] == 'passed' and equation['source_sha256'] == sha(source)
            and equation['docx_sha256'] == sha(args.docx)
            and equation['rendered_pdf_sha256'] == sha(pdf), 'Equation receipt differs')
    require(equation['structure']['data_tables'] == 22
            and equation['structure']['equation_layout_rows'] == 6,
            'Equation checker validated a different table inventory')
    pages = []
    visual = sorted(evidence.glob('visual-pages-*.json'))
    for path in visual:
        receipt = read(path)
        require(receipt['status'] == 'passed' and not receipt['blocking_defects'],
                'Unresolved visual defect: ' + path.name)
        require(receipt['docx_sha256'] == sha(args.docx) and receipt['pdf_sha256'] == sha(pdf)
                and receipt['final_report_page_count'] == page_count,
                'Visual receipt binds another render: ' + path.name)
        require(receipt['pages_reviewed'] == [p['page'] for p in receipt['pages']],
                'Visual page list and details differ')
        for page in receipt['pages']:
            require(page['individually_opened_full_resolution']
                    and page['no_clipping_overlap_broken_glyphs_or_footer_collision'],
                    'Page lacks a completed individual visual review')
            require(page['png_sha256'] == sha(args.render_dir / f"page-{page['page']}.png"),
                    'Reviewed page bytes differ')
            pages.append(page['page'])
    require(sorted(pages) == list(range(1, page_count + 1)), 'Page review is incomplete or duplicated')
    prior = read(previous_validation)
    require(prior['status'] == 'passed' and prior['report_source_sha256'] == sha(previous)
            and prior['delivery_files_sha256']['docs/thesis/bibliography-fyp-i.json'] == sha(previous_bibliography),
            'Preceding source or bibliography binding differs')
    historical_bindings = {}
    for path, expected in prior['delivery_files_sha256'].items():
        if (path.startswith('docs/thesis/evidence/qfl-') or path.startswith('docs/thesis/evidence/report-r87/')
                or path in ('docs/thesis/research-qfl-cases-r87.md', 'scripts/analyze_qfl_cases_r87.py',
                            'scripts/probe_qfl_gradient_r87.py', 'scripts/build_qfl_casebook_r87.py')):
            require(sha(root / path) == expected, 'Preserved R87 evidence changed: ' + path)
            historical_bindings[path] = expected
    require(historical_bindings, 'No historical scientific bindings were retained')
    delivery_paths = [source, previous, previous_validation, previous_bibliography,
                      thesis / 'bibliography-fyp-i.json', thesis / 'report-source-map.md',
                      thesis / 'requirements.md', thesis / 'classification-gain-results-r88.md',
                      thesis / 'research-next-methods-r88.md', Path(__file__),
                      root / 'scripts/build_thesis_docx_r56.py',
                      root / 'scripts/analyze_classification_gain_r88.py',
                      root / 'scripts/review_classification_gain_r88.py',
                      root / 'scripts/analyze_corner_suppression_r69.py']
    for name in ('classification-gain-r88', 'classification-review-r88', 'report-r88'):
        delivery_paths.extend(p for p in (thesis / 'evidence' / name).rglob('*')
                              if p.is_file() and '__pycache__' not in p.parts)
    if equation_path.resolve().is_relative_to(root):
        delivery_paths.append(equation_path.resolve())
    result = {
        'schema': 'fyp-i-report-validation-r88-classification-seed46-v1', 'status': 'passed',
        'validated_at': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope': 'Returned seed-46 paired evidence, separate cached output-rule analysis and document integrity. No new model execution.',
        'title': title, 'report_source_sha256': sha(source),
        'docx_filename': args.docx.name, 'docx_sha256': sha(args.docx),
        'docx_bytes': args.docx.stat().st_size, 'rendered_pdf_sha256': sha(pdf),
        'pages': page_count, 'abstract_words': words, 'decimal_headings_in_contents': 44,
        'heading_page_map': actual, 'first_citation_numbers': first,
        'tables': 22, 'numbered_major_equations': 6, 'figures': 1,
        'all_preceding_table_cells_equations_and_figure_preserved': True,
        'new_table_number': 20, 'preceding_appendix_table_renumbering': {'20': 21, '21': 22},
        'preceding_bibliography_entries_preserved': 37, 'new_reference_number': 38,
        'all_final_pages_visually_reviewed': True,
        'visual_receipts': [str(p.relative_to(root)) for p in visual],
        'equation_validation_sha256': sha(equation_path),
        'page_map_sha256': sha(args.page_map), 'headings_manifest_sha256': sha(args.headings),
        'previous_validation': 'history/report-validation-r87.json',
        'previous_validation_sha256': sha(previous_validation),
        'preserved_historical_scientific_files_sha256': historical_bindings,
        'seed46_evidence_bindings': scientific,
        'delivery_files_sha256': {str(p.relative_to(root)): sha(p) for p in sorted(set(delivery_paths))},
        'validator_model_forwards': 0, 'validator_optimizer_updates': 0,
        'limits': [
            'Seed 46 is complete. Seed 47 is running as reported by the user and has no result in this revision.',
            'Archived recognition and training receipts are reviewed. This validator does not recreate training tensors or load model weights.',
            'The new prediction cache is after native NMS and confidence filtering above 0.25. It cannot recover raw proposals or low-floor AP.',
            'The fixed output rule is a separate intervention from classification strength.',
            'QFL assignment and shared-gradient proposals remain unexecuted hypotheses.',
            'R87 scientific evidence is preserved by historical hashes, without rerunning it.',
            'Earlier R82/R84 missing-return limitations remain in the preserved historical validation chain.',
            'The reused development images are not independent new captures.',
        ],
    }
    (thesis / 'report-validation-fyp-i.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'pages', 'abstract_words', 'tables',
          'numbered_major_equations', 'all_final_pages_visually_reviewed')}))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Bind the detection-priority revision and prepared notebook to the final report.

This checks existing evidence, source identities and document integrity. It does
not run a model, optimizer, native assignment diagnostic or training experiment.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import fitz
from docx import Document

from build_thesis_docx_r56 import load_page_map, pages_from_pdf, parse_markdown
from verify_thesis_delivery_r89 import check_new_evidence as check_r89_evidence
from verify_thesis_delivery_r89 import read, require, sha


PRIMARY = ('misses', 'duplicates', 'other_extras')
GAIN_IDS = ['r73/new_000008/R001', 'r73/new_000010/R014',
            'r73/new_000010/R032', 'r73/new_000011/R059']
LOSS_IDS = ['r73/new_000010/R031', 'r73/new_000089/R042']


def check_detection_evidence(root, thesis):
    folder = thesis / 'evidence/detection-priorities-r90'
    summary = read(folder / 'summary.json')
    require(summary['status'] == 'passed' and summary['total_recipe_rows'] == 104
            and summary['existing_qfl_rows_exactly_replayed'] == 44
            and summary['new_corrected_reference_rows'] == 12
            and summary['classification_rows_retained'] == 48,
            'Detection-priority evidence inventory differs')
    require(summary['model_forwards'] == summary['optimizer_updates'] == 0
            and not summary['new_thresholds'] and not summary['annotations_changed'],
            'Cached comparison execution scope differs')
    require(summary['objective'] == {
        'automatic_promotion': False, 'corner_metric_veto': False,
        'extras_equal_duplicates_plus_other_extras': True,
        'five_pixel_accuracy_is_secondary': True, 'minimize': list(PRIMARY),
        'numeric_tradeoff_weights': None}, 'Primary outcome definition differs')
    require(summary['script_sha256'] == sha(root / 'scripts/analyze_detection_priorities_r90.py'),
            'Detection-priority helper changed after replay')
    for name, expected in summary['source_files_sha256'].items():
        require(sha(root / name) == expected, 'Cached comparison source changed: ' + name)
    for name, expected in summary['output_sha256'].items():
        require(sha(folder / name) == expected, 'Cached comparison output changed: ' + name)
    with (folder / 'matrix.csv').open(newline='') as source:
        rows = list(csv.DictReader(source))
    numeric = ('fronts', 'outputs', 'misses', 'extras', 'duplicates', 'other_extras')
    for row in rows:
        row.update({key: int(row[key]) for key in numeric})
        require(row['extras'] == row['duplicates'] + row['other_extras']
                and row['outputs'] == row['fronts'] - row['misses'] + row['extras'],
                'Detection outcomes do not conserve counts')
    keys = [(r['experiment'], r['reference'], r['method'], r['variant']) for r in rows]
    require(len(rows) == len(set(keys)) == 104, 'Repeated or missing recipe row')
    groups = defaultdict(list)
    for row in rows:
        groups[row['experiment'], row['reference']].append(row)
    stored_groups = {(g['experiment'], g['reference']): g for g in summary['nondominated_groups']}
    require(len(groups) == len(stored_groups) == 13 and groups.keys() == stored_groups.keys(),
            'Experimental or reference populations were pooled')
    for key, members in groups.items():
        stored = stored_groups[key]
        dominated = {}
        for row in members:
            name = row['method'] + '/' + row['variant']
            dominated[name] = sorted(other['method'] + '/' + other['variant'] for other in members
                                     if all(other[k] <= row[k] for k in PRIMARY)
                                     and any(other[k] < row[k] for k in PRIMARY))
        require(stored['recipe_count'] == len(members)
                and {k: sorted(v) for k, v in stored['dominated_by'].items()} == dominated
                and sorted(stored['nondominated']) == sorted(k for k, v in dominated.items() if not v),
                'Independent detection-only dominance differs: ' + '/'.join(key))
    by_key = dict(zip(keys, rows))
    for ref, native_counts, candidate_counts in (
            ('r50', [18, 49, 4, 45], [16, 42, 0, 42]),
            ('r73', [21, 48, 4, 44], [19, 41, 0, 41])):
        control = by_key['qfl_pr157', ref, 'pr157_native', 'unchanged']
        candidate = by_key['qfl_pr157', ref, 'pr157_qfl', 'additional_nms_050']
        fields = ('misses', 'extras', 'duplicates', 'other_extras')
        require([control[k] for k in fields] == native_counts
                and [candidate[k] for k in fields] == candidate_counts,
                'Selected full-recipe counts differ: ' + ref)
        comparison = next(r for r in summary['full_recipe_vs_unchanged_control']
                          if r['experiment'] == 'qfl_pr157' and r['reference'] == ref
                          and r['candidate'] == 'pr157_qfl/additional_nms_050')
        require(comparison['control'] == 'pr157_native/unchanged'
                and comparison['relationship'] == 'candidate_dominates'
                and comparison['candidate_minus_control'] == {
                    'misses': -2, 'extras': -7, 'duplicates': -4, 'other_extras': -3},
                'Full-recipe detection improvement differs: ' + ref)
    for ref in ('supplied664', 'frozen666'):
        control = by_key['qfl_pr157', ref, 'pr157_native', 'unchanged']
        candidate = by_key['qfl_pr157', ref, 'pr157_qfl', 'additional_nms_050']
        require(candidate['misses'] - control['misses'] == 2,
                'Adverse older-reference sensitivity was lost')
    cases = read(folder / 'corrected-reference-case-changes.json')
    require(len(cases) == 16 and Counter(r['comparison'] for r in cases) == {
        'within_model_rule': 10, 'full_recipe': 6}, 'Case comparison inventory differs')
    selected = next(r for r in cases if r.get('candidate') == 'pr157_qfl/additional_nms_050')
    require(selected['reference'] == 'r73' and selected['control'] == 'pr157_native/unchanged'
            and selected['detection_gain_ids'] == GAIN_IDS and selected['detection_loss_ids'] == LOSS_IDS,
            'Four-gain/two-loss detection ledger differs')
    focus = summary['corrected_reference_qfl_050_vs_native_unchanged']
    require(all(focus[key] == selected[key] for key in focus), 'Summary and full-recipe ledger differ')
    require(not any(d['rematched_within_one_model'] for d in selected['details']),
            'Different model identities were described as within-model rematches')
    full_corner = next(d for d in selected['details'] if d['reference_id'] == 'r73/new_000056/R014')
    within = next(r for r in cases if r.get('method') == 'pr157_qfl'
                  and r.get('variant') == 'additional_nms_050')
    within_corner = next(d for d in within['details'] if d['reference_id'] == 'r73/new_000056/R014')
    for record, before in ((full_corner, 2.7498236615363787), (within_corner, 2.434512761425339)):
        require(math.isclose(record['before']['known_corner_outcomes'][0]['error_px'], before, abs_tol=1e-12)
                and math.isclose(record['after']['known_corner_outcomes'][0]['error_px'],
                                 15.262921050449137, abs_tol=1e-12),
                'Secondary corner regression or comparison baseline differs')
    return {'recipe_rows': 104, 'historical_qfl_rows_exactly_replayed': 44,
            'new_corrected_reference_rows': 12, 'classification_rows_retained': 48,
            'separate_experiment_reference_groups': 13,
            'independent_detection_only_dominance_checked': True,
            'detection_gain_ids': GAIN_IDS, 'detection_loss_ids': LOSS_IDS,
            'five_pixel_corner_metric_is_secondary_without_veto': True,
            'additional_filter_is_not_changed_native_nms': True,
            'full_recipe_difference_does_not_isolate_training_loss': True,
            'model_forwards': 0, 'optimizer_updates': 0}, by_key


def check_notebook_evidence(root, thesis):
    folder = thesis / 'evidence/qfl-assignment-r90'
    preflight = read(folder / 'preexecution-validation.json')
    core = root / 'scripts/analyze_qfl_assignment_r90.py'
    require(preflight['status'] == 'passed' and preflight['script_sha256'] == sha(core)
            and preflight['archive_sha256'] == 'cf7b7b71349b9412bd5272001f5071afcf8d3b356423deb6c233cb1e6c326c4a'
            and preflight['archive_inventory_members_verified'] == 509
            and preflight['development_images'] == 20
            and preflight['original_per_image_metric_groups_exactly_replayed'] == 40
            and preflight['operating_output_selectors'] == 1410
            and preflight['archived_support_selectors'] == 72
            and preflight['archived_support_roles_without_saved_candidate'] == 6,
            'Core preexecution scope or source differs')
    require(preflight['image_forwards'] == preflight['optimizer_updates'] == 0
            and not preflight['model_weights_loaded'] and not preflight['native_preflight_executed'],
            'Preexecution evidence was mistaken for a native model run')
    scalar = preflight['scalar_preflight']
    require(scalar['status'] == 'passed' and scalar['finite_difference_checks'] == 168
            and scalar['foreground_identity_checks'] == 70
            and max(scalar['maximum_absolute_errors'].values()) < 3e-9
            and scalar['zero_target_foreground_preserved']
            and scalar['unevaluated_zero_target_foreground_owner_preserved']
            and scalar['ambiguity_and_no_match_stay_unavailable']
            and scalar['distinct_archived_outputs_cannot_share_one_current_anchor']
            and scalar['repeated_roles_for_same_archived_output_preserved'], 'Core scalar guard differs')
    require(preflight['operating_counts'] == {
        'native': {'duplicate': 4, 'matched': 636, 'other_extra': 45},
        'qfl': {'duplicate': 17, 'matched': 642, 'other_extra': 66}},
        'Archived operating-output membership differs')
    require(preflight['existing_additional_nms_050_selection_membership_bound_to_exact_archived_predictions']
            and preflight['retained_operating_outputs_additional_nms_050'] == {'native': 657, 'qfl': 680},
            'Existing output-rule subset is not bound to the saved pool')
    packaging = read(folder / 'packaging-validation.json')
    require(packaging['status'] == 'passed' and packaging['synthetic_packaging_fixtures_only']
            and packaging['script_sha256'] == sha(root / 'scripts/package_qfl_assignment_return_r90.py')
            and packaging['production_upload_limit_bytes'] == 20 * 1024 * 1024
            and packaging['model_forwards'] == packaging['optimizer_updates'] == 0
            and len(packaging['cases']) == 6 and all(r['passed'] for r in packaging['cases']),
            'Return packaging fixtures differ')
    delivery = read(folder / 'notebook-delivery-validation.json')
    require(delivery['schema'] == 'qfl-assignment-r90-notebook-delivery-v1'
            and delivery['status'] == 'passed' and delivery['driver_sha256'] == sha(core)
            and delivery['builder_sha256'] == sha(root / 'scripts/build_qfl_assignment_r90_notebook.py'),
            'Notebook delivery source differs')
    book_path = root / delivery['notebook']
    require(book_path == root / 'notebooks/baomai_qfl_assignment_r90.ipynb'
            and delivery['notebook_sha256'] == sha(book_path), 'Delivered notebook bytes differ')
    book = read(book_path)
    cells = [c for c in book['cells'] if c['cell_type'] == 'code']
    require(len(cells) == delivery['code_cells_compiled'] == 4
            and delivery['actual_code_cells_executed'] == [1]
            and len(delivery['checks']) == 6 and all(r['passed'] for r in delivery['checks'])
            and {r['case'] for r in delivery['checks']} == {
                'fresh-remote-bootstrap', 'existing-checkout-replay', 'untracked-source-preserved',
                'manifest-hash-mismatch-preserved', 'nonempty-unrelated-source-preserved',
                'nested-cache-refused-before-creation'},
            'Notebook compilation or bootstrap checks differ')
    for cell in cells:
        require(cell['execution_count'] is None and not cell['outputs'], 'Notebook includes an execution claim')
        compile(''.join(cell['source']), 'r90-delivered-cell', 'exec')
    first_cell = ''.join(cells[0]['source'])
    assignments = {}
    for node in ast.parse(first_cell).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('SOURCE_COMMIT', 'DRIVER_SHA256', 'SOURCE_HASHES'):
                assignments[node.targets[0].id] = ast.literal_eval(node.value)
    metadata = book['metadata']
    require(re.fullmatch('[0-9a-f]{40}', delivery['source_commit'])
            and assignments['SOURCE_COMMIT'] == metadata['source_commit'] == delivery['source_commit']
            and assignments['DRIVER_SHA256'] == metadata['driver_sha256'] == sha(core)
            and metadata['status'] == 'prepared-not-executed'
            and metadata['image_forwards'] == 40 and metadata['assignment_records'] == 160
            and not metadata['training'] and not metadata['automatic_promotion'],
            'Notebook immutable pin or planned execution scope differs')
    hashes = assignments['SOURCE_HASHES']
    require(delivery['source_files_verified'] == len(hashes)
            and delivery['source_files_sha256'] == hashlib.sha256(
                json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            and delivery['executed_cell_sha256'] == hashlib.sha256(first_cell.encode()).hexdigest(),
            'Executed bootstrap or source manifest identity differs')
    for name, expected in hashes.items():
        require(sha(root / name) == expected, 'Pinned notebook source changed: ' + name)
    require(delivery['new_model_forwards'] == delivery['new_optimizer_updates'] == 0
            and not any(delivery[k] for k in (
                'runtime_package_installation_executed', 'native_model_guards_executed_in_this_delivery',
                'full_diagnostic_executed', 'recognition_improvement_claimed')),
            'Prepared notebook delivery was mistaken for a completed diagnostic')
    return {'notebook': delivery['notebook'], 'source_commit': delivery['source_commit'],
            'notebook_sha256': sha(book_path), 'core_script_sha256': sha(core),
            'bootstrap_cases_passed': 6, 'packaging_fixture_groups_passed': 6,
            'synthetic_derivative_checks': 168, 'actual_notebook_code_cells_executed': [1],
            'native_model_guards_executed_locally': False, 'forty_forward_diagnostic_executed': False,
            'recognition_improvement_claimed': False}, [book_path, *(root / name for name in hashes)]


def check_manuscript(thesis):
    source, previous = thesis / 'report.md', thesis / 'history/report-r89.md'
    title, blocks, headings = parse_markdown(source)
    _, old_blocks, old_headings = parse_markdown(previous)
    counts = Counter(block.kind for block in blocks)
    require(counts['table'] == 24 and counts['equation'] == 6 and counts['image'] == 1,
            'Data-table, equation or figure inventory differs')
    tables = [b.data for b in blocks if b.kind == 'table']
    old_tables = [b.data for b in old_blocks if b.kind == 'table']
    require(len(old_tables) == 23 and tables[:21] + tables[22:] == old_tables,
            'A preceding table body changed or new Table 22 is misplaced')
    for kind in ('equation', 'image'):
        require([(b.text, b.data) for b in blocks if b.kind == kind]
                == [(b.text, b.data) for b in old_blocks if b.kind == kind],
                'Preceding ' + kind + ' content differs')
    heading_keys = ('id', 'number', 'level', 'title', 'search_text')
    require(len(headings) == 46 and len(old_headings) == 45
            and [{k: h[k] for k in heading_keys} for h in headings if h['id'] != 'hdg_7_21']
            == [{k: h[k] for k in heading_keys} for h in old_headings],
            'Heading inventory differs beyond new Section 7.21')
    text = source.read_text()
    require(';' not in text and 'github.com/' not in text, 'Manuscript prose or link style differs')
    require([int(n) for n in re.findall(r'^Table (\d+)\.', text, flags=re.M)] == list(range(1, 25)),
            'Table captions are not consecutively numbered')
    abstract = text.split('## 1 Abstract\n', 1)[1].split('## 2 Table of Contents', 1)[0]
    words = len(abstract.split())
    require(150 <= words <= 300, 'Abstract is outside its required range')
    references = [int(n) for n in re.findall(r'^\[(\d+)\]', text, flags=re.M)]
    first = []
    for number in re.findall(r'\[(\d+)\]', text.split('## 10 References', 1)[0]):
        if int(number) not in first:
            first.append(int(number))
    require(first == references == list(range(1, 40)), 'Reference order differs')
    bibliography = read(thesis / 'bibliography-fyp-i.json')
    old_bibliography = read(thesis / 'history/bibliography-r89.json')
    require(len(bibliography['entries']) == 39 and bibliography == old_bibliography,
            'Preceding bibliography changed')
    for entry in bibliography['entries']:
        require(f"[{entry['reference_number']}] {entry['ieee_entry']}" in text,
                'Bibliography metadata and manuscript differ')
    require(tables[21]['rows'] == [
        ['Model and output rule', 'Misses', 'Extras', 'Duplicates', 'Other extras'],
        ['Native, unchanged', '21', '48', '4', '44'],
        ['Native, additional IoU 0.50', '26', '25', '0', '25'],
        ['Quality Focal Loss, unchanged', '15', '82', '17', '65'],
        ['Quality Focal Loss, corner agreement', '15', '76', '16', '60'],
        ['Quality Focal Loss, additional IoU 0.60', '17', '57', '4', '53'],
        ['Quality Focal Loss, additional IoU 0.50', '19', '41', '0', '41']],
        'Table 22 differs from corrected-reference cached evidence')
    return title, headings, words, first


def historical_bindings(root, thesis):
    prior = read(thesis / 'history/report-validation-r89.json')
    require(prior['status'] == 'passed'
            and prior['report_source_sha256'] == sha(thesis / 'history/report-r89.md')
            and prior['delivery_files_sha256']['docs/thesis/bibliography-fyp-i.json']
            == sha(thesis / 'history/bibliography-r89.json'), 'Previous revision bindings differ')
    bindings = dict(prior['preserved_historical_scientific_files_sha256'])
    for name, expected in prior['delivery_files_sha256'].items():
        if (any(name.startswith('docs/thesis/evidence/' + folder + '/') for folder in (
                'classification-gain-r89', 'classification-review-r89', 'background-floor-r89', 'report-r89'))
                or name in ('docs/thesis/classification-gain-results-r89.md',
                            'docs/thesis/research-next-methods-r89.md',
                            'scripts/analyze_classification_gain_r89.py',
                            'scripts/review_classification_gain_r89.py',
                            'scripts/probe_background_floor_r89.py', 'scripts/verify_thesis_delivery_r89.py')):
            bindings[name] = expected
    require(bindings, 'No historical scientific bindings retained')
    for name, expected in bindings.items():
        require(sha(root / name) == expected, 'Preserved historical evidence changed: ' + name)
    return bindings


def report_links(root, thesis):
    paths = []
    source_map = thesis / 'report-source-map.md'
    for target in re.findall(r'!?\[[^\]]*\]\(([^\s)]+)\)', source_map.read_text()):
        if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target) or target.startswith('#'):
            continue
        path = (source_map.parent / target.split('#', 1)[0]).resolve()
        require(path.is_relative_to(root) and path.exists(), 'Report source link is missing: ' + target)
        if path.is_file() and path != thesis / 'report-validation-fyp-i.json':
            paths.append(path)
    require(paths, 'Report source map contains no bound local files')
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docx', type=Path)
    parser.add_argument('--render-dir', type=Path)
    parser.add_argument('--page-map', type=Path)
    parser.add_argument('--headings', type=Path)
    parser.add_argument('--equation-validation', type=Path)
    parser.add_argument('--source-only', action='store_true',
                        help='Check manuscript and completed evidence without writing a final delivery receipt.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    thesis, evidence = root / 'docs/thesis', root / 'docs/thesis/evidence/report-r90'
    source = thesis / 'report.md'
    title, headings, words, first = check_manuscript(thesis)
    r89_scientific = check_r89_evidence(root, thesis)
    scientific, _ = check_detection_evidence(root, thesis)
    preserved = historical_bindings(root, thesis)
    linked_files = report_links(root, thesis)
    if args.source_only:
        print(json.dumps({'status': 'passed', 'scope': 'source_and_completed_cached_evidence_only',
                          'abstract_words': words, 'tables': 24, 'headings': len(headings),
                          'recipe_rows': 104, 'historical_files_bound': len(preserved),
                          'source_links_bound': len(set(linked_files)), 'final_delivery_validated': False}))
        return
    require(all((args.docx, args.render_dir, args.page_map, args.headings)),
            '--docx, --render-dir, --page-map and --headings are required for full delivery validation')
    notebook, notebook_files = check_notebook_evidence(root, thesis)
    pdf = args.render_dir / (args.docx.stem + '.pdf')
    equation_path = args.equation_validation or evidence / 'equation-layout-validation.json'
    document = Document(args.docx)
    require(len(document.tables) == 30 and len(document.element.body.xpath('.//m:oMath')) == 6
            and len(document.inline_shapes) == 1, 'Native Word structure differs')
    mapped, actual = load_page_map(args.page_map, headings), pages_from_pdf(pdf, headings)
    require(mapped == actual, 'Contents pagination is not stable')
    manifest = read(args.headings)
    require(manifest['source_sha256'] == sha(source) and manifest['toc_has_page_numbers']
            and {h['id']: h['page'] for h in manifest['headings']} == actual,
            'Heading manifest source or pagination differs')
    with fitz.open(pdf) as rendered:
        page_count = len(rendered)
    equation = read(equation_path)
    require(equation['status'] == 'passed' and equation['source_sha256'] == sha(source)
            and equation['docx_sha256'] == sha(args.docx) and equation['rendered_pdf_sha256'] == sha(pdf)
            and equation['structure']['data_tables'] == 24
            and equation['structure']['equation_layout_rows'] == 6,
            'Equation receipt describes another source, render or table inventory')
    pages, visual = [], sorted(evidence.glob('visual-pages-*.json'))
    for path in visual:
        receipt = read(path)
        require(receipt['status'] == 'passed' and not receipt['blocking_defects']
                and receipt['docx_sha256'] == sha(args.docx) and receipt['pdf_sha256'] == sha(pdf)
                and receipt['final_report_page_count'] == page_count,
                'Visual receipt differs or has unresolved defects: ' + path.name)
        require(receipt['pages_reviewed'] == [p['page'] for p in receipt['pages']],
                'Visual page inventory and details differ')
        for page in receipt['pages']:
            require(page['individually_opened_full_resolution']
                    and page['no_clipping_overlap_broken_glyphs_or_footer_collision']
                    and page['png_sha256'] == sha(args.render_dir / f"page-{page['page']}.png"),
                    'Page lacks an individual review of the delivered bytes')
            pages.append(page['page'])
    require(sorted(pages) == list(range(1, page_count + 1)), 'Page review is incomplete or duplicated')
    delivery_paths = [source, thesis / 'history/report-r89.md', thesis / 'history/report-validation-r89.json',
                      thesis / 'history/bibliography-r89.json', thesis / 'bibliography-fyp-i.json',
                      thesis / 'report-source-map.md', thesis / 'requirements.md', thesis / 'README.md',
                      thesis / 'experiments.md', thesis / 'research-detection-priorities-r90.md',
                      Path(__file__), root / 'scripts/build_thesis_docx_r56.py',
                      *linked_files, *notebook_files]
    for folder in ('detection-priorities-r90', 'qfl-assignment-r90', 'report-r90'):
        delivery_paths.extend(p for p in (thesis / 'evidence' / folder).rglob('*')
                              if p.is_file() and '__pycache__' not in p.parts)
    if equation_path.resolve().is_relative_to(root):
        delivery_paths.append(equation_path.resolve())
    result = {
        'schema': 'fyp-i-report-validation-r90-detection-priorities-v1', 'status': 'passed',
        'validated_at': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope': 'Cached detection-priority comparison, preserved returned evidence, prepared notebook delivery and final document integrity. No new model execution.',
        'title': title, 'report_source_sha256': sha(source),
        'docx_filename': args.docx.name, 'docx_sha256': sha(args.docx), 'docx_bytes': args.docx.stat().st_size,
        'rendered_pdf_sha256': sha(pdf), 'pages': page_count, 'abstract_words': words,
        'decimal_headings_in_contents': 46, 'heading_page_map': actual, 'first_citation_numbers': first,
        'tables': 24, 'numbered_major_equations': 6, 'figures': 1,
        'all_preceding_table_cells_equations_and_figure_preserved': True,
        'new_table_number': 22, 'preceding_appendix_table_renumbering': {'22': 23, '23': 24},
        'preceding_bibliography_entries_preserved': 39, 'new_reference_numbers': [],
        'all_final_pages_visually_reviewed': True,
        'visual_receipts': [str(p.relative_to(root)) for p in visual],
        'equation_validation_sha256': sha(equation_path),
        'page_map_sha256': sha(args.page_map), 'headings_manifest_sha256': sha(args.headings),
        'previous_validation': 'history/report-validation-r89.json',
        'previous_validation_sha256': sha(thesis / 'history/report-validation-r89.json'),
        'preserved_historical_scientific_files_sha256': preserved,
        'preserved_seed47_and_comparison_evidence_bindings': r89_scientific,
        'detection_priority_evidence_bindings': scientific, 'prepared_notebook_evidence_bindings': notebook,
        'report_source_local_links_bound': len(set(linked_files)),
        'report_validation_self_link_checked_without_circular_self_hash': True,
        'delivery_files_sha256': {str(p.relative_to(root)): sha(p) for p in sorted(set(delivery_paths))},
        'validator_model_forwards': 0, 'validator_optimizer_updates': 0,
        'limits': [
            'The 104 rows reuse existing development photographs and fixed output rules. They are not an independent new-image test.',
            'A full-recipe improvement changes training and output handling together. Same-rule contrasts and adverse annotation sensitivity remain separate.',
            'Detection gains and losses are both retained. A five-pixel corner regression is secondary, not a selection veto.',
            'The notebook source bootstrap and synthetic mathematical/packaging checks passed. The native runtime guards and forty-forward diagnostic have not run locally.',
            'No QFL training benefit, historical training cause or shared-parameter gradient conclusion follows from the prepared diagnostic.',
            'Seed 46 used L4 and seed 47 used T4. Between-return variation does not isolate seed effects.',
            'Preserved historical validation retains earlier raw-return limitations without rerunning those experiments.',
        ],
    }
    (thesis / 'report-validation-fyp-i.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'pages', 'abstract_words', 'tables',
          'numbered_major_equations', 'all_final_pages_visually_reviewed')}))


if __name__ == '__main__':
    main()

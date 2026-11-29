#!/usr/bin/env python3
"""Bind R92 one-to-one evidence, an unexecuted batch probe and final report.

This reader preserves the R89--R91 scientific checks. It does not load model
weights, perform native assignments or gradients, or update an optimizer.
Notebook preparation is distinct from the earlier completed PR165 return.
"""
from __future__ import annotations

import argparse
import ast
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
from verify_thesis_delivery_r89 import check_new_evidence as check_r89_evidence
from verify_thesis_delivery_r89 import read, require, sha
from verify_thesis_delivery_r90 import (
    check_detection_evidence, check_notebook_evidence, report_links,
)
from verify_thesis_delivery_r91 import (
    check_cache_evidence, check_returned_evidence, compressed_json,
)


PRIOR_COMMIT = 'cc02b675268354f5276d321c699fc5526b904c15'


def bound_path(base, name):
    path = (base / name).resolve()
    require(path.is_relative_to(base.resolve()) and path.is_file()
            and not (base / name).is_symlink(), 'Invalid bound evidence path: ' + name)
    return path


def check_one2one_evidence(root, thesis):
    folder = thesis / 'evidence/one2one-r92'
    inventory = read(folder / 'inventory.json')
    require(inventory['schema'] == 'cassette-one2one-r92-inventory-v1'
            and set(inventory['files']) == {'README.md', 'summary.json', 'cases.json.gz'},
            'One-to-one inventory differs')
    for name, record in inventory['files'].items():
        path = bound_path(folder, name)
        require(path.stat().st_size == record['bytes'] and sha(path) == record['sha256'],
                'One-to-one evidence bytes differ: ' + name)
    summary = read(folder / 'summary.json')
    cases = compressed_json(folder / 'cases.json.gz')
    require(summary['schema'] == 'cassette-one2one-cases-r92-v1'
            and summary['status'] == 'completed' and summary['prior_commit'] == PRIOR_COMMIT
            and summary['new_model_forwards'] == summary['optimizer_updates']
            == summary['new_thresholds_tested'] == 0,
            'One-to-one cached-analysis scope differs')
    require(summary['protocol']['branch'] == 'one2one'
            and summary['protocol']['checkpoint'] == 'qfl'
            and summary['protocol']['cutoff_strict'] == .25
            and summary['protocol']['matching_iou_inclusive'] == .5
            and summary['protocol']['suppression_iou_strict'] == .5
            and summary['protocol']['selection_cap'] == 300
            and summary['protocol']['one2one_assignment']
            == {'alpha': .5, 'beta': 6., 'topk': 7, 'topk2': 1},
            'One-to-one protocol or native assignment differs')
    require(summary['package_verification']
            == read(thesis / 'evidence/qfl-assignment-r91/package-verification.json'),
            'One-to-one cache provenance differs from the verified return')
    for name, expected in summary['source_sha256'].items():
        require(sha(bound_path(root, name)) == expected, 'Case-analysis source changed: ' + name)
    require('scripts/analyze_one2one_cases_r92.py' in summary['source_sha256'],
            'Case-analysis driver is not bound')
    for name, expected in summary['prior_evidence_sha256'].items():
        require(sha(bound_path(thesis / 'evidence/qfl-assignment-r91', name)) == expected,
                'Earlier head evidence changed: ' + name)
    checks = summary['checks']
    require(checks['fresh_scores_compared_exactly'] == 160 and checks['selected_image_pools'] == 20
            and checks['all_after_and_before_matching_bounds_equal_official']
            and checks['vectorized_iou_max_abs_error'] < 1e-12,
            'One-to-one matching replay checks differ')
    require(len(checks['assignment_reconstructions']) == 40
            and all(row['max_q_abs_error'] == 0 for row in checks['assignment_reconstructions'])
            and len(checks['cap_and_tie_checks']) == 20
            and all(row['above_cutoff_ties'] == 0 and not row['cap_reached']
                    for row in checks['cap_and_tie_checks']),
            'One-to-one assignment, tie or cap evidence differs')
    require(set(cases) == set(summary['references']) == {'r50', 'r73'},
            'One-to-one reference inventory differs')
    expected = {
        'r50': {'gold': 654, 'matched': 636, 'misses': 18, 'extras': 28, 'background': 17,
                'bounds': [652, 636, 636], 'miss_types': {'confidence': 16, 'geometry': 2},
                'corners': {'0': 5, '1': 13}, 'bg_weak': 5, 'extra_weak': 2, 'low_bg': 6},
        'r73': {'gold': 658, 'matched': 637, 'misses': 21, 'extras': 27, 'background': 18,
                'bounds': [656, 638, 637],
                'miss_types': {'confidence': 18, 'geometry': 2, 'suppression': 1},
                'corners': {'0': 5, '1': 16}, 'bg_weak': 6, 'extra_weak': 1, 'low_bg': 8},
    }
    bound_names = ('all_raw_without_score_gate', 'above_cutoff_before_suppression',
                   'after_suppression')
    for reference, want in expected.items():
        detail, recorded = cases[reference], summary['references'][reference]
        require(len(detail['images']) == len({row['image'] for row in detail['images']}) == 20,
                'Case image membership differs')
        counts = {key: sum(row['counts'][key] for row in detail['images'])
                  for key in recorded['counts']}
        require(counts == recorded['counts'] == {
            'gold_count': want['gold'], 'tp': want['matched'], 'fn': want['misses'],
            'duplicate_fp': 1, 'other_fp': want['extras'], 'fp': 1 + want['extras'],
            'prediction_count': 665}, 'One-to-one output counts differ')
        for key, total in zip(bound_names, want['bounds']):
            require(sum(row['bounds'][key]['matches'] for row in detail['images'])
                    == recorded['candidate_bound_totals'][key] == total,
                    'Candidate-pool matching bound differs')
        owners = Counter(str(n) for row in detail['images']
                         for n in row['assigned_positive_count_per_owner'])
        require(dict(owners) == recorded['assigned_positive_count_per_owner_distribution']
                == {'1': want['gold']}, 'Final one-to-one cardinality differs')
        require(all(row['bounds']['after_suppression']['multiply_eligible_candidates'] == 0
                    for row in detail['images']), 'Retained ambiguity was omitted')
        require(len(detail['misses']) == want['misses']
                and dict(Counter(row['mechanism'] for row in detail['misses']))
                == recorded['miss_mechanisms'] == want['miss_types']
                and dict(Counter(str(row['known_corners']) for row in detail['misses']))
                == recorded['miss_known_corners'] == want['corners'],
                'Miss mechanism or corner inventory differs')
        low = [row for row in detail['misses'] if row['mechanism'] == 'confidence']
        require(all(row['sole_assigned_positive']['native_foreground']
                    and row['sole_assigned_positive']['native_owner'] == row['reference']
                    and row['sole_assigned_positive']['q'] > .25
                    and row['sole_assigned_positive']['p'] < row['sole_assigned_positive']['q']
                    and row['above_cutoff_eligible_candidates'] == 0
                    and row['raw_eligible_candidates'] > 0 for row in low),
                'Low-score misses no longer have the recorded positive support')
        require(sum(row['sole_assigned_positive']['owner_components']['ordinary_iou_original']
                    >= .5 for row in low) == 14
                and sum(not row['highest_score_eligible']['native_foreground'] for row in low)
                == want['low_bg'], 'Eligible geometry and assigned positives were conflated')
        background = detail['matched_background']
        require(len(background) == want['background']
                and all(not row['native_foreground'] and row['q'] == 0
                        and row['final_category'] == 'matched' for row in background)
                and Counter(row['mixture_direct_effect'] for row in background)
                == {'stronger_downward': 12, 'weaker_downward': want['bg_weak']},
                'Useful background-match gradient-pressure inventory differs')
        strong = [row for row in background if row['mixture_direct_effect'] == 'stronger_downward']
        require(sum(row['single_output_deletion_front_still_matched'] for row in strong) == 1
                and recorded['matched_background_stronger_with_surviving_replacement'] == 1
                and recorded['matched_background_stronger_without_surviving_replacement'] == 11,
                'Fixed-pool background-match protection differs')
        extras = detail['other_extras']
        fg = [row for row in extras if row['native_foreground']]
        require(len(extras) == want['extras'] and len(fg) == 3
                and Counter(row['mixture_direct_effect'] for row in extras)
                == {'unchanged_foreground': 3, 'stronger_downward': 23,
                    'weaker_downward': want['extra_weak']},
                'Other-extra assignment or pressure inventory differs')
        require({row['native_owner'] for row in fg}
                == {'new_000008/R001', 'new_000011/R057', 'new_000089/R048'}
                and all(row['greatest_overlap']['reference'] == row['native_owner']
                        and row['owner_components']['known_corners'] == 1
                        and row['owner_components']['ordinary_iou_original'] < .5
                        and row['fixed_owner_box_quality_q'] > .25
                        and row['p'] < row['q'] for row in fg),
                'One-to-many target-drop evidence was incorrectly transferred')
        require(len(detail['duplicates']) == 1, 'Duplicate inventory differs')
        duplicate = detail['duplicates'][0]
        require(duplicate['evaluation_reference'] == 'new_000010/R033'
                and duplicate['anchor'] == 11129 and duplicate['native_foreground']
                and duplicate['q'] > .25 and duplicate['pair_iou'] < .5
                and not duplicate['corner_agreement']['both_pairs_accepted']
                and duplicate['evaluation_winner']['anchor'] == 10969
                and not duplicate['evaluation_winner']['native_foreground']
                and duplicate['evaluation_winner']['p'] > duplicate['p'],
                'Duplicate and useful winner were conflated')
        require(len(detail['original_recoveries']) == 6
                and sum(row['matched'] for row in detail['original_recoveries']) == 2,
                'Original six recovery protection differs')
    suppression = [row for row in cases['r73']['suppressed']
                   if row['image'] == 'new_000009' and row['anchor'] == 10155]
    require(len(suppression) == 1 and suppression[0]['suppressor'] == 10156
            and suppression[0]['candidate']['native_foreground']
            and not suppression[0]['suppressor_record']['native_foreground']
            and suppression[0]['suppressor_record']['mixture_direct_effect'] == 'stronger_downward'
            and suppression[0]['pair_iou'] > .5,
            'Suppression-limited front has a different recorded competitor')
    return {
        'summary_sha256': sha(folder / 'summary.json'),
        'inventory_sha256': sha(folder / 'inventory.json'),
        'cases_sha256': sha(folder / 'cases.json.gz'),
        'source_sha256': summary['source_sha256'],
        'references': summary['references'], 'fresh_scores_compared_exactly': 160,
        'new_model_forwards': 0, 'optimizer_updates': 0, 'new_thresholds_tested': 0,
        'native_torch_assignment_rerun': False,
    }


def check_manuscript(thesis):
    source, previous = thesis / 'report.md', thesis / 'history/report-r91.md'
    title, blocks, headings = parse_markdown(source)
    _, old_blocks, old_headings = parse_markdown(previous)
    counts = Counter(block.kind for block in blocks)
    require(counts['table'] == 27 and counts['equation'] == 6 and counts['image'] == 1,
            'Data-table, equation or figure inventory differs')
    tables = [b.data for b in blocks if b.kind == 'table']
    old_tables = [b.data for b in old_blocks if b.kind == 'table']
    require(len(old_tables) == 26 and tables[:24] + tables[25:] == old_tables,
            'A preceding table body changed or new Table 25 is misplaced')
    for kind in ('equation', 'image'):
        require([(b.text, b.data) for b in blocks if b.kind == kind]
                == [(b.text, b.data) for b in old_blocks if b.kind == kind],
                'Preceding ' + kind + ' content differs')
    heading_keys = ('id', 'number', 'level', 'title', 'search_text')
    require(len(headings) == 48 and len(old_headings) == 47
            and [{k: h[k] for k in heading_keys} for h in headings if h['id'] != 'hdg_7_23']
            == [{k: h[k] for k in heading_keys} for h in old_headings],
            'Heading inventory differs beyond new Section 7.23')
    text = source.read_text()
    require(';' not in text and 'github.com/' not in text, 'Manuscript prose or link style differs')
    require([int(n) for n in re.findall(r'^Table (\d+)\.', text, flags=re.M)] == list(range(1, 28)),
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
    require(len(bibliography['entries']) == 39
            and bibliography == read(thesis / 'history/bibliography-r91.json'),
            'Preceding bibliography changed')
    for entry in bibliography['entries']:
        require(f"[{entry['reference_number']}] {entry['ieee_entry']}" in text,
                'Bibliography metadata and manuscript differ')
    require(tables[24]['rows'] == [
        ['Final output category', 'Foreground', 'Background', 'Total'],
        ['Matched front', '619', '18', '637'], ['Duplicate extra', '1', '0', '1'],
        ['Other extra', '3', '24', '27']], 'Table 25 differs from the corrected-reference cases')
    return title, headings, words, first


def historical_bindings(root, thesis):
    prior = read(thesis / 'history/report-validation-r91.json')
    require(prior['status'] == 'passed' and prior['tables'] == 26
            and prior['report_source_sha256'] == sha(thesis / 'history/report-r91.md')
            and prior['delivery_files_sha256']['docs/thesis/bibliography-fyp-i.json']
            == sha(thesis / 'history/bibliography-r91.json'), 'Previous revision bindings differ')
    bindings = dict(prior['preserved_historical_scientific_files_sha256'])
    exact = {
        'docs/thesis/qfl-assignment-results-r91.md',
        'docs/thesis/research-assignment-mechanisms-r91.md',
        'docs/thesis/research-prior-findings-r91.md',
        'scripts/analyze_qfl_cache_r91.py', 'scripts/audit_qfl_return_r91.py',
        'scripts/verify_thesis_delivery_r91.py',
    }
    for name, expected in prior['delivery_files_sha256'].items():
        if (any(name.startswith('docs/thesis/evidence/' + folder + '/') for folder in (
                'qfl-assignment-r91', 'report-r91')) or name in exact):
            bindings[name] = expected
    require(exact <= bindings.keys(), 'Preceding scientific source identity is missing')
    for name, expected in bindings.items():
        require(sha(bound_path(root, name)) == expected, 'Preserved historical evidence changed: ' + name)
    return bindings


def check_training_preparation(root, thesis):
    folder = thesis / 'evidence/training-batch-r92'
    receipt = read(folder / 'preexecution-validation.json')
    driver = root / 'scripts/analyze_training_batch_r92.py'
    builder = root / 'scripts/build_training_batch_r92_notebook.py'
    protocol_path = folder / 'protocol.json'
    require(receipt['schema'] == 'training-batch-r92-preexecution-v1'
            and receipt['status'] == 'passed' and receipt['native_execution'] == 'not_run'
            and receipt['driver_sha256'] == sha(driver)
            and receipt['builder_sha256'] == sha(builder)
            and receipt['protocol_sha256'] == sha(protocol_path),
            'Prepared batch diagnostic source or execution scope differs')
    require(receipt['planned_model_forwards'] == 4
            and receipt['planned_parameter_gradient_calls'] == 32
            and receipt['planned_logit_gradient_calls'] == 16
            and receipt['planned_optimizer_updates'] == 0
            and receipt['actual_model_forwards'] == receipt['actual_parameter_gradient_calls']
            == receipt['actual_logit_gradient_calls'] == receipt['actual_optimizer_updates'] == 0,
            'Planned batch diagnostic was mistaken for completed native execution')
    source_files = receipt['source_files_sha256']
    require({'scripts/analyze_training_batch_r92.py',
             'scripts/build_training_batch_r92_notebook.py'} <= source_files.keys(),
            'Batch driver or builder is absent from the preparation source manifest')
    for name, expected in source_files.items():
        require(sha(bound_path(root, name)) == expected, 'Prepared batch source changed: ' + name)
    checks = receipt['local_checks']
    require(isinstance(checks, list) and checks and all(row['passed'] for row in checks),
            'A local preparation check is absent or failed')
    index = {row['check']: row for row in checks}
    require(len(index) == len(checks) and set(index) == {
        'scalar_gradients_foreground_zero_target_and_gram_combinations',
        'driver_builder_and_four_code_cells_compile', 'unpublished_source_pin_refused',
        'pinned_native_source_review', 'r92_multipart_names_and_lossless_roundtrip'},
        'Preparation check coverage differs')
    scalar = index['scalar_gradients_foreground_zero_target_and_gram_combinations']
    require(scalar['foreground_zero_q_preserved']
            and scalar['scalar_derivative_max_abs_error'] < 1e-8
            and scalar['gram_combination_max_abs_error'] < 1e-10
            and scalar['selection_cases'] == 5
            and scalar['model_forwards'] == scalar['optimizer_updates'] == 0
            and index['driver_builder_and_four_code_cells_compile']['code_cells'] == 4,
            'Local scalar, selection or Gram preparation checks differ')
    protocol = read(protocol_path)
    require(protocol['schema'] == 'training-batch-r92-protocol-v1'
            and protocol['status'] == 'prepared_not_executed'
            and protocol['training_inventory']['images'] == 142
            and protocol['training_inventory']['fronts'] == 3999
            and protocol['training_inventory']['originally_empty'] == 13
            and protocol['seed'] == 46 and protocol['workers'] == 0 and protocol['batch_size'] == 4
            and protocol['planned_model_forwards'] == 4
            and protocol['planned_parameter_gradient_calls'] == 32
            and protocol['planned_logit_gradient_calls'] == 16 and protocol['optimizer_updates'] == 0,
            'Prepared native-batch protocol differs')
    require(protocol['objectives'] == ['qfl', 'both_heads_background_half', 'one2one_background_half']
            and protocol['branch_context'] == {
                'initializer': {'one2many': .8, 'one2one': .2},
                'qfl_return': {'one2many': .1, 'one2one': .9}}
            and len(protocol['components']) == 8,
            'The fixed three-objective or checkpoint-weight diagnostic differs')
    return {
        'preexecution_sha256': sha(folder / 'preexecution-validation.json'),
        'protocol_sha256': sha(protocol_path), 'source_files_sha256': source_files,
        'native_execution': 'not_run', 'planned_model_forwards': 4,
        'planned_parameter_gradient_calls': 32, 'planned_logit_gradient_calls': 16,
        'actual_model_forwards': 0, 'actual_parameter_gradient_calls': 0,
        'actual_logit_gradient_calls': 0, 'actual_optimizer_updates': 0,
    }, [bound_path(root, name) for name in source_files]


def check_training_notebook(root, thesis, required):
    path = thesis / 'evidence/training-batch-r92/notebook-delivery-validation.json'
    if not path.exists():
        require(not required, 'The actual first-cell notebook delivery receipt is required')
        return {'status': 'not_yet_validated', 'native_execution': 'not_run'}, []
    receipt = read(path)
    require(receipt['schema'] == 'training-batch-r92-notebook-delivery-v1'
            and receipt['status'] == 'passed'
            and receipt['driver_sha256'] == sha(root / 'scripts/analyze_training_batch_r92.py')
            and receipt['builder_sha256'] == sha(root / 'scripts/build_training_batch_r92_notebook.py'),
            'Batch notebook delivery source differs')
    notebook = bound_path(root, receipt['notebook'])
    require(notebook == root / 'notebooks/baomai_training_batch_r92.ipynb'
            and receipt['notebook_sha256'] == sha(notebook), 'Batch notebook bytes differ')
    book = read(notebook)
    cells = [row for row in book['cells'] if row['cell_type'] == 'code']
    require(len(cells) == receipt['code_cells_compiled'] == 4
            and receipt['actual_code_cells_executed'] == [1]
            and receipt['native_execution'] == 'not_run'
            and receipt['actual_model_forwards'] == receipt['actual_parameter_gradient_calls']
            == receipt['actual_logit_gradient_calls'] == receipt['actual_optimizer_updates'] == 0,
            'Notebook bootstrap was mistaken for native batch execution')
    metadata = book['metadata']
    require(metadata['status'] == 'prepared-not-executed'
            and metadata['experiment'] == 'training-batch-r92'
            and re.fullmatch(r'[0-9a-f]{40}', receipt['source_commit'])
            and receipt['source_commit'] != '0' * 40
            and metadata['source_commit'] == receipt['source_commit']
            and metadata['driver_sha256'] == receipt['driver_sha256']
            and metadata['planned_model_forwards'] == 4
            and metadata['planned_parameter_gradient_calls'] == 32
            and metadata['planned_logit_gradient_calls'] == 16
            and metadata['optimizer_updates'] == 0
            and not metadata['training_result'] and not metadata['automatic_promotion'],
            'Notebook metadata lacks the published prepared-only contract')
    constants = {}
    for node in ast.parse(''.join(cells[0]['source'])).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in {'SOURCE_COMMIT', 'DRIVER_SHA256', 'SOURCE_HASHES'}:
            constants[node.targets[0].id] = ast.literal_eval(node.value)
    preparation_path = path.parent / 'preexecution-validation.json'
    preparation = read(preparation_path)
    require(constants.get('SOURCE_COMMIT') == receipt['source_commit']
            and constants.get('DRIVER_SHA256') == receipt['driver_sha256']
            and constants.get('SOURCE_HASHES') == preparation['source_files_sha256']
            == receipt['source_files_sha256']
            and receipt['preexecution_sha256'] == sha(preparation_path)
            and receipt['protocol_sha256'] == sha(path.parent / 'protocol.json'),
            'Notebook bootstrap pins, preparation and delivery manifest differ')
    for index, cell in enumerate(cells):
        compile(''.join(cell['source']), f'notebook-code-cell-{index + 1}', 'exec')
        require(not cell.get('outputs') and cell.get('execution_count') is None,
                'Delivered notebook contains execution output or state')
    checks = receipt['checks']
    index = {row['case']: row for row in checks}
    first_cell_sha = hashlib.sha256(''.join(cells[0]['source']).encode()).hexdigest()
    require(len(checks) == len(index) == receipt['actual_first_cell_processes'] == 5
            and set(index) == {'fresh-remote-bootstrap', 'existing-checkout-replay',
                              'tracked-source-modification-preserved',
                              'nonempty-unversioned-source-preserved',
                              'nested-cache-refused-before-creation'}
            and all(row['passed'] and row['first_code_cell_sha256'] == first_cell_sha
                    and row['native_cells_executed'] == [] for row in checks),
            'Batch notebook exact-first-cell coverage differs')
    fresh, reuse = index['fresh-remote-bootstrap'], index['existing-checkout-replay']
    modified = index['tracked-source-modification-preserved']
    require(fresh['fresh_remote_fetch'] and fresh['source_commit'] == receipt['source_commit']
            and fresh['verified_runtime_files'] == reuse['verified_runtime_files']
            == len(receipt['source_files_sha256'])
            and fresh['checkout_clean'] and reuse['checkout_clean']
            and fresh['process_returncode'] == reuse['process_returncode'] == 0
            and modified['modified_source_preserved'] and modified['original_source_restored_exactly']
            and modified['checkout_clean_after_restoration']
            and index['nonempty-unversioned-source-preserved']['existing_source_preserved']
            and not index['nonempty-unversioned-source-preserved']['source_git_created']
            and index['nested-cache-refused-before-creation']['no_base_source_work_or_cache_created']
            and all(index[name]['process_returncode'] != 0 for name in (
                'tracked-source-modification-preserved', 'nonempty-unversioned-source-preserved',
                'nested-cache-refused-before-creation')),
            'Actual notebook bootstrap or preservation results differ')
    require(not receipt['packages_installed'] and not receipt['model_weights_downloaded']
            and not receipt['native_cells_two_to_four_executed']
            and receipt['report_builder_outside_runtime_source_manifest']
            and 'scripts/build_thesis_docx_r56.py' not in receipt['source_files_sha256'],
            'Bootstrap scope was extended to native preparation or the report builder')
    return {
        'receipt_sha256': sha(path), 'notebook_sha256': sha(notebook),
        'status': 'passed', 'native_execution': 'not_run',
        'source_commit': receipt['source_commit'],
        'source_files_sha256': receipt['source_files_sha256'],
        'actual_code_cells_executed': [1], 'actual_model_forwards': 0,
        'actual_parameter_gradient_calls': 0, 'actual_logit_gradient_calls': 0,
        'actual_optimizer_updates': 0,
    }, [path, notebook]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docx', type=Path)
    parser.add_argument('--render-dir', type=Path)
    parser.add_argument('--page-map', type=Path)
    parser.add_argument('--headings', type=Path)
    parser.add_argument('--equation-validation', type=Path)
    parser.add_argument('--source-only', action='store_true',
                        help='Check source, evidence and preparation without a final document receipt.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    thesis, evidence = root / 'docs/thesis', root / 'docs/thesis/evidence/report-r92'
    source = thesis / 'report.md'
    title, headings, words, first = check_manuscript(thesis)
    r89_scientific = check_r89_evidence(root, thesis)
    detection, detection_rows = check_detection_evidence(root, thesis)
    notebook, notebook_files = check_notebook_evidence(root, thesis)
    returned = check_returned_evidence(root, thesis, detection_rows)
    cache = check_cache_evidence(root, thesis)
    residuals = check_one2one_evidence(root, thesis)
    preparation, prepared_files = check_training_preparation(root, thesis)
    delivery, delivered_files = check_training_notebook(root, thesis, required=not args.source_only)
    preserved = historical_bindings(root, thesis)
    linked_files = report_links(root, thesis)
    if args.source_only:
        print(json.dumps({
            'status': 'passed', 'scope': 'source_cached_evidence_and_unexecuted_batch_preparation',
            'abstract_words': words, 'tables': 27, 'headings': len(headings),
            'historical_recipe_rows': 104, 'current_head_rows': 20,
            'returned_r91_model_forwards_recorded': 40, 'r92_one2one_scores_replayed': 160,
            'r92_native_batch_execution': 'not_run', 'r92_planned_model_forwards': 4,
            'r92_notebook_delivery_validated': delivery['status'] == 'passed',
            'validator_model_forwards': 0, 'validator_optimizer_updates': 0,
            'historical_files_bound': len(preserved), 'source_links_bound': len(set(linked_files)),
            'final_delivery_validated': False,
        }))
        return
    require(all((args.docx, args.render_dir, args.page_map, args.headings)),
            '--docx, --render-dir, --page-map and --headings are required for full delivery validation')
    pdf = args.render_dir / (args.docx.stem + '.pdf')
    equation_path = args.equation_validation or evidence / 'equation-layout-validation.json'
    document = Document(args.docx)
    require(len(document.tables) == 33 and len(document.element.body.xpath('.//m:oMath')) == 6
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
            and equation['structure']['data_tables'] == 27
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
    delivery_paths = [
        source, thesis / 'history/report-r91.md', thesis / 'history/report-validation-r91.json',
        thesis / 'history/bibliography-r91.json', thesis / 'bibliography-fyp-i.json',
        thesis / 'report-source-map.md', thesis / 'requirements.md', thesis / 'README.md',
        thesis / 'experiments.md', Path(__file__), root / 'scripts/build_thesis_docx_r56.py',
        *linked_files, *notebook_files, *prepared_files, *delivered_files,
    ]
    for folder in ('one2one-r92', 'training-batch-r92', 'report-r92'):
        delivery_paths.extend(p for p in (thesis / 'evidence' / folder).rglob('*')
                              if p.is_file() and '__pycache__' not in p.parts)
    delivery_paths.extend(thesis.glob('*r92*.md'))
    delivery_paths.extend((root / 'scripts').glob('*r92*.py'))
    if equation_path.resolve().is_relative_to(root):
        delivery_paths.append(equation_path.resolve())
    result = {
        'schema': 'fyp-i-report-validation-r92-one2one-v1', 'status': 'passed',
        'validated_at': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope': 'Preserved completed R91 return, R92 cached residual analysis, unexecuted native '
                 'batch preparation, actual notebook bootstrap and final document integrity.',
        'title': title, 'report_source_sha256': sha(source),
        'docx_filename': args.docx.name, 'docx_sha256': sha(args.docx), 'docx_bytes': args.docx.stat().st_size,
        'rendered_pdf_sha256': sha(pdf), 'pages': page_count, 'abstract_words': words,
        'decimal_headings_in_contents': 48, 'heading_page_map': actual, 'first_citation_numbers': first,
        'tables': 27, 'numbered_major_equations': 6, 'figures': 1,
        'all_preceding_table_cells_equations_and_figure_preserved': True,
        'new_table_numbers': [25], 'preceding_appendix_table_renumbering': {'25': 26, '26': 27},
        'preceding_bibliography_entries_preserved': 39, 'new_reference_numbers': [],
        'all_final_pages_visually_reviewed': True,
        'visual_receipts': [str(p.relative_to(root)) for p in visual],
        'equation_validation_sha256': sha(equation_path),
        'page_map_sha256': sha(args.page_map), 'headings_manifest_sha256': sha(args.headings),
        'previous_validation': 'history/report-validation-r91.json',
        'previous_validation_sha256': sha(thesis / 'history/report-validation-r91.json'),
        'preserved_historical_scientific_files_sha256': preserved,
        'preserved_seed47_and_comparison_evidence_bindings': r89_scientific,
        'detection_priority_evidence_bindings': detection,
        'historical_notebook_preparation_evidence_bindings': notebook,
        'completed_return_evidence_bindings': returned, 'cached_head_and_budget_evidence_bindings': cache,
        'one2one_residual_evidence_bindings': residuals,
        'training_batch_preparation_evidence_bindings': preparation,
        'training_batch_notebook_delivery_evidence_bindings': delivery,
        'report_source_local_links_bound': len(set(linked_files)),
        'report_validation_self_link_checked_without_circular_self_hash': True,
        'delivery_files_sha256': {str(p.relative_to(root)): sha(p) for p in sorted(set(delivery_paths))},
        'validator_model_forwards': 0, 'validator_optimizer_updates': 0,
        'limits': [
            'The new native TRAIN-mode batch diagnostic is prepared, not executed. No new training result is claimed.',
            'Notebook cell-one execution establishes bootstrap behavior only. It does not execute a model or gradient.',
            'The earlier recorded forty-forward diagnostic remains a separate completed R91 record.',
            'One-to-one cases use repeatedly inspected original-view development predictions and reference-conditioned assignments.',
            'Cached-case validation does not repeat native Torch FP32 assignment, model forwards or a suppression kernel.',
            'All-raw matching bounds and single-row removal cases do not establish achievable recall or a deployable filter.',
            'Direct logit derivatives and fixed-owner targets do not establish parameter gradients or training outcomes.',
            'Historical scientific files and their stated limitations remain preserved.',
        ],
    }
    (thesis / 'report-validation-fyp-i.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'pages', 'abstract_words', 'tables',
                     'numbered_major_equations', 'all_final_pages_visually_reviewed')}))


if __name__ == '__main__':
    main()

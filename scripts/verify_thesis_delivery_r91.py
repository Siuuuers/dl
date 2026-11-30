#!/usr/bin/env python3
"""Bind the completed QFL assignment return and cached head comparison to R91.

The validator reads saved evidence and checks source and document identities.
It performs no model forward, native Torch assignment, optimizer update or
training experiment. Original notebook preparation and the later returned
forty-forward diagnostic remain separate records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import gzip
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
from verify_thesis_delivery_r90 import (
    check_detection_evidence, check_notebook_evidence, report_links,
)


RETURN_COMMIT = '49a46bbc1d41c6a7e7c4c8cb64124079e70878e1'
SOURCE_COMMIT = '9f8c710fb2f14f14c9508c3206af905088e1a239'
ARCHIVE_SHA = '83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966'
HEAD_GAINS = ['new_000009/R051', 'new_000010/R014',
              'new_000010/R033', 'new_000089/R043']
HEAD_LOSSES = ['new_000010/R031', 'new_000055/R023',
               'new_000056/R015', 'new_000090/R049']
SOURCE_ARTIFACTS = {
    'archived-support-cases.json.gz': 'b497a6841ad3c1e62b8e6ee5504c1998db86d950e1ee922c154deec1b67ee119',
    'calls.json': '0eebc4b68970f035b7ae1c3537baf902b56821e1931a4feea877aedbcce7759d',
    'images.json': 'aee260bebf0420a2cbec13fc07c696d3a51db3a64578426421e51bb3d13a5a44',
    'miss-recovery-roles.json.gz': '672f622e4542ba7164c93c7c4674cb3c84679e32ba03f24127c7c0e0567d1276',
    'operating-replay.json.gz': '8263fb1d8d96566ea2e554d86d25e09cb53c9dfb51656eb54df0e7317bc24458',
    'output-cases.json.gz': '7e7df57427ca7345fc5ff59e6c03a90480081f0f168397b035c5ab87882c2c10',
    'plan.json': 'ce39a6271a6db401a40796263d44424123b2add2a87c5dbf678ca899ac42b645',
    'raw-files.json': 'cc35bcf6fcfaae78d7dc497ccf9988c04d3889ac92dd910b387b81d4d07897ce',
    'selectors.json': 'aad9138ca42f068d215da6bbd501a301b915829c9d0fc020f248deb6d1566c1f',
    'states.json': '6d4359e1dedf9ff845c8edee04f6b7743eea4b952cc11f27110f4176e259ee16',
    'summary.json': '54f8773d3e28a09476edf353286c15c90f5f5f3a4a44cac2aec9ae1c944aef62',
}


def compressed_json(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def group_index(rows):
    keys = [(r['checkpoint'], r['reference'], r['rule'], r['category']) for r in rows]
    require(len(keys) == len(set(keys)), 'Repeated assignment category group')
    for row in rows:
        require(row['cases'] == row['mapped'] + row['unavailable']
                and row['mapped'] == row['native_foreground'] + row['native_background']
                and row['q_above025'] <= row['positive_q'] <= row['native_foreground'],
                'Assignment category counts do not conserve their population')
    return dict(zip(keys, rows))


def check_returned_evidence(root, thesis, detection_rows):
    folder = thesis / 'evidence/qfl-assignment-r91'
    package = read(folder / 'package-verification.json')
    require(package['status'] == 'passed' and package['archive_sha256'] == ARCHIVE_SHA
            and package['return_commit'] == RETURN_COMMIT and package['source_commit'] == SOURCE_COMMIT
            and package['archive_bytes'] == 150088271
            and package['wrapper_and_member_hashes_verified'] == 8
            and package['inventory_files_verified'] == 214
            and package['extracted_members_bound_to_verified_archive'] == 215
            and package['embedded_source_files_verified'] == 147
            and package['source_files_compared_to_published_git']
            and package['recorded_frozen_state_checks_passed']
            and package['new_model_forwards'] == package['new_optimizer_updates'] == 0,
            'Returned archive or published-source verification differs')
    audit = read(folder / 'audit.json')
    require(audit['status'] == 'passed'
            and audit['schema'] == 'qfl-assignment-r91-independent-audit-v1'
            and audit['pr'] == 165 and audit['return_commit'] == RETURN_COMMIT
            and audit['source_commit'] == SOURCE_COMMIT and audit['archive_sha256'] == ARCHIVE_SHA
            and audit['driver_sha256'] == sha(root / 'scripts/analyze_qfl_assignment_r90.py')
            and audit['independent_audit_driver_sha256'] == sha(root / 'scripts/audit_qfl_return_r91.py')
            and audit['source_artifact_sha256'] == SOURCE_ARTIFACTS,
            'Independent audit source or returned artifact identities differ')
    checked = audit['independently_checked']
    expected_counts = {
        'recorded_forward_membership': 40, 'unique_forward_membership': 40,
        'branch_images': 80, 'assignment_records': 160,
        'all_anchor_assignment_entries': 3091200, 'operating_output_correspondences': 1410,
        'output_cases': 2820, 'producer_replay_rows_consistent': 80,
        'saved_output_recipes_recomputed': 8, 'recomputed_original_category_groups': 22,
        'miss_recovery_support_anchor_cases_checked': 266,
        'new_model_forwards': 0, 'optimizer_updates': 0, 'model_backwards': 0,
    }
    require(all(checked[k] == value for k, value in expected_counts.items()),
            'Completed diagnostic or independent audit population differs')
    require(all(checked[k] for k in (
        'all_forty_reference_label_sha256_checked', 'case_groups_all_counts_and_scalar_sums_reproduced',
        'correspondence_all_unique_and_collision_free', 'frozen_state_receipts_consistent',
        'raw_npz_sha256_and_sizes_checked', 'raw_owner_components_of_all_operating_cases_checked'))
        and not checked['exact_native_torch_fp32_replay_rerun'],
        'Audit verification scope was changed or overstated')
    for key, bound in (
            ('correspondence_max_coordinate_delta_px', .01),
            ('correspondence_max_probability_delta', 1e-5),
            ('native_probability_float64_sigmoid_max_abs', 1e-7),
            ('normalizer_numpy_fp32_max_abs', 1e-4),
            ('alignment_reconstruction_float64_max_abs', 3e-7),
            ('mixed_quality_reconstruction_max_abs', 3e-7),
            ('q_reconstruction_numpy_max_abs', 3e-7),
            ('scalar_objective_or_derivative_max_abs', 1e-12)):
        require(0 <= checked[key] <= bound, 'Audit numerical bound exceeded: ' + key)
    require(checked['support_correspondences_independently_reconstructed'] == {
        'unavailable_no_archived_support': 6, 'unique_within_fixed_bounds': 66}
        and audit['archived_support_case_status_under_both_references'] == {
            'unavailable_no_archived_support': 12, 'unique_within_fixed_bounds': 132},
        'Unavailable support or repeated reference populations were conflated')
    raw = audit['raw_assignment_checks']
    raw_keys = {(r['checkpoint'], r['image_id'], r['branch'], r['reference']) for r in raw}
    require(len(raw) == len(raw_keys) == 160
            and sum(r['anchors'] for r in raw) == 3091200
            and all(r['anchors'] == 19320 for r in raw), 'Raw assignment record inventory differs')
    original = group_index(audit['original_category_case_groups'])
    fresh = group_index(audit['fresh_filtered_case_groups'])
    require(len(original) == 22 and len(fresh) == 20, 'Original and fresh category inventory differs')
    fields = ('cases', 'native_foreground', 'native_background', 'q_above025')
    for key, values in (
            (('qfl', 'r73', 'unchanged', 'duplicate'), [17, 10, 7, 8]),
            (('qfl', 'r73', 'unchanged', 'other_extra'), [65, 36, 29, 18]),
            (('qfl', 'r73', 'additional_nms_050', 'other_extra'), [41, 22, 19, 11]),
            (('qfl', 'r73', 'additional_nms_050', 'matched'), [639, 635, 4, 633])):
        require([fresh[key][f] for f in fields] == values, 'Reported assignment categories differ')
    retained_duplicates = original['qfl', 'r73', 'existing_additional_nms_050', 'duplicate']
    require(retained_duplicates['cases'] == 2
            and ('qfl', 'r73', 'additional_nms_050', 'duplicate') not in fresh,
            'Original-category retained outputs were mistaken for final duplicates')
    transitions = audit['original_category_to_fresh_category_transitions']
    require(len(transitions) == 4
            and {(r['reference'], r['image_id'], r['original_prediction_index']) for r in transitions}
            == {(ref, image, index) for ref in ('r50', 'r73')
                for image, index in (('new_000056', 23), ('new_000087', 59))}
            and all(r['from_category'] == 'duplicate' and r['to_category'] == 'matched'
                    for r in transitions), 'Useful duplicate-to-match transitions differ')
    require(len(audit['detection_matrix']) == len(audit['maximum_cardinality_checks']) == 8,
            'Fresh output-recipe matrix differs')
    for row in audit['detection_matrix']:
        old = detection_rows['qfl_pr157', row['reference'], 'pr157_' + row['checkpoint'], row['rule']]
        require([row[k] for k in ('fn', 'fp', 'duplicate_fp', 'other_fp')]
                == [old[k] for k in ('misses', 'extras', 'duplicates', 'other_extras')],
                'Fresh matching disagrees with the preceding fixed recipe')
    require(all(r['identical_to_official_matching_in_every_image']
                and r['predictions_eligible_for_multiple_references'] == 0
                for r in audit['maximum_cardinality_checks']), 'Matching-bound receipt differs')
    require(len(audit['six_original_r50_recovery_protections']) == 6
            and all(r['qfl_unchanged_matched_output']['native_foreground']
                    and r['qfl_unchanged_matched_output']['fixed_owner_box_quality_q'] > .25
                    for r in audit['six_original_r50_recovery_protections']),
            'Protected recovery cases differ')
    counterfactual = audit['fixed_owner_box_quality_counterfactual']
    require(counterfactual['not_native_box_only_assignment']
            and counterfactual['not_calibrated_score'] and not counterfactual['predictions_changed']
            and counterfactual['eleven_other_extras']['cases'] == 11
            and counterfactual['eleven_other_extras']['fixed_owner_box_q_above025'] == 2
            and counterfactual['eleven_other_extras']['all_one_known_corner']
            and counterfactual['eleven_other_extras']['all_owner_matches_greatest_overlap']
            and counterfactual['current_matched_one_corner']['cases'] == 41
            and counterfactual['current_matched_one_corner']['fixed_owner_box_q_above025'] == 38
            and counterfactual['background_mixture'] == {
                'matched_stronger': 0, 'matched_weaker': 4,
                'other_extra_stronger': 17, 'other_extra_weaker': 2},
            'Conditional target or background comparison differs')
    return {
        'return_commit': RETURN_COMMIT, 'source_commit': SOURCE_COMMIT,
        'archive_sha256': ARCHIVE_SHA, 'archive_bytes': 150088271,
        'bound_archive_members': 215, 'published_source_files_verified': 147,
        'recorded_model_forwards': 40, 'recorded_assignment_records': 160,
        'raw_anchor_reference_entries': 3091200, 'strict_operating_correspondences': 1410,
        'independent_audit_new_model_forwards': 0, 'independent_native_torch_replay': False,
        'actual_completed_return_is_distinct_from_original_notebook_preparation': True,
        'final_filtered_duplicates_recomputed_instead_of_inheriting_old_categories': True,
        'fixed_owner_target_counterfactual_does_not_rerun_assignment_or_change_predictions': True,
        'files_sha256': {p.name: sha(p) for p in (folder / 'package-verification.json',
                                                  folder / 'audit.json', folder / 'audit.md')},
    }


def check_cache_evidence(root, thesis):
    folder = thesis / 'evidence/qfl-assignment-r91'
    result = read(folder / 'cache-analysis.json')
    require(result['schema'] == 'qfl-cache-r91-v1' and result['status'] == 'completed'
            and result['archive_sha256'] == ARCHIVE_SHA
            and result['script_sha256'] == sha(root / 'scripts/analyze_qfl_cache_r91.py')
            and result['new_model_forwards'] == result['new_optimizer_updates'] == 0
            and result['references'] == {'r50': 654, 'r73': 658}
            and result['returned_group_statistics_recomputed'] == 144
            and result['maximum_group_absolute_difference'] < 2e-12
            and result['topk_images_checked'] == 40,
            'Cached head or background-budget source and execution scope differ')
    require(math.isclose(result['background_gradient_crossover_probability'],
                         .7023634450182954, abs_tol=1e-14), 'Background crossover differs')
    with (folder / 'head-matrix.csv').open(newline='') as source:
        csv_rows = list(csv.DictReader(source))
    for row in csv_rows:
        for key in row.keys() - {'checkpoint', 'variant', 'reference'}:
            row[key] = int(row[key])
    require(csv_rows == result['head_rows'] and len(csv_rows) == 20, 'Head CSV and JSON differ')
    keys = [(r['checkpoint'], r['variant'], r['reference']) for r in csv_rows]
    require(len(set(keys)) == 20, 'Repeated head comparison population')
    table = dict(zip(keys, csv_rows))
    expected_r73 = {
        ('native', 'one2many_existing_070'): [21, 48, 4, 44],
        ('native', 'one2many_existing_050'): [26, 25, 0, 25],
        ('native', 'one2one_top300'): [33, 41, 20, 21],
        ('native', 'one2one_postclip_070'): [33, 22, 3, 19],
        ('native', 'one2one_postclip_050'): [34, 19, 0, 19],
        ('qfl', 'one2many_existing_070'): [15, 82, 17, 65],
        ('qfl', 'one2many_existing_050'): [19, 41, 0, 41],
        ('qfl', 'one2one_top300'): [20, 83, 50, 33],
        ('qfl', 'one2one_postclip_070'): [20, 39, 9, 30],
        ('qfl', 'one2one_postclip_050'): [21, 28, 1, 27],
    }
    for key, values in expected_r73.items():
        require([table[*key, 'r73'][k] for k in ('fn', 'fp', 'duplicate_fp', 'other_fp')] == values,
                'Corrected-reference head outcome differs: ' + '/'.join(key))
    cases = compressed_json(folder / 'head-cases.json.gz')
    selection = compressed_json(folder / 'head-selection.json.gz')
    selected = {(r['checkpoint'], r['image'], r['variant']): r['anchors'] for r in selection['selected']}
    require(len(selection['selected']) == len(selected) == 200
            and len(selection['topk_audit']) == 40, 'Head-selection inventory differs')
    require(len({(r['checkpoint'], r['image']) for r in selection['topk_audit']}) == 40
            and all(not r['cap_reached'] and r['above_cutoff_score_ties'] == 0
                    and r['above_cutoff'] == len(r['ordered_anchor_ids']) < 300
                    and r['ordered_anchor_ids'] == selected[r['checkpoint'], r['image'], 'one2one_top300']
                    for r in selection['topk_audit']), 'Top-k ambiguity or cap affects the comparison')
    require(len(cases) == 20, 'Head case inventory differs')
    for key, row in table.items():
        require(row['gold_count'] == result['references'][row['reference']]
                and row['tp'] + row['fn'] == row['gold_count']
                and row['tp'] + row['fp'] == row['prediction_count']
                and row['duplicate_fp'] + row['other_fp'] == row['fp'],
                'Head outcome counts do not conserve their population')
        case = cases['/'.join(key)]
        require(len(case['images']) == 20 and len(case['matched']) == len(set(case['matched'])) == row['tp']
                and len(case['missed']) == len(set(case['missed'])) == row['fn']
                and not set(case['matched']) & set(case['missed']), 'Head reference ledger differs')
        totals = Counter()
        for image, detail in case['images'].items():
            anchors = detail['anchors']
            require(anchors == selected[key[0], image, key[1]]
                    and len(anchors) == len(set(anchors)) == detail['score']['prediction_count']
                    and all(isinstance(a, int) and 0 <= a < 19320 for a in anchors),
                    'Head anchor lineage differs')
            totals.update({name: detail['score'][name] for name in (
                'gold_count', 'prediction_count', 'tp', 'fn', 'fp', 'duplicate_fp', 'other_fp',
                'visible_endpoints', 'returned_endpoints')})
            totals['known5'] += sum(e <= 5 for e in detail['score']['endpoint_errors_px'])
            totals['known10'] += sum(e <= 10 for e in detail['score']['endpoint_errors_px'])
        require(all(row[name] == value for name, value in totals.items()),
                'Head matrix is not the aggregate of its saved per-image scores')
    before = set(cases['native/one2many_existing_070/r73']['matched'])
    after = set(cases['qfl/one2one_postclip_050/r73']['matched'])
    require(sorted(after - before) == HEAD_GAINS and sorted(before - after) == HEAD_LOSSES,
            'Four-gain/four-loss head recipe comparison differs')
    budgets = result['budgets']
    require(len(budgets) == len({(r['checkpoint'], r['branch'], r['reference'], r['stratum'])
                                for r in budgets}) == 88, 'Background budget groups differ')
    require(len(result['fixed_four_image_denominator_sensitivity']) == 8
            and 'not a native training-batch replay' in result['denominator_sensitivity_scope'],
            'Denominator sensitivity was conflated with training')
    for row in result['fixed_four_image_denominator_sensitivity']:
        require(len(row['groups']) == 5 and all(len(g['images']) == 4 for g in row['groups'])
                and len({image for g in row['groups'] for image in g['images']}) == 20,
                'Four-image denominator grouping changed')
    return {
        'script_sha256': result['script_sha256'], 'head_rows': 20,
        'distinct_original_view_image_recipe_selections': 200,
        'one_to_one_pools_without_above_cutoff_ties_or_cap': 40,
        'returned_group_statistics_recomputed': 144, 'budget_groups': 88,
        'head_recipe_gain_ids': HEAD_GAINS, 'head_recipe_loss_ids': HEAD_LOSSES,
        'head_coordinate_scope': 'original_view_only', 'native_torch_topk_rerun': False,
        'denominator_sensitivity_is_not_training_batch_replay': True,
        'new_model_forwards': 0, 'new_optimizer_updates': 0,
        'files_sha256': {p.name: sha(p) for p in (
            folder / 'cache-analysis.json', folder / 'head-matrix.csv',
            folder / 'head-cases.json.gz', folder / 'head-selection.json.gz')},
    }


def check_manuscript(thesis):
    source, previous = thesis / 'report.md', thesis / 'history/report-r90.md'
    title, blocks, headings = parse_markdown(source)
    _, old_blocks, old_headings = parse_markdown(previous)
    counts = Counter(block.kind for block in blocks)
    require(counts['table'] == 26 and counts['equation'] == 6 and counts['image'] == 1,
            'Data-table, equation or figure inventory differs')
    tables = [b.data for b in blocks if b.kind == 'table']
    old_tables = [b.data for b in old_blocks if b.kind == 'table']
    require(len(old_tables) == 24 and tables[:22] + tables[24:] == old_tables,
            'A preceding table body changed or new Tables 23 and 24 are misplaced')
    for kind in ('equation', 'image'):
        require([(b.text, b.data) for b in blocks if b.kind == kind]
                == [(b.text, b.data) for b in old_blocks if b.kind == kind],
                'Preceding ' + kind + ' content differs')
    heading_keys = ('id', 'number', 'level', 'title', 'search_text')
    require(len(headings) == 47 and len(old_headings) == 46
            and [{k: h[k] for k in heading_keys} for h in headings if h['id'] != 'hdg_7_22']
            == [{k: h[k] for k in heading_keys} for h in old_headings],
            'Heading inventory differs beyond new Section 7.22')
    text = source.read_text()
    require(';' not in text and 'github.com/' not in text, 'Manuscript prose or link style differs')
    require([int(n) for n in re.findall(r'^Table (\d+)\.', text, flags=re.M)] == list(range(1, 27)),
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
            and bibliography == read(thesis / 'history/bibliography-r90.json'),
            'Preceding bibliography changed')
    for entry in bibliography['entries']:
        require(f"[{entry['reference_number']}] {entry['ieee_entry']}" in text,
                'Bibliography metadata and manuscript differ')
    require(tables[22]['rows'] == [
        ['Output pool and category', 'Outputs', 'Foreground', 'Background', 'Target above 0.25'],
        ['Before additional suppression, duplicates', '17', '10', '7', '8'],
        ['Before additional suppression, other extras', '65', '36', '29', '18'],
        ['After additional IoU 0.50, other extras', '41', '22', '19', '11']],
        'Table 23 differs from the returned corrected-reference assignments')
    require(tables[23]['rows'] == [
        ['Checkpoint and output recipe', 'Misses', 'Extras', 'Duplicates', 'Other extras'],
        ['Native, one-to-many, existing output', '21', '48', '4', '44'],
        ['Quality Focal Loss, one-to-many, existing output', '15', '82', '17', '65'],
        ['Quality Focal Loss, one-to-many, IoU 0.50', '19', '41', '0', '41'],
        ['Quality Focal Loss, one-to-one, no suppression', '20', '83', '50', '33'],
        ['Quality Focal Loss, one-to-one, IoU 0.70', '20', '39', '9', '30'],
        ['Quality Focal Loss, one-to-one, IoU 0.50', '21', '28', '1', '27']],
        'Table 24 differs from the cached original-view head recipes')
    return title, headings, words, first


def historical_bindings(root, thesis):
    prior = read(thesis / 'history/report-validation-r90.json')
    require(prior['status'] == 'passed' and prior['tables'] == 24
            and prior['report_source_sha256'] == sha(thesis / 'history/report-r90.md')
            and prior['delivery_files_sha256']['docs/thesis/bibliography-fyp-i.json']
            == sha(thesis / 'history/bibliography-r90.json'), 'Previous revision bindings differ')
    bindings = dict(prior['preserved_historical_scientific_files_sha256'])
    exact = {
        'docs/thesis/research-detection-priorities-r90.md',
        'scripts/analyze_detection_priorities_r90.py', 'scripts/analyze_qfl_assignment_r90.py',
        'scripts/build_qfl_assignment_r90_notebook.py', 'scripts/package_qfl_assignment_return_r90.py',
        'scripts/verify_thesis_delivery_r90.py', 'notebooks/baomai_qfl_assignment_r90.ipynb',
    }
    for name, expected in prior['delivery_files_sha256'].items():
        if (any(name.startswith('docs/thesis/evidence/' + folder + '/') for folder in (
                'detection-priorities-r90', 'qfl-assignment-r90', 'report-r90')) or name in exact):
            bindings[name] = expected
    require(exact <= bindings.keys(), 'Preceding scientific source or notebook identity is missing')
    for name, expected in bindings.items():
        require(sha(root / name) == expected, 'Preserved historical evidence changed: ' + name)
    return bindings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docx', type=Path)
    parser.add_argument('--render-dir', type=Path)
    parser.add_argument('--page-map', type=Path)
    parser.add_argument('--headings', type=Path)
    parser.add_argument('--equation-validation', type=Path)
    parser.add_argument('--source-only', action='store_true',
                        help='Check source, preserved notebook and completed evidence without a final receipt.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    thesis, evidence = root / 'docs/thesis', root / 'docs/thesis/evidence/report-r91'
    source = thesis / 'report.md'
    title, headings, words, first = check_manuscript(thesis)
    r89_scientific = check_r89_evidence(root, thesis)
    detection, detection_rows = check_detection_evidence(root, thesis)
    notebook, notebook_files = check_notebook_evidence(root, thesis)
    returned = check_returned_evidence(root, thesis, detection_rows)
    cache = check_cache_evidence(root, thesis)
    preserved = historical_bindings(root, thesis)
    linked_files = report_links(root, thesis)
    if args.source_only:
        print(json.dumps({
            'status': 'passed', 'scope': 'source_completed_return_cached_analysis_and_preserved_notebook',
            'abstract_words': words, 'tables': 26, 'headings': len(headings),
            'historical_recipe_rows': 104, 'current_head_rows': 20,
            'returned_model_forwards_recorded': 40, 'validator_model_forwards': 0,
            'historical_files_bound': len(preserved), 'source_links_bound': len(set(linked_files)),
            'final_delivery_validated': False,
        }))
        return
    require(all((args.docx, args.render_dir, args.page_map, args.headings)),
            '--docx, --render-dir, --page-map and --headings are required for full delivery validation')
    pdf = args.render_dir / (args.docx.stem + '.pdf')
    equation_path = args.equation_validation or evidence / 'equation-layout-validation.json'
    document = Document(args.docx)
    require(len(document.tables) == 32 and len(document.element.body.xpath('.//m:oMath')) == 6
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
            and equation['structure']['data_tables'] == 26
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
        source, thesis / 'history/report-r90.md', thesis / 'history/report-validation-r90.json',
        thesis / 'history/bibliography-r90.json', thesis / 'bibliography-fyp-i.json',
        thesis / 'report-source-map.md', thesis / 'requirements.md', thesis / 'README.md',
        thesis / 'experiments.md', Path(__file__), root / 'scripts/build_thesis_docx_r56.py',
        *linked_files, *notebook_files,
    ]
    for folder in ('qfl-assignment-r91', 'report-r91'):
        delivery_paths.extend(p for p in (thesis / 'evidence' / folder).rglob('*')
                              if p.is_file() and '__pycache__' not in p.parts)
    delivery_paths.extend(thesis.glob('*r91*.md'))
    delivery_paths.extend((root / 'scripts').glob('*r91*.py'))
    if equation_path.resolve().is_relative_to(root):
        delivery_paths.append(equation_path.resolve())
    result = {
        'schema': 'fyp-i-report-validation-r91-qfl-assignment-v1', 'status': 'passed',
        'validated_at': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope': 'Completed returned assignment diagnostic, independent saved-output and head analysis, '
                 'preserved notebook preparation and final document integrity. No new validator model execution.',
        'title': title, 'report_source_sha256': sha(source),
        'docx_filename': args.docx.name, 'docx_sha256': sha(args.docx), 'docx_bytes': args.docx.stat().st_size,
        'rendered_pdf_sha256': sha(pdf), 'pages': page_count, 'abstract_words': words,
        'decimal_headings_in_contents': 47, 'heading_page_map': actual, 'first_citation_numbers': first,
        'tables': 26, 'numbered_major_equations': 6, 'figures': 1,
        'all_preceding_table_cells_equations_and_figure_preserved': True,
        'new_table_numbers': [23, 24], 'preceding_appendix_table_renumbering': {'23': 25, '24': 26},
        'preceding_bibliography_entries_preserved': 39, 'new_reference_numbers': [],
        'all_final_pages_visually_reviewed': True,
        'visual_receipts': [str(p.relative_to(root)) for p in visual],
        'equation_validation_sha256': sha(equation_path),
        'page_map_sha256': sha(args.page_map), 'headings_manifest_sha256': sha(args.headings),
        'previous_validation': 'history/report-validation-r90.json',
        'previous_validation_sha256': sha(thesis / 'history/report-validation-r90.json'),
        'preserved_historical_scientific_files_sha256': preserved,
        'preserved_seed47_and_comparison_evidence_bindings': r89_scientific,
        'detection_priority_evidence_bindings': detection,
        'historical_notebook_preparation_evidence_bindings': notebook,
        'completed_return_evidence_bindings': returned, 'cached_head_and_budget_evidence_bindings': cache,
        'report_source_local_links_bound': len(set(linked_files)),
        'report_validation_self_link_checked_without_circular_self_hash': True,
        'delivery_files_sha256': {str(p.relative_to(root)): sha(p) for p in sorted(set(delivery_paths))},
        'validator_model_forwards': 0, 'validator_optimizer_updates': 0,
        'limits': [
            'The recorded forty-forward run is a frozen diagnostic, not new training or an independent capture-session test.',
            'Independent NumPy checks do not rerun native Torch FP32 assignment or the original native NMS kernel.',
            'The original notebook preparation receipt is preserved unchanged. The actual returned diagnostic is a separate completed record.',
            'Head reconstruction uses original-view cached coordinates. Reflected one-to-one outputs are absent.',
            'Complete-recipe contrasts do not isolate training-loss effects. Gains and newly lost fronts remain explicit.',
            'Native foreground, reconstructed targets and formal evaluation error categories are different concepts.',
            'Direct logit derivatives and fixed-owner counterfactuals do not establish shared-parameter gradients or training outcomes.',
            'Four-image denominator regrouping is not a native training-batch replay or a batch-size recommendation.',
            'Historical raw-return limitations remain preserved without rerunning those experiments.',
        ],
    }
    (thesis / 'report-validation-fyp-i.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'pages', 'abstract_words', 'tables',
                     'numbered_major_equations', 'all_final_pages_visually_reviewed')}))


if __name__ == '__main__':
    main()

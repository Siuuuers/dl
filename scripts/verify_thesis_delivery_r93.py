#!/usr/bin/env python3
"""Bind the completed PR166 batch audit, fixed head fusion and R93 report.

All R89--R92 scientific and notebook gates remain enforced through their
unchanged readers and historical file bindings. This validator uses cached
records only, performs no model forward, native assignment or optimizer step,
and distinguishes historical preparation from the later completed return.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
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
from verify_thesis_delivery_r92 import (
    bound_path, check_one2one_evidence, check_training_preparation,
    check_training_notebook,
)
from analyze_head_fusion_r93 import (
    ONE, MANY, RECIPES, PREREG_SHA, METRICS, associate, recipes,
    independent_selection_check, key,
)


def check_manuscript(thesis):
    source, previous = thesis / 'report.md', thesis / 'history/report-r92.md'
    title, blocks, headings = parse_markdown(source)
    _, old_blocks, old_headings = parse_markdown(previous)
    counts = Counter(block.kind for block in blocks)
    require(counts['table'] == 29 and counts['equation'] == 6 and counts['image'] == 1,
            'Data-table, equation or figure inventory differs')
    tables = [b.data for b in blocks if b.kind == 'table']
    old_tables = [b.data for b in old_blocks if b.kind == 'table']
    require(len(old_tables) == 27 and tables[:25] + tables[27:] == old_tables,
            'A preceding table body changed or Tables 26 and 27 are misplaced')
    for kind in ('equation', 'image'):
        require([(b.text, b.data) for b in blocks if b.kind == kind]
                == [(b.text, b.data) for b in old_blocks if b.kind == kind],
                'Preceding ' + kind + ' content differs')
    heading_keys = ('id', 'number', 'level', 'title', 'search_text')
    require(len(headings) == 50 and len(old_headings) == 48
            and [{k: h[k] for k in heading_keys} for h in headings
                 if h['id'] not in {'hdg_7_24', 'hdg_7_25'}]
            == [{k: h[k] for k in heading_keys} for h in old_headings],
            'Heading inventory differs beyond Sections 7.24 and 7.25')
    text = source.read_text()
    require(';' not in text and 'github.com/' not in text, 'Manuscript prose or link style differs')
    require([int(n) for n in re.findall(r'^Table (\d+)\.', text, flags=re.M)] == list(range(1, 30)),
            'Table captions are not consecutively numbered')
    appendix_reference = text.split('### 11.1 Sensitivity to the annotation reference\n', 1)[1].split(
        '### 11.2 Training and coordinate settings\n', 1)[0]
    appendix_training = text.split('### 11.3 Training-label results under all references\n', 1)[1]
    require('Table 28 gives complete-pair counts.' in appendix_reference
            and 'Table 26' not in appendix_reference
            and 'Table 29 holds each evaluation reference fixed' in appendix_training
            and 'Table 27' not in appendix_training,
            'Appendix prose still cites a table number from an earlier revision')
    abstract = text.split('## 1 Abstract\n', 1)[1].split('## 2 Table of Contents', 1)[0]
    words = len(abstract.split())
    require(150 <= words <= 300, 'Abstract is outside its required range')
    references = [int(n) for n in re.findall(r'^\[(\d+)\]', text, flags=re.M)]
    first = []
    for number in re.findall(r'\[(\d+)\]', text.split('## 10 References', 1)[0]):
        if int(number) not in first:
            first.append(int(number))
    require(first == references == list(range(1, 42)), 'Reference order differs')
    bibliography = read(thesis / 'bibliography-fyp-i.json')
    old_bibliography = read(thesis / 'history/bibliography-r92.json')
    require(len(bibliography['entries']) == 41 and len(old_bibliography['entries']) == 39
            and bibliography['entries'][:39] == old_bibliography['entries']
            and [e['key'] for e in bibliography['entries'][39:]]
            == ['solovyev2021wbf', 'gidaris2015boxvoting'],
            'Preceding bibliography changed or the two new sources differ')
    for entry in bibliography['entries']:
        require(f"[{entry['reference_number']}] {entry['ieee_entry']}" in text,
                'Bibliography metadata and manuscript differ')
    require(tables[24]['rows'] == [
        ['Final output category', 'Foreground', 'Background', 'Total'],
        ['Matched front', '619', '18', '637'], ['Duplicate extra', '1', '0', '1'],
        ['Other extra', '3', '24', '27']], 'Preserved Table 25 differs')
    batch = read(thesis / 'evidence/training-batch-r93/audit.json')
    table26 = [['Snapshot and batch', 'QFL norm', 'Mixture norm', 'Direction cosine']]
    for graph, label in (
            ('initializer-mixed', 'Initializer, mixed'),
            ('initializer-nonempty', 'Initializer, nonempty'),
            ('qfl_return-mixed', 'Trained QFL, mixed'),
            ('qfl_return-nonempty', 'Trained QFL, nonempty')):
        row = batch['graphs'][graph]['parameter_gram']['summary']['all']['objectives'][
            'one2one_background_half']
        table26.append([label, f"{row['left_norm']:.4f}", f"{row['right_norm']:.4f}",
                        f"{row['cosine']:.6f}"])
    require(tables[25]['rows'] == table26, 'Table 26 differs from audited complete gradients')
    fusion = read(thesis / 'evidence/head-fusion-r93/summary.json')
    selected = {r['variant']: r for r in fusion['rows'] if r['reference'] == 'r73'}
    table27 = [['Output rule', 'Misses', 'Extras', 'Duplicates', 'Other extras']]
    for variant, label in (
            (ONE, 'One-to-one, IoU 0.50'), (MANY, 'One-to-many, IoU 0.50'),
            ('score_union_nms050', 'Score-ordered union'),
            ('one2one_priority_union050', 'One-to-one-priority union'),
            ('paired_box_average050', 'Paired box average')):
        row = selected[variant]
        table27.append([label, *(str(row[k]) for k in ('fn', 'fp', 'duplicate_fp', 'other_fp'))])
    require(tables[26]['rows'] == table27, 'Table 27 differs from the fixed fusion panel')
    return title, headings, words, first


def historical_bindings(root, thesis):
    prior = read(thesis / 'history/report-validation-r92.json')
    require(prior['status'] == 'passed' and prior['tables'] == 27
            and prior['decimal_headings_in_contents'] == 48
            and prior['report_source_sha256'] == sha(thesis / 'history/report-r92.md')
            and prior['delivery_files_sha256']['docs/thesis/bibliography-fyp-i.json']
            == sha(thesis / 'history/bibliography-r92.json'), 'Previous revision bindings differ')
    bindings = dict(prior['preserved_historical_scientific_files_sha256'])
    exact = {
        'docs/thesis/one2one-investigation-r92.md', 'docs/thesis/research-one2one-r92.md',
        'scripts/analyze_one2one_cases_r92.py', 'scripts/analyze_training_batch_r92.py',
        'scripts/build_training_batch_r92_notebook.py', 'scripts/verify_thesis_delivery_r92.py',
        'notebooks/baomai_training_batch_r92.ipynb',
    }
    for name, expected in prior['delivery_files_sha256'].items():
        if (any(name.startswith('docs/thesis/evidence/' + folder + '/') for folder in (
                'one2one-r92', 'training-batch-r92', 'report-r92')) or name in exact):
            bindings[name] = expected
    require(exact <= bindings.keys(), 'Preceding R92 scientific source identity is missing')
    for name, expected in bindings.items():
        require(sha(bound_path(root, name)) == expected, 'Preserved historical evidence changed: ' + name)
    return bindings


def check_completed_training_batch(root, thesis):
    folder = thesis / 'evidence/training-batch-r93'
    manifest = read(folder / 'artifact-manifest.json')
    require(manifest['schema'] == 'training-batch-r93-artifacts-v1'
            and manifest['status'] == 'passed' and set(manifest['files']) == {'audit.json'}
            and set(manifest['repository_files']) == {
                'scripts/audit_training_batch_return_r93.py',
                'docs/thesis/evidence/training-batch-r93/README.md'},
            'Completed-batch artifact manifest differs')
    for base, records in ((folder, manifest['files']), (root, manifest['repository_files'])):
        for name, record in records.items():
            path = bound_path(base, name)
            require(path.stat().st_size == record['bytes'] and sha(path) == record['sha256'],
                    'Completed-batch artifact bytes differ: ' + name)
    audit = read(folder / 'audit.json')
    require(audit['schema'] == 'training-batch-r93-independent-return-audit-v1'
            and audit['status'] == 'passed' and not audit['training_result']
            and not audit['automatic_promotion']
            and audit['audit_script_sha256'] == sha(root / 'scripts/audit_training_batch_return_r93.py')
            and audit['model_forwards_during_this_audit']
            == audit['parameter_backward_calls_during_this_audit']
            == audit['optimizer_updates_during_this_audit'] == 0,
            'Completed-batch audit source or execution scope differs')
    package, provenance = audit['packaging'], audit['provenance']
    require(package['return_commit'] == '490c29a9d42ca915126baa658d0a6ad9d31ce625'
            and package['archive_sha256']
            == '66a6d9221b2bfcf96e0f46c4a8ee1267c175c2b00847c703e57bd60c57e13e5a'
            and package['archive_bytes'] == 23519956 and package['archive_members'] == 261
            and package['verified_inventory_files'] == 260
            and len(package['committed_files']) == 5
            and package['duplicate_or_unsafe_members'] == 0
            and package['all_member_crcs_passed'] and package['git_object_bytes_match'],
            'PR166 returned archive identity or inventory differs')
    require(provenance['source_commit'] == '346e989b2be7971fc8e46c3bfb33bfdf8bd436f6'
            and provenance['embedded_python_files_checked_against_git'] == 100
            and provenance['import_closure_reconstructed']
            and provenance['native_source_pin_receipts_match_prepared_code']
            and provenance['protocol_content_matches']
            and provenance['driver_sha256'] == sha(root / 'scripts/analyze_training_batch_r92.py')
            and provenance['protocol_sha256'] == sha(thesis / 'evidence/training-batch-r92/protocol.json')
            and provenance['checkpoint_hash_declarations'] == {
                'initializer': 'e0aab1b377491700318e0b14cd4c558ec3c1684087a13b7dde2298ebdbf2847e',
                'qfl_return': '8760602df814f47685dde25a2e389a554f623a7280473c90d5e94a0f30fe519f'},
            'Completed-batch source, protocol or checkpoint declarations differ')
    require(audit['returned_execution_receipts'] == {
        'model_forwards': 4, 'parameter_gradient_calls': 32,
        'logit_gradient_calls': 16, 'optimizer_updates': 0},
        'Returned execution was conflated with training or local audit execution')
    batches = audit['batches']
    require(batches['label_census'] == [142, 3999, 7259, 739, 13]
            and batches['all_142_label_byte_hashes_checked']
            and batches['recorded_selection_first_qualifying_batches']
            and set(batches['selected']) == {'mixed', 'nonempty'},
            'Consumed training-batch selection or label census differs')
    for name, want in {'mixed': [34, 8, 53, 0], 'nonempty': [29, 9, 15, 50]}.items():
        row = batches['selected'][name]
        require(row['augmented_front_counts'] == want
                and row['input_tensor']['shape'] == [4, 3, 736, 1280]
                and row['input_tensor']['dtype'] == 'float32',
                'Consumed augmented batch differs: ' + name)
    fixture = audit['independent_finite_difference_fixture']
    require(fixture['foreground_q_zero_fixture_preserved']
            and not fixture['fixture_is_an_observed_checkpoint_case']
            and fixture['maximum_absolute_finite_difference_error'] < 1e-8
            and audit['maximum_absolute_direct_derivative_error'] < 1e-7,
            'Independent derivative reconstruction differs')
    graphs = audit['graphs']
    require(set(graphs) == {'initializer-mixed', 'initializer-nonempty',
                            'qfl_return-mixed', 'qfl_return-nonempty'},
            'Completed-batch graph inventory differs')
    for name, graph in graphs.items():
        gram = graph['parameter_gram']
        expected_weight = .8 if name.startswith('initializer-') else .1
        require(abs(graph['branch_weights']['one2many'] - expected_weight) < 1e-12
                and abs(graph['branch_weights']['one2one'] - (1 - expected_weight)) < 1e-12
                and graph['complete_state_restoration_receipt_consistent']
                and graph['temporary_bn_buffers_changed_receipt'] == 378
                and re.fullmatch(r'[0-9a-f]{64}', graph['state_hash_before_and_after']),
                'Native state or branch-weight receipt differs: ' + name)
        require(gram['gram_symmetric_finite_and_positive_semidefinite_within_rounding']
                and gram['disconnected_gram_rows_zero']
                and gram['one2one_classification_shared_route_absent_in_saved_connectivity'],
                'Parameter Gram structure or detach route differs: ' + name)
        require({k: v['parameters'] for k, v in gram['summary'].items()} == {
            'all': 498, 'shared_features': 234, 'one2many_head': 96,
            'one2one_head': 96, 'pose_flow': 72}, 'Parameter-group inventory differs')
        for group in ('shared_features', 'one2many_head', 'pose_flow'):
            require(gram['objective_deltas'][group]['one2one_background_half']['delta_norm'] == 0,
                    'One-to-one-only direct parameter delta reached another group')
        for head in ('one2one', 'one2many'):
            direct = graph['direct_logits'][head]
            budgets = direct['direct_logit_budgets']
            require(direct['foreground_derivatives_bitwise_unchanged']
                    and direct['foreground_zero_quality_anchors'] == 0
                    and budgets['all']['anchors'] == 77280
                    and max(direct['maximum_absolute_direct_derivative_error'].values()) < 1e-7
                    and len(direct['owner_census']) == 4,
                    'Direct gradient preservation or anchor accounting differs')
            require(budgets['all']['anchors'] == budgets['foreground']['anchors']
                    + budgets['background']['anchors'], 'Foreground/background anchor partition differs')
        mixed = name.endswith('-mixed')
        require(graph['direct_logits']['one2one']['direct_logit_budgets']['background_empty_image']['anchors']
                == (19320 if mixed else 0), 'Empty-image and nonempty-image budgets were conflated')
    for snapshot in ('initializer', 'qfl_return'):
        require(graphs[snapshot + '-mixed']['state_hash_before_and_after']
                == graphs[snapshot + '-nonempty']['state_hash_before_and_after'],
                'Graphs for a snapshot have different frozen-state receipts')
    return {
        'audit_sha256': sha(folder / 'audit.json'),
        'artifact_manifest_sha256': sha(folder / 'artifact-manifest.json'),
        'script_sha256': audit['audit_script_sha256'],
        'return_commit': package['return_commit'], 'source_commit': provenance['source_commit'],
        'archive_sha256': package['archive_sha256'], 'archive_members': 261,
        'inventory_files_verified': 260, 'returned_execution_receipts': audit['returned_execution_receipts'],
        'local_audit_model_forwards': 0, 'local_audit_parameter_backward_calls': 0,
        'local_audit_optimizer_updates': 0, 'graphs': sorted(graphs),
        'maximum_absolute_direct_derivative_error': audit['maximum_absolute_direct_derivative_error'],
        'training_result': False, 'automatic_promotion': False,
    }


def check_fusion_evidence(root, thesis):
    folder = thesis / 'evidence/head-fusion-r93'
    inventory = read(folder / 'inventory.json')
    require(inventory['schema'] == 'head-fusion-r93-inventory-v1'
            and set(inventory['files']) == {'summary.json', 'cases.json.gz', 'matrix.csv'},
            'Fusion inventory differs')
    for name, record in inventory['files'].items():
        path = bound_path(folder, name)
        require(path.stat().st_size == record['bytes'] and sha(path) == record['sha256'],
                'Fusion artifact bytes differ: ' + name)
    summary = read(folder / 'summary.json')
    detail = compressed_json(folder / 'cases.json.gz')
    require(summary['schema'] == 'head-fusion-r93-summary-v1' and summary['status'] == 'completed'
            and summary['new_model_forwards'] == summary['new_optimizer_updates'] == 0
            and summary['baseline_image_scores_exactly_replayed'] == 80
            and summary['candidate_image_scores_computed'] == 120,
            'Fusion evaluation scope differs')
    require(sha(folder / 'preregistration.json') == PREREG_SHA
            == summary['preregistration_sha256'] == inventory['preregistration_sha256']
            and sha(root / 'scripts/analyze_head_fusion_r93.py') == summary['script_sha256']
            == inventory['script_sha256']
            and detail['protocol'] == read(folder / 'preregistration.json')
            and detail['source_integrity'] == summary['integrity'],
            'Fusion preregistration, analysis source or return identity differs')
    require(summary['integrity'] == read(thesis / 'evidence/qfl-assignment-r91/package-verification.json'),
            'Fusion input provenance differs from the independently verified PR165 return')
    for name, expected in summary['input_evidence_sha256'].items():
        require(sha(bound_path(root, name)) == expected, 'Fusion prior evidence changed: ' + name)
    replay = summary['independent_replay']
    require(replay['images'] == 20 and replay['all_vectorized_selections_pairings_and_means_match']
            and replay['maximum_iou_absolute_difference'] < 1e-12
            and replay['every_official_match_count_equals_maximum'],
            'Fusion independent selection or matching replay differs')
    operations = detail['operations']
    require(len(operations) == len({r['image'] for r in operations}) == 20,
            'Fusion image membership differs')
    association_total = Counter()
    for op in operations:
        pools = op['variants']
        require(set(pools) == {ONE, MANY, *RECIPES}, 'Fusion fixed recipe inventory differs')
        pairs, association = associate(pools[ONE], pools[MANY])
        require(pairs == op['pairs'] and association == op['association'],
                'Recorded cross-head association differs')
        chosen, removed = recipes(pools[ONE], pools[MANY], pairs)
        require(removed == op['removed'] and all(chosen[k] == pools[k] for k in RECIPES),
                'Recorded runtime fusion differs from its declared rule')
        independent_selection_check(pools[ONE], pools[MANY], pairs, chosen)
        require(op['cross_head_equal_scores'] == 0, 'Unreported pooled-score tie')
        association_total.update(association)
    require(dict(association_total) == summary['association'] == {
        'associated_pairs': 654, 'eligible_cross_head_pairs': 660,
        'equal_eligible_iou_pairs': 0, 'one2many_rows': 680, 'one2one_rows': 665,
        'one2many_rows_with_multiple_partners': 3, 'one2one_rows_with_multiple_partners': 3,
        'pairs_skipped_due_to_consumed_partner': 6,
        'unpaired_one2many_rows': 26, 'unpaired_one2one_rows': 11},
        'Association cardinality or ambiguity differs')
    variants = (ONE, MANY, *RECIPES)
    expected_counts = {
        'r50': [(636, 18, 1, 28, 665), (638, 16, 0, 42, 680), (641, 13, 1, 45, 687),
                (641, 13, 2, 45, 688), (634, 20, 1, 30, 665)],
        'r73': [(637, 21, 1, 27, 665), (639, 19, 0, 41, 680), (642, 16, 1, 44, 687),
                (642, 16, 2, 44, 688), (635, 23, 1, 29, 665)],
    }
    row_index = {(r['reference'], r['variant']): r for r in summary['rows']}
    require(len(row_index) == len(summary['rows']) == 10, 'Fusion metric matrix differs')
    with (folder / 'matrix.csv').open(newline='') as stream:
        csv_rows = list(csv.DictReader(stream))
    require(csv_rows == [{k: str(v) for k, v in row.items()} for row in summary['rows']],
            'CSV and JSON metric matrices differ')
    old_scores = compressed_json(thesis / 'evidence/qfl-assignment-r91/head-cases.json.gz')
    prior_cases = compressed_json(thesis / 'evidence/one2one-r92/cases.json.gz')
    for ref in ('r50', 'r73'):
        evs = detail['evaluations'][ref]
        baseline_matched = set(evs[ONE]['matched'])
        for variant, want in zip(variants, expected_counts[ref]):
            row, ev = row_index[ref, variant], evs[variant]
            require(tuple(row[k] for k in ('tp', 'fn', 'duplicate_fp', 'other_fp', 'prediction_count')) == want
                    and row['tp'] == row['maximum_matching']
                    and row['fp'] == row['duplicate_fp'] + row['other_fp'],
                    'Fixed fusion primary metric vector differs')
            totals, all_matched, all_missed = Counter(), [], []
            retained, unchanged, rematched, source_categories = 0, 0, [], Counter()
            for op in operations:
                image = op['image']
                image_ev = ev['images'][image]
                score = image_ev['score']
                totals.update({k: score[k] for k in METRICS})
                totals['known5'] += sum(e <= 5 for e in score['endpoint_errors_px'])
                totals['known10'] += sum(e <= 10 for e in score['endpoint_errors_px'])
                totals['maximum_matching'] += image_ev['maximum_matching']['matches']
                require(score['tp'] == image_ev['maximum_matching']['matches']
                        and score['tp'] == len(image_ev['matched']) == len(image_ev['matches'])
                        and score['fn'] == len(image_ev['missed'])
                        and score['prediction_count'] == len(op['variants'][variant]),
                        'Per-image fusion matching or selected count differs')
                all_matched.extend(image_ev['matched'])
                all_missed.extend(image_ev['missed'])
                original = {key(r): r for r in op['variants'][ONE]}
                candidate = {key(r): r for r in op['variants'][variant]}
                retained += len(original.keys() & candidate.keys())
                unchanged += sum(candidate[k]['prediction'] == r['prediction']
                                 for k, r in original.items() if k in candidate)
                before = evs[ONE]['images'][image]['matches']
                after = image_ev['matches']
                for target in sorted(before.keys() & after.keys()):
                    if before[target]['row'] != after[target]['row']:
                        rematched.append({'reference': target, 'before': before[target], 'after': after[target]})
                for output in op['variants'][variant]:
                    source_categories[output['head'] + '/' + image_ev['row_categories'][key(output)]] += 1
                if variant in (ONE, MANY):
                    old = old_scores[f'qfl/{variant}/{ref}']['images'][image]
                    require(score == old['score']
                            and [r['anchor'] for r in op['variants'][variant]] == old['anchors'],
                            'Fusion baseline no longer replays the historical scores')
            require(dict(totals) == {k: row[k] for k in totals}
                    and all_matched == ev['matched'] and all_missed == ev['missed'],
                    'Fusion aggregate counts or per-front identities differ')
            matched = set(all_matched)
            change = summary['changes'][ref][variant]
            require(change['gained'] == sorted(matched - baseline_matched)
                    and change['lost'] == sorted(baseline_matched - matched)
                    and change['fresh_matched_fronts_retained'] == len(matched & baseline_matched)
                    and change['baseline_one2one_rows_retained'] == retained
                    and change['baseline_one2one_rows_exactly_unchanged'] == unchanged
                    and change['rematched_fronts'] == rematched
                    and change['source_category_counts'] == dict(source_categories),
                    'Fusion gains, losses or match retention differs')
            protections = summary['protections'][ref][variant]
            original_six = sorted(r['reference'] for r in prior_cases[ref]['original_recoveries'])
            require(protections['original_six_recoveries']
                    == [{'reference': r, 'matched': r in matched} for r in original_six]
                    and len(original_six) == 6, 'Original QFL recovery ledger differs')
            useful = protections['useful_background']
            require(len(useful) == (18 if ref == 'r73' else 17)
                    and all(r['matched'] == (r['reference'] in matched) for r in useful)
                    and [r['reference'] for r in useful if not r['matched']]
                    == (['new_000010/R033'] if variant == MANY else [])
                    and {r['reference'] for r in useful}
                    == {r['evaluation_reference'] for r in prior_cases[ref]['matched_background']},
                    'Useful background matches were not preserved')
        complementary = summary['complementarity'][ref]
        mset = set(evs[MANY]['matched'])
        require(complementary['one2one_only'] == sorted(baseline_matched - mset)
                and complementary['one2many_only'] == sorted(mset - baseline_matched)
                and complementary['union_of_matched_fronts'] == len(baseline_matched | mset)
                == complementary['union_pool_maximum_matches'] == (643 if ref == 'r73' else 642),
                'Reference-conditioned complementarity bound differs')
        assoc = summary['association_diagnostics'][ref]
        require(assoc['associated_pairs'] == 654 and assoc['both_native_foreground'] == 618
                and assoc['different_native_owners'] == assoc['different_evaluation_owners'] == 0
                and assoc['both_evaluation_matched'] == (631 if ref == 'r73' else 630)
                and assoc['evaluation_category_pairs']['matched/other_extra'] == 3,
                'Association ownership diagnostics differ')
        failures = summary['failure_examples'][ref]
        crossing = {r['reference']: r for r in failures if r['type'] == 'averaged_box_loses_eligibility'}
        require(set(crossing) == {'new_000009/R051', 'new_000056/R014'}
                and all(r['one2one_reference_iou'] >= .5 and r['one2many_reference_iou'] < .5
                        and r['averaged_reference_iou'] < .5 for r in crossing.values()),
                'Averaging eligibility crossings differ')
        for target, failure in crossing.items():
            image = target.split('/')[0]
            association = next(r for r in detail['association_diagnostics'][ref]
                               if r['image'] == image
                               and r['one2one_anchor'] == failure['one2one']['anchor'])
            require(association['one2one_evaluation_category'] == 'matched'
                    and association['one2many_evaluation_category'] == 'other_extra',
                    'Averaging-loss pairs were conflated with two independently matched outputs')
    require(summary['grid_audit'] == {
        'all_identical_grids': True, 'entries': 40,
        'same_anchor_different_foreground_owners': 0,
        'same_anchor_foreground_in_both_heads': 1292,
        'selected_anchor_intersection_once_per_image': 39}, 'Native grid correspondence audit differs')
    return {
        'summary_sha256': sha(folder / 'summary.json'), 'cases_sha256': sha(folder / 'cases.json.gz'),
        'inventory_sha256': sha(folder / 'inventory.json'), 'preregistration_sha256': PREREG_SHA,
        'script_sha256': summary['script_sha256'], 'rows': summary['rows'],
        'baseline_image_scores_exactly_replayed': 80, 'candidate_image_scores_computed': 120,
        'reference_free_recipe_replays': 60, 'new_model_forwards': 0, 'new_optimizer_updates': 0,
        'known_corner_metrics_secondary': True, 'reference_conditioned_bounds_are_runtime_rules': False,
        'automatic_promotion': False,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docx', type=Path)
    parser.add_argument('--render-dir', type=Path)
    parser.add_argument('--page-map', type=Path)
    parser.add_argument('--headings', type=Path)
    parser.add_argument('--equation-validation', type=Path)
    parser.add_argument('--source-only', action='store_true',
                        help='Check sources, preserved gates and completed evidence without a final document receipt.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    thesis, evidence = root / 'docs/thesis', root / 'docs/thesis/evidence/report-r93'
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
    batch_return = check_completed_training_batch(root, thesis)
    fusion = check_fusion_evidence(root, thesis)
    preserved = historical_bindings(root, thesis)
    linked_files = report_links(root, thesis)
    if args.source_only:
        print(json.dumps({
            'status': 'passed', 'scope': 'source_historical_gates_completed_batch_return_and_fixed_cached_fusion',
            'abstract_words': words, 'tables': 29, 'headings': len(headings),
            'historical_recipe_rows': 104, 'current_head_rows': 20,
            'returned_r91_model_forwards_recorded': 40, 'r92_one2one_scores_replayed': 160,
            'r92_native_batch_execution': 'completed_return_audited_in_r93',
            'returned_r92_model_forwards_recorded': 4,
            'returned_r92_parameter_gradient_calls_recorded': 32,
            'returned_r92_logit_gradient_calls_recorded': 16,
            'r93_fusion_candidate_image_scores': 120,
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
    require(len(document.tables) == 35 and len(document.element.body.xpath('.//m:oMath')) == 6
            and len(document.inline_shapes) == 1, 'Native Word structure differs')
    normal = document.styles['Normal']
    require(normal.font.name == 'Times New Roman' and normal.font.size.pt == 12
            and abs(normal.paragraph_format.line_spacing - 1.15) < 1e-12,
            'Required body font, size or spacing differs')
    require(all(document.styles[f'Thesis TOC {level}'].font.name == 'Times New Roman'
                and document.styles[f'Thesis TOC {level}'].font.size.pt == 11
                for level in range(1, 6)), 'Contents font or size differs')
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
            and equation['structure']['data_tables'] == 29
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
        source, thesis / 'history/report-r92.md', thesis / 'history/report-validation-r92.json',
        thesis / 'history/bibliography-r92.json', thesis / 'bibliography-fyp-i.json',
        thesis / 'report-source-map.md', thesis / 'requirements.md', thesis / 'README.md',
        thesis / 'experiments.md', Path(__file__), root / 'scripts/build_thesis_docx_r56.py',
        *linked_files, *notebook_files, *prepared_files, *delivered_files,
    ]
    for folder in ('one2one-r92', 'training-batch-r92', 'training-batch-r93',
                   'head-fusion-r93', 'report-r93'):
        delivery_paths.extend(p for p in (thesis / 'evidence' / folder).rglob('*')
                              if p.is_file() and '__pycache__' not in p.parts)
    delivery_paths.extend(thesis.glob('*r93*.md'))
    delivery_paths.extend((root / 'scripts').glob('*r93*.py'))
    if equation_path.resolve().is_relative_to(root):
        delivery_paths.append(equation_path.resolve())
    result = {
        'schema': 'fyp-i-report-validation-r93-fusion-v1', 'status': 'passed',
        'validated_at': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope': 'Preserved R89-R92 scientific and notebook gates, completed PR166 native-batch '
                 'return audit, fixed cached head-fusion panel and final document integrity.',
        'title': title, 'report_source_sha256': sha(source),
        'docx_filename': args.docx.name, 'docx_sha256': sha(args.docx), 'docx_bytes': args.docx.stat().st_size,
        'rendered_pdf_sha256': sha(pdf), 'pages': page_count, 'abstract_words': words,
        'decimal_headings_in_contents': 50, 'heading_page_map': actual, 'first_citation_numbers': first,
        'tables': 29, 'numbered_major_equations': 6, 'figures': 1,
        'all_preceding_table_cells_equations_and_figure_preserved': True,
        'new_table_numbers': [26, 27], 'preceding_appendix_table_renumbering': {'26': 28, '27': 29},
        'preceding_bibliography_entries_preserved': 39, 'new_reference_numbers': [40, 41],
        'all_final_pages_visually_reviewed': True,
        'visual_receipts': [str(p.relative_to(root)) for p in visual],
        'equation_validation_sha256': sha(equation_path),
        'page_map_sha256': sha(args.page_map), 'headings_manifest_sha256': sha(args.headings),
        'previous_validation': 'history/report-validation-r92.json',
        'previous_validation_sha256': sha(thesis / 'history/report-validation-r92.json'),
        'preserved_historical_scientific_files_sha256': preserved,
        'preserved_seed47_and_comparison_evidence_bindings': r89_scientific,
        'detection_priority_evidence_bindings': detection,
        'historical_notebook_preparation_evidence_bindings': notebook,
        'completed_return_evidence_bindings': returned, 'cached_head_and_budget_evidence_bindings': cache,
        'one2one_residual_evidence_bindings': residuals,
        'training_batch_preparation_evidence_bindings': preparation,
        'training_batch_notebook_delivery_evidence_bindings': delivery,
        'completed_training_batch_return_evidence_bindings': batch_return,
        'fixed_head_fusion_evidence_bindings': fusion,
        'report_source_local_links_bound': len(set(linked_files)),
        'report_validation_self_link_checked_without_circular_self_hash': True,
        'delivery_files_sha256': {str(p.relative_to(root)): sha(p) for p in sorted(set(delivery_paths))},
        'validator_model_forwards': 0, 'validator_optimizer_updates': 0,
        'limits': [
            'The PR166 return records four native forwards, 32 parameter-gradient calls and 16 logit-gradient calls with zero optimizer updates. Its stored bytes and numerical summaries were audited without repeating native execution.',
            'Historical R92 preparation and first-cell bootstrap receipts remain distinct from the later completed return.',
            'The three R93 fusion candidates use repeatedly inspected development caches. No independently captured evaluation or new model default is established.',
            'Notebook cell-one execution establishes bootstrap behavior only. It does not execute a model or gradient.',
            'The earlier recorded forty-forward diagnostic remains a separate completed R91 record.',
            'One-to-one cases use repeatedly inspected original-view development predictions and reference-conditioned assignments.',
            'Cached-case validation does not repeat native Torch FP32 assignment, model forwards or a suppression kernel.',
            'All-raw matching bounds and single-row removal cases do not establish achievable recall or a deployable filter.',
            'Direct logit derivatives and fixed-owner targets alone do not establish parameter gradients or training outcomes. The later parameter Gram audit is separately bound.',
            'Historical scientific files and their stated limitations remain preserved.',
        ],
    }
    (thesis / 'report-validation-fyp-i.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'pages', 'abstract_words', 'tables',
                     'numbered_major_equations', 'all_final_pages_visually_reviewed')}))


if __name__ == '__main__':
    main()

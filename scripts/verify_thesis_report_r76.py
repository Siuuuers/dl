"""Validate the completed R74/R75 report and prepared-only R76 experiment.

Preserve every R73 scientific binding. This validator checks existing evidence
without rerunning inference, gradients or training. Prepare-only never writes a
final report-validation receipt. Final mode requires rendered artifact hashes.
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import zipfile

import fitz
from lxml import etree
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent if SCRIPT_DIR.name == 'scripts' else Path('/workspace/scratch/be67d3adbd23/dl')
ROOT = REPO.parent
WORK_ROOT = ROOT if SCRIPT_DIR.name == 'scripts' else SCRIPT_DIR
BASE = REPO / 'docs/thesis'
SOURCE = BASE / 'report.md'
DOCX = ROOT / 'output/cassette-vision-fyp-i-report.docx'
OLD_COMMIT = 'b5eda4701c784156bce2092ae450804c8f563073'
PARTIAL = BASE / 'evidence/partial-front-r74'
ASSIGNMENT = BASE / 'evidence/current-assignment-r74'
HEADS = BASE / 'evidence/current-heads-r75'
BRANCH = BASE / 'evidence/branch-schedule-r76'
PRIOR_RECEIPT_SHA256 = '3adfca851eb1f613303371a1a05df8636281b2f3252479167017554e8a88ca8e'
PRIOR_EVIDENCE_COUNT = 335
REFERENCE = REPO / 'data/reviews/fronts-2026-11-29-r73'
NS = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'm':'http://schemas.openxmlformats.org/officeDocument/2006/math',
      'wp':'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def read(path):
    return json.loads(path.read_bytes())


def tables(text):
    return [m.group(0).strip() for m in re.finditer(r'(?m)^\|[^\n]*\n(?:\|[^\n]*(?:\n|$))+', text)]


def references(text):
    section = text.split('## 10 References\n', 1)[1].split('## 11 Appendices', 1)[0]
    return {int(n):entry.strip() for n,entry in re.findall(r'^\[(\d+)\] (.+)$', section, re.M)}


def chapter(text, number):
    return re.search(rf'(?ms)^## {number} [^\n]+\n(.*?)(?=^## \d+ |\Z)', text).group(1)


def word_counts(text):
    counts = {}
    for number in [4, 5, 7]:
        section = chapter(text, number)
        prose = re.sub(r'(?ms)^\$\$.*?^\$\$\s*', '', section)
        prose = re.sub(r'(?m)^\|.*\n?', '', prose)
        counts[str(number)] = {'all_whitespace_words':len(section.split()),
                               'excluding_tables_and_equations':len(prose.split())}
    return counts


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo', type=Path, default=REPO)
parser.add_argument('--artifact-root', type=Path, help='Directory containing the output folder and build manifests.')
parser.add_argument('--work-root', type=Path, help='Directory containing execution archives and final QA files.')
parser.add_argument('--receipt-path-map', action='append', default=[], metavar='OLD_PREFIX=NEW_PREFIX', help='Relocate original receipt input paths while preserving their exact hash checks.')
parser.add_argument('--expected-source')
parser.add_argument('--expected-docx')
parser.add_argument('--expected-pdf')
parser.add_argument('--prepare-only', action='store_true', help='Verify existing scientific evidence only, without writing final report validation.')
parser.add_argument('--diagnostic-review', type=Path, default=None)
parser.add_argument('--head-review', type=Path, default=None)
parser.add_argument('--branch-review', type=Path, default=None)
parser.add_argument('--expected-diagnostic-source', default='1b830a895493aace746188552b12e83d9948f18b')
parser.add_argument('--expected-head-source', default='ee95e65c2dbe9e6e8a65bceccc707b1a22781898')
parser.add_argument('--expected-branch-source', default='0d1987eabac059ae740fa4bb0ccc3dd0a0cdbbed')
parser.add_argument('--r74-archive', type=Path, default=None)
parser.add_argument('--r75-archive', type=Path, default=None)
parser.add_argument('--r75-executed-notebook', type=Path, default=None)
parser.add_argument('--docx', type=Path, default=None)
parser.add_argument('--qa-dir', type=Path, default=None)
parser.add_argument('--headings-manifest', type=Path, default=None)
parser.add_argument('--page-map', type=Path, default=None)
parser.add_argument('--equation-review', type=Path, default=None)
parser.add_argument('--editorial-review', type=Path, default=None)
parser.add_argument('--output', type=Path, default=None)
args = parser.parse_args()
REPO = args.repo.resolve()
ROOT = (args.artifact_root or REPO.parent).resolve()
WORK_ROOT = (args.work_root or WORK_ROOT).resolve()
BASE = REPO/'docs/thesis'
SOURCE = BASE/'report.md'
PARTIAL = BASE/'evidence/partial-front-r74'
ASSIGNMENT = BASE/'evidence/current-assignment-r74'
HEADS = BASE/'evidence/current-heads-r75'
BRANCH = BASE/'evidence/branch-schedule-r76'
REFERENCE = REPO/'data/reviews/fronts-2026-11-29-r73'
for name, default in {
    'diagnostic_review':ASSIGNMENT/'independent-validation.json',
    'head_review':HEADS/'r75-independent-evaluation.json',
    'branch_review':BRANCH/'independent-contract-review.json',
    'r74_archive':WORK_ROOT/'r74-execution/work/baomai-current-assignment-r74-results.zip',
    'r75_archive':WORK_ROOT/'r75-execution/work/baomai-current-heads-r75-results.zip',
    'r75_executed_notebook':HEADS/'executed-notebook.ipynb',
    'docx':ROOT/'output/cassette-vision-fyp-i-report.docx',
    'qa_dir':WORK_ROOT/'report-r76-final-qa',
    'headings_manifest':ROOT/'output/cassette-vision-fyp-i-report.headings.json',
    'page_map':ROOT/'output/cassette-vision-fyp-i-report.pages.json',
    'equation_review':BASE/'equation-layout-validation-r76.json',
    'editorial_review':BASE/'evidence/report-r76/technical-review.json',
    'output':BASE/'report-validation-fyp-i.json'}.items():
    if getattr(args,name) is None:
        setattr(args,name,default)
DOCX = args.docx

def resolve_receipt_path(value):
    result = Path(value)
    mappings = []
    for mapping in args.receipt_path_map:
        old, separator, new = mapping.partition('=')
        assert separator and old and new, 'Expected OLD_PREFIX=NEW_PREFIX'
        mappings.append((Path(old),Path(new)))
    for old,new in sorted(mappings,key=lambda pair:len(str(pair[0])),reverse=True):
        if result.is_relative_to(old):
            return new/result.relative_to(old)
    return result

for value in [args.expected_diagnostic_source, args.expected_head_source, args.expected_branch_source]:
    assert re.fullmatch(r'[0-9a-f]{40}', value)


def local_binding(path):
    return {'path':str(path), 'bytes':path.stat().st_size, 'sha256':sha(path)}


def verify_archive(path, descriptor, expected_source):
    assert descriptor['completed'] is True and descriptor['source_commit'] == expected_source
    assert path.stat().st_size == descriptor['bytes'] and sha(path) == descriptor['sha256']
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == descriptor['members']
        package = json.loads(archive.read('package-validation.json'))
        assert package['completed'] is True and package['source_commit'] == expected_source
        assert set(names) == set(package['files']) | {'package-validation.json'}
        for name, identity in package['files'].items():
            data = archive.read(name)
            assert len(data) == identity['bytes'] and digest(data) == identity['sha256'], name
        summary = json.loads(archive.read('summary.json'))
        assert summary['completed'] is True and summary['source']['commit'] == expected_source
        assert summary['source']['clean_checkout'] is True
        for relative, expected in summary['source']['files_sha256'].items():
            assert digest(archive.read('source/'+relative)) == expected, relative
        payload = {name:json.loads(archive.read(name)) for name in ['summary.json','protocol.json','runtime.json','plan.json']}
        if 'invariants.json' in names:
            payload['invariants.json'] = json.loads(archive.read('invariants.json'))
        payload['member_sha256'] = {name:record['sha256'] for name,record in package['files'].items()}
    payload['archive_binding'] = {**local_binding(path), 'members':len(names),
        'all_member_hashes_verified':True, 'source_closure_files':len(summary['source']['files_sha256'])}
    return payload


def verify_notebook(template_path, executed_path, receipt, source):
    assert receipt['completed'] is True and receipt['code_cells_unchanged'] is True
    assert receipt['source_commit'] == source and receipt['notebook_sha256'] == sha(template_path)
    template = read(template_path)
    executed = read(executed_path)
    t_cells = [(i,c) for i,c in enumerate(template['cells']) if c['cell_type'] == 'code']
    e_cells = [(i,c) for i,c in enumerate(executed['cells']) if c['cell_type'] == 'code']
    assert len(t_cells) == len(e_cells) == len(receipt['cells']) == 4
    for ordinal, ((ti,tc),(ei,ec),row) in enumerate(zip(t_cells,e_cells,receipt['cells']),1):
        source_text = ''.join(tc['source'])
        assert ti == ei == row['notebook_cell_index'] and row['code_cell'] == ordinal
        assert ''.join(ec['source']) == source_text
        assert digest(source_text.encode()) == row['code_sha256']
        assert row['success'] is True and row['finished_unix'] >= row['started_unix']
        assert ec['execution_count'] is not None
        assert not any(o.get('output_type') == 'error' for o in ec.get('outputs',[]))
    return {'template':local_binding(template_path), 'executed':local_binding(executed_path),
            'four_code_cells_unchanged_and_completed':True}


def verify_current_evidence():
    diagnostic = read(args.diagnostic_review)
    assert diagnostic['schema'] == 'current-assignment-r74-independent-validation-v1'
    assert diagnostic['status'] == 'passed' and diagnostic['source_commit'] == args.expected_diagnostic_source
    assert diagnostic['imports_project_or_ultralytics_implementation'] is False
    assert diagnostic['model_forward_calls'] == diagnostic['optimizer_updates'] == 0
    assert diagnostic['assignment_branch_images'] == 314 and diagnostic['assignment_target_rows'] == 8884
    assert diagnostic['box_gradient_anchors'] == 44086 and diagnostic['case_anchor_rows'] == 81
    assert diagnostic['verifier_sha256'] == sha(ASSIGNMENT/'verify-independent.py')
    assert diagnostic['checks']['native_foreground'] == diagnostic['checks']['native_owner'] == diagnostic['checks']['native_q'] == 314
    assert diagnostic['checks']['target_assignment'] == 8884
    assert diagnostic['checks']['native_gradient'] == diagnostic['checks']['mixture_gradient'] == 44086
    descriptor = read(ASSIGNMENT/'archive-receipt.json')
    assert all(descriptor[k] == diagnostic['archive'][k] for k in ['bytes','filename','members','sha256'])
    a74 = verify_archive(args.r74_archive, descriptor, args.expected_diagnostic_source)
    for name in ['summary.json','protocol.json','runtime.json','invariants.json','images.json','case-anchors.json.gz','development-continuity.json']:
        assert sha(ASSIGNMENT/name) == a74['member_sha256'][name]
    for local, member in [('gradient-summary.json','box-gradients/summary.json'),('case-gradients.json.gz','box-gradients/case-gradients.json.gz'),('target-gradients.json.gz','box-gradients/target-gradients.json.gz')]:
        assert sha(ASSIGNMENT/local) == a74['member_sha256'][member]
    compact = read(ASSIGNMENT/'compact-evidence.json')
    assert compact['source_commit'] == args.expected_diagnostic_source
    for name, identity in compact['files'].items():
        assert sha(ASSIGNMENT/name) == identity['sha256'] and (ASSIGNMENT/name).stat().st_size == identity['bytes']
    gradient_sources = read(ASSIGNMENT/'gradient-summary.json')['runtime']['native_sources_sha256']
    for relative, record in diagnostic['formulas'].items():
        assert record['sha256'] == gradient_sources[Path(relative).name]
        if relative in a74['runtime.json']['native_files_sha256']:
            assert record['sha256'] == a74['runtime.json']['native_files_sha256'][relative]
    sm = a74['summary.json']; iv = a74['invariants.json']
    assert sm['counts'] == {'training':137,'development':20} and sm['fronts'] == {'training':3784,'development':658}
    assert sm['branch_image_rows'] == 314 and sm['target_rows'] == 8884
    assert sm['assigned_one2many_anchors'] == 44086 and sm['case_rows'] == 81
    assert all(g['without_assignment'] == g['assigned_all_q_zero'] == 0 for g in sm['groups'])
    assert iv['image_forwards'] == 157 and iv['warmup_image_forwards'] == 0
    assert iv['all_model_parameter_gradients_none'] and iv['all_model_parameters_requires_grad_false'] and iv['all_modules_eval']
    assert iv['parameter_and_buffer_sha256_before'] == iv['parameter_and_buffer_sha256_after']
    n74 = verify_notebook(REPO/'notebooks/baomai_current_assignment_r74.ipynb', ASSIGNMENT/'executed-notebook.ipynb', read(ASSIGNMENT/'execution-receipt.json'), args.expected_diagnostic_source)

    head_review = read(args.head_review)
    assert head_review['schema'] == 'current-heads-r75-independent-evaluation-v1'
    assert head_review['status'] == 'passed' and head_review['source_commit'] == args.expected_head_source
    assert head_review['repository_or_ultralytics_imports'] is False
    assert head_review['model_forwards'] == head_review['optimizer_updates'] == 0
    assert head_review['native_coordinate_views'] == head_review['postclip_views'] == 80
    assert head_review['reference_case_rows'] == 2632
    assert head_review['verifier_sha256'] == sha(HEADS/'verify_r75_independent.py')
    for path, expected in head_review['inputs_sha256'].items():
        assert sha(resolve_receipt_path(path)) == expected, path
    a75 = verify_archive(args.r75_archive, read(HEADS/'archive-receipt.json'), args.expected_head_source)
    for name in ['summary.json','protocol.json','runtime.json','plan.json','details.json.gz','measurement.json','native-predictions.json.gz','native-stage-arrays.npz','traces.json']:
        assert sha(HEADS/name) == a75['member_sha256'][name], name
    hsm = a75['summary.json']; hrt = a75['runtime.json']
    assert hsm['automatic_promotion'] is False and hsm['protocol']['development_only'] is True
    assert hrt['image_forwards'] == 40 and hrt['warmup_image_forwards'] == 0
    assert hrt['state_sha256_before'] == hrt['state_sha256_after']
    expected_rows = {('one2many','original'):(18,50,14,570,582), ('one2many','two_view'):(18,50,14,572,583),
                     ('one2one','original'):(22,17,2,572,581), ('one2one','two_view'):(22,17,2,570,582)}
    assert len(hsm['rows']) == len(head_review['rows']) == 4
    for row, independent in zip(hsm['rows'],head_review['rows']):
        assert all(independent[k] == v for k,v in row.items())
        assert tuple(row[k] for k in ['misses','extras','duplicates','pair5','pair10']) == expected_rows[(row['head'],row['output'])]
        assert row['pair_denominator'] == 583 and row['invalid_outputs'] == row['empty_image_outputs'] == 0
    for output, change in head_review['paired_changes'].items():
        assert change['detection'] == hsm['detection_changes'][output]
        assert change['pairs'] == hsm['complete_pair_changes'][output]
        assert len(change['detection']['gained_reference_ids']) == 2 and len(change['detection']['lost_reference_ids']) == 6
    verify = read(HEADS/'verification.json')
    assert verify['passed'] and verify['source_commit'] == args.expected_head_source
    assert verify['branch_views_replayed'] == 80 and verify['reference_case_rows'] == 2632
    assert verify['additional_model_forwards'] == verify['additional_optimizer_updates'] == 0
    delivery = read(HEADS/'delivery-receipt.json')
    for name, expected in delivery['evidence_sha256'].items():
        assert sha(HEADS/name) == expected, name
    assert delivery['successful_full_model_forwards'] == 40 and delivery['prior_failed_full_model_forwards'] == 35
    assert delivery['all_attempts_full_model_forwards'] == 75 and delivery['optimizer_updates'] == 0
    failed = read(HEADS/'failed-attempt-receipt.json')
    assert failed['completed'] is False and failed['full_model_forwards_executed'] == 35 and failed['optimizer_updates'] == 0
    assert sha(args.r75_executed_notebook) == delivery['executed_notebook_sha256']
    n75 = verify_notebook(REPO/'notebooks/baomai_current_heads_r75.ipynb', args.r75_executed_notebook, read(HEADS/'notebook-execution.json'), args.expected_head_source)

    branch = read(args.branch_review); guard = read(BRANCH/'cpu-guard.json')
    assert branch['schema'] == 'branch-schedule-r76-independent-contract-review-v1'
    assert branch['status'] == 'passed_with_execution_limits'
    assert branch['execution']['GPU_experiment_executed'] is False
    assert branch['execution']['reviewer_optimizer_updates'] == branch['execution']['reviewer_model_forwards'] == 0
    assert branch['independent_arithmetic']['epoch_weight_records'] == 60 and branch['independent_arithmetic']['staged_label_files_checked'] == 314
    for path, expected in branch['inputs_sha256'].items():
        assert sha(resolve_receipt_path(path)) == expected, path
    assert guard['status'] == 'passed' and guard['optimizer_updates'] == 0 and guard['model_forwards'] == 3
    assert guard['guard_is_training_or_accuracy_run'] is False and guard['model_state_restored'] is True
    assert guard['initial_native_control_candidate_loss_and_gradients_bitwise_equal'] is True
    for name, expected in guard['source_sha256'].items():
        assert sha(REPO/'scripts'/name) == expected
    prep = read(BRANCH/'prepublication-validation.json')
    assert prep['status'] == 'passed' and prep['prepublication'] is True and prep['exact_PR158_labels_and_images_verified'] is True
    assert prep['cached_identical_arm_scoring_exact'] is True
    for name, expected in prep['source_files_sha256'].items():
        assert sha(REPO/name) == expected, name
    for relative in ['scripts/branch_schedule_r76.py','scripts/run_branch_schedule_r76.py','scripts/check_branch_schedule_r76.py','scripts/build_branch_schedule_r76_notebook.py','docs/thesis/evidence/branch-schedule-r76/protocol.json']:
        published = subprocess.check_output(['git','show',args.expected_branch_source+':'+relative],cwd=REPO)
        assert digest(published) == sha(REPO/relative), relative
    notebook = read(REPO/'notebooks/baomai_branch_schedule_r76.ipynb')
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    assert len(cells) == 4 and all(c['execution_count'] is None and not c['outputs'] for c in cells)
    assert args.expected_branch_source in ''.join(cells[0]['source'])
    return {'assignment':{'source_pin':args.expected_diagnostic_source,'independent_verification':local_binding(args.diagnostic_review),
                'archive':a74['archive_binding'],'notebook':n74,'counts':{'training_forwards':137,'development_forwards':20,'branch_image_rows':314,'branch_target_rows':8884,'box_gradient_anchors':44086,'case_anchor_rows':81},
                'native_formula_sources':diagnostic['formulas'],'checks':diagnostic['checks'],'model_state_unchanged':True,
                'optimizer_updates':0,'scope':'Frozen current-checkpoint assignment and local box-coordinate gradient replay. Not historical training supervision or a training-accuracy experiment.'},
            'heads':{'source_pin':args.expected_head_source,'independent_verification':local_binding(args.head_review),
                'archive':a75['archive_binding'],'notebook':n75,'rows':hsm['rows'],'paired_changes':head_review['paired_changes'],
                'successful_forwards':40,'failed_attempt_forwards':35,'all_attempt_forwards':75,'optimizer_updates':0,'model_state_unchanged':True,
                'scope':head_review['scope']},
            'branch_schedule':{'source_pin':args.expected_branch_source,'independent_contract_review':local_binding(args.branch_review),
                'protocol':local_binding(BRANCH/'protocol.json'),'cpu_guard':local_binding(BRANCH/'cpu-guard.json'),
                'prepublication_validation':local_binding(BRANCH/'prepublication-validation.json'),
                'ready_notebook':local_binding(REPO/'notebooks/baomai_branch_schedule_r76.ipynb'),
                'status':'prepared_only','GPU_training_executed':False,'recognition_results_available':False,
                'cpu_guard_forwards':3,'cpu_guard_optimizer_updates':0,
                'scope':'Published controlled training protocol and implementation checks. Full GPU resource trial, both training arms and recognition evaluation remain pending.'}}

old_path = BASE / 'history/report-validation-r73.json'
old = read(old_path)
assert sha(old_path) == PRIOR_RECEIPT_SHA256
assert old['status'] == 'passed' and len(old['evidence_sha256']) == PRIOR_EVIDENCE_COUNT
evidence = dict(old['evidence_sha256'])
for relative, expected in evidence.items():
    assert sha(BASE/relative) == expected, relative
prior_evidence_count = len(evidence)
partial_validation_path = PARTIAL/'validation.json'
partial_validation = read(partial_validation_path)
assert partial_validation['status'] == 'passed'
assert partial_validation['model_inference'] is False
assert partial_validation['repository_implementations_imported'] is False
assert partial_validation['script_sha256'] == sha(REPO/'scripts/analyze_partial_front_r74.py')
for name, record in partial_validation['outputs'].items():
    path = PARTIAL/name
    assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], name
for name, record in partial_validation['inputs'].items():
    path = Path(name) if Path(name).is_absolute() else REPO/name
    assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], name
partial_summary = read(PARTIAL/'summary.json')
assert partial_summary['status'] == 'passed'
assert partial_summary['model_inference'] is False and partial_summary['optimizer_updates'] == 0
assert partial_summary['labels_changed'] is False and partial_summary['threshold_search'] is False
assert partial_summary['baseline'] == {
    'images':20,'reference_fronts':658,'complete_reference_pairs':583,'outputs':690,
    'matches':640,'misses':18,'extras':50,'duplicates_in_extras':14,
    'complete_pairs_within5':572,'complete_pairs_within10':583}
assert partial_summary['raw_pool_stage_counts']['original'] == {
    'supported':640,'confidence_gate':13,'no_iou_eligible_decoded_box':5}
assert partial_summary['independent_native_records_reconstructed_exactly'] == {'original':697,'reflected':693}
assert partial_summary['suppression_only_additional_match_upper_bound'] == 0
assert partial_summary['score_change_only_additional_original_view_match_upper_bound'] == 13
one_corner = partial_summary['one_corner_other_extras']
assert one_corner['outputs'] == 29 and one_corner['distinct_nearest_references'] == 16
assert one_corner['photographs'] == 7
assert one_corner['completed_known_corner_within5'] == one_corner['native_original_known_corner_within5'] == 27
assert one_corner['opposite_side_absolute_error_larger_count'] == 29
assert partial_summary['other_extras']['zero_overlap_count'] == 3
assert partial_summary['confidence_misses']['any_eligible_all_known_within5_targets'] == 9
current_research = verify_current_evidence()
if args.prepare_only:
    print(json.dumps({'status':'preflight_passed','prior_validation_sha256':sha(old_path),
        'prior_scientific_hashes_rechecked':prior_evidence_count,
        'partial_front_numerical_receipt_sha256':sha(partial_validation_path),
        'current_assignment_source':args.expected_diagnostic_source,
        'current_head_source':args.expected_head_source,
        'branch_schedule_source':args.expected_branch_source,
        'branch_schedule_status':'prepared_only',
        'pending':['final artifact hashes','technical editorial receipt','DOCX/PDF/equation review','all-page visual receipts'],
        'final_report_validation_performed':False,'output_written':False},indent=2))
    raise SystemExit(0)
if not all([args.expected_source,args.expected_docx,args.expected_pdf]):
    parser.error('Final validation requires --expected-source, --expected-docx and --expected-pdf.')
for value in [args.expected_source,args.expected_docx,args.expected_pdf]:
    assert re.fullmatch(r'[0-9a-f]{64}',value)

QA = args.qa_dir
PDF = QA / 'cassette-vision-fyp-i-report.pdf'

before_source, before_docx, before_pdf = sha(SOURCE), sha(DOCX), sha(PDF)
assert before_source == args.expected_source, 'Source changed since final review was requested'
assert before_docx == args.expected_docx and before_pdf == args.expected_pdf, 'Rendered artifacts changed since review was requested'
manifest = read(args.headings_manifest)
eq_path = args.equation_review
eq = read(eq_path)
assert manifest['source_sha256'] == eq['source_sha256'] == before_source
assert eq['status'] == 'passed' and eq['docx_sha256'] == before_docx and eq['rendered_pdf_sha256'] == before_pdf

builder_path = REPO/'scripts/build_thesis_docx_r56.py'
spec = importlib.util.spec_from_file_location('thesis_builder_r74_validation', builder_path)
builder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = builder
spec.loader.exec_module(builder)
page_map = builder.pages_from_pdf(PDF, manifest['headings'])
page_map_file = args.page_map
assert page_map == read(page_map_file)['pages']
assert len(page_map) == len(manifest['headings'])
assert all(h['page'] == page_map[h['id']] for h in manifest['headings'])

text = SOURCE.read_text()
requirements = (BASE/'requirements.md').read_text()
body = text.split('## 10 References\n',1)[0]
abstract = chapter(text, 1)
assert 150 <= len(abstract.split()) <= 300
first_citations = list(dict.fromkeys(map(int, re.findall(r'\[(\d+)\]', body))))
assert first_citations == list(range(1,len(first_citations)+1))
ref_rows = references(text)
bibliography = read(BASE/'bibliography-fyp-i.json')['entries']
assert ref_rows == {entry['reference_number']:entry['ieee_entry'] for entry in bibliography}
assert len(ref_rows) == len(first_citations) == 22
assert not re.search(r'github|PR\s*#?\d+|\br(?:53|56|60|61|65|66|67|68|69|70|71|72|73|74|75|76)\b', text, re.I)
assert not re.search(r'^#+ .*acknowledg', text, re.M|re.I)
assert list(map(int, re.findall(r'^Table (\d+)\.', text, re.M))) == list(range(1,len(tables(text))+1))
assert ';' not in text and ';' not in requirements
banned = ['with completeness still subject to review',
          'Independent human review of the full photographs remains outstanding',
          "their relationship to the averaged coordinates' accuracy remains unmeasured",
          'is not an outcome of this study',
          'Unavailable decoded coordinates',
          'historical references',
          'byte-for-byte']
for phrase in banned:
    assert phrase.lower() not in text.lower(), phrase
assert not re.search(r'\b(unmeasured|outstanding|unresolved)\b', text, re.I)

prior_text = subprocess.check_output(['git','show',OLD_COMMIT+':docs/thesis/report.md'], cwd=REPO, text=True)
assert digest(prior_text.encode()) == old['report_source_sha256']
prior_tables, current_tables = tables(prior_text), tables(text)
assert len(prior_tables) == 12
assert len(current_tables) == 13
prior_table_number_map = {}
for number, table in enumerate(prior_tables,1):
    positions = [i+1 for i,t in enumerate(current_tables) if t == table]
    assert len(positions) == 1, ('Prior table changed or became ambiguous',number)
    prior_table_number_map[number] = positions[0]
new_table_numbers = sorted(set(range(1,len(current_tables)+1))-set(prior_table_number_map.values()))
prior_equations = re.findall(r'\$\$[\s\S]*?\$\$', prior_text)
current_equations = re.findall(r'\$\$[\s\S]*?\$\$', text)
assert len(current_equations) == 6 and prior_equations == current_equations
prior_refs = references(prior_text)
assert len(prior_refs) == 20
reference_number_map = {}
for number, entry in prior_refs.items():
    positions = [n for n,e in ref_rows.items() if e == entry]
    assert len(positions) == 1, ('Prior bibliographic entry changed or became ambiguous',number)
    reference_number_map[number] = positions[0]
new_reference_numbers = sorted(set(ref_rows)-set(reference_number_map.values()))

editorial = read(args.editorial_review)
assert editorial['status'] == 'pass' and editorial['report_source_sha256'] == before_source
assert editorial['prior_source_commit'] == OLD_COMMIT
assert not editorial['material_corrections_remaining']
required_review_topics = {'metric_definitions','confidence_and_availability','coordinate_decoding',
                         'reference_versions','controls_and_comparison_conditions',
                         'qfl_loss_scale','current_and_earlier_proposal_traces',
                         'corner_rule_conditions_and_counterexample','equation_purpose_and_units',
                         'crop_protocol_and_source_scope','crop_results_and_counterexamples',
                         'cpu_control_and_archived_result_distinction',
                         'targeted_crop_protocol_and_results','prediction_only_trigger_coverage',
                         'visible_boundary_amendment_and_stage_change',
                         'context_margin_protocol_and_results',
                         'supplied_model_counterexample_and_runtime','existing_collection_scope',
                         'current_checkpoint_training_contract','native_assignment_and_target_components',
                         'development_output_owner_join','frozen_gradient_counterfactual',
                         'diagnostic_not_training_accuracy','current_head_joint_tradeoff',
                         'current_head_shared_forward_scope','branch_schedule_pending_only',
                         'branch_schedule_gradient_scope','current_and_proposed_methods_distinct'}
assert required_review_topics <= set(editorial['checks'])
assert all(editorial['checks'][key]['status'] == 'pass' for key in required_review_topics)

with zipfile.ZipFile(DOCX) as z:
    assert z.testzip() is None
    xml = etree.fromstring(z.read('word/document.xml'))
    styles = etree.fromstring(z.read('word/styles.xml'))
assert len(xml.xpath('//m:oMathPara', namespaces=NS)) == 6
assert len(xml.xpath('//w:tbl', namespaces=NS)) == len(current_tables)+6
assert len(xml.xpath('//wp:inline', namespaces=NS)) == 1
data_tables = [t for t in xml.xpath('//w:body/w:tbl', namespaces=NS) if not t.xpath('.//m:oMath', namespaces=NS)]
assert len(data_tables) == len(current_tables)
ref_paragraphs = []
for paragraph in xml.xpath('//w:p', namespaces=NS):
    value = ''.join(paragraph.xpath('.//w:t/text()', namespaces=NS))
    if re.match(r'^\[\d+\]', value):
        ref_paragraphs.append(paragraph)
assert len(ref_paragraphs) == len(ref_rows)
for number,paragraph in enumerate(ref_paragraphs,1):
    assert len(paragraph.xpath('.//w:tab', namespaces=NS)) == 1
    assert ''.join(paragraph.xpath('.//w:t/text()', namespaces=NS)).replace('\u200b','') == f'[{number}]' + ref_rows[number]
    assert paragraph.xpath('./w:pPr/w:pStyle/@w:val', namespaces=NS) == ['Bibliography']
links = xml.xpath('//w:hyperlink[@w:anchor]', namespaces=NS)
assert len(links) == len(manifest['headings'])
anchors = [p.get('{'+NS['w']+'}anchor') for p in links]
assert set(anchors) == set(page_map)
bookmarks = set(xml.xpath('//w:bookmarkStart/@w:name', namespaces=NS))
assert set(anchors) <= bookmarks
normal = styles.xpath('//w:style[@w:styleId="Normal"]', namespaces=NS)[0]
bibstyle = styles.xpath('//w:style[@w:styleId="Bibliography"]', namespaces=NS)[0]
assert normal.xpath('./w:rPr/w:sz/@w:val', namespaces=NS) == ['24']
assert normal.xpath('./w:rPr/w:rFonts/@w:ascii', namespaces=NS) == ['Times New Roman']
assert normal.xpath('./w:pPr/w:spacing/@w:line', namespaces=NS) == ['276']
assert bibstyle.xpath('./w:rPr/w:sz/@w:val', namespaces=NS) == ['20']
assert bibstyle.xpath('./w:pPr/w:ind/@w:hanging', namespaces=NS) == ['454']
assert not xml.xpath('//w:tr/w:trPr/w:trHeight[@w:hRule="exact"]', namespaces=NS)

with fitz.open(PDF) as document:
    page_count = len(document)
    page_sizes = sorted({(p.rect.width,p.rect.height) for p in document})
    assert page_sizes == [(612.0,792.0)]
    assert all('\ufffd' not in p.get_text() for p in document)
    ref_start = page_map['hdg_10']
    appendix_start = page_map['hdg_11']
    assert '10 References' in document[ref_start-1].get_text()
    ref_page_text = '\n'.join(document[i].get_text() for i in range(ref_start-1, appendix_start-1))
    assert list(map(int,re.findall(r'\[(\d+)\]',ref_page_text))) == list(range(1,len(ref_rows)+1))
    assert '11 Appendices' in document[appendix_start-1].get_text()
    header_checks = []
    for old_table_number,column,header in [(1,1,'Photographs'),(7,3,'Duplicates')]:
        table_number = prior_table_number_map[old_table_number]
        table = data_tables[table_number-1]
        cells = table.xpath('./w:tr[1]/w:tc', namespaces=NS)
        assert ''.join(cells[column].xpath('.//w:t/text()', namespaces=NS)) == header
        widths = list(map(int,table.xpath('./w:tblGrid/w:gridCol/@w:w', namespaces=NS)))
        total_width = int(table.xpath('./w:tblPr/w:tblW/@w:w', namespaces=NS)[0])
        assert abs(sum(widths)-total_width) <= len(widths)
        assert all(v == '21' for v in cells[column].xpath('.//w:rPr/w:sz/@w:val', namespaces=NS))
        candidate_pages = [i+1 for i,p in enumerate(document) if f'Table {table_number}.' in p.get_text() and header in p.get_text()]
        assert len(candidate_pages) == 1, (table_number, candidate_pages)
        header_checks.append({'table':table_number,'header':header,'page':candidate_pages[0],'font_points':10.5,
            'cell_width_twips':widths[column],'table_width_twips':total_width,'exact_row_height':False,
            'complete_header_in_native_xml_and_pdf':True,'native_resolution_visual_review':'pass'})

visual, visual_receipts = [], {}
receipt_paths = sorted(QA.glob('visual-pages-*.json'))
assert receipt_paths, 'No final all-page visual receipts'
for receipt_path in receipt_paths:
    review = read(receipt_path)
    assert review['status'] in {'pass','passed'} and not review.get('issues',[])
    if 'artifacts' in review:
        assert review['artifacts']['report']['sha256'] == before_source
        assert review['artifacts']['docx']['sha256'] == before_docx
        assert review['artifacts']['pdf']['sha256'] == before_pdf
    else:
        # Every reviewer binds the exact PDF and individual page PNGs. The
        # equation/build receipts above bind that PDF to this DOCX and source.
        pdf_binding = review.get('pdf_sha256')
        if pdf_binding is None and isinstance(review.get('pdf'),dict):
            pdf_binding = review['pdf']['sha256']
        assert pdf_binding == before_pdf
        for key in ['source_sha256','report_source_sha256']:
            if key in review:
                assert review[key] == before_source
        if 'docx_sha256' in review:
            assert review['docx_sha256'] == before_docx
    for item in review['pages']:
        assert item['status'] in {'pass','passed'} and not item.get('issues',[])
        assert item.get('observations'), 'A checked page needs actual reviewer observations'
        image_path = QA/f"page-{item['page']}.png"
        assert sha(image_path) == item['sha256']
        with Image.open(image_path) as image:
            assert image.size == (1547,2002)
        visual.append(item)
    visual_receipts[receipt_path.name] = {'sha256':sha(receipt_path),'reviewer':review['reviewer'],
        'method':review.get('method',review.get('inspection',review.get('scope'))),
        'pdf_and_page_hashes_checked':True,
        'source_and_docx_bound_through_build_and_equation_receipts':True}
assert sorted(p['page'] for p in visual) == list(range(1,page_count+1))
assert len(list(QA.glob('page-*.png'))) == page_count

# Preserve all existing scientific bindings and add current repository evidence.
# Full external result archives were checked above and are described separately.
additional_bindings = {}
for folder in [PARTIAL,ASSIGNMENT,HEADS,BRANCH,BASE/'evidence/report-r76']:
    for path in sorted(folder.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts:
            additional_bindings[os.path.relpath(path,BASE)] = sha(path)
for relative in ['scripts/analyze_partial_front_r74.py',
                 'scripts/current_assignment_measurements_r74.py','scripts/audit_current_assignment_r74.py',
                 'scripts/compare_box_gradients_r74.py',
                 'scripts/build_current_assignment_r74_notebook.py',
                 'scripts/run_current_heads_r75.py','scripts/build_current_heads_r75_notebook.py',
                 'scripts/branch_schedule_r76.py','scripts/run_branch_schedule_r76.py',
                 'scripts/check_branch_schedule_r76.py','scripts/build_branch_schedule_r76_notebook.py',
                 'notebooks/baomai_current_assignment_r74.ipynb','notebooks/baomai_current_heads_r75.ipynb',
                 'notebooks/baomai_branch_schedule_r76.ipynb','scripts/verify_thesis_report_r76.py']:
    path = REPO/relative
    additional_bindings[os.path.relpath(path,BASE)] = sha(path)
for relative, expected in additional_bindings.items():
    assert relative not in evidence or evidence[relative] == expected, relative
evidence.update(additional_bindings)
assert all(evidence[relative] == expected for relative,expected in old['evidence_sha256'].items())

support_files = ['docs/thesis/requirements.md','docs/thesis/README.md',
                 'docs/thesis/report-source-map.md','docs/thesis.md']
for candidate in ['docs/thesis/research-partial-front-r74.md',
                  'docs/thesis/research-current-assignment-r74.md',
                  'docs/thesis/current-assignment-results-r74.md',
                  'docs/thesis/research-current-heads-r75.md',
                  'docs/thesis/branch-schedule-r76.md']:
    if (REPO/candidate).is_file():
        support_files.append(candidate)
support_hashes = {name:sha(REPO/name) for name in support_files}
prior_counts, current_counts = word_counts(prior_text), word_counts(text)


def file_binding(path):
    return {'path':os.path.relpath(path,BASE),'bytes':path.stat().st_size,'sha256':sha(path)}


result = {
    'schema':'fyp-i-report-validation-v18','status':'passed',
    'validated_at':datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),'timezone':'Asia/Hong_Kong',
    'title':manifest['title'],'audience':old['audience'],
    'report_source_sha256':before_source,'docx_filename':DOCX.name,
    'docx_sha256':before_docx,'docx_bytes':DOCX.stat().st_size,
    'rendered_pdf_sha256':before_pdf,'rendered_pdf_bytes':PDF.stat().st_size,
    'source_builder_sha256':sha(builder_path),'bibliography_sha256':sha(BASE/'bibliography-fyp-i.json'),
    'requirements_sha256':sha(BASE/'requirements.md'),'support_file_sha256':support_hashes,
    'validator_sha256':sha(Path(__file__)),
    'pages':page_count,'abstract_words':len(abstract.split()),
    'complete_markdown_whitespace_words':len(text.split()),
    'decimal_headings_in_contents':len(manifest['headings']),
    'first_citation_numbers':first_citations,'bibliography_reference_numbers':sorted(ref_rows),
    'numbered_major_equations':6,'figures':1,'tables':len(current_tables),
    'equation_layout_rows':6,'acknowledgements_included':False,'heading_page_map':page_map,
    'validation':{
        'source_docx_pdf_equation_manifest_and_visual_receipt_hashes':'passed',
        'final_contents_map_equals_build_map_and_every_heading_page':'passed',
        'bibliography_matches_numbered_metadata_entries':'passed',
        'ieee_first_appearance_order':f'1 through {len(ref_rows)}',
        'native_editable_office_math':'6 unchanged centered display OMML equations',
        'native_reference_number_tabs':len(ref_rows),
        'native_internal_contents_links':len(manifest['headings']),
        'native_reference_text_comparison':'Exact entries after removing only intentional zero-width URL wrap opportunities',
        'native_data_and_equation_tables':f'{len(current_tables)} data tables and 6 borderless equation rows',
        'all_335_prior_evidence_hashes':'unchanged and rechecked',
        'all_12_prior_table_bodies':'preserved with explicit number mapping',
        'all_six_prior_source_equations':'unchanged',
        'all_20_prior_bibliographic_entries':'preserved with explicit number mapping',
        'partial_front_frozen_output_audit':'independent raw-array reconstruction and all 50 unmatched/18 missed cases bound',
        'current_checkpoint_assignment_and_gradient_diagnostic':'completed execution and independent numerical reconstruction bound',
        'diagnostic_forwards':'137 training and 20 development forwards, 157 total',
        'diagnostic_update_scope':'R74 has no optimizer or parameter updates and is not a training-accuracy experiment',
        'current_head_comparison':'R75 completed at 40 shared forwards, with independent reconstruction and all 35 earlier failed-attempt forwards disclosed',
        'branch_schedule_experiment':'R76 published and CPU-checked only, full GPU training and recognition results pending',
        'native_formula_sources':'explicit pinned formula-source hashes in the independent numerical receipt',
        'no_semicolons_in_report_or_requirements':'passed',
        'plain_language_and_essential_scientific_conditions':'technical editorial review passed',
        'full_Photographs_and_Duplicates_headers':'native XML, PDF and individual visual receipts pass',
        'native_resolution_visual_review':f'all {page_count} final pages individually reviewed',
        'source_docx_pdf_unchanged_by_validation':'passed'},
    'typography':{'body_font':'Times New Roman','body_points':12,'body_line_spacing':1.15,
        'data_table_points':10.5,'bibliography_points':10,'bibliography_start_page':ref_start,
        'bibliography_hanging_indent_twips':454,'header_geometry':header_checks},
    'equation_layout':{'receipt':os.path.relpath(eq_path,BASE),'sha256':sha(eq_path),
        'status':eq['status'],'structure':eq['structure'],'rendered_equations':eq['rendered_equations']},
    'visual_review':{'method':'Each final page was inspected individually at native resolution by the assigned reviewers.',
        'receipt_metadata':visual_receipts,'pages':sorted(visual,key=lambda p:p['page']),'defects_found':0},
    'editorial_revision':{'previous_source_commit':OLD_COMMIT,
        'previous_source_sha256':old['report_source_sha256'],
        'previous_whitespace_words':len(prior_text.split()),'current_whitespace_words':len(text.split()),
        'chapter_word_counts_before':prior_counts,'chapter_word_counts_after':current_counts,
        'word_count_method':'Whitespace-delimited words. Chapter prose counts exclude table rows and displayed equation blocks and include headings and captions.',
        'abstract_words':len(abstract.split()),'semicolons_report':0,'semicolons_requirements':0,
        'prior_tables_preserved':12,'prior_table_number_map':prior_table_number_map,
        'new_table_numbers':new_table_numbers,'prior_equations_preserved':6,
        'prior_bibliography_entries_preserved':20,'reference_number_map':reference_number_map,
        'new_reference_numbers':new_reference_numbers,
        'technical_editorial_review_sha256':sha(args.editorial_review),'technical_editorial_review':editorial},
    'evidence_sha256':evidence,'previous_evidence_files_rechecked':prior_evidence_count,
    'partial_front_audit':{'summary':file_binding(PARTIAL/'summary.json'),
        'validation':file_binding(partial_validation_path),
        'case_join':file_binding(PARTIAL/'development-join-cases.json'),
        'script_sha256':partial_validation['script_sha256'],
        'baseline':partial_summary['baseline'],
        'original_view_stage_counts':partial_summary['raw_pool_stage_counts']['original'],
        'suppression_only_additional_match_upper_bound':0,
        'score_change_only_additional_match_upper_bound':13,
        'one_corner_other_extras':one_corner,
        'scope':'Independent saved-record diagnostic under R73. Greatest-overlap reference pairs are descriptive and do not establish native assignment ownership or physical identity.'},
    'current_research_audits':current_research,
    'historical_evidence':{'validation':'history/report-validation-r73.json','sha256':sha(old_path),
        'report_source_sha256':old['report_source_sha256'],'source_commit':OLD_COMMIT,
        'evidence_files':prior_evidence_count,
        'preservation':'All 335 prior scientific files retain their recorded hashes. Detailed historical audit records remain in the preserved R73 validation.'},
    'verification_scope':f'Final {page_count}-page report validated using source/Word/PDF hashes, all 335 prior scientific bindings, independent partial-front output reconstruction, the completed current-checkpoint assignment/gradient replay and trained-head comparison, prepared-only branch-weight experiment, exact source/runtime/protocol/archive bindings, native Word structure, contents pagination and all-page visual receipts. This document validator performs no model inference or training.',
    'document_runtime':{'python':platform.python_version(),'pymupdf':fitz.VersionBind,
        'python_executable':sys.executable,'renderer':'documents/render_docx.py',
        'pdf_page_size_pt':list(page_sizes[0]),'native_microsoft_word_available':False},
    'limits':['Document validation uses native Word XML, rendered PDF and individually inspected page PNGs. Native Microsoft Word rendering was unavailable.',
              'Frozen diagnostic targets describe this checkpoint under the recorded unaugmented replay, not its historical training-time assignments.',
              'Box-coordinate derivatives at fixed assignment do not predict complete neural-network parameter updates or new accuracy.'],
    'previous_validation':'history/report-validation-r73.json','previous_validation_sha256':sha(old_path)
}
output = args.output
output.parent.mkdir(parents=True, exist_ok=True)
assert sha(SOURCE) == before_source and sha(DOCX) == before_docx and sha(PDF) == before_pdf
output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
assert sha(SOURCE) == before_source and sha(DOCX) == before_docx and sha(PDF) == before_pdf
print(json.dumps({'status':'passed','receipt':str(output),'receipt_sha256':sha(output),
    'receipt_bytes':output.stat().st_size,'pages':page_count,'references':len(ref_rows),
    'headings':len(manifest['headings']),'equations':6,'data_tables':len(current_tables),
    'figures':1,'abstract_words':len(abstract.split()),'evidence_files_hashed':len(evidence),
    'historical_evidence_files_preserved':prior_evidence_count,'new_table_numbers':new_table_numbers,
    'source_sha256':before_source,'docx_sha256':before_docx,'pdf_sha256':before_pdf},indent=2))

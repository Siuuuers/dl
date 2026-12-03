#!/usr/bin/env python3
"""Carry unchanged R114 missed-reference stages into R116 by exact identity.

No dense arithmetic or model code is executed. The unchanged target row bytes,
all saved predictions/anchors/suppression records, final matching decisions,
and the independently reviewed old stage ledger must agree before reuse.
Only missed targets are carried. Changed detected-reference diagnostics are
not claimed current under R116.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

STAGES_SHA = '8a48f7b77825dede9a755ef21228739328ba7f95f8c24107674e0ef6381aa4d4'
DENSE_SHA = '4a29fb16fabdf33aac58dcd81368863da7055b6f42a81158407fed5b7517daeb'
DETAILS_SHA = '98534eff3b5939019ac4731b045321ea68f8b4eae4f9bfff650076917ac84f0a'
ANALYZER_SHA = '047c552ca402001defaaaa62ff9ba1f4251bb6b4f1cebe6e618d730900cda94a'
BASE_REFERENCE_SHA = '1a1d4860d74a32317a5ad0dc3c849ea3a0bacac807059cd3640ce49960a236c9'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes())

def need(value, text):
    if not value:
        raise ValueError(text)

def suppression_equal(first, second):
    if isinstance(first, dict):
        need(isinstance(second, dict) and set(first) == set(second), 'Suppression audit keys differ')
        return max([suppression_equal(first[k], second[k]) for k in first]+[0.])
    if isinstance(first, list):
        need(isinstance(second, list) and len(first) == len(second), 'Suppression audit list differs')
        return max([suppression_equal(a,b) for a,b in zip(first,second)]+[0.])
    if isinstance(first, float):
        need(isinstance(second, float) and math.isclose(first,second,rel_tol=1e-12,abs_tol=1e-12), 'Suppression scalar differs')
        return abs(first-second)
    need(first == second, 'Suppression identity or decision differs')
    return 0.


def parse_box(line):
    values = list(map(float, line.split()))
    _, x, y, w, h = values[:5]
    return [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--return-dir', type=Path, required=True)
    p.add_argument('--replay', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    need(not a.output.exists(), 'Preserve existing carry-forward receipt')
    previous = a.repo/'docs/thesis/evidence/training-label-return-r114'
    need(sha(previous/'all-reference-stages.json.gz') == STAGES_SHA, 'Original stage ledger differs')
    need(sha(a.return_dir/'evaluation/native-stage-arrays.npz') == DENSE_SHA, 'Dense prediction bytes differ')
    need(sha(a.return_dir/'evaluation/details.json.gz') == DETAILS_SHA, 'Original output details differ')
    need(sha(a.repo/'scripts/analyze_training_label_return_r114.py') == ANALYZER_SHA, 'Stage algorithm source differs')
    old_review = read(previous/'evaluation-review/root-diagnostics-review.json')
    need(old_review['passed'] and old_review['all_reference_stage_rows_verified'] == 1332 and
         old_review['output_hashes']['all-reference-stages.json.gz'] == STAGES_SHA and
         old_review['analysis_script_sha256'] == ANALYZER_SHA, 'Original independent stage review not established')
    receipt = read(a.replay/'receipt.json')
    need(receipt['passed'] and receipt['amended_manifest_sha256'] == a.manifest_sha256,
         'New replay receipt is not bound to this manifest')
    for name, expected in receipt['artifacts'].items():
        need(sha(a.replay/name) == expected, 'New replay artifact differs: '+name)
    need(sha(a.manifest) == a.manifest_sha256, 'Amended manifest bytes differ')
    old_manifest_path = a.return_dir/'references/r111/manifest.json'
    need(sha(old_manifest_path) == BASE_REFERENCE_SHA, 'Old reference manifest differs')
    old_manifest, new_manifest = read(old_manifest_path), read(a.manifest)
    old, new = read(a.return_dir/'evaluation/details.json.gz'), read(a.replay/'amended-details.json.gz')
    for name in ('native_predictions', 'native_anchor_ids', 'predictions', 'final_anchor_ids'):
        need(old[name] == new[name], 'Prediction or suppression identity differs: '+name)
    suppression_delta = suppression_equal(old['suppression'], new['suppression'])
    stages = read(previous/'all-reference-stages.json.gz')
    carried, verification = {}, {}
    for role in ('reference', 'candidate'):
        old_cases = {r['reference_id']:r for r in old['references']['r111'][role]['one2one']['cases']}
        new_cases = {r['reference_id']:r for r in new['references']['r116'][role]['one2one']['cases']}
        old_ids = sorted(k for k,v in old_cases.items() if not v['detected'])
        new_ids = sorted(k for k,v in new_cases.items() if not v['detected'])
        need(old_ids == new_ids, 'Missed reference membership changed: '+role)
        ledger = {r['reference_id']:r for r in stages[role]}
        carried[role], verification[role] = [], []
        for identity in old_ids:
            first, second = old_cases[identity], new_cases[identity]
            need(first == second, 'Missed reference case changed: '+identity)
            image, index = first['image'], first['reference_index']
            old_path = old_manifest_path.parent/old_manifest['files'][image]['path']
            new_path = a.manifest.parent/new_manifest['files'][image]['path']
            need(sha(old_path) == old_manifest['files'][image]['sha256'] and
                 sha(new_path) == new_manifest['files'][image]['sha256'], 'Reference label file differs')
            old_row = old_path.read_bytes().splitlines(keepends=True)[index]
            new_row = new_path.read_bytes().splitlines(keepends=True)[index]
            need(old_row == new_row, 'Missed target row bytes changed: '+identity)
            need(ledger[identity]['reference_box'] == parse_box(old_row), 'Old stage target box differs')
            need(not ledger[identity]['detected'] and ledger[identity]['earliest_failure'] != 'matched',
                 'Original ledger does not identify this miss')
            carried[role].append(ledger[identity])
            verification[role].append({'reference_id':identity,
                'unchanged_row_sha256':hashlib.sha256(old_row).hexdigest(),
                'reference_row_exact':True, 'final_case_exact':True,
                'earliest_failure':ledger[identity]['earliest_failure']})
    result = {'schema':'r116-unchanged-missed-stage-carryforward-v1','passed':True,
        'amended_manifest_sha256':a.manifest_sha256,'replay_receipt_sha256':sha(a.replay/'receipt.json'),
        'source_stage_ledger_sha256':STAGES_SHA,'source_dense_arrays_sha256':DENSE_SHA,
        'original_independent_review_sha256':sha(previous/'evaluation-review/root-diagnostics-review.json'),
        'source_stage_algorithm_sha256':ANALYZER_SHA,'carryforward_script_sha256':sha(Path(__file__)),
        'whole_prediction_and_suppression_membership_identity_verified':True,
        'prediction_coordinates_scores_anchor_ids_exact':True,
        'suppression_iou_relative_and_absolute_tolerance':1e-12,
        'suppression_iou_maximum_absolute_difference':suppression_delta,
        'missed_reference_counts':{role:len(rows) for role,rows in carried.items()},
        'failure_counts':{role:dict(sorted(Counter(r['earliest_failure'] for r in rows).items())) for role,rows in carried.items()},
        'row_verification':verification,'unchanged_stage_rows':carried,
        'new_dense_stage_audits':0,'model_calls':0,'native_assignment_calls':0,
        'limits':['Only unchanged missed-reference rows are carried; the three amended detected-reference stage rows are not relabeled as new evidence.',
                  'Stage categories diagnose the fixed output path, not a training cause.',
                  'All current miss identities, complete target row bytes and relevant prediction/matching inputs agree exactly.']}
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'failure_counts':result['failure_counts'],'new_dense_stage_audits':0}))

if __name__ == '__main__':
    main()

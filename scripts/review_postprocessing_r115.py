#!/usr/bin/env python3
"""Independent scalar R115 postprocessing review; no model or production suppressor.

Required paths make the checker portable. Matching/corner scalar functions are
copied from the independently reviewed R114 verifier, with one-to-one scope.
The two suppression policies are separately implemented here. No new settings
are explored. Floating arithmetic compares at 1e-12 absolute/relative; all
identities, statuses, event counts and integer metrics must agree exactly.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import gzip
import hashlib
import importlib.abc
import json
import math
from pathlib import Path
import statistics
import sys

class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','torchvision','ultralytics'}:
            raise RuntimeError('Model import prohibited: '+fullname)
sys.meta_path.insert(0, NoModels())
ROLES=('reference','candidate')
HEADS=('one2one',)
POLICIES=('gaussian_soft_nms_050','diou_nms_050')
PROTOCOL_SHA='64c5400be68f7099efea9445f10fa9144576ff28f2436e5634394bcb58c35fdd'
ANCESTOR_SHA='34665ebdac02b389bfc4ab4f3c0966b160db67cf254be978e2c88e86624f1326'
CHECK={'numeric_values_compared':0,'exact_non_numeric_values_compared':0,
       'maximum_absolute_numeric_difference':0.,'maximum_difference_path':None}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)
def write(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def suppress(records,head):
    # The independent aggregator scores our already-selected proposals only.
    return list(range(len(records))),{}


def iou(first, second):
    # Direct area/union expression independent of the scaled production formula.
    w = max(0., min(first[2], second[2]) - max(first[0], second[0]))
    h = max(0., min(first[3], second[3]) - max(first[1], second[1]))
    overlap = w * h
    if overlap == 0:
        return 0.
    area1 = (first[2] - first[0]) * (first[3] - first[1])
    area2 = (second[2] - second[0]) * (second[3] - second[1])
    return overlap / (area1 + area2 - overlap)

def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    pos = q * (len(values) - 1)
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (pos - low)

def describe(values):
    if not values:
        return {'n': 0, 'mean': None, 'median': None, 'p95': None, 'max': None}
    return {'n': len(values), 'mean': statistics.fmean(values),
            'median': statistics.median(values), 'p95': quantile(values, .95), 'max': max(values)}

def available(point):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in point) and \
        0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5

def compare(actual, expected, path='root'):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), path
        for key in expected:
            compare(actual[key], expected[key], path + '/' + str(key))
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, path + '/' + str(i))
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), path
        delta = abs(actual - expected)
        CHECK['numeric_values_compared'] += 1
        if delta > CHECK['maximum_absolute_numeric_difference']:
            CHECK['maximum_absolute_numeric_difference'] = delta
            CHECK['maximum_difference_path'] = path
        if isinstance(expected, int):
            assert actual == expected, (path, actual, expected)
        else:
            assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), (path, actual, expected)
    else:
        CHECK['exact_non_numeric_values_compared'] += 1
        assert actual == expected, (path, actual, expected)

def baseline_suppress(records, head):
    assert all(p['confidence'] > .25 for p in records)
    order = sorted(range(len(records)), key=lambda i: (-records[i]['confidence'], i))
    prepass = None
    eligible = order
    if head == 'one2many':
        kept, removed = [], []
        for index in order:
            owner = next((j for j in kept if records[index]['class_id'] == records[j]['class_id']
                          and iou(records[j]['bbox_xyxy'], records[index]['bbox_xyxy']) > .7), None)
            if owner is None:
                kept.append(index)
            else:
                removed.append({'primary_prediction_id': index + 1,
                    'suppressor_primary_prediction_id': owner + 1,
                    'postclip_prediction_iou': iou(records[owner]['bbox_xyxy'], records[index]['bbox_xyxy']),
                    'prediction': records[index]})
        eligible = kept
        prepass = {'iou_threshold': .7, 'primary_prediction_count': len(records),
                   'retained_primary_prediction_ids': [i + 1 for i in kept], 'suppressed_predictions': removed}
    kept, removed = [], []
    for index in eligible:
        owner = next((j for j in kept if iou(records[index]['bbox_xyxy'], records[j]['bbox_xyxy']) > .5), None)
        if owner is None:
            kept.append(index)
        else:
            removed.append({'native_prediction_index': index,
                            'suppressor_native_prediction_index': owner,
                            'iou': iou(records[index]['bbox_xyxy'], records[owner]['bbox_xyxy'])})
    return kept, {'retained_native_prediction_indices': kept, 'postclip_070_prepass': prepass,
                  'postclip_050_suppressed': removed, 'strict_iou': .5}

def metrics(gold_count, pred_count, matched, duplicates, visible, errors):
    return {'gold_count': gold_count, 'prediction_count': pred_count, 'tp': matched,
            'fn': gold_count - matched, 'fp': pred_count - matched, 'duplicate_fp': duplicates,
            'other_fp': pred_count - matched - duplicates, 'visible_endpoints': visible,
            'returned_endpoints': len(errors), 'missing_endpoints': visible - len(errors),
            'endpoint_coverage': len(errors) / visible if visible else None,
            'conditional_median_error_px': quantile(errors, .5),
            'conditional_p95_error_px': quantile(errors, .95), 'endpoint_errors_px': errors}

def score_image(gold, predictions):
    left = set(range(len(gold)))
    matches = []
    assigned_predictions = set()
    overlaps = [[iou(p['bbox_xyxy'], g['bbox_xyxy']) for g in gold] for p in predictions]
    for pi in sorted(range(len(predictions)), key=lambda i: (-predictions[i]['confidence'], i)):
        candidates = [gi for gi in left if gold[gi]['class_id'] == predictions[pi]['class_id'] and overlaps[pi][gi] >= .5]
        if candidates:
            gi = sorted(candidates, key=lambda j: (-overlaps[pi][j], j))[0]
            left.remove(gi)
            assigned_predictions.add(pi)
            matches.append({'gold_index': gi, 'prediction_index': pi, 'iou': overlaps[pi][gi]})
    unused = [pi for pi in range(len(predictions)) if pi not in assigned_predictions]
    assigned_gold = set(range(len(gold))) - left
    duplicates = [pi for pi in unused if any(gold[gi]['class_id'] == predictions[pi]['class_id'] and overlaps[pi][gi] >= .5
                                           for gi in assigned_gold)]
    errors = []
    for pair in matches:
        for target, pred in zip(gold[pair['gold_index']]['keypoints'], predictions[pair['prediction_index']]['keypoints']):
            if target[2] == 2 and available(pred):
                errors.append(math.hypot(pred[0] - target[0], pred[1] - target[1]))
    result = metrics(len(gold), len(predictions), len(matches), len(duplicates),
                     sum(k[2] == 2 for g in gold for k in g['keypoints']), errors)
    result.update(matches=matches, unmatched_gold_indices=sorted(left), unmatched_prediction_indices=unused,
                  duplicate_prediction_indices=duplicates, other_fp_prediction_indices=[i for i in unused if i not in duplicates])
    return result

def case_row(image, gi, target, pi, prediction, anchor):
    complete = all(k[2] == 2 for k in target['keypoints'])
    outcomes = []
    if prediction is not None:
        for slot, point in enumerate(target['keypoints']):
            if point[2] == 2:
                pred = prediction['keypoints'][slot]
                valid = available(pred)
                error = math.hypot(pred[0] - point[0], pred[1] - point[1]) if valid else None
                outcomes.append({'slot': slot, 'available': valid, 'error_px': error,
                                 'within5': valid and error <= 5, 'within10': valid and error <= 10})
    pair_error = max(x['error_px'] for x in outcomes) if complete and len(outcomes) == 2 and all(x['available'] for x in outcomes) else None
    return {'image': image, 'reference_index': gi, 'prediction_index': pi,
            'complete_reference': complete, 'detected': prediction is not None,
            'maximum_corner_error_px': pair_error, 'within5': pair_error is not None and pair_error <= 5,
            'within10': pair_error is not None and pair_error <= 10, 'reference_id': f'{image}/R{gi + 1:03}',
            'anchor': anchor, 'known_corner_outcomes': outcomes}

def independent(native, anchors, gold):
    details = {'native_predictions': native, 'native_anchor_ids': anchors, 'predictions': {},
               'final_anchor_ids': {}, 'suppression': {}, 'references': {'r111': {}}}
    measurement = {'references': {'r111': {}}, 'paired_changes': {'r111': {}}}
    for role in ROLES:
        for key in ('predictions', 'final_anchor_ids', 'suppression'):
            details[key][role] = {head: {} for head in HEADS}
        details['references']['r111'][role] = {}
        measurement['references']['r111'][role] = {}
        for head in HEADS:
            images, cases, owners, extras = {}, [], [], []
            for image in sorted(gold):
                kept, audit = suppress(native[role][head][image], head)
                preds = [native[role][head][image][i] for i in kept]
                final_anchors = [anchors[role][head][image][i] for i in kept]
                details['predictions'][role][head][image] = preds
                details['final_anchor_ids'][role][head][image] = final_anchors
                details['suppression'][role][head][image] = audit
                assert all(p['bbox_xyxy'][2] > p['bbox_xyxy'][0] and p['bbox_xyxy'][3] > p['bbox_xyxy'][1] for p in preds)
                result = score_image(gold[image], preds)
                images[image] = result
                matched = {p['gold_index']: p['prediction_index'] for p in result['matches']}
                for gi, target in enumerate(gold[image]):
                    pi = matched.get(gi)
                    cases.append(case_row(image, gi, target, pi, preds[pi] if pi is not None else None,
                                          final_anchors[pi] if pi is not None else None))
                for pi in result['duplicate_prediction_indices']:
                    eligible = [gi for gi in matched if iou(preds[pi]['bbox_xyxy'], gold[image][gi]['bbox_xyxy']) >= .5]
                    owners.append({'image': image, 'prediction_index': pi, 'anchor': final_anchors[pi],
                                   'matched_reference_owners': [f'{image}/R{gi + 1:03}' for gi in eligible]})
                for pi in result['unmatched_prediction_indices']:
                    extras.append({'image': image, 'prediction_index': pi, 'anchor': final_anchors[pi],
                                   'category': 'duplicate' if pi in result['duplicate_prediction_indices'] else 'other',
                                   'prediction': preds[pi]})
            scores = list(images.values())
            det = metrics(sum(s['gold_count'] for s in scores), sum(s['prediction_count'] for s in scores),
                          sum(s['tp'] for s in scores), sum(s['duplicate_fp'] for s in scores),
                          sum(s['visible_endpoints'] for s in scores), [e for s in scores for e in s['endpoint_errors_px']])
            det.pop('endpoint_errors_px')
            det['image_count'] = len(scores)
            complete = [c for c in cases if c['complete_reference']]
            pairs = {'eligible': len(complete), 'missed_box': sum(not c['detected'] for c in complete),
                     'returned_pairs': sum(c['maximum_corner_error_px'] is not None for c in complete),
                     'matched_pair_unavailable': sum(c['detected'] and c['maximum_corner_error_px'] is None for c in complete),
                     'within5': sum(c['within5'] for c in complete), 'within10': sum(c['within10'] for c in complete)}
            pairs['over5'] = pairs['returned_pairs'] - pairs['within5']
            groups = {str(n): {'fronts': sum(sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases),
                              'matched': sum(c['detected'] and sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases)} for n in (0, 1, 2)}
            measurement['references']['r111'][role][head] = {'detection': det, 'pairs': pairs, 'invalid_outputs': 0,
                'empty_image_outputs': sum(len(details['predictions'][role][head][i]) for i, rows in gold.items() if not rows), 'known_corner_groups': groups}
            details['references']['r111'][role][head] = {'per_image': images, 'cases': cases, 'duplicate_owners': owners, 'unmatched': extras}
    for head in HEADS:
        old, new = [{c['reference_id']: c for c in details['references']['r111'][role][head]['cases']} for role in ROLES]
        measurement['paired_changes']['r111'][head] = {
            'gained_reference_ids': sorted(k for k in old if not old[k]['detected'] and new[k]['detected']),
            'lost_reference_ids': sorted(k for k in old if old[k]['detected'] and not new[k]['detected']),
            'complete_pair_changes': {str(n): {'gained': sorted(k for k in old if not old[k]['within' + str(n)] and new[k]['within' + str(n)]),
                                               'lost': sorted(k for k in old if old[k]['within' + str(n)] and not new[k]['within' + str(n)])} for n in (5, 10)}}
    return measurement, details


def scalar_geometry(a,b):
    overlap=iou(a,b)
    ax,ay=(a[0]+a[2])/2,(a[1]+a[3])/2
    bx,by=(b[0]+b[2])/2,(b[1]+b[3])/2
    enclosing_w=max(a[2],b[2])-min(a[0],b[0])
    enclosing_h=max(a[3],b[3])-min(a[1],b[1])
    denominator=enclosing_w*enclosing_w+enclosing_h*enclosing_h
    penalty=((ax-bx)**2+(ay-by)**2)/denominator if denominator else 0.
    return overlap,penalty,overlap-penalty


def alternative(records,policy):
    assert policy in POLICIES
    assert all(r['class_id']==0 and math.isfinite(r['confidence']) and r['confidence']>.25 for r in records)
    remaining=list(range(len(records)))
    current=[float(r['confidence']) for r in records]
    kept,events,discarded=[],[],[]
    boundary_ties,score_tie_steps,dynamic_reorders=0,0,0
    while remaining:
        ordered=sorted(remaining,key=lambda index:(-current[index],index))
        choice=ordered[0]
        score_tie_steps+=sum(current[i]==current[choice] for i in remaining)>1
        if current[choice]<=.25:
            discarded += [dict(native_index=i,reason='decayed_score',final_score=current[i]) for i in sorted(remaining)]
            break
        static_choice=min(remaining,key=lambda index:(-records[index]['confidence'],index))
        dynamic_reorders+=choice!=static_choice
        kept.append(choice)
        remaining.remove(choice)
        next_remaining=[]
        for other in sorted(remaining):
            overlap,penalty,criterion=scalar_geometry(records[choice]['bbox_xyxy'],records[other]['bbox_xyxy'])
            if policy=='gaussian_soft_nms_050':
                if overlap>0:
                    before=current[other]
                    factor=math.exp(-(overlap*overlap)/.5)
                    current[other]=before*factor
                    events.append(dict(selected_native_index=choice,affected_native_index=other,
                        iou=overlap,factor=factor,score_before=before,score_after=current[other]))
                next_remaining.append(other)
            else:
                boundary_ties+=criterion==.5
                if criterion>=.5:
                    events.append(dict(selected_native_index=choice,affected_native_index=other,
                        iou=overlap,center_penalty=penalty,diou=criterion))
                    discarded.append(dict(native_index=other,reason='diou_suppression',
                        final_score=current[other],suppressor_native_index=choice))
                else:
                    next_remaining.append(other)
        remaining=next_remaining
    ids=kept+[r['native_index'] for r in discarded]
    assert sorted(ids)==list(range(len(records))) and len(set(ids))==len(records)
    final=[]
    for index in kept:
        row=deepcopy(records[index])
        row['confidence']=current[index]
        assert row['confidence']>.25
        final.append(row)
    trace={'retained_native_indices':kept,'discarded':discarded,'events':events,
           'final_scores_by_native_index':current,'exact_diou_threshold_ties':boundary_ties}
    accounting={'input':len(records),'kept':len(kept),'discarded':len(discarded),
                'events':len(events),'exact_maximum_score_tie_steps':int(score_tie_steps),
                'selection_changes_from_original_score_order':int(dynamic_reorders),
                'exact_diou_threshold_ties':int(boundary_ties)}
    return final,trace,accounting


def reference_data(evidence):
    ref=evidence/'references/r111'
    manifest_path=ref/'manifest.json'
    assert sha(manifest_path)=='1a1d4860d74a32317a5ad0dc3c849ea3a0bacac807059cd3640ce49960a236c9'
    manifest=read(manifest_path)
    gold,hashes={},{}
    for image,record in sorted(manifest['files'].items()):
        path=ref/record['path']
        assert sha(path)==record['sha256']
        hashes[image]=sha(path)
        gold[image]=[]
        for line in path.read_text().splitlines():
            if not line.strip(): continue
            values=list(map(float,line.split()))
            assert len(values)==11 and values[0]==0 and values[7] in (0,2) and values[10] in (0,2)
            _,x,y,w,h,lx,ly,lv,rx,ry,rv=values
            gold[image].append({'class_id':0,'bbox_xyxy':[(x-w/2)*1280,(y-h/2)*720,(x+w/2)*1280,(y+h/2)*720],
                'keypoints':[[lx*1280,ly*720,int(lv)],[rx*1280,ry*720,int(rv)]]})
    assert len(gold)==20 and sum(map(len,gold.values()))==666
    return gold,hashes


def transitions(before,after):
    old={r['reference_id']:r for r in before['cases']}
    new={r['reference_id']:r for r in after['cases']}
    return {'gained':sorted(k for k in old if not old[k]['detected'] and new[k]['detected']),
            'lost':sorted(k for k in old if old[k]['detected'] and not new[k]['detected']),
            'pair_changes':{str(n):{'gained':sorted(k for k in old if not old[k]['within'+str(n)] and new[k]['within'+str(n)]),
                                  'lost':sorted(k for k in old if old[k]['within'+str(n)] and not new[k]['within'+str(n)])} for n in (5,10)}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    ap.add_argument('--analysis',type=Path,required=True,help='Directory with the completed R115 postprocess result files')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    protocol_path=args.repo/'docs/thesis/evidence/model-diagnostics-r115/postprocess-protocol.json'
    assert sha(protocol_path)==PROTOCOL_SHA
    protocol=read(protocol_path)
    for name,wanted in protocol['inputs'].items(): assert sha(args.evidence/name)==wanted,name
    assert sha(args.repo/protocol['analysis_helper']['path'])==protocol['analysis_helper']['sha256']
    expected=read(args.analysis/'postprocess-summary.json')
    detail=read(args.analysis/'postprocess-details.json.gz')
    assert expected['protocol_sha256']==PROTOCOL_SHA
    assert sha(args.repo/'scripts/probe_postprocessing_r115.py')==expected['script_sha256']
    assert expected['input_hashes']==protocol['inputs']
    assert expected['work']==protocol['budget_per_execution']
    raw=read(args.evidence/'evaluation/native-predictions.json.gz')
    old_details=read(args.evidence/'evaluation/details.json.gz')
    old_summary=read(args.evidence/'evaluation/summary.json')
    gold,reference_hashes=reference_data(args.evidence)
    base_predictions={role:{'one2one':{}} for role in ROLES}
    base_anchors=deepcopy(base_predictions)
    for role in ROLES:
        assert set(raw['predictions'][role]['one2one'])==set(gold)
        for image in gold:
            records=raw['predictions'][role]['one2one'][image]
            indices,audit=baseline_suppress(records,'one2one')
            compare(audit,old_details['suppression'][role]['one2one'][image],f'baseline/{role}/{image}/suppression')
            base_predictions[role]['one2one'][image]=[records[i] for i in indices]
            base_anchors[role]['one2one'][image]=[raw['anchor_ids'][role]['one2one'][image][i] for i in indices]
            compare(base_predictions[role]['one2one'][image],old_details['predictions'][role]['one2one'][image],f'baseline/{role}/{image}/predictions')
            compare(base_anchors[role]['one2one'][image],old_details['final_anchor_ids'][role]['one2one'][image],f'baseline/{role}/{image}/anchors')
    base_measurement,base_details=independent(base_predictions,base_anchors,gold)
    for role in ROLES:
        m=base_measurement['references']['r111'][role]['one2one']
        compare(m,expected['baseline'][role],f'baseline/{role}/measurement')
        compare(m,old_summary['measurement']['references']['r111'][role]['one2one'],f'baseline/{role}/returned_measurement')
        compare(base_details['references']['r111'][role]['one2one'],old_details['references']['r111'][role]['one2one'],f'baseline/{role}/all_details')
    accounting,reviewed={},{'baseline':{r:base_measurement['references']['r111'][r]['one2one'] for r in ROLES},'alternatives':{}}
    rebuilt={}
    for policy in POLICIES:
        predictions={role:{'one2one':{}} for role in ROLES}
        anchors=deepcopy(predictions)
        accounting[policy]={}
        for role in ROLES:
            accounting[policy][role]={}
            for image in gold:
                p,trace,counts=alternative(raw['predictions'][role]['one2one'][image],policy)
                a=[raw['anchor_ids'][role]['one2one'][image][i] for i in trace['retained_native_indices']]
                predictions[role]['one2one'][image]=p
                anchors[role]['one2one'][image]=a
                accounting[policy][role][image]=counts
                compare(trace,detail[policy][role]['suppression'][image],f'{policy}/{role}/{image}/trace')
                compare(p,detail[policy][role]['predictions'][image],f'{policy}/{role}/{image}/predictions')
                compare(a,detail[policy][role]['anchors'][image],f'{policy}/{role}/{image}/anchors')
        measurement,case_details=independent(predictions,anchors,gold)
        rebuilt[policy]={'predictions':predictions,'anchors':anchors}
        reviewed['alternatives'][policy]={}
        for role in ROLES:
            m=measurement['references']['r111'][role]['one2one']
            d=case_details['references']['r111'][role]['one2one']
            compare(m,expected['alternatives'][policy][role]['measurement'],f'{policy}/{role}/measurement')
            for key in ('per_image','cases','duplicate_owners','unmatched'):
                compare(d[key],detail[policy][role][key],f'{policy}/{role}/{key}')
            change=transitions(base_details['references']['r111'][role]['one2one'],d)
            compare(change,expected['alternatives'][policy][role]['changes'],f'{policy}/{role}/changes')
            changed={}
            for image in gold:
                before,after=base_anchors[role]['one2one'][image],anchors[role]['one2one'][image]
                if before!=after: changed[image]={'added_anchors':sorted(set(after)-set(before)),
                    'removed_anchors':sorted(set(before)-set(after)),'ordered_anchor_list_equal':False}
            compare(changed,expected['alternatives'][policy][role]['changed_output_images'],f'{policy}/{role}/changed_output_images')
            ties=sum(x['exact_diou_threshold_ties'] for x in accounting[policy][role].values())
            assert ties==expected['alternatives'][policy][role]['exact_diou_threshold_ties']
            reviewed['alternatives'][policy][role]={'measurement':m,'changes':change}
    pair=expected['suppression_pair_8_R001']
    ids=raw['anchor_ids']['candidate']['one2one']['new_000008']
    records=raw['predictions']['candidate']['one2one']['new_000008']
    for anchor in (239,14759):
        assert pair[str(anchor)]['native_index']==ids.index(anchor)
        compare(pair[str(anchor)]['prediction'],records[ids.index(anchor)],f'pair/{anchor}/input')
    overlap,penalty,distance_iou=scalar_geometry(records[ids.index(239)]['bbox_xyxy'],records[ids.index(14759)]['bbox_xyxy'])
    factor=math.exp(-overlap*overlap/.5)
    geometry={'iou':overlap,'center_penalty':penalty,'diou':distance_iou,
              'single_gaussian_decay_factor':factor,'single_gaussian_decayed_score_239':records[ids.index(239)]['confidence']*factor}
    compare(geometry,pair['pair_geometry'],'suppression_pair/geometry')
    for policy in POLICIES:
        trace=detail[policy]['candidate']['suppression']['new_000008']
        for anchor in (239,14759):
            compare({'retained':anchor in rebuilt[policy]['anchors']['candidate']['one2one']['new_000008'],
                     'final_score':trace['final_scores_by_native_index'][ids.index(anchor)]},
                    pair['outcomes'][policy][str(anchor)],f'suppression_pair/{policy}/{anchor}')
    receipt={'schema':'r115-independent-postprocess-review-v1','passed':True,
        'protocol_sha256':PROTOCOL_SHA,'checker_sha256':sha(Path(__file__)),
        'prior_independent_scalar_source_sha256':ANCESTOR_SHA,
        'inputs':protocol['inputs'],'reference_sha256':reference_hashes,
        'result_files_sha256':{name:sha(args.analysis/name) for name in ('postprocess-summary.json','postprocess-details.json.gz')},
        'comparison':CHECK,'baseline_images':40,'alternative_images':80,
        'all_algorithm_traces_and_final_records_verified':True,
        'all_measurements_cases_and_changes_verified':True,
        'selection_tie_break':'Current score descending, then original native index ascending',
        'accounting':accounting,'reviewed_results':reviewed,'pair_geometry':geometry,
        'new_settings':0,'new_model_loads':0,'new_model_forwards':0,'optimizer_updates':0,
        'interpretation':'Both frozen suppression alternatives fail to improve the complete development error vector; keep existing suppression.'}
    write(args.output/'independent-review.json',receipt)
    print(json.dumps({'passed':True,'baseline_images':40,'alternative_images':80,'comparison':CHECK,
        'output':str(args.output/'independent-review.json')},indent=2))


if __name__=='__main__':
    main()


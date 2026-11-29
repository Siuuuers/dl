#!/usr/bin/env python3
"""Independently replay two hypothetical R039 right edges using frozen records.

No repository imports, inference, label writes, or edits to scientific records.
Only in-memory copies of the r67 evaluation reference are changed.
"""
from pathlib import Path
from copy import deepcopy
from collections import Counter
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import zipfile

import numpy as np

PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[4])
PARSER.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'case-replay')
ARGS = PARSER.parse_args()
REPO = ARGS.repo.resolve()
E = REPO / 'docs/thesis/evidence'
OUT = ARGS.output.resolve()
IMAGE = 'new_000090'
INDEX = 38
RIGHT_EDGES = [('recorded_620', 620.0), ('green_nominal_615', 615.0), ('blue_nominal_611', 611.0)]
INPUTS = {}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(path):
    data = path.read_bytes()
    INPUTS[path.relative_to(REPO).as_posix()] = {'sha256': digest(data), 'bytes': len(data)}
    return data


def read(path):
    data = read_bytes(path)
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def parse_labels(text):
    out = []
    for line in text.splitlines():
        v = list(map(float, line.split()))
        c, x, y, w, h = v[:5]
        out.append({'class_id': int(c),
            'bbox_xyxy': [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720],
            'keypoints': [[v[5]*1280,v[6]*720,int(v[7])], [v[8]*1280,v[9]*720,int(v[10])]]})
    return out


def iou(a, b):
    intersection = max(0., min(a[2],b[2])-max(a[0],b[0])) * max(0., min(a[3],b[3])-max(a[1],b[1]))
    if intersection == 0:
        return 0.
    aa, bb = (a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])
    scale = max(aa,bb)
    return (intersection/scale) / (aa/scale + bb/scale - intersection/scale)


def accepted(point):
    return (all(isinstance(v,(int,float)) and math.isfinite(v) for v in point)
            and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5)


def score_image(gold, predictions):
    unmatched = set(range(len(gold)))
    matches = []
    for pi in sorted(range(len(predictions)), key=lambda i: (-predictions[i]['confidence'],i)):
        eligible = [(iou(predictions[pi]['bbox_xyxy'],gold[gi]['bbox_xyxy']), gi)
            for gi in unmatched if gold[gi]['class_id'] == predictions[pi]['class_id']]
        eligible = [p for p in eligible if p[0] >= .5]
        if eligible:
            overlap,gi = min(eligible,key=lambda x: (-x[0],x[1]))
            unmatched.remove(gi)
            matches.append({'gold_index':gi,'prediction_index':pi,'iou':overlap})
    matched = {m['gold_index']:m['prediction_index'] for m in matches}
    matched_pred = set(matched.values())
    extras = [pi for pi in range(len(predictions)) if pi not in matched_pred]
    duplicates = [pi for pi in extras if any(predictions[pi]['class_id']==gold[gi]['class_id']
        and iou(predictions[pi]['bbox_xyxy'],gold[gi]['bbox_xyxy']) >= .5 for gi in matched)]
    states = []
    for gi,target in enumerate(gold):
        pi = matched.get(gi)
        p = predictions[pi] if pi is not None else None
        known = []
        for slot,point in enumerate(target['keypoints']):
            if point[2] != 2:
                continue
            valid = p is not None and accepted(p['keypoints'][slot])
            error = math.hypot(p['keypoints'][slot][0]-point[0],p['keypoints'][slot][1]-point[1]) if valid else None
            known.append({'slot':slot,'available':valid,'error_px':error,
                'within5':error is not None and error<=5,'within10':error is not None and error<=10})
        full = len(known)==2
        maximum = max(x['error_px'] for x in known) if full and all(x['available'] for x in known) else None
        states.append({'reference_index':gi,'prediction_index':pi,'detected':pi is not None,
            'known_corner_count':len(known),'known_corners':known,
            'complete_reference':full,'maximum_corner_error_px':maximum,
            'within5':maximum is not None and maximum<=5,'within10':maximum is not None and maximum<=10})
    return {'matches':matches,'unmatched_gold_indices':sorted(unmatched),
        'unmatched_prediction_indices':extras,'duplicate_prediction_indices':duplicates,'states':states}


def evaluate(gold, predictions):
    count = Counter(fronts=0,outputs=0,matched=0,missed=0,extras=0,duplicates=0,
        other_extras=0,eligible_pairs=0,within5=0,within10=0,known_corners=0,
        known_corners_returned=0,known_corners_within5=0,known_corners_within10=0,
        complete_pair_missed_boxes=0,matched_pair_unavailable=0,empty_scene_outputs=0)
    per = {}
    maxima = []
    for image, targets in gold.items():
        pred = predictions[image]
        result = score_image(targets,pred)
        per[image] = result
        count.update(fronts=len(targets),outputs=len(pred),matched=len(result['matches']),
            missed=len(result['unmatched_gold_indices']),extras=len(result['unmatched_prediction_indices']),
            duplicates=len(result['duplicate_prediction_indices']),
            other_extras=len(result['unmatched_prediction_indices'])-len(result['duplicate_prediction_indices']),
            empty_scene_outputs=len(pred) if not targets else 0)
        for state in result['states']:
            count.update(eligible_pairs=state['complete_reference'],within5=state['within5'],within10=state['within10'],
                known_corners=state['known_corner_count'],
                known_corners_returned=sum(x['available'] for x in state['known_corners']),
                known_corners_within5=sum(x['within5'] for x in state['known_corners']),
                known_corners_within10=sum(x['within10'] for x in state['known_corners']),
                complete_pair_missed_boxes=state['complete_reference'] and not state['detected'],
                matched_pair_unavailable=state['complete_reference'] and state['detected'] and state['maximum_corner_error_px'] is None)
            if state['maximum_corner_error_px'] is not None:
                maxima.append(state['maximum_corner_error_px'])
    return {**dict(count),'mean_maximum_complete_pair_error_px':sum(maxima)/len(maxima) if maxima else None}, per


def native_boxes(raw, view):
    xywh = raw[0,:4].T
    boxes = np.empty_like(xywh)
    boxes[:,:2] = xywh[:,:2] - xywh[:,2:]/2
    boxes[:,2:] = xywh[:,:2] + xywh[:,2:]/2
    boxes[:,[1,3]] -= np.float32(8)
    boxes[:,[0,2]] = np.clip(boxes[:,[0,2]],0,1280)
    boxes[:,[1,3]] = np.clip(boxes[:,[1,3]],0,720)
    boxes = boxes.astype(np.float64)
    if view == 'reflected':
        left = 1280-boxes[:,2]
        boxes[:,2] = 1280-boxes[:,0]
        boxes[:,0] = left
    return boxes


def array_iou(boxes, target):
    t = target['bbox_xyxy']
    intersection = np.maximum(0,np.minimum(boxes[:,2],t[2])-np.maximum(boxes[:,0],t[0])) * np.maximum(0,np.minimum(boxes[:,3],t[3])-np.maximum(boxes[:,1],t[1]))
    a = (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
    b = (t[2]-t[0])*(t[3]-t[1])
    scale = np.maximum(a,b)
    return (intersection/scale)/(a/scale+b/scale-intersection/scale)


def main():
    r69 = E/'current-proposals-r69'
    labels = read(r69/'reference-labels.json.gz')['r67']
    gold = {image:parse_labels(text) for image,text in labels.items()}
    reference_root = REPO/'data/reviews/fronts-2026-11-29-r73'
    manifest = read(reference_root/'manifest.json')
    assert digest((reference_root/'manifest.json').read_bytes()) == '34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c'
    actual_r73 = {}
    assert set(manifest['files']) == set(gold)
    for image, spec in manifest['files'].items():
        data = read_bytes(reference_root/spec['path'])
        assert len(data) == spec['bytes'] and digest(data) == spec['sha256']
        actual_r73[image] = parse_labels(data.decode())
    nominal_green = deepcopy(gold)
    nominal_green[IMAGE][INDEX]['bbox_xyxy'][2] = 615.
    assert actual_r73 == nominal_green, 'The published R73 reference differs from the single nominal green-boundary change'
    old_box = gold[IMAGE][INDEX]['bbox_xyxy']
    assert old_box[0] == 569 and old_box[2] == 620
    assert abs(old_box[1]-449)<1e-8 and abs(old_box[3]-470)<1e-8
    current = read(r69/'predictions.json.gz')['fresh_cpu']
    controls = read(r69/'per-image.json.gz')['fresh_cpu']
    traces = read(r69/'traces.json.gz')
    prior_stages = read(r69/'target-stages.json.gz')
    r67_path = E/'partial-inclusion-r67'
    archived_six = read(r67_path/'predictions.json.gz')
    r69_rules = read(E/'corner-suppression-r69/predictions.json.gz')
    raw_summary = read(r69/'summary.json')
    storage = read(r69/'repository-storage.json')
    parts = []
    for spec in storage['parts']:
        data = read_bytes(REPO/spec['repository_path'])
        assert len(data)==spec['bytes'] and digest(data)==spec['sha256']
        parts.append(data)
    archive = b''.join(parts)
    assert len(archive)==storage['original_archive']['bytes'] and digest(archive)==storage['original_archive']['sha256']
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        raw_bytes = z.read(storage['decoded_proposals_member']['name'])
    assert digest(raw_bytes) == raw_summary['decoded_archive']['sha256']
    arrays = {}
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as z:
        for view in ['original','reflected']:
            trace = traces[view][IMAGE]
            raw_member = z.read(trace['decoded_member'])
            assert digest(raw_member) == trace['decoded_member_sha256']
            raw = np.load(io.BytesIO(raw_member),allow_pickle=False)
            assert raw.dtype == np.float32 and list(raw.shape)==trace['decoded_shape']
            assert digest(raw.tobytes())==trace['decoded_tensor_sha256']
            arrays[view] = raw
    p72 = E/'targeted-crop-r72/baomai-targeted-crop-r72-results.zip'
    with zipfile.ZipFile(io.BytesIO(read_bytes(p72))) as z:
        r72 = json.loads(gzip.decompress(z.read('predictions.json.gz')))
        r72_summary = json.loads(z.read('summary.json'))
    methods = {f'current_r69/{stage}':current[stage] for stage in ['postclip_original','postclip_reflected','two_view']}
    methods.update({f'archived_six/{name}':values for name,values in archived_six.items()})
    methods.update({f'archived_r69/{name}/{variant}':values for name,variants in r69_rules.items() for variant,values in variants.items()})
    methods.update({f'r72/{name}/{variant}':values for name,variants in r72.items() for variant,values in variants.items()})
    baseline = {name:evaluate(gold,pred) for name,pred in methods.items()}
    assert len(methods)==30
    for stage in ['postclip_original','postclip_reflected','two_view']:
        for image,result in baseline[f'current_r69/{stage}'][1].items():
            old = controls[stage]['r67'][image]
            for key in ['unmatched_gold_indices','unmatched_prediction_indices','duplicate_prediction_indices']:
                assert result[key]==old[key],(stage,image,key)
            assert len(result['matches'])==len(old['matches'])
            for a,b in zip(result['matches'],old['matches']):
                assert a['gold_index']==b['gold_index'] and a['prediction_index']==b['prediction_index']
                assert abs(a['iou']-b['iou'])<1e-12
    for path,prefix in [(r67_path/'matrix.csv','archived_six'),(E/'corner-suppression-r69/matrix.csv','archived_r69')]:
        for row in csv.DictReader(io.StringIO(read_bytes(path).decode())):
            if row['reference']!='r67':
                continue
            name=f'{prefix}/{row["method"]}' + (f'/{row["variant"]}' if 'variant' in row else '')
            actual=baseline[name][0]
            assert all(str(actual[k])==v for k,v in row.items() if k in actual),(name,actual,row)
    for row in r72_summary['matrix']:
        if row['reference']=='r67':
            name=f'r72/{row["model"]}/{row["variant"]}'
            actual=baseline[name][0]
            assert all(actual[k]==v for k,v in row.items() if k in actual),(name,actual,row)
    results,stage_rows=[],[]
    for alternative,right in RIGHT_EDGES:
        variant_gold=deepcopy(gold)
        variant_gold[IMAGE][INDEX]['bbox_xyxy'][2]=right
        target=variant_gold[IMAGE][INDEX]
        for name,pred in methods.items():
            metrics,per=evaluate(variant_gold,pred)
            old_metrics,old_per=baseline[name]
            changes=[]
            for image in per:
                for before,after in zip(old_per[image]['states'],per[image]['states']):
                    if before!=after:
                        changes.append({'image':image,'reference_id':f'R{after["reference_index"]+1:03d}','before':before,'after':after})
            results.append({'alternative':alternative,'hypothetical_xmax':right,'method':name,**metrics,
                'metric_changes':{k:{'before':old_metrics[k],'after':v} for k,v in metrics.items() if v!=old_metrics[k]},
                'R039_state':per[IMAGE]['states'][INDEX], 'changed_target_states':changes,
                'R039_nearest_final_outputs':sorted([{'prediction_index':pi,'confidence':p['confidence'],
                    'iou':iou(p['bbox_xyxy'],target['bbox_xyxy']),'bbox_xyxy':p['bbox_xyxy']}
                    for pi,p in enumerate(pred[IMAGE])],key=lambda x:(-x['iou'],-x['confidence'],x['prediction_index']))[:3]})
        for view,raw in arrays.items():
            trace=traces[view][IMAGE]
            boxes=native_boxes(raw,view)
            overlap=array_iou(boxes,target)
            eligible=np.flatnonzero(overlap>=.5).tolist()
            above=[i for i in eligible if raw[0,4,i]>.25]
            native=[i for i in eligible if i in set(trace['native_anchor_indices'])]
            final=[i for i in eligible if i in set(trace['postclip_anchor_indices'])]
            matched=score_image(variant_gold[IMAGE],current[f'postclip_{view}'][IMAGE])['states'][INDEX]
            stage='matched' if matched['detected'] else 'no_iou_eligible_decoded_box' if not eligible else 'confidence_gate' if not above else 'native_nms' if not native else 'postclip_suppression' if not final else 'retained_assignment_contention'
            def candidate(i):
                if i is None:
                    return None
                return {'anchor_index':i,'candidate_id':f'{view}/{IMAGE}/A{i:05d}',
                    'confidence':float(raw[0,4,i]),'reference_iou':float(overlap[i]),'bbox_xyxy':boxes[i].tolist(),
                    'native_retained':i in set(trace['native_anchor_indices']),
                    'postclip_retained':i in set(trace['postclip_anchor_indices'])}
            best=int(np.argmax(overlap))
            highest=max(eligible,key=lambda i:(float(raw[0,4,i]),-i)) if eligible else None
            row={'alternative':alternative,'view':view,'target':target,'stage':stage,
                'eligible_decoded_anchor_indices':eligible,'eligible_above_confidence_anchor_indices':above,
                'eligible_native_anchor_indices':native,'eligible_postclip_anchor_indices':final,
                'best_iou_candidate':candidate(best),'highest_score_eligible_candidate':candidate(highest),
                'eligible_candidates':[candidate(i) for i in eligible],
                'original_witnesses':[candidate(i) for i in [9354,9355,9515]] if view=='original' else [candidate(9365)],
                'final_match_state':matched}
            if alternative=='recorded_620':
                old=next(r for r in prior_stages if r['reference']=='r67' and r['image']==IMAGE and r['reference_index']==INDEX and r['view']==view)
                assert row['stage']==old['stage']
                for key in ['eligible_decoded_anchor_indices','eligible_above_confidence_anchor_indices','eligible_native_anchor_indices','eligible_postclip_anchor_indices']:
                    assert row[key]==old[key],key
                for key in ['best_iou_candidate','highest_score_eligible_candidate']:
                    assert row[key]['anchor_index']==old[key]['anchor_index']
                    assert abs(row[key]['reference_iou']-old[key]['reference_iou'])<1e-12
            stage_rows.append(row)
    original_stages = [r for r in prior_stages if r['reference']=='r67' and r['view']=='original']
    assert len(original_stages)==658
    baseline_metrics,baseline_scores = baseline['current_r69/postclip_original']
    missed_keys = {(image,gi) for image,score in baseline_scores.items() for gi in score['unmatched_gold_indices']}
    assert len(missed_keys)==18 and baseline_metrics['matched']==640
    other_misses = [r for r in original_stages if (r['image'],r['reference_index']) in missed_keys and (r['image'],r['reference_index'])!=(IMAGE,INDEX)]
    assert len(other_misses)==17 and all(not r['eligible_above_confidence_anchor_indices'] for r in other_misses)
    assert sum(bool(r['eligible_above_confidence_anchor_indices']) for r in original_stages)==641
    pool_bound = []
    for alternative,right in RIGHT_EDGES[1:]:
        case = next(r for r in stage_rows if r['alternative']==alternative and r['view']=='original')
        assert not case['eligible_above_confidence_anchor_indices']
        outcome = next(r for r in results if r['alternative']==alternative and r['method']=='current_r69/postclip_original')
        assert not outcome['changed_target_states'] and outcome['matched']==640
        pool_bound.append({'alternative':alternative,'retained_one_to_one_matches':640,
            'reference_fronts_with_any_above_cutoff_original_candidate':640,
            'missed_reference_fronts_without_above_cutoff_candidates':18,
            'maximum_one_to_one_matches_in_above_cutoff_original_pool':640,
            'additional_recoveries_possible_by_suppression_alone':0,
            'proof':'All 17 other missed fronts already have no above-cutoff eligible original candidate. Only R039 changes, and it also has none under this boundary. The 640 existing one-to-one retained matches are unchanged. Exactly 640 reference vertices have candidate support, giving an upper bound of 640, and the retained matching attains that bound. No new maximum-matching solver run is claimed.'})
    for path,expected in INPUTS.items():
        assert digest((REPO/path).read_bytes())==expected['sha256'],path
    out={'schema':'r73-r039-hypothetical-edge-replay-v1','status':'passed',
        'script_sha256':digest(Path(__file__).read_bytes()),'repository_imports':False,
        'inference':False,'labels_written':False,'model_predictions_changed':False,
        'hypothetical_reference_only':True,'original_box':old_box,'coordinate_interpretation':
        '615 and 611 are nominal original-image right edges supplied by root after reviewing the user screenshot. This replay measures consequences and does not establish the physically correct edge.',
        'published_r73_reference_exactly_equals_green_nominal_615': True,
        'inputs':INPUTS,'baseline_controls':{'methods':len(methods),'current_stage_images_verified':60,
        'archived_six_rows_verified':6,'archived_r69_rows_verified':15,'r72_rows_verified':6,
        'raw_views_verified':2,'all_inputs_unchanged':True},'matrix':results,'stage_replays':stage_rows,
        'suppression_only_bound_proof':pool_bound}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'result.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    fields=['alternative','method','fronts','outputs','matched','missed','extras','duplicates','within5','within10','known_corners_within5','known_corners_within10']
    with (OUT/'matrix.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(results)
    brief={'status':'passed','methods':len(methods),'stage_replays':[{'alternative':r['alternative'],'view':r['view'],'stage':r['stage'],
        'decoded':len(r['eligible_decoded_anchor_indices']),'above_confidence':len(r['eligible_above_confidence_anchor_indices']),
        'retained':len(r['eligible_postclip_anchor_indices']),'highest_eligible':r['highest_score_eligible_candidate']} for r in stage_rows],
        'metric_changes':[{'alternative':r['alternative'],'method':r['method'],'changes':r['metric_changes']} for r in results if r['metric_changes']],
        'result_sha256':digest((OUT/'result.json').read_bytes())}
    (OUT/'summary.json').write_text(json.dumps(brief,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(brief,indent=2))


if __name__=='__main__':
    main()

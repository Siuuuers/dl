#!/usr/bin/env python3
"""Independent cached-output replay. Imports no project code, Torch or Ultralytics."""
# Adaptation: copied from the frozen R76 independent scorer; only R77 archive,
# protocol path, and output receipt identities change. Scoring arithmetic is unchanged.
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

W, H = 1280, 720
ARMS = ('native_decay', 'constant_many')
VIEWS = ('original', 'two_view')
COUNT_KEYS = ('gold_count', 'prediction_count', 'tp', 'fn', 'fp', 'duplicate_fp', 'other_fp',
              'visible_endpoints', 'returned_endpoints', 'missing_endpoints')
checks = Counter()
maximum_float_difference = 0.0


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith('.gz') else data)


def save(path, obj):
    data = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    Path(path).write_bytes(gzip.compress(data, mtime=0) if str(path).endswith('.gz') else data)


def equal(observed, saved, label):
    global maximum_float_difference
    if isinstance(saved, dict):
        assert isinstance(observed, dict) and set(observed) == set(saved), (label, 'keys', set(observed)^set(saved))
        for k in saved:
            equal(observed[k], saved[k], label+'/'+str(k))
    elif isinstance(saved, list):
        assert isinstance(observed, list) and len(observed) == len(saved), (label, 'length')
        for i, (a, b) in enumerate(zip(observed, saved)):
            equal(a, b, label+'/'+str(i))
    elif isinstance(saved, float):
        delta = abs(float(observed)-saved)
        maximum_float_difference = max(maximum_float_difference, delta)
        assert delta <= 2e-11, (label, observed, saved, delta)
        checks['scalar_floats_compared'] += 1
    else:
        assert observed == saved, (label, observed, saved)
        checks['exact_scalar_values_compared'] += 1


def labels(data):
    values = []
    for line in data.decode().splitlines():
        if not line.strip():
            continue
        v = [float(x) for x in line.split()]
        assert len(v) == 11 and all(math.isfinite(x) for x in v)
        assert v[0] == 0 and v[7] in (0, 2) and v[10] in (0, 2)
        assert v[3] > 0 and v[4] > 0
        values.append({'class_id':0,
            'bbox_xyxy':[(v[1]-v[3]/2)*W,(v[2]-v[4]/2)*H,(v[1]+v[3]/2)*W,(v[2]+v[4]/2)*H],
            'keypoints':[[v[5]*W,v[6]*H,int(v[7])],[v[8]*W,v[9]*H,int(v[10])]]})
    return values


def area(box):
    return max(0., box[2]-box[0])*max(0., box[3]-box[1])


def iou(a, b):
    if a['class_id'] != b['class_id']:
        return 0.
    x, y = a['bbox_xyxy'], b['bbox_xyxy']
    inter = max(0., min(x[2],y[2])-max(x[0],y[0]))*max(0., min(x[3],y[3])-max(x[1],y[1]))
    union = area(x)+area(y)-inter
    return inter/union if union > 0 else 0.


def usable(point):
    return all(isinstance(v,(int,float)) and math.isfinite(v) for v in point) and 0 <= point[0] < W and 0 <= point[1] < H and point[2] >= .5


def reflect(rows):
    out = deepcopy(rows)
    for before, after in zip(rows,out):
        a,b,c,d = before['bbox_xyxy']
        after['bbox_xyxy'] = [W-c,b,W-a,d]
        after['keypoints'] = [[None if p[0] is None else W-p[0],p[1],p[2]] for p in reversed(before['keypoints'])]
    return out


def suppress(rows):
    order = sorted(range(len(rows)), key=lambda i:(-rows[i]['confidence'],i))
    kept, removed = [], []
    for index in order:
        owner = next((j for j in kept if iou(rows[index],rows[j]) > .7), None)
        if owner is None:
            kept.append(index)
        else:
            removed.append({'primary_prediction_id':index+1,'suppressor_primary_prediction_id':owner+1,
                'postclip_prediction_iou':iou(rows[index],rows[owner]),'prediction':deepcopy(rows[index])})
    return [{**deepcopy(rows[i]),'primary_prediction_id':i+1} for i in kept], {
        'iou_threshold':.7,'primary_prediction_count':len(rows),
        'retained_primary_prediction_ids':[i+1 for i in kept],'suppressed_predictions':removed}


def average(original, mirrored):
    out, associations = deepcopy(original), []
    matrix = np.array([[iou(a,b) for b in mirrored] for a in original], dtype=np.float64).reshape(len(original),len(mirrored))
    forward = np.argmax(matrix,axis=1) if mirrored and original else []
    backward = np.argmax(matrix,axis=0) if mirrored and original else []
    for i, p in enumerate(original):
        record = {'original_index':i,'original_prediction_id':p['primary_prediction_id'],
                  'status':'no_mutual_match','reflected_index':None}
        if mirrored and backward[forward[i]] == i and matrix[i,forward[i]] >= .5:
            j = int(forward[i])
            record.update(reflected_index=j,box_iou=float(matrix[i,j]),
                original_eligible_partners=int(np.count_nonzero(matrix[i,:]>=.5)),
                reflected_eligible_partners=int(np.count_nonzero(matrix[:,j]>=.5)))
            if not all(usable(k) for k in p['keypoints']):
                record['status'] = 'original_pair_unavailable'
            elif not all(usable(k) for k in mirrored[j]['keypoints']):
                record['status'] = 'reflected_pair_unavailable'
            else:
                record['status'] = 'averaged'
                for k in range(2):
                    for dim in range(2):
                        out[i]['keypoints'][k][dim] = (p['keypoints'][k][dim]+mirrored[j]['keypoints'][k][dim])/2
        associations.append(record)
    return out, associations


def metrics(gold, pred, tp, duplicates, visible, errors):
    ordered = np.sort(np.asarray(errors,dtype=np.float64))
    returned = len(errors)
    return {'gold_count':gold,'prediction_count':pred,'tp':tp,'fn':gold-tp,'fp':pred-tp,
        'duplicate_fp':duplicates,'other_fp':pred-tp-duplicates,'visible_endpoints':visible,
        'returned_endpoints':returned,'missing_endpoints':visible-returned,
        'endpoint_coverage':returned/visible if visible else None,
        'conditional_median_error_px':float(np.quantile(ordered,.5)) if returned else None,
        'conditional_p95_error_px':float(np.quantile(ordered,.95)) if returned else None,
        'endpoint_errors_px':errors}


def score_image(gold, predicted):
    overlaps = np.array([[iou(p,g) for g in gold] for p in predicted],dtype=np.float64).reshape(len(predicted),len(gold))
    unmatched = set(range(len(gold)))
    matches, used = [], set()
    for pi in sorted(range(len(predicted)),key=lambda i:(-predicted[i]['confidence'],i)):
        if area(predicted[pi]['bbox_xyxy']) <= 0:
            continue
        choices = [gi for gi in unmatched if overlaps[pi,gi] >= .5]
        if not choices:
            continue
        gi = min(choices,key=lambda i:(-overlaps[pi,i],i))
        unmatched.remove(gi); used.add(pi)
        matches.append({'gold_index':gi,'prediction_index':pi,'iou':float(overlaps[pi,gi])})
    extras = [i for i in range(len(predicted)) if i not in used]
    matched_gold = set(range(len(gold)))-unmatched
    duplicates = [i for i in extras if area(predicted[i]['bbox_xyxy'])>0 and any(overlaps[i,j]>=.5 for j in matched_gold)]
    errors = []
    for m in matches:
        for g,p in zip(gold[m['gold_index']]['keypoints'],predicted[m['prediction_index']]['keypoints']):
            if g[2] == 2 and usable(p):
                errors.append(math.hypot(p[0]-g[0],p[1]-g[1]))
    visible = sum(p[2] == 2 for g in gold for p in g['keypoints'])
    result = metrics(len(gold),len(predicted),len(matches),len(duplicates),visible,errors)
    result.update(matches=matches,unmatched_gold_indices=sorted(unmatched),
        unmatched_prediction_indices=extras,duplicate_prediction_indices=duplicates,
        other_fp_prediction_indices=[i for i in extras if i not in set(duplicates)])
    return result


def report(gold, predictions):
    images, cases, pooled = {}, [], []
    for identity, targets in sorted(gold.items()):
        predicted = predictions[identity]
        scores = score_image(targets,predicted)
        images[identity] = scores
        matched = {m['gold_index']:m['prediction_index'] for m in scores['matches']}
        pooled += scores['endpoint_errors_px']
        for gi, target in enumerate(targets):
            pi = matched.get(gi)
            complete = all(p[2] == 2 for p in target['keypoints'])
            accepted = pi is not None and all(usable(p) for p in predicted[pi]['keypoints'])
            error = max(math.hypot(p[0]-g[0],p[1]-g[1]) for p,g in zip(predicted[pi]['keypoints'],target['keypoints'])) if complete and accepted else None
            cases.append({'image':identity,'reference_index':gi,'prediction_index':pi,
                'complete_reference':complete,'detected':pi is not None,'maximum_corner_error_px':error,
                'within5':error is not None and error<=5,'within10':error is not None and error<=10})
    counts = {k:sum(x[k] for x in images.values()) for k in COUNT_KEYS}
    aggregate = metrics(counts['gold_count'],counts['prediction_count'],counts['tp'],counts['duplicate_fp'],counts['visible_endpoints'],pooled)
    aggregate.pop('endpoint_errors_px'); aggregate['image_count'] = len(images)
    complete = [c for c in cases if c['complete_reference']]
    pairs = {'eligible':len(complete),'missed_box':sum(not c['detected'] for c in complete),
        'returned_pairs':sum(c['maximum_corner_error_px'] is not None for c in complete),
        'matched_pair_unavailable':sum(c['detected'] and c['maximum_corner_error_px'] is None for c in complete),
        'within5':sum(c['within5'] for c in complete),'within10':sum(c['within10'] for c in complete)}
    pairs['over5'] = pairs['returned_pairs']-pairs['within5']
    return {'detection':aggregate,'pairs':pairs}, images, cases


def case_id(row):
    return row['image']+'/R'+str(row['reference_index']+1).zfill(3)


def description(row, references, predictions):
    target = references[row['image']][row['reference_index']]
    p = predictions[row['image']][row['prediction_index']] if row['prediction_index'] is not None else None
    return {**row,'id':case_id(row),'reference':target,'known_corners':sum(k[2]==2 for k in target['keypoints']),
        'prediction':p,'matched_box_iou':iou(target,p) if p else None,
        'known_corner_errors_px':[math.hypot(k[0]-g[0],k[1]-g[1]) if g[2]==2 and usable(k) else None for g,k in zip(target['keypoints'],p['keypoints'])] if p else [None,None]}


def distribution(values):
    v = np.asarray(values,dtype=np.float64)
    return {'count':len(values),'mean':float(np.mean(v)),'median':float(np.median(v)),
        'p95':float(np.quantile(v,.95)),'p99':float(np.quantile(v,.99)),'max':float(np.max(v))} if len(v) else {'count':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--pack',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();ev=args.evidence.resolve();pack=args.pack.resolve();out=args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    inventory=read(ev/'inventory.json')
    for name,entry in inventory.items():
        data=(ev/name).read_bytes()
        assert len(data)==entry['bytes'] and sha_bytes(data)==entry['sha256'],name
    checks['archive_member_payloads_verified']=len(inventory)
    archive=pack/'baomai-branch-schedule-r77-results.zip'
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(inventory)+1
        assert set(z.namelist())==set(inventory)|{'inventory.json'}
        for name in z.namelist():
            assert z.read(name)==(ev/name).read_bytes(),name
    plan=read(ev/'plan.json');saved=read(ev/'summary.json')
    source=read(ev/'source.json')
    protocol=read(ev/'source/docs/thesis/evidence/branch-schedule-r77/protocol.json')
    assert plan['protocol']==protocol and saved['measurement']['protocol']==protocol['evaluation']
    assert protocol['evaluation']['box_confidence_strictly_greater']==.25
    assert protocol['evaluation']['endpoint_confidence_inclusive']==protocol['evaluation']['matching_iou_inclusive']==protocol['evaluation']['association_iou_inclusive']==.5
    assert protocol['evaluation']['native_nms_iou']==protocol['evaluation']['postclip_suppression_iou_strictly_greater']==.7
    refs, reference_files = {}, {}
    inputs=ev/'inputs/training-labels-pr158.zip'
    assert sha(inputs)==plan['PR158_archive_sha256']
    with ZipFile(inputs) as z:
        for name,descriptor in plan['references'].items():
            refs[name]={}
            for identity,item in descriptor['labels'].items():
                payload=z.read('source/'+item['path'])
                assert sha_bytes(payload)==item['sha256']
                reference_files[name+'/'+identity]={'path':'inputs/training-labels-pr158.zip::source/'+item['path'],'sha256':sha_bytes(payload)}
                refs[name][identity]=labels(payload)
            assert sum(map(len,refs[name].values()))==descriptor['objects']
    base=ev/'source/data/reviews/fronts-2026-11-29-r73'
    assert sha(base/'manifest.json')==plan['r73_manifest_sha256']
    manifest=read(base/'manifest.json');refs['r73']={}
    for identity,item in manifest['files'].items():
        data=(base/item['path']).read_bytes();assert sha_bytes(data)==item['sha256']
        refs['r73'][identity]=labels(data)
        reference_files['r73/'+identity]={'path':str((base/item['path']).relative_to(ev)),'sha256':sha_bytes(data)}
    assert sum(map(len,refs['r73'].values()))==658
    identities=sorted(refs['r73']);assert len(identities)==20
    assert all(sorted(v)==identities for v in refs.values())
    native=read(ev/'native-predictions.json.gz')
    assert set(native)==set(ARMS)
    predictions={};suppression={};associations={};mirrored_outputs={}
    for arm in ARMS:
        predictions[arm]={'original':{},'two_view':{}};suppression[arm]={};associations[arm]={};mirrored_outputs[arm]={}
        assert set(native[arm])=={'original','reflected'}
        for identity in identities:
            for view in ['original','reflected']:
                assert sorted(native[arm][view])==identities
                for p in native[arm][view][identity]:
                    assert p['class_id']==0 and all(math.isfinite(v) for v in p['bbox_xyxy'])
                    assert 0<=p['confidence']<=1 and len(p['keypoints'])==2
            original=[p for p in native[arm]['original'][identity] if p['confidence']>.25]
            mirrored=[p for p in reflect(native[arm]['reflected'][identity]) if p['confidence']>.25]
            kept,s1=suppress(original);flipped,s2=suppress(mirrored)
            averaged,links=average(kept,flipped)
            predictions[arm]['original'][identity]=kept;predictions[arm]['two_view'][identity]=averaged
            mirrored_outputs[arm][identity]=flipped
            suppression[arm][identity]={'original':s1,'reflected':s2};associations[arm][identity]=links
    equal(predictions,read(ev/'predictions.json.gz'),'predictions')
    equal(suppression,read(ev/'suppression.json.gz'),'suppression')
    equal(associations,read(ev/'associations.json.gz'),'associations')
    checks['native_records_reconstructed']=sum(len(rows) for arm in native.values() for view in arm.values() for rows in view.values())
    checks['native_branch_view_images']=80
    summaries={};per_image={};cases={};changes={};detection_changes={};flat=[]
    for reference,gold in refs.items():
        summaries[reference]={};per_image[reference]={};cases[reference]={};changes[reference]={'constant_many':{}};detection_changes[reference]={}
        for arm in ARMS:
            summaries[reference][arm]={};per_image[reference][arm]={};cases[reference][arm]={}
            for view in VIEWS:
                summary,images,states=report(gold,predictions[arm][view])
                summaries[reference][arm][view]=summary;per_image[reference][arm][view]=images;cases[reference][arm][view]=states
                d,p=summary['detection'],summary['pairs']
                flat.append({'reference':reference,'arm':arm,'view':view,'fronts':d['gold_count'],'matches':d['tp'],
                    'misses':d['fn'],'extras':d['fp'],'duplicates':d['duplicate_fp'],'pair5':p['within5'],'pair10':p['within10'],'pair_denominator':p['eligible'],
                    'known_corner_groups':{str(k):{'fronts':sum(sum(x[2]==2 for x in t['keypoints'])==k for ts in gold.values() for t in ts),
                        'matched':sum(s['detected'] and sum(x[2]==2 for x in gold[s['image']][s['reference_index']]['keypoints'])==k for s in states)} for k in range(3)}})
        for view in VIEWS:
            old,new=cases[reference]['native_decay'][view],cases[reference]['constant_many'][view]
            assert [case_id(c) for c in old]==[case_id(c) for c in new]
            for threshold in (5,10):
                key='within'+str(threshold)
                gains=[case_id(b) for a,b in zip(old,new) if not a[key] and b[key]]
                losses=[case_id(a) for a,b in zip(old,new) if a[key] and not b[key]]
                changes[reference]['constant_many'].setdefault(view,{})[str(threshold)]={'gained':len(gains),'lost':len(losses),'gained_ids':gains,'lost_ids':losses}
            detection_changes[reference][view]={'gained':[case_id(b) for a,b in zip(old,new) if not a['detected'] and b['detected']],
                'lost':[case_id(a) for a,b in zip(old,new) if a['detected'] and not b['detected']]}
    equal(summaries,saved['measurement']['references'],'aggregate_metrics')
    equal(per_image,read(ev/'per-image.json.gz'),'per_image')
    equal(cases,read(ev/'cases.json.gz'),'reference_cases')
    equal(changes,saved['measurement']['paired_changes'],'paired_changes')
    equal(detection_changes['r73'],saved['measurement']['r73_detection_changes'],'r73_detection_changes')
    checks['reference_output_comparisons']=16;checks['reference_image_scores']=320
    checks['reference_case_rows']=sum(len(rows) for refs_ in cases.values() for arm_ in refs_.values() for rows in arm_.values())
    diagnostics={}
    for arm in ARMS:
        diagnostics[arm]={}
        for view in VIEWS:
            row=next(x for x in flat if x['reference']=='r73' and x['arm']==arm and x['view']==view)
            diagnostics[arm][view]={'known_corner_groups':row['known_corner_groups'],
                'invalid_outputs':sum(area(p['bbox_xyxy'])<=0 for ps in predictions[arm][view].values() for p in ps),
                'empty_image_outputs':sum(len(predictions[arm][view][i]) for i,g in refs['r73'].items() if not g)}
    equal(diagnostics,saved['measurement']['r73_diagnostics'],'r73_diagnostics')
    primary_changes={};continuous={};detailed={}
    for view in VIEWS:
        primary_changes[view]=[];continuous[view]={}
        old,new=cases['r73']['native_decay'][view],cases['r73']['constant_many'][view]
        for arm in ARMS:
            errors=[c['maximum_corner_error_px'] for c in cases['r73'][arm][view] if c['maximum_corner_error_px'] is not None]
            continuous[view][arm]=distribution(errors)
        deltas=[]
        for a,b in zip(old,new):
            if a['maximum_corner_error_px'] is not None and b['maximum_corner_error_px'] is not None:
                deltas.append(b['maximum_corner_error_px']-a['maximum_corner_error_px'])
            if a['detected']!=b['detected'] or a['within5']!=b['within5'] or a['within10']!=b['within10']:
                da=description(a,refs['r73'],predictions['native_decay'][view]);db=description(b,refs['r73'],predictions['constant_many'][view])
                record={'id':case_id(a),'native_decay':da,'constant_many':db,
                    'detection_change':'gain' if not a['detected'] and b['detected'] else 'loss' if a['detected'] and not b['detected'] else 'unchanged',
                    'five_pixel_change':'gain' if not a['within5'] and b['within5'] else 'loss' if a['within5'] and not b['within5'] else 'unchanged'}
                if da['prediction'] and db['prediction']:
                    p,q=da['prediction'],db['prediction']
                    record['matched_boxes_cross_arm_iou']=iou(p,q)
                    record['endpoint_movement_px']=[math.hypot(p['keypoints'][k][0]-q['keypoints'][k][0],p['keypoints'][k][1]-q['keypoints'][k][1]) for k in range(2)]
                    allp=predictions['native_decay'][view][a['image']];allq=predictions['constant_many'][view][a['image']]
                    bestq=max(range(len(allq)),key=lambda j:(iou(p,allq[j]),-j));bestp=max(range(len(allp)),key=lambda i:(iou(q,allp[i]),-i))
                    record['matched_boxes_mutual_best_across_arms']=(bestq==b['prediction_index'] and bestp==a['prediction_index'])
                for arm,state in [('native_decay',a),('constant_many',b)]:
                    target=refs['r73'][state['image']][state['reference_index']]
                    candidates=predictions[arm][view][state['image']]
                    nearest=sorted(range(len(candidates)),key=lambda i:(-iou(target,candidates[i]),-candidates[i]['confidence'],i))[:3]
                    record[arm]['highest_overlap_returned_candidates']=[{'prediction_index':i,'iou':iou(target,candidates[i]),'confidence':candidates[i]['confidence'],
                        'bbox_xyxy':candidates[i]['bbox_xyxy'],'keypoints':candidates[i]['keypoints']} for i in nearest]
                    if state['prediction_index'] is not None:
                        link=associations[arm][state['image']][state['prediction_index']]
                        record[arm]['association']=link
                        record[arm]['original_prediction']=predictions[arm]['original'][state['image']][state['prediction_index']]
                        record[arm]['reflected_prediction']=mirrored_outputs[arm][state['image']][link['reflected_index']] if link['reflected_index'] is not None else None
                primary_changes[view].append(record)
        continuous[view]['paired_delta_candidate_minus_control']=distribution(deltas)
        continuous[view]['pairs_improved']=sum(d<0 for d in deltas)
        continuous[view]['pairs_worsened']=sum(d>0 for d in deltas)
        continuous[view]['pairs_unchanged']=sum(d==0 for d in deltas)
    result={'schema':'branch-schedule-r77-independent-outcomes-v1','status':'passed','source_commit':source['commit'],
        'rows':flat,'paired_complete_pair_changes':changes,'detection_changes':detection_changes,'primary_diagnostics':diagnostics,
        'exploratory_primary_continuous_pair_errors':continuous,'development_only':True,'automatic_promotion':False}
    save(out/'summary.json',result);save(out/'primary-changed-cases.json',primary_changes)
    save(out/'reconstructed-reference-cases.json.gz',cases)
    inputs_to_bind=[ev/name for name in ['inventory.json','plan.json','summary.json','source.json','native-predictions.json.gz','predictions.json.gz','suppression.json.gz','associations.json.gz','per-image.json.gz','cases.json.gz']]
    inputs_to_bind += [archive,inputs,ev/'source/docs/thesis/evidence/branch-schedule-r77/protocol.json',base/'manifest.json']
    receipt={'schema':'branch-schedule-r77-independent-outcome-verification-v1','status':'passed','source_commit':source['commit'],
        'verifier_sha256':sha(Path(__file__)),'repository_implementations_imported':False,'torch_or_ultralytics_imported':False,
        'model_forwards':0,'optimizer_updates':0,'checks':dict(checks),'maximum_float_difference':maximum_float_difference,
        'inputs_sha256':{str(p):sha(p) for p in inputs_to_bind},'reference_files':reference_files,
        'outputs_sha256':{p.name:sha(p) for p in [out/'summary.json',out/'primary-changed-cases.json',out/'reconstructed-reference-cases.json.gz']},
        'scope':'Reconstructed full downstream results from archived native records using separate stdlib/NumPy implementation: reflection, common postclip suppression, mutual box association, corner averaging, matching, all extras/duplicates, known-corner errors, complete-pair states and paired changes for all four references.',
        'limits':['No native detector forward, native NMS kernel, training optimizer or model-state operation is rerun. Execution contract is audited separately.','Changed endpoint positions compare matched predictions across trained models, not proven identity of a decoded anchor or a causal parameter trajectory.','Continuous error and detailed changed-case analysis are exploratory diagnostics on repeatedly used development photographs.']}
    save(out/'receipt.json',receipt)
    print(json.dumps({'status':'passed','checks':dict(checks),'maximum_float_difference':maximum_float_difference,'rows':flat,'receipt':str(out/'receipt.json')},indent=2))


if __name__=='__main__':
    main()

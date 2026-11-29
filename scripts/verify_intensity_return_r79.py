#!/usr/bin/env python3
"""Independently verify the R78 returned intensity probe, without model execution."""
# Scoring primitives originate in the independent R77 replay, not the experiment
# producer. This standalone adapter reconstructs every R78 gain/checkpoint outcome.
# Imports no project scorer, Torch, OpenCV or Ultralytics.
import argparse
import ast
import csv
import subprocess
from PIL import Image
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


SOURCE_COMMIT = 'b5e4ab659c66a6632acf7d7ff1b7fece14e3c289'
NOTEBOOK_COMMIT = '2e93963fd997a29477bcf8647b18bd08f266b7f6'
RETURN_COMMIT = '2750a53ba24023fee2067fca7d98767a64f7c488'
RETURN_PATH = 'results/t4/baomai-intensity-probe-r78-t4-001'
ARCHIVE_SHA = 'c58e484b114f1792b4c5cbde19523d9c0043ac7461de73d60997c8436ee23038'
GAINS = ('0.8','1.0','1.2')
MODEL_ORDER = ('r76_native_decay','r76_constant_many','r77_native_decay','r77_constant_many')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--images',type=Path,required=True)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();ev=args.evidence.resolve();archive=args.archive.resolve();out=args.output_dir.resolve();repo=args.repo.resolve()
    out.mkdir(parents=True,exist_ok=True)
    def git(*items): return subprocess.check_output(['git',*items],cwd=repo)
    def published(commit,path): return git('show',commit+':'+path)
    assert archive.stat().st_size==9736438 and sha(archive)==ARCHIVE_SHA
    assert published(RETURN_COMMIT,RETURN_PATH+'/'+archive.name)==archive.read_bytes()
    gitfiles={}
    for name in ('README.md',archive.name):
        path=RETURN_PATH+'/'+name;b=published(RETURN_COMMIT,path)
        mode,kind,oid=git('ls-tree',RETURN_COMMIT,'--',path).decode().split()[:3]
        assert mode=='100644' and kind=='blob'
        gitfiles[path]={'git_blob':oid,'bytes':len(b),'sha256':sha_bytes(b)}
    inventory=read(ev/'inventory.json')
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==193
        assert set(z.namelist())==set(inventory)|{'inventory.json'}
        for name in z.namelist():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            b=z.read(name); assert b==(ev/name).read_bytes()
            if name!='inventory.json': assert inventory[name]=={'bytes':len(b),'sha256':sha_bytes(b)}
    checks['returned_git_blobs']=2;checks['archive_members_verified']=193
    source=read(ev/'source.json');proto=read(ev/'protocol.json')
    assert source['commit']==SOURCE_COMMIT
    assert source['driver_sha256']=='bccd12db8366e97d17fad42cf9bd7e49761a5b8a7461e8c5d3c545aec5f29c88'
    assert proto==json.loads(published(SOURCE_COMMIT,'docs/thesis/evidence/intensity-probe-r78/protocol.json'))
    assert proto['gains']==list(GAINS) and proto['image_geometry']==[W,H]
    assert proto['inference']['imgsz']==1280 and proto['inference']['conf']==.25 and proto['inference']['iou']==.7
    for path,h in source['files_sha256'].items():
        b=(ev/'source'/path).read_bytes(); assert sha_bytes(b)==h and b==published(SOURCE_COMMIT,path),path
    published_scripts=set(git('ls-tree','--name-only',SOURCE_COMMIT+':scripts').decode().splitlines())
    pending={'run_intensity_probe_r78.py','build_intensity_probe_r78_notebook.py','validate_intensity_probe_r78.py'};seen=set()
    while pending:
        name=pending.pop()
        if name in seen: continue
        seen.add(name);path=ev/'source/scripts'/name;assert path.is_file()
        for node in ast.walk(ast.parse(path.read_text())):
            mods=[x.name for x in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for mod in mods:
                candidate=mod.split('.')[0]+'.py'
                if candidate in published_scripts:pending.add(candidate)
    assert set(source['files_sha256'])=={'scripts/'+x for x in seen}|{'docs/thesis/evidence/intensity-probe-r78/protocol.json'}
    checks['published_source_files_verified']=len(source['files_sha256']);checks['source_scripts_in_closure']=len(seen)
    notebook=published(NOTEBOOK_COMMIT,'notebooks/baomai_intensity_probe_r78.ipynb')
    assert sha_bytes(notebook)=='09d73d70ec61be7ce9981413567a74c3bfffc39ac45022e797505cee8108ec3e'
    plans={};archived={};expected_models={};input_bindings={}
    for name,d in proto['returns'].items():
        q=ev/'inputs'/name
        assert sha(q/'return-manifest.json')==d['manifest_sha256']
        manifest=read(q/'return-manifest.json');assert manifest['evidence_sha256']==d['evidence_sha256'] and manifest['status']=='completed'
        for member,h in d['members'].items(): assert sha(q/member)==h
        plans[name]=read(q/'plan.json');archived[name]=read(q/'native-predictions.json.gz')
        assert read(q/'summary.json')['model_sha256']==d['models']
        for arm,h in d['models'].items():
            expected_models[name+'_'+arm]=h
            model=manifest['models'][arm];assert model['model_sha256']==h and model['model_file']==arm+'-last.pt'
            assert sum(part['member_bytes'] for part in model['parts'])==model['model_bytes']
        for f in q.iterdir():input_bindings[f.relative_to(ev).as_posix()]=sha(f)
    rows=[r for r in plans['r76']['roles']['native_decay'] if r['split']=='val']
    assert rows==[r for r in plans['r77']['roles']['native_decay'] if r['split']=='val']
    assert plans['r76']['references']==plans['r77']['references']
    ids=sorted(r['id'] for r in rows);assert len(ids)==len(set(ids))==20
    manifest=read(ev/'inputs/r73-manifest.json');assert sha(ev/'inputs/r73-manifest.json')==proto['references']['r73_manifest_sha256']
    descriptors={k:v['labels'] for k,v in plans['r76']['references'].items()}
    descriptors['r73']={i:{'path':'data/reviews/fronts-2026-11-29-r73/'+r['path'],'sha256':r['sha256']} for i,r in manifest['files'].items()}
    refs={}
    for reference,items in descriptors.items():
        refs[reference]={}
        for identity,item in items.items():
            path='inputs/reference-files/'+item['path'];b=(ev/path).read_bytes();assert sha_bytes(b)==item['sha256']
            refs[reference][identity]=labels(b);input_bindings[path]=sha_bytes(b)
        assert sorted(refs[reference])==ids and sum(map(len,refs[reference].values()))==proto['references']['counts'][reference]
    checks['reference_label_files_verified']=80
    if args.model_dir:
        for key,h in expected_models.items():assert sha(args.model_dir/(key+'.pt'))==h
        checks['local_checkpoint_hashes_verified_without_unpickling']=4
    saved=read(ev/'summary.json');native=read(ev/'native-predictions.json.gz');returned_details=read(ev/'replay-details.json.gz')
    assert saved['status']=='completed' and saved['interpretation_allowed'] is True and saved['training'] is False
    assert saved['automatic_promotion'] is False and saved['development_only'] is True and saved['fresh_inference'] is True
    assert saved['model_sha256']==expected_models and set(native)==set(MODEL_ORDER)
    gates=read(ev/'baseline-gates.json')
    for model in MODEL_ORDER:
        name,arm=model.split('_',1);assert native[model]['1.0']==archived[name][arm]
        assert gates[model]=={'passed':True,'exact_json_equal':True,'maximum_drift':{k:0. for k in proto['identity_tolerances']},'tolerances':proto['identity_tolerances'],'failures':[]}
    checks['exact_identity_checkpoint_controls']=4
    expected_calls=[]
    for model in MODEL_ORDER:
        for identity in ids:
            for view in ('original','reflected'):expected_calls.append([model,'1.0',view,identity])
    for model in MODEL_ORDER:
        for gain in ('0.8','1.2'):
            for identity in ids:
                for view in ('original','reflected'):expected_calls.append([model,gain,view,identity])
    assert read(ev/'calls.json')==expected_calls and len(expected_calls)==saved['inference_calls']==480
    checks['ordered_inference_call_records']=480;checks['identity_calls_before_treatment']=160
    runtime=read(ev/'runtime.json')
    assert runtime['inference']==proto['inference'] and runtime['inference_sources_verified']==proto['inference_source_sha256']
    assert runtime['tf32'] is False and runtime['cudnn_benchmark'] is False and runtime['cudnn_deterministic'] is True
    assert all(runtime['packages'][k]==v for k,v in proto['packages'].items())
    photo=read(ev/'photometry.json');computed_photo={g:{} for g in GAINS}
    image_bindings={}
    for row in rows:
        path=args.images/(row['id']+'.png');assert sha(path)==row['image_sha256'];image_bindings[row['id']]=sha(path)
        rgb=np.asarray(Image.open(path).convert('RGB'),dtype=np.uint8);a=np.ascontiguousarray(rgb[:,:,::-1]);assert a.shape==(H,W,3)
        for gain in GAINS:
            values=a.astype(np.float64)*float(gain);low=values<0;high=values>255
            b=a.copy() if gain=='1.0' else np.clip(np.rint(values),0,255).astype(np.uint8)
            m={'gain':gain,'channel_values':int(a.size),'pixels':W*H,'clipped_low_channel_fraction':float(low.mean()),'clipped_high_channel_fraction':float(high.mean()),'clipped_any_pixel_fraction':float(np.any(low|high,axis=2).mean()),'original_zero_channel_fraction':float((a==0).mean()),'original_255_channel_fraction':float((a==255).mean()),'output_zero_channel_fraction':float((b==0).mean()),'output_255_channel_fraction':float((b==255).mean()),'decoded_bgr_sha256':sha_bytes(a.tobytes()),'transformed_bgr_sha256':sha_bytes(b.tobytes())}
            computed_photo[gain][row['id']]=m
    equal(computed_photo,photo,'photometry');checks['original_image_hashes_verified']=20;checks['pixel_transforms_reconstructed']=60
    flat=[];all_measurements={};all_cases={};changes=[];predictions_by_model={};all_per_image={}
    for model in MODEL_ORDER:
        assert set(native[model])==set(GAINS)
        predictions={};suppression={};associations={}
        for gain in GAINS:
            predictions[gain]={'original':{},'two_view':{}};suppression[gain]={};associations[gain]={}
            assert set(native[model][gain])=={'original','reflected'}
            for identity in ids:
                for view in ('original','reflected'):
                    assert sorted(native[model][gain][view])==ids
                    for p in native[model][gain][view][identity]:
                        assert p['class_id']==0 and all(math.isfinite(v) for v in p['bbox_xyxy'])
                        assert 0<=p['confidence']<=1 and len(p['keypoints'])==2
                        checks['native_records_reconstructed']+=1
                kept,s1=suppress([p for p in native[model][gain]['original'][identity] if p['confidence']>.25])
                flipped,s2=suppress([p for p in reflect(native[model][gain]['reflected'][identity]) if p['confidence']>.25])
                averaged,links=average(kept,flipped)
                predictions[gain]['original'][identity]=kept;predictions[gain]['two_view'][identity]=averaged
                suppression[gain][identity]={'original':s1,'reflected':s2};associations[gain][identity]=links
        equal(predictions,returned_details[model]['predictions'],model+'/predictions')
        equal(suppression,returned_details[model]['suppression'],model+'/suppression')
        equal(associations,returned_details[model]['associations'],model+'/associations')
        equal(native[model],returned_details[model]['native-predictions'],model+'/raw_native_copy')
        measurement={'protocol':proto['scoring'],'baseline_arm':'1.0','primary_reference':'r73','references':{},'paired_changes':{},'detection_changes':{}}
        cases_by_ref={};images_by_ref={}
        for reference,gold in refs.items():
            measurement['references'][reference]={};measurement['paired_changes'][reference]={};measurement['detection_changes'][reference]={};cases_by_ref[reference]={};images_by_ref[reference]={}
            for gain in GAINS:
                measurement['references'][reference][gain]={};measurement['detection_changes'][reference][gain]={};cases_by_ref[reference][gain]={};images_by_ref[reference][gain]={}
                for view in VIEWS:
                    summary,images,states=report(gold,predictions[gain][view]);errors=[c['maximum_corner_error_px'] for c in states if c['maximum_corner_error_px'] is not None]
                    summary['mean_maximum_corner_error_px']=math.fsum(errors)/len(errors) if errors else None
                    summary['mean_maximum_corner_error_denominator']=len(errors)
                    summary['known_corner_groups']={str(k):{'fronts':sum(sum(p[2]==2 for p in gold[c['image']][c['reference_index']]['keypoints'])==k for c in states),'missed':sum(not c['detected'] and sum(p[2]==2 for p in gold[c['image']][c['reference_index']]['keypoints'])==k for c in states)} for k in (0,1,2)}
                    measurement['references'][reference][gain][view]=summary;cases_by_ref[reference][gain][view]=states;images_by_ref[reference][gain][view]=images
                    d,q=summary['detection'],summary['pairs']
                    flat.append({'model':model,'reference':reference,'gain':gain,'view':view,'fronts':d['gold_count'],'matches':d['tp'],'misses':d['fn'],'extras':d['fp'],'duplicates':d['duplicate_fp'],'other_extras':d['other_fp'],'pair5':q['within5'],'pair10':q['within10'],'pair_denominator':q['eligible'],'returned_pairs':q['returned_pairs'],'mean_pair_max_error_px':summary['mean_maximum_corner_error_px'],'known_corner_groups':summary['known_corner_groups'],'invalid_outputs':sum(area(p['bbox_xyxy'])<=0 for ps in predictions[gain][view].values() for p in ps),'empty_image_outputs':sum(len(predictions[gain][view][i]) for i,g in gold.items() if not g)})
            for gain in GAINS:
                if gain!='1.0':measurement['paired_changes'][reference][gain]={}
                for view in VIEWS:
                    old,new=cases_by_ref[reference]['1.0'][view],cases_by_ref[reference][gain][view]
                    assert [case_id(x) for x in old]==[case_id(x) for x in new]
                    measurement['detection_changes'][reference][gain][view]={'gained':[case_id(b) for a,b in zip(old,new) if not a['detected'] and b['detected']],'lost':[case_id(a) for a,b in zip(old,new) if a['detected'] and not b['detected']]}
                    if gain=='1.0':continue
                    measurement['paired_changes'][reference][gain][view]={}
                    for tolerance in (5,10):
                        key='within'+str(tolerance);gained=[case_id(b) for a,b in zip(old,new) if not a[key] and b[key]];lost=[case_id(a) for a,b in zip(old,new) if a[key] and not b[key]]
                        measurement['paired_changes'][reference][gain][view][str(tolerance)]={'gained':len(gained),'lost':len(lost),'gained_ids':gained,'lost_ids':lost}
                    if reference=='r73':
                        for a,b in zip(old,new):
                            if all(a[k]==b[k] for k in ('detected','within5','within10')):continue
                            da=description(a,gold,predictions['1.0'][view]);db=description(b,gold,predictions[gain][view])
                            for state,g in ((da,'1.0'),(db,gain)):
                                target=state['reference'];ps=predictions[g][view][state['image']]
                                nearest=sorted(range(len(ps)),key=lambda i:(-iou(target,ps[i]),-ps[i]['confidence'],i))[:3]
                                state['highest_overlap_retained']=[{'prediction_index':i,'iou':iou(target,ps[i]),'prediction':ps[i]} for i in nearest]
                            changes.append({'model':model,'gain':gain,'view':view,'id':case_id(a),'baseline':da,'changed':db,'detection_change':'gain' if not a['detected'] and b['detected'] else 'loss' if a['detected'] and not b['detected'] else 'unchanged','five_pixel_change':'gain' if not a['within5'] and b['within5'] else 'loss' if a['within5'] and not b['within5'] else 'unchanged','ten_pixel_change':'gain' if not a['within10'] and b['within10'] else 'loss' if a['within10'] and not b['within10'] else 'unchanged'})
        equal(cases_by_ref,returned_details[model]['cases'],model+'/cases')
        equal(images_by_ref,returned_details[model]['per-image'],model+'/per_image')
        equal(measurement,saved['measurement'][model],model+'/measurement')
        all_measurements[model]=measurement;all_cases[model]=cases_by_ref;all_per_image[model]=images_by_ref;predictions_by_model[model]=predictions
    checks['native_checkpoint_gain_view_images']=480;checks['reference_output_comparisons']=len(flat);checks['reference_image_scores']=len(flat)*20
    checks['reference_case_rows']=sum(len(c) for m in all_cases.values() for r in m.values() for g in r.values() for c in g.values())
    clipping_summary={gain:{'min_pixel_fraction':min(x['clipped_any_pixel_fraction'] for x in rows.values()),'max_pixel_fraction':max(x['clipped_any_pixel_fraction'] for x in rows.values()),'mean_pixel_fraction':sum(x['clipped_any_pixel_fraction'] for x in rows.values())/len(rows),'mean_channel_fraction':sum(x['clipped_high_channel_fraction'] for x in rows.values())/len(rows)} for gain,rows in computed_photo.items()}
    missed_sets={(model,gain):{case_id(c) for c in all_cases[model]['r73'][gain]['original'] if not c['detected']} for model in MODEL_ORDER for gain in GAINS}
    persistent={'all_four_identity_controls':sorted(set.intersection(*(v for (m,g),v in missed_sets.items() if g=='1.0'))),'all_twelve_model_gain_conditions':sorted(set.intersection(*missed_sets.values()))}
    output={'schema':'intensity-probe-r78-independent-outcomes-v1','status':'passed','source_commit':SOURCE_COMMIT,'return_commit':RETURN_COMMIT,'rows':flat,'measurement':all_measurements,'clipping_summary':clipping_summary,'persistent_primary_misses':persistent,'development_only':True,'automatic_promotion':False}
    save(out/'independent-outcome-summary.json',output);save(out/'independent-primary-changed-cases.json',changes);save(out/'independent-reference-cases.json.gz',all_cases)
    columns=['model','gain','view','fronts','matches','misses','extras','duplicates','other_extras','pair5','pair10','pair_denominator','returned_pairs','mean_pair_max_error_px']
    with (out/'primary-matrix.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');writer.writeheader();writer.writerows({k:r[k] for k in columns} for r in flat if r['reference']=='r73')
    retained=['baseline-gates.json','calls.json','protocol.json','source.json','runtime.json','photometry.json','inventory.json','summary.json','native-predictions.json.gz']
    for name in retained:(out/name).write_bytes((ev/name).read_bytes())
    output_names=retained+['independent-outcome-summary.json','independent-primary-changed-cases.json','independent-reference-cases.json.gz','primary-matrix.csv']
    receipt={'schema':'intensity-probe-r78-independent-verification-v1','status':'passed','return_commit':RETURN_COMMIT,'source_commit':SOURCE_COMMIT,'notebook_commit':NOTEBOOK_COMMIT,'notebook_sha256':sha_bytes(notebook),'archive':{'name':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),'members':193},'git_files':gitfiles,'verifier_sha256':sha(Path(__file__)),'producer_or_project_scorer_imported':False,'torch_ultralytics_cv2_imported':False,'model_forwards':0,'optimizer_updates':0,'checks':dict(checks),'maximum_float_difference':maximum_float_difference,'source_files_sha256':source['files_sha256'],'input_files_sha256':input_bindings,'original_images_sha256':image_bindings,'returned_evidence_sha256':{name:sha(ev/name) for name in retained+['replay-details.json.gz']},'outputs_sha256':{name:sha(out/name) for name in output_names},'limits':['Recorded native detector outputs are replayed, not detector execution or native NMS kernels. The call log and pinned source document the returned 480 inference calls.','The compact return omits weights and photographs. Original image bytes and optional local reconstructed checkpoint hashes are verified separately without unpickling.','Repeated development photographs and four related checkpoints do not provide independent new-capture evidence. Gain changes alter encoded appearance and clipping, not measured physical illumination.','Reference ownership of unmatched predictions cannot be inferred solely from greatest IoU.']}
    save(out/'independent-validation.json',receipt)
    print(json.dumps({'status':'passed','checks':dict(checks),'maximum_float_difference':maximum_float_difference,'primary_rows':[r for r in flat if r['reference']=='r73'],'clipping_summary':clipping_summary,'receipt':str(out/'independent-validation.json')},indent=2))


if __name__=='__main__':
    main()

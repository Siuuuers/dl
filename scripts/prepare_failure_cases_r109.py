#!/usr/bin/env python3
"""Normalize all current supplied-start misses and extras for an image-led atlas.

No model calls, matching changes, label changes or new output rule. Dense raw
candidates are mapped from the saved FP32 tensors and explicitly distinguished
from returned predictions. The eight misses and 28 extras are never subsampled.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def load(path):
    p = Path(path)
    data = p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix == '.gz' else data)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iou(a, b):
    overlap = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    denominator = max(0., a[2]-a[0])*max(0., a[3]-a[1]) + max(0., b[2]-b[0])*max(0., b[3]-b[1]) - overlap
    return overlap/denominator if denominator > 0 else 0.


def reference_rows(path, image):
    result = []
    for n, line in enumerate(Path(path).read_text().splitlines()):
        f = list(map(float, line.split()))
        if not f:
            continue
        assert len(f) == 11
        cx, cy, w, h = f[1:5]
        box = [(cx-w/2)*1280, (cy-h/2)*720, (cx+w/2)*1280, (cy+h/2)*720]
        result.append({'id':f'{image}/R{n+1:03d}', 'class_id':int(f[0]), 'bbox_xyxy':box,
                       'keypoints':[[f[5]*1280,f[6]*720,int(f[7])], [f[8]*1280,f[9]*720,int(f[10])]],
                       'known_corners':int(f[7]>0)+int(f[10]>0)})
    return result


def raw_record(archive, role, image, anchor):
    values = archive[f'{role}/one2one/{image}/decoded'][0,:,anchor].copy()
    assert values.shape == (11,) and values.dtype == np.float32
    values[[1,3,6,9]] -= np.float32(8)
    values[[0,2,5,8]] = np.clip(values[[0,2,5,8]],0,1280)
    values[[1,3,6,9]] = np.clip(values[[1,3,6,9]],0,720)
    return {'anchor':int(anchor),'class_id':0,'bbox_xyxy':values[:4].tolist(),
            'confidence':float(values[4]),'keypoints':values[5:].reshape(2,3).tolist()}


def crop_for(boxes):
    x0, y0 = min(x[0] for x in boxes), min(x[1] for x in boxes)
    x1, y1 = max(x[2] for x in boxes), max(x[3] for x in boxes)
    w, h = max(170.,(x1-x0)*1.5), max(100.,(y1-y0)*1.8)
    cx, cy = (x0+x1)/2, (y0+y1)/2
    return [max(0,math.floor(cx-w/2)),max(0,math.floor(cy-h/2)),
            min(1280,math.ceil(cx+w/2)),min(720,math.ceil(cy+h/2))]


def prepare(repo, returned, output):
    paths = {'details':returned/'evaluation/details.json.gz',
             'dense':returned/'evaluation/native-stage-arrays.npz',
             'manifest':returned/'references/r102/manifest.json',
             'stage':repo/'docs/thesis/evidence/initialization-return-r105/cases-stage-ledger.json',
             'extras':repo/'docs/thesis/evidence/initialization-return-r105/cases-extra-ledger.json',
             'geometry':repo/'docs/thesis/evidence/quality-extent-r106/geometry-ledger.json.gz'}
    details, manifest = load(paths['details']), load(paths['manifest'])
    stages = {(r['role'],r['reference_id']):r for r in load(paths['stage']) if r['head']=='one2one'}
    extras = [r for r in load(paths['extras']) if r['head']=='one2one']
    geometry = {r['reference_id']:r for r in load(paths['geometry'])['references']}
    images, case_lookup = {}, {}
    for role in ('reference','candidate'):
        case_lookup[role] = {r['reference_id']:r for r in details['references']['r102'][role]['one2one']['cases']}
    raw = np.load(paths['dense'],allow_pickle=False)
    for image, meta in sorted(manifest['files'].items()):
        labels = returned/'references/r102'/meta['path']
        assert sha(labels) == meta['sha256']
        refs = reference_rows(labels,image)
        models = {}
        for role in ('reference','candidate'):
            predictions = details['predictions'][role]['one2one'][image]
            anchors = details['final_anchor_ids'][role]['one2one'][image]
            categories = {r['anchor']:r['category'] for r in extras if r['role']==role and r['image']==image}
            records = []
            for anchor,pred in zip(anchors,predictions):
                dense = raw_record(raw,role,image,anchor)
                assert dense['bbox_xyxy']==pred['bbox_xyxy'] and dense['keypoints']==pred['keypoints'] and dense['confidence']==pred['confidence']
                records.append({'anchor':anchor,**pred,'category':categories.get(anchor,'matched'),'returned':True})
            models[role] = {'label':'Supplied cassette start' if role=='reference' else 'Generic pose start',
                            'predictions':records,
                            'reference_cases':{r['id']:case_lookup[role][r['id']] for r in refs}}
        images[image] = {'width':1280,'height':720,'image_file':image+'.png','image_sha256':meta['image_sha256'],
                         'reference_label_sha256':meta['sha256'],'references':refs,'models':models}
    def prediction(role,image,anchor,state='raw diagnostic candidate'):
        found = [p for p in images[image]['models'][role]['predictions'] if p['anchor']==anchor]
        if found:
            return {**found[0],'display_state':'final '+found[0]['category']}
        return {**raw_record(raw,role,image,anchor),'returned':False,'category':'raw','display_state':state}
    def generic_compare(image,ref,primary):
        if ref:
            m=case_lookup['candidate'][ref['id']]
            if m['detected']:
                return prediction('candidate',image,m['anchor'])
            g=geometry[ref['id']]['outputs']['candidate']['one2one']['highest_score_eligible']
            return prediction('candidate',image,g['anchor'],'raw eligible; reference remains missed') if g else None
        rows=images[image]['models']['candidate']['predictions']
        if not rows:return None
        p=max(rows,key=lambda r:(iou(r['bbox_xyxy'],primary['bbox_xyxy']),-r['anchor']))
        overlap=iou(p['bbox_xyxy'],primary['bbox_xyxy'])
        return {**p,'display_state':f'final {p["category"]}; nearest box by mutual IoU {overlap:.3f}'} if overlap>0 else None
    cases=[]
    misses=sorted([r for r in case_lookup['reference'].values() if not r['detected']],key=lambda r:r['reference_id'])
    assert len(misses)==8
    for m in misses:
        rid=m['reference_id'];image=m['image']; ref=next(r for r in images[image]['references'] if r['id']==rid)
        stage=stages[('reference',rid)]
        eligible=[r for r in stage['selected_candidates'] if r['eligible']]
        selected=min(eligible,key=lambda r:(-r['score'],r['anchor']))
        p=prediction('reference',image,selected['anchor'],'raw eligible; '+stage['diagnostic_stage'])
        assert p['bbox_xyxy']==selected['bbox_xyxy'] and p['confidence']==selected['score']
        related=[]
        for b in selected['blockers']:
            if b.get('final_selected'):
                related.append(prediction('reference',image,b['anchor'],'suppression competitor'))
        gen=generic_compare(image,ref,p)
        boxes=[ref['bbox_xyxy'],p['bbox_xyxy']]+[r['bbox_xyxy'] for r in related]
        if gen:boxes.append(gen['bbox_xyxy'])
        cases.append({'key':'miss_'+rid.replace('/','_'),'kind':'miss','image':image,'reference_id':rid,
                      'focus_reference':ref,'primary':p,'related_primary':related,'generic':gen,
                      'stage':stage['diagnostic_stage'],'source_stage_record':stage,
                      'primary_reference_iou':iou(p['bbox_xyxy'],ref['bbox_xyxy']),'crop_xyxy':crop_for(boxes)})
    selected_extras=sorted([r for r in extras if r['role']=='reference'],key=lambda r:(r['category']!='duplicate',r['image'],r['anchor']))
    assert len(selected_extras)==28
    for x in selected_extras:
        image=x['image']; p=prediction('reference',image,x['anchor']);ref=None
        if x['maximum_reference_iou']>0:
            ref=next(r for r in images[image]['references'] if r['id']==x['maximum_overlap_reference_id'])
        related=[]
        if x['category']=='duplicate':
            assert x['duplicate_owners']
            rid=x['duplicate_owners'][0]
            ref=next(r for r in images[image]['references'] if r['id']==rid)
            related.append(prediction('reference',image,case_lookup['reference'][rid]['anchor']))
        elif ref and case_lookup['reference'][ref['id']]['detected']:
            related.append(prediction('reference',image,case_lookup['reference'][ref['id']]['anchor']))
        gen=generic_compare(image,ref,p)
        boxes=[p['bbox_xyxy']]+([ref['bbox_xyxy']] if ref else [])+[r['bbox_xyxy'] for r in related]
        if gen:boxes.append(gen['bbox_xyxy'])
        cases.append({'key':f'extra_{image}_A{x["anchor"]}','kind':x['category'],'image':image,
                      'reference_id':ref['id'] if ref else None,'focus_reference':ref,'primary':p,
                      'related_primary':related,'generic':gen,'stage':'retained '+x['category']+' output',
                      'source_extra_record':x,'primary_reference_iou':x['maximum_reference_iou'],
                      'crop_xyxy':crop_for(boxes)})
    assert len(cases)==36 and len({r['key'] for r in cases})==36
    data={'schema':'r109-complete-primary-failure-atlas-v1','reference':'R102','development_only':True,
          'source_parent_commit':'104d840d9e4226427e66b4c0a22fa64d915df1c9',
          'counts':{'misses':8,'duplicate_extras':2,'other_extras':26,'cases':36,'reference_fronts':658,'complete_pairs':583},
          'policy':{'score_strictly_above':.25,'matching_iou_inclusive':.50,'additional_nms_iou_strictly_above':.50,'point_confidence_inclusive':.50},
          'images':images,'cases':cases,'source_sha256':{k:sha(p) for k,p in paths.items()},
          'preparer_sha256':sha(__file__),'model_calls':0,'recognition_evaluations':0,'annotation_changes':0,
          'limitations':['All cases are reused development material.','A raw eligible candidate is not a returned detection.',
                         'Reference overlap and mutual prediction overlap do not establish physical ownership.',
                         'Unknown reference corners remain unknown; predicted low-confidence points are shown only as predictions.']}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'output':str(output),'sha256':sha(output),'cases':len(cases),'counts':data['counts']}))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--return-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();prepare(args.repo,args.return_root,args.output)

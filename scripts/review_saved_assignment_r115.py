#!/usr/bin/env python3
"""Bounded retained-array review of R115; no native assigner or model calls."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np


def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter) if inter else 0.


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepared',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    result=read(args.prepared/'results.json');protocol=read(args.prepared/'protocol.json')
    freeze=read(args.prepared/'freeze.json')
    assert sha(args.prepared/'protocol.json')==freeze['protocol_sha256']==result['protocol_sha256']
    assert sha(args.prepared/'cohort.json')==freeze['cohort_sha256']==result['cohort_sha256']
    assert result['counters']=={k:v for k,v in protocol['budget'].items()if k!='conditions'}
    for name,h in result['artifacts'].items():assert sha(args.prepared/name)==h,name
    assert len(result['native_numpy_checks'])==80
    assert all(r['foreground_and_owner_exact'] and r['center_and_final_masks_exact']for r in result['native_numpy_checks'])
    rows=read(args.prepared/'all-reference-assignments.json.gz')
    probes=read(args.prepared/'highlighted-probes.json.gz')
    details=read(args.evidence/'evaluation/details.json.gz')
    manifest=read(args.evidence/'references/r111/manifest.json')
    gold={}
    for image,item in manifest['files'].items():
        path=args.evidence/'references/r111'/item['path'];assert sha(path)==item['sha256']
        gold[image]=[]
        for line in path.read_text().splitlines():
            if not line.strip():continue
            v=list(map(float,line.split()));x,y,w,h=v[1:5]
            gold[image].append({'box':[(x-w/2)*1280,(y-h/2)*720,(x+w/2)*1280,(y+h/2)*720],
                                'known':int(v[7]>0)+int(v[10]>0)})
    assert len(rows)==2664 and len(probes)==172
    indexed={(r['role'],r['condition'],r['reference_id']):r for r in rows};assert len(indexed)==len(rows)
    group=defaultdict(list);checked_anchors=0;max_iou_error=0.
    with np.load(args.prepared/'assignment-arrays.npz',allow_pickle=False)as stored, np.load(args.evidence/'evaluation/native-stage-arrays.npz',allow_pickle=False)as original:
        cached={}
        for role in ('candidate','reference'):
            for image in gold:
                cached[role,image]=original[f'{role}/one2one/{image}/decoded'][0]
        for role in ('candidate','reference'):
            for condition in ('native_pose','single_corner_ciou'):
                for image,targets in gold.items():
                    prefix=f'{role}/{condition}/{image}'
                    fg,owner,q=(stored[prefix+'/'+k]for k in ('fg','owner','q'))
                    assert int(fg.sum())==len(targets)
                    decoded=cached[role,image]
                    for gi,target in enumerate(targets):
                        identity=f'{image}/R{gi+1:03}'
                        row=indexed[role,condition,identity]
                        assert row['known_corners']==target['known'] and len(row['assigned'])==1
                        assigned=row['assigned'][0];a=assigned['anchor']
                        assert bool(fg[a]) and int(owner[a])==gi and assigned['quality_target']==float(q[a])
                        assert assigned['score']==float(decoded[4,a])
                        assert assigned['score_minus_target']==float(decoded[4,a])-float(q[a])
                        b=decoded[:4,a].copy();b[[1,3]]-=np.float32(8)
                        b[[0,2]]=np.clip(b[[0,2]],0,1280);b[[1,3]]=np.clip(b[[1,3]],0,720)
                        actual=overlap(b.astype(float).tolist(),target['box'])
                        error=abs(actual-assigned['clipped_reference_iou']);max_iou_error=max(max_iou_error,error)
                        assert error<1e-12
                        group[role,condition,target['known']].append(assigned);checked_anchors+=1
        for (role,condition,known),values in group.items():
            expected=result['groups'][role][condition][str(known)]
            assert len(values)==expected['references']==expected['references_with_assignment']
            assert sum(v['clipped_reference_iou']>=.5 for v in values)==expected['assigned_geometrically_eligible']
            assert sum(v['score']>.25 for v in values)==expected['assigned_above_current_score_gate']
            assert sum(v['score']<v['quality_target']for v in values)==expected['assigned_positive_own_logit_direction']
            assert math.isclose(statistics.fmean(v['quality_target']for v in values),expected['assigned_quality_targets']['mean'],abs_tol=1e-12)
        final_match_assignments={}
        for role in ('candidate','reference'):
            counts=Counter()
            for row in details['references']['r111'][role]['one2one']['cases']:
                if not row['detected']:continue
                prefix=f"{role}/native_pose/{row['image']}";a=row['anchor']
                fg=bool(stored[prefix+'/fg'][a]);owner=int(stored[prefix+'/owner'][a])
                counts['matched']+=1
                counts['background_match' if not fg else 'own_foreground_match' if owner==row['reference_index'] else 'other_owner_foreground_match']+=1
            final_match_assignments[role]=dict(counts)
        extra_counts={}
        for condition in ('native_pose','single_corner_ciou'):
            extras=[r for r in probes if r['role']=='candidate'and r['condition']==condition and r['category']=='extra']
            assert len(extras)==15
            for r in extras:
                prefix=f"candidate/{condition}/{r['image']}";a=r['anchor']
                assert not bool(stored[prefix+'/fg'][a]) and float(stored[prefix+'/q'][a])==0
                assert not r['observation']['native_foreground']and r['observation']['quality_target']==0
            extra_counts[condition]={'final_extras':15,'native_background':15}
    changes={}
    for role in ('candidate','reference'):
        changed=[];unchanged_zero_two=0
        for key,row in indexed.items():
            if key[:2]!=(role,'native_pose'):continue
            after=indexed[role,'single_corner_ciou',row['reference_id']]
            a,b=row['assigned'][0],after['assigned'][0]
            if row['known_corners']!=1:
                assert a['anchor']==b['anchor'] and a['quality_target']==b['quality_target'];unchanged_zero_two+=1
            if a['anchor']!=b['anchor']:
                changed.append({'reference_id':row['reference_id'],'saved_detected':row['saved_detected'],
                    'known_corners':row['known_corners'],'before_anchor':a['anchor'],'after_anchor':b['anchor'],
                    'before_iou':a['clipped_reference_iou'],'after_iou':b['clipped_reference_iou']})
        changes[role]={'changed':changed,'count':len(changed),'all_changed_iou_increases':all(v['after_iou']>v['before_iou']for v in changed),
                       'changed_detected':sum(v['saved_detected']for v in changed),'zero_two_unchanged':unchanged_zero_two}
    receipt={'schema':'r115-saved-assignment-independent-inspection-v1','passed':True,
        'script_sha256':sha(Path(__file__)),'results_sha256':sha(args.prepared/'results.json'),
        'protocol_sha256':result['protocol_sha256'],'artifact_sha256':result['artifacts'],
        'reference_rows':len(rows),'highlight_rows':len(probes),'assigned_anchors_checked':checked_anchors,
        'max_scalar_reference_iou_difference':max_iou_error,'recorded_native_numpy_max_q_difference':max(x['q_max_abs_error']for x in result['native_numpy_checks']),
        'recorded_counters':result['counters'],'final_match_assignments':final_match_assignments,
        'candidate_extra_assignments':extra_counts,'assignment_changes':changes,
        'review_native_assigner_calls':0,'review_model_calls':0,'review_new_treatments':0}
    (args.output/'saved-array-review.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:receipt[k]for k in ('passed','reference_rows','assigned_anchors_checked','max_scalar_reference_iou_difference','final_match_assignments')},indent=2))


if __name__=='__main__':
    main()

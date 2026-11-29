#!/usr/bin/env python3
"""Independently reconstruct R75 coordinate handling, selection and scoring from saved native rows."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def read(path):
    path=Path(path)
    return json.load(gzip.open(path,'rt')) if path.suffix=='.gz' else json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def overlap(a,b):
    if a['class_id']!=b['class_id']: return 0.0
    a,b=a['bbox_xyxy'],b['bbox_xyxy']
    intersection=max(0.0,min(a[2],b[2])-max(a[0],b[0]))*max(0.0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.0


def valid(p):
    return all(isinstance(v,(int,float)) and math.isfinite(v) for v in p) and 0<=p[0]<1280 and 0<=p[1]<720 and p[2]>=0.5


def invalid(p):
    b=p['bbox_xyxy'];return b[2]<=b[0] or b[3]<=b[1]


def labels(path):
    output=[]
    for line in Path(path).read_text().splitlines():
        if not line.strip(): continue
        v=list(map(float,line.split()))
        assert len(v)==11 and v[0]==0 and v[7] in (0,2) and v[10] in (0,2)
        output.append({'class_id':0,'bbox_xyxy':[(v[1]-v[3]/2)*1280,(v[2]-v[4]/2)*720,(v[1]+v[3]/2)*1280,(v[2]+v[4]/2)*720],
                       'keypoints':[[v[5]*1280,v[6]*720,int(v[7])],[v[8]*1280,v[9]*720,int(v[10])]]})
    return output


def native_mapping(rows):
    out=[]
    for r in np.asarray(rows,dtype=np.float32):
        assert len(r)==12 and np.isfinite(r).all() and r[5]==0
        v=r.copy()
        for i in (1,3,7,10): v[i]=np.clip(v[i]-np.float32(8),0,720)
        for i in (0,2,6,9): v[i]=np.clip(v[i],0,1280)
        out.append({'class_id':0,'bbox_xyxy':v[:4].tolist(),'confidence':float(v[4]),'keypoints':v[6:].reshape(2,3).tolist()})
    return out


def flip(records):
    out=deepcopy(records)
    for p in out:
        a,b,c,d=p['bbox_xyxy'];p['bbox_xyxy']=[1280-c,b,1280-a,d]
        p['keypoints']=[[1280-pt[0] if pt[0] is not None else None,pt[1],pt[2]] for pt in p['keypoints'][::-1]]
    return out


def suppress(records):
    accepted=[];removed=[]
    for i in sorted(range(len(records)),key=lambda i:(-records[i]['confidence'],i)):
        if any(overlap(records[j],records[i])>0.7 for j in accepted): removed.append(i)
        else: accepted.append(i)
    return [{**deepcopy(records[i]),'primary_prediction_id':i+1} for i in accepted],accepted,removed


def average(original,reflected):
    out=deepcopy(original); links=[]
    matrix=[[overlap(a,b) for b in reflected] for a in original]
    forward=[max(range(len(reflected)),key=lambda j:(row[j],-j)) if reflected else None for row in matrix]
    backward=[max(range(len(original)),key=lambda i:(matrix[i][j],-i)) if original else None for j in range(len(reflected))]
    for i,a in enumerate(original):
        j=forward[i];status='no_mutual_match';ri=None
        if j is not None and backward[j]==i and matrix[i][j]>=0.5:
            ri=j
            status='original_pair_unavailable' if not all(valid(p) for p in a['keypoints']) else 'reflected_pair_unavailable' if not all(valid(p) for p in reflected[j]['keypoints']) else 'averaged'
            if status=='averaged':
                for k in (0,1):
                    for axis in (0,1):out[i]['keypoints'][k][axis]=(a['keypoints'][k][axis]+reflected[j]['keypoints'][k][axis])/2
        links.append((i,ri,status))
    return out,links


def score(gold,predictions):
    unused=set(range(len(gold)));matched={};used=set()
    for i in sorted(range(len(predictions)),key=lambda i:(-predictions[i]['confidence'],i)):
        if invalid(predictions[i]):continue
        options=[(overlap(predictions[i],gold[j]),j) for j in unused]
        if not options:continue
        value,j=max(options,key=lambda pair:(pair[0],-pair[1]))
        if value>=0.5:matched[j]=i;used.add(i);unused.remove(j)
    extras=[i for i in range(len(predictions)) if i not in used]
    dup=[i for i in extras if not invalid(predictions[i]) and any(overlap(predictions[i],gold[j])>=0.5 for j in matched)]
    errors=[];cases=[]
    for j,i in matched.items():
        errors.extend(math.hypot(a[0]-b[0],a[1]-b[1]) for a,b in zip(predictions[i]['keypoints'],gold[j]['keypoints']) if b[2]==2 and valid(a))
    for j,g in enumerate(gold):
        i=matched.get(j);p=predictions[i] if i is not None else None
        complete=all(k[2]==2 for k in g['keypoints'])
        error=max(math.hypot(a[0]-b[0],a[1]-b[1]) for a,b in zip(p['keypoints'],g['keypoints'])) if p is not None and complete and all(valid(k) for k in p['keypoints']) else None
        cases.append({'reference_index':j,'prediction_index':i,'complete_reference':complete,'detected':p is not None,'maximum_corner_error_px':error,'within5':error is not None and error<=5,'within10':error is not None and error<=10})
    known=sum(pt[2]==2 for g in gold for pt in g['keypoints'])
    return {'tp':len(matched),'fn':len(unused),'fp':len(extras),'duplicate_fp':len(dup),'other_fp':len(extras)-len(dup),
            'prediction_count':len(predictions),'gold_count':len(gold),'visible_endpoints':known,'returned_endpoints':len(errors),'missing_endpoints':known-len(errors),
            'matches':matched,'unmatched_prediction_indices':extras,'duplicate_prediction_indices':dup,'other_fp_prediction_indices':[i for i in extras if i not in dup],'unmatched_gold_indices':sorted(unused),'cases':cases,'endpoint_errors_px':errors}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--work',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    work=args.work.resolve();folder=work/'results';plan=read(work/'plan.json');details=read(folder/'details.json.gz');native=read(folder/'native-predictions.json.gz');summary=read(folder/'summary.json');traces=read(folder/'traces.json')
    reference={r['id']:labels(work/'dataset'/r['label']) for r in plan['entries']}
    assert len(reference)==20 and sum(map(len,reference.values()))==658
    assert Counter(sum(p[2]==2 for p in g['keypoints']) for gs in reference.values() for g in gs)=={0:18,1:57,2:583}
    input_hashes={}
    for r in plan['entries']:
        for typ in ('image','label'):
            path=work/'dataset'/r[typ];assert sha(path)==r[typ+'_sha256'];input_hashes[str(path)]=sha(path)
    arrays=np.load(folder/'native-stage-arrays.npz',allow_pickle=False)
    assert len(traces)==80
    for t in traces:
        key=t['array_prefix'];records=native_mapping(arrays[key+'/preclip_rows'])
        assert records==native[t['head']][t['view']][t['image_id']]
        assert [i+1 for i,p in enumerate(records) if invalid(p)]==t['invalid_clipped_output_ids']
        assert arrays[key+'/selected_anchor_ids'].tolist()==t['native_anchor_indices']
    arrays.close()
    rows=[];all_cases={};suppression_count=association_count=0
    for head in ('one2many','one2one'):
        by_output={'original':{},'two_view':{}}
        for identity in sorted(reference):
            original=[p for p in native[head]['original'][identity] if p['confidence']>0.25]
            reflected=[p for p in flip(native[head]['reflected'][identity]) if p['confidence']>0.25]
            kept,ids,_=suppress(original);flipped,fids,_=suppress(reflected)
            rec=details['suppression'][head][identity]
            assert [i+1 for i in ids]==rec['original']['retained_primary_prediction_ids']
            assert [i+1 for i in fids]==rec['reflected']['retained_primary_prediction_ids'];suppression_count+=2
            averaged,links=average(kept,flipped)
            assert links==[(r['original_index'],r['reflected_index'],r['status']) for r in details['associations'][head][identity]];association_count+=len(links)
            by_output['original'][identity]=kept;by_output['two_view'][identity]=averaged
        assert by_output==details['predictions'][head]
        for output,predictions in by_output.items():
            count=Counter();all_cases[head+'/'+output]=[];groups={str(k):{'fronts':0,'matched':0} for k in (0,1,2)}
            for identity in sorted(reference):
                result=score(reference[identity],predictions[identity]);saved=details['per-image']['r73'][head][output][identity]
                for name in ('tp','fn','fp','duplicate_fp','other_fp','prediction_count','gold_count','visible_endpoints','returned_endpoints','missing_endpoints'):
                    assert result[name]==saved[name],(head,output,identity,name);count[name]+=result[name]
                assert result['matches']=={r['gold_index']:r['prediction_index'] for r in saved['matches']}
                for name in ('unmatched_prediction_indices','duplicate_prediction_indices','other_fp_prediction_indices','unmatched_gold_indices'):
                    assert result[name]==saved[name],(head,output,identity,name)
                assert np.allclose(result['endpoint_errors_px'],saved['endpoint_errors_px'],rtol=0,atol=1e-12)
                for case in result['cases']:
                    case={'image':identity,**case};all_cases[head+'/'+output].append(case)
                    known=str(sum(p[2]==2 for p in reference[identity][case['reference_index']]['keypoints']))
                    groups[known]['fronts']+=1;groups[known]['matched']+=case['detected']
            assert all_cases[head+'/'+output]==details['cases']['r73'][head][output]
            row={'head':head,'output':output,'misses':count['fn'],'extras':count['fp'],'duplicates':count['duplicate_fp'],'pair5':sum(r['within5'] for r in all_cases[head+'/'+output]),'pair10':sum(r['within10'] for r in all_cases[head+'/'+output]),'pair_denominator':583,'invalid_outputs':sum(invalid(p) for ps in predictions.values() for p in ps),'empty_image_outputs':sum(len(predictions[i]) for i,gs in reference.items() if not gs),'known_corner_groups':groups}
            assert row==next(r for r in summary['rows'] if r['head']==head and r['output']==output);rows.append(row)
    paired={}
    for output in ('original','two_view'):
        a,b=all_cases['one2many/'+output],all_cases['one2one/'+output]
        identity=lambda r:r['image']+'/R'+str(r['reference_index']+1).zfill(3)
        detection={'gained_reference_ids':[identity(y) for x,y in zip(a,b) if not x['detected'] and y['detected']],'lost_reference_ids':[identity(x) for x,y in zip(a,b) if x['detected'] and not y['detected']]}
        assert detection==summary['detection_changes'][output]
        pairs={}
        for tolerance in (5,10):
            key='within'+str(tolerance);gain=[identity(y) for x,y in zip(a,b) if x['complete_reference'] and not x[key] and y[key]];loss=[identity(x) for x,y in zip(a,b) if x['complete_reference'] and x[key] and not y[key]]
            pairs[str(tolerance)]={'gained':len(gain),'lost':len(loss),'gained_ids':gain,'lost_ids':loss}
        assert pairs==summary['complete_pair_changes'][output]
        paired[output]={'detection':detection,'pairs':pairs}
    files=['native-stage-arrays.npz','native-predictions.json.gz','details.json.gz','measurement.json','summary.json','traces.json','runtime.json']
    result={'schema':'current-heads-r75-independent-evaluation-v1','status':'passed','source_commit':summary['source']['commit'],'repository_or_ultralytics_imports':False,'model_forwards':0,'optimizer_updates':0,'native_coordinate_views':80,'postclip_views':suppression_count,'association_records':association_count,'reference_case_rows':2632,'rows':rows,'paired_changes':paired,'inputs_sha256':{**{str(folder/name):sha(folder/name) for name in files},**input_hashes},'verifier_sha256':sha(__file__),'scope':'Independent parsing, fixed inverse-letterbox mapping, reflection with corner-slot exchange, common postclip suppression, within-head two-view averaging, greedy reference matching, every unmatched/duplicate identity, accepted-known-corner errors, complete-pair states and paired changes. Native top-k/NMS kernels and image forwards are not re-executed by this verifier.'}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':'passed','source_commit':result['source_commit'],'rows':rows,'output':str(args.out)},indent=2))


if __name__=='__main__':main()

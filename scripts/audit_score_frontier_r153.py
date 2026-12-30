#!/usr/bin/env python3
"""Independent saved-array and aggregate audit of R153; no analyzer imports.

Uses only the standard library and NumPy. Private scene-level diagnostics stay
outside the repository. This verifies a reference-aware feasibility diagnostic;
it does not select an application confidence cutoff.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'docs/thesis/evidence/score-frontier-r153'
PROTOCOL_SHA='c88018a32866d6ae3180ec2d8f2dcec1beb8e033dc7bd2acc5863eadcaf6d60b'
ANALYZER_SHA='5d47e1317d1abe5f0273dc26e5e1c0078ba2a5b107eda848f6be61da9338d325'
NATIVE_SHA='386cd0e3e38fddef5d434fbcfd58264bedfa37295534e9a2b7174a3436d4db62'
GROUPS={'all30':910,'dominant':60,'other29':850}


def check(value,message):
    if not value: raise AssertionError(message)


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    raw=Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith('.gz') else raw)


def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def write(path,value):
    raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():check(path.read_bytes()==raw,'Different existing audit output is preserved')
    else:path.write_bytes(raw)


def overlap_matrix(a,b):
    """FP64 overlap calculation, independently broadcast from original boxes."""
    a=np.asarray(a,dtype=np.float64).reshape(-1,4)
    b=np.asarray(b,dtype=np.float64).reshape(-1,4)
    side=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    intersection=side[:,:,0]*side[:,:,1]
    area_a=(a[:,2]-a[:,0])*(a[:,3]-a[:,1])
    area_b=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    scale=np.maximum(area_a[:,None],area_b[None,:])
    with np.errstate(divide='ignore',invalid='ignore'):
        out=(intersection/scale)/(area_a[:,None]/scale+area_b[None,:]/scale-intersection/scale)
    out[intersection==0]=0
    check(np.isfinite(out).all(),'Independent IoU contains nonfinite values')
    return out


def parse_gold(raw):
    result=[]
    for line in raw.decode().splitlines():
        if not line.strip():continue
        v=list(map(float,line.split()))
        check(len(v)==11 and v[0]==0 and all(map(math.isfinite,v)),'Source row schema')
        check(v[7] in [0,2] and v[10] in [0,2],'Source point states')
        cx,cy,w,h=v[1:5]
        result.append({'class_id':0,'bbox_xyxy':[(cx-w/2)*1280,(cy-h/2)*720,(cx+w/2)*1280,(cy+h/2)*720],
                       'keypoints':[[v[5]*1280,v[6]*720,int(v[7])],[v[8]*1280,v[9]*720,int(v[10])]]})
    return result


def mapped_rows(array,anchors):
    result=[]
    for anchor in anchors:
        v=array[0,:,anchor].copy()
        box=v[:4].copy();box[1]=np.float32(box[1]-np.float32(8));box[3]=np.float32(box[3]-np.float32(8))
        for i,limit in [(0,1280),(1,720),(2,1280),(3,720)]:box[i]=min(max(box[i],np.float32(0)),np.float32(limit))
        pts=v[5:].reshape(2,3).copy()
        for p in pts:
            p[1]=np.float32(p[1]-np.float32(8));p[0]=min(max(p[0],np.float32(0)),np.float32(1280));p[1]=min(max(p[1],np.float32(0)),np.float32(720))
        result.append({'anchor':anchor,'prediction':{'class_id':0,'confidence':float(v[4]),'bbox_xyxy':box.tolist(),'keypoints':pts.tolist()}})
    return result


def prepare(pool,gold):
    boxes=[x['prediction']['bbox_xyxy'] for x in pool]
    scores=np.array([x['prediction']['confidence'] for x in pool])
    valid=np.array([b[2]>b[0] and b[3]>b[1] for b in boxes])
    return {'pool':pool,'gold':gold,'scores':scores,'valid':valid,
            'pp':overlap_matrix(boxes,boxes),'pg':overlap_matrix(boxes,[g['bbox_xyxy'] for g in gold]),
            'order':np.argsort(-scores,kind='stable').tolist()}


def direct(p,cutoff):
    """Independent fixed-pool native filter, greedy NMS and greedy matching."""
    check(float(np.float32(cutoff))==cutoff and 0<=cutoff<=1,'Effective cutoff outside FP32 domain')
    kept=[]
    for i in p['order']:
        if p['scores'][i]<=cutoff:continue
        if kept and np.any(p['pp'][i,kept]>.5):continue
        kept.append(i)
    free=set(range(len(p['gold'])));owners={};matches=[]
    for position,i in enumerate(kept):
        choices=[g for g in free if p['valid'][i] and p['pg'][i,g]>=.5]
        if choices:
            g=min(choices,key=lambda gi:(-p['pg'][i,gi],gi));free.remove(g);owners[i]=g
            matches.append({'gold_index':g,'prediction_index':position,'iou':float(p['pg'][i,g])})
    assigned=set(owners.values());labels=[]
    for i in kept:
        owner=owners.get(i)
        duplicate=owner is None and p['valid'][i] and any(p['pg'][i,g]>=.5 for g in assigned)
        row=p['pool'][i]
        labels.append({'anchor':row['anchor'],'score':row['prediction']['confidence'],
                       'classification':'matched' if owner is not None else ('duplicate_extra' if duplicate else 'other_extra'),
                       'reference_index':owner,'invalid_geometry':None if p['valid'][i] else 'nonpositive_box_area',
                       'prediction':row['prediction']})
    return labels,matches


def score_snapshot(image,role,gold,labels,matches):
    # Construct the original full fixed-.25 snapshot independently, including
    # endpoint order and availability. No corner frontier is created.
    predicted=[x['prediction'] for x in labels]
    assigned={x['gold_index']:x['prediction_index'] for x in matches}
    tp=len(matches);invalid={str(i):r['invalid_geometry'] for i,r in enumerate(labels) if r['invalid_geometry']}
    dup=[i for i,r in enumerate(labels) if r['classification']=='duplicate_extra']
    other=[i for i,r in enumerate(labels) if r['classification']=='other_extra']
    errors=[]
    for match in matches:
        for g,p in zip(gold[match['gold_index']]['keypoints'],predicted[match['prediction_index']]['keypoints']):
            if g[2]==2 and p[2]>=.5 and 0<=p[0]<1280 and 0<=p[1]<720:
                errors.append(math.hypot(p[0]-g[0],p[1]-g[1]))
    ordered=sorted(errors)
    def quantile(q):
        if not ordered:return None
        position=q*(len(ordered)-1);lo=math.floor(position);hi=math.ceil(position)
        return ordered[lo]+(ordered[hi]-ordered[lo])*(position-lo)
    visible=sum(p[2]==2 for g in gold for p in g['keypoints'])
    score={'gold_count':len(gold),'prediction_count':len(labels),'tp':tp,'fn':len(gold)-tp,'fp':len(labels)-tp,
           'duplicate_fp':len(dup),'other_fp':len(other),'visible_endpoints':visible,'returned_endpoints':len(errors),
           'missing_endpoints':visible-len(errors),'endpoint_coverage':len(errors)/visible if visible else None,
           'conditional_median_error_px':quantile(.5),'conditional_p95_error_px':quantile(.95),'endpoint_errors_px':errors,
           'matches':matches,'unmatched_gold_indices':[g for g in range(len(gold)) if g not in assigned],
           'unmatched_prediction_indices':sorted(dup+other),'duplicate_prediction_indices':dup,'other_fp_prediction_indices':other,
           'invalid_prediction_reasons':invalid}
    owners={};endpoints={};pairs={};groups={str(k):{'fronts':0,'matched':0,'missed':0} for k in range(3)}
    for gi,g in enumerate(gold):
        rid=f'{image}/R{gi+1:03}';pi=assigned.get(gi);known=sum(p[2]==2 for p in g['keypoints'])
        groups[str(known)]['fronts']+=1;groups[str(known)]['matched' if pi is not None else 'missed']+=1
        if pi is not None:owners[rid]=f'{role}/one2one/A{labels[pi]["anchor"]}'
        local=[]
        for slot,point in enumerate(g['keypoints']):
            if point[2]!=2:continue
            p=predicted[pi]['keypoints'][slot] if pi is not None else None
            available=bool(p is not None and p[2]>=.5 and 0<=p[0]<1280 and 0<=p[1]<720)
            error=math.hypot(p[0]-point[0],p[1]-point[1]) if available else None
            endpoints[f'{rid}/K{slot}']={'available':available,'error_px':error}
            if available:local.append(error)
        if known==2:pairs[rid]={'available':len(local)==2,'within5':len(local)==2 and max(local)<=5,'within10':len(local)==2 and max(local)<=10}
    return {'score':score,'owners':owners,'endpoints':endpoints,'pairs':pairs,'known_corner_groups':groups}


def count(labels,fronts):
    c=Counter(x['classification'] for x in labels)
    return {'fronts':fronts,'matched':c['matched'],'misses':fronts-c['matched'],'outputs':len(labels),
            'total_extras':c['other_extra']+c['duplicate_extra'],'duplicate_extras':c['duplicate_extra'],
            'other_extras':c['other_extra'],'invalid_extras':sum(x['invalid_geometry'] is not None for x in labels)}


def aggregate(events,cutoff):
    return {g:count([x for subgroup,x in events if (g=='all30' or subgroup==g) and x['score']>cutoff],n) for g,n in GROUPS.items()}


def ascending_frontier(events):
    """Remove score groups in ascending order, unlike the production sweep."""
    scores=sorted({x['score'] for _,x in events})
    counts=aggregate(events,0.0);states=[];lower=0.0
    for value in scores:
        states.append({'cutoff':{'lower':lower,'lower_closed':True,'upper':value,'upper_closed':False},'counts':{g:dict(c) for g,c in counts.items()}})
        for subgroup,row in events:
            if row['score']!=value:continue
            for g in ['all30',subgroup]:
                counts[g]['outputs']-=1
                if row['classification']=='matched':counts[g]['matched']-=1;counts[g]['misses']+=1
                else:
                    counts[g]['total_extras']-=1
                    counts[g]['duplicate_extras' if row['classification']=='duplicate_extra' else 'other_extras']-=1
                counts[g]['invalid_extras']-=int(row['invalid_geometry'] is not None)
        lower=value
    states.append({'cutoff':{'lower':lower,'lower_closed':True,'upper':1.0,'upper_closed':True},'counts':counts})
    return list(reversed(states))


def qualify(state,group,target):
    c=state['counts'][group]
    return c['misses']<=target['misses'] and c['total_extras']<=target['total_extras'] and (c['misses'],c['total_extras'])!=(target['misses'],target['total_extras'])


def feasible_summary(states,group,target):
    mask=[qualify(s,group,target) for s in states];runs=[];i=0
    while i<len(states):
        if not mask[i]:i+=1;continue
        end=i
        while end+1<len(states) and mask[end+1]:end+=1
        block=states[i:end+1];c=[s['counts'][group] for s in block]
        runs.append({'cutoff':{'lower':block[-1]['cutoff']['lower'],'lower_closed':True,'upper':block[0]['cutoff']['upper'],'upper_closed':block[0]['cutoff']['upper_closed']},
                     'aggregate_states':len(block),'misses_range':[min(x['misses'] for x in c),max(x['misses'] for x in c)],
                     'extras_range':[min(x['total_extras'] for x in c),max(x['total_extras'] for x in c)],
                     'highest_cutoff_state':block[0],'lowest_cutoff_state':block[-1]})
        i=end+1
    return {'comparator':target,'joint_improvement_attainable':any(mask),'feasible_aggregate_states':sum(mask),'cutoff_intervals':runs}


def synthetic_checks():
    def row(a,score,box):return {'anchor':a,'prediction':{'class_id':0,'confidence':score,'bbox_xyxy':box,'keypoints':[[0.,0.,0.],[0.,0.,0.]]}}
    # Exactly .50 overlap survives strict >.50 suppression; tied scores must
    # enter together. The zero-area row cannot suppress or match anything.
    pool=[row(0,.5,[0.,0.,4.,2.]),row(1,.5,[0.,0.,2.,2.]),row(2,.5,[2.,0.,2.,2.])]
    gold=[{'class_id':0,'bbox_xyxy':[0.,0.,4.,2.],'keypoints':[[0.,0.,0.],[0.,0.,0.]]}]
    p=prepare(pool,gold);check(p['pp'][0,1]==.5,'Synthetic equality geometry')
    below=float(np.nextafter(np.float32(.5),np.float32(-np.inf)))
    labels,_=direct(p,below);check(len(labels)==3,'Equality NMS / atomic tie / invalid preservation')
    check([r['classification'] for r in labels]==['matched','duplicate_extra','other_extra'],'Duplicate and invalid synthetic accounting')
    check(direct(p,.5)[0]==[],'Strict score equality must be excluded')
    # Ambiguous first output owns the lower-index tied reference. A later output
    # does not reassign that higher-score owner; this is greedy, not rematching.
    gold2=[{'class_id':0,'bbox_xyxy':[0.,0.,2.,2.],'keypoints':[[0.,0.,0.],[0.,0.,0.]]},
           {'class_id':0,'bbox_xyxy':[2.,0.,4.,2.],'keypoints':[[0.,0.,0.],[0.,0.,0.]]}]
    p2=prepare([row(3,.75,[0.,0.,4.,2.]),row(4,.5,[0.,0.,2.,2.])],gold2)
    high,_=direct(p2,.5);low,_=direct(p2,below)
    check(high[0]['reference_index']==low[0]['reference_index']==0,'Greedy ownership prefix')
    check(low[1]['classification']=='duplicate_extra','Later duplicate cannot steal ownership')
    return {'strict_score_equality':True,'equal_score_group_atomic':True,'suppression_iou_equality_retained':True,'invalid_geometry_preserved':True,'greedy_owner_prefix':True}


def run(args):
    check(not args.private.resolve().is_relative_to(ROOT),'Private audit must be outside repository')
    protocol=read(EVIDENCE/'protocol.json');public=read(EVIDENCE/'results.json');full=read(EVIDENCE/'full-frontier.json.gz')
    check(digest(EVIDENCE/'protocol.json')==PROTOCOL_SHA and digest(ROOT/'scripts/analyze_score_frontier_r153.py')==ANALYZER_SHA,'Frozen R153 source bindings')
    check(digest(EVIDENCE/'full-frontier.json.gz')==public['full_frontier']['sha256'],'Public full-frontier binding')
    for name,value in protocol['inputs']['source_files_sha256'].items():check(digest(ROOT/name)==value,'Frozen dependency binding')
    private=read(args.ledger);check(private['public']==public,'Private/public result identity')
    check(digest(args.native)==NATIVE_SHA,'Native NMS source binding')
    native=Path(args.native).read_text()
    check('mask = pred[:, 4] > conf_thres' in native and 'if prediction.shape[-1] == 6 or end2end:' in native,'Native end2end strict filter branch')
    inventory=read(args.return_dir/'inventory.json')
    check(digest(args.return_dir/'inventory.json')==public['authentication']['inventory_sha256'],'Returned inventory binding')
    authenticated=set()
    def returned(relative):
        p=args.return_dir/relative;binding=inventory[relative]
        check(digest(p)==binding['sha256'] and p.stat().st_size==binding['bytes'],'Read input inventory authentication')
        authenticated.add(relative);return p
    role_manifest=read(returned('work/inputs/audit.json'))
    check(digest(args.return_dir/'work/inputs/audit.json')==public['authentication']['role_manifest_sha256'],'Role manifest binding')
    records={r['id']:r for r in role_manifest['records'] if r['role']=='heldout'}
    original=read(returned('work/evaluation/private-results.json.gz'))
    original={r['image_id']:r for r in original['per_image']}
    exports={role:read(returned(f'work/exports/{role}/proposals.json.gz'))['images'] for role in ['reference','candidate']}
    for role in ['reference','candidate']:
        receipt=read(returned(f'work/exports/{role}/receipt.json'))
        check(receipt['runtime']['native_files_sha256']['utils/nms.py']==NATIVE_SHA,'Export runtime NMS binding')
    check(len(records)==len(private['per_image'])==30,'Photo denominator')
    total_fronts=0;invalid_total=0;mapped_total=0;full_snapshots=0;all_labels={r:[] for r in ['reference','candidate']};prepared={};details=[]
    for photo in private['per_image']:
        image=photo['image_id'];record=records[image];label=args.labels/record['label_relative_path']
        check(digest(label)==record['label_sha256'] and label.stat().st_size==record['label_bytes'],'Frozen label binding')
        gold=parse_gold(label.read_bytes());check(len(gold)==photo['fronts']==record['front_count'],'Photo front denominator')
        total_fronts+=len(gold);subgroup='dominant' if record['image_sha256']==protocol['cohort']['dominant_image_sha256'] else 'other29'
        check(subgroup==photo['subgroup'],'Predeclared subgroup binding')
        for role in ['reference','candidate']:
            block=photo['arms'][role];frame=exports[role][image];branch=frame['one2one']
            anchors=frame['primary_pool_anchor_ids']+frame['primary_pool_invalid_anchor_ids']
            check(len(anchors)==len(set(anchors))==300 and anchors==block['top300_anchors_reconstructed_valid_then_invalid'],'Top300 membership/order')
            with np.load(returned(f'work/exports/{role}/full-decoder-{image}.npz'),allow_pickle=False) as archive:array=archive['one2one']
            check(array.shape==(1,11,19320) and array.dtype==np.float32 and np.isfinite(array).all(),'Saved dense array schema')
            pool=mapped_rows(array,anchors);by_anchor={r['anchor']:r['prediction'] for r in pool}
            for aa,pp in [(frame['primary_pool_anchor_ids'],frame['primary_pool_predictions']),(branch['native_anchor_ids'],branch['native_predictions']),(branch['final_anchor_ids'],branch['predictions'])]:
                for a,pred in zip(aa,pp):check(by_anchor[a]==pred,'Independent FP32 mapping differs');mapped_total+=1
            prepared[(image,role)]=p=prepare(pool,gold)
            invalid=np.flatnonzero(~p['valid']).tolist();invalid_total+=len(invalid)
            check(len(invalid)==block['invalid_top300_count'] and all(np.all(p['pp'][i,:]==0) and np.all(p['pp'][:,i]==0) and np.all(p['pg'][i,:]==0) for i in invalid),'Invalid interleaving independence')
            baseline,matches=direct(p,.25)
            check([r['anchor'] for r in baseline]==branch['final_anchor_ids'] and [r['prediction'] for r in baseline]==branch['predictions'],'Exact fixed .25 outputs')
            native_valid=[r['anchor'] for i,r in enumerate(pool) if p['valid'][i] and r['prediction']['confidence']>.25]
            recorded_valid=[a for a,pred in zip(branch['native_anchor_ids'],branch['native_predictions']) if pred['bbox_xyxy'][2]>pred['bbox_xyxy'][0] and pred['bbox_xyxy'][3]>pred['bbox_xyxy'][1]]
            check(native_valid==recorded_valid,'Native valid tie order at .25')
            snapshot=score_snapshot(image,role,gold,baseline,matches)
            check(canonical(snapshot)==canonical(block['fixed025_snapshot'])==canonical(original[image]['snapshots'][role]['one2one']),'Full exact .25 snapshot replay')
            full_snapshots+=1
            zero,_=direct(p,0.0)
            check(zero==block['positive_score_labels'],'Independent zero-cutoff NMS, owners or extras differ')
            all_labels[role].extend((subgroup,r) for r in zero)
            details.append({'image_id':image,'role':role,'zero_outputs':len(zero),'zero_label_digest':hashlib.sha256(canonical(zero)).hexdigest(),'fixed025_snapshot_digest':hashlib.sha256(canonical(snapshot)).hexdigest()})
    check(total_fronts==910 and full_snapshots==60,'Global denominator/replay count')
    audit_results={};target_checks=0;global_checks=0;photo_checks=0;interval_checks=0
    for role,events in all_labels.items():
        states=ascending_frontier(events);check(states==full['frontiers'][role],'Ascending-removal aggregate frontier differs')
        interval_checks+=len(states)
        summary=public['results'][role];check(len(states)==summary['frontier_states'],'Frontier state count')
        ties=Counter(r['score'] for _,r in events)
        ti={'distinct_positive_output_scores':len(ties),'positive_outputs':len(events),'score_groups_with_multiple_outputs':sum(n>1 for n in ties.values()),'largest_equal_score_group':max(ties.values())}
        check(ti==summary['ties'],'Atomic tie census')
        check(all(float(np.float32(s))==s for s in ties),'Output scores are exact FP32 values')
        for group in GROUPS:
            pairs=sorted(set((s['counts'][group]['misses'],s['counts'][group]['total_extras']) for s in states))
            best=min(fp for _,fp in pairs)+1;pareto=[]
            # Direct pair domination, independently arranged by increasing misses.
            for fn,fp in pairs:
                if not any(a<=fn and b<=fp and (a,b)!=(fn,fp) for a,b in pairs):pareto.append({'misses':fn,'total_extras':fp})
            check(pareto==summary['pareto_count_states'][group],'Pareto states differ')
        audit_results[role]={'states':len(states),'ties':ti,'feasibility':{}}
        cutoffs={0.0,.25,1.0}
        for target_name in ['contemporary_primary_fixed025','historical_R144_primary_fixed025']:
            audit_results[role]['feasibility'][target_name]={}
            for group,target in protocol['targets'][target_name].items():
                result=feasible_summary(states,group,target)
                check(result==summary['feasibility'][target_name][group],'Feasibility union or interval endpoint differs')
                target_checks+=1;audit_results[role]['feasibility'][target_name][group]=result
                for span in result['cutoff_intervals']:
                    for key in ['lower','upper']:
                        x=span['cutoff'][key];cutoffs.add(x)
                        if x>0:cutoffs.add(float(np.nextafter(np.float32(x),np.float32(-np.inf))))
        for value,n in ties.items():
            if n>1:cutoffs|={value,float(np.nextafter(np.float32(value),np.float32(-np.inf)))}
        for cutoff in sorted(cutoffs):
            direct_events=[]
            for photo in private['per_image']:
                rows,_=direct(prepared[(photo['image_id'],role)],cutoff);photo_checks+=1
                direct_events.extend((photo['subgroup'],r) for r in rows)
            actual=aggregate(direct_events,0.0);expected=aggregate(events,cutoff)
            check(actual==expected,'Direct endpoint validation differs from prefix accounting')
            matching=[s for s in states if s['cutoff']['lower']<=cutoff and (cutoff<s['cutoff']['upper'] or s['cutoff']['upper_closed'] and cutoff==s['cutoff']['upper'])]
            check(len(matching)==1 and matching[0]['counts']==actual,'FP32 endpoint interval membership')
            global_checks+=1
        audit_results[role]['fixed025_counts']=aggregate(events,.25)
        check(audit_results[role]['fixed025_counts']==summary['fixed025']['counts'],'Fixed .25 aggregate replay')
        audit_results[role]['direct_global_cutoffs_checked']=len(cutoffs)
    cb=audit_results['candidate']['fixed025_counts']['other29'];rb=protocol['targets']['contemporary_primary_fixed025']['other29']
    check(cb['misses']>rb['misses'] and cb['total_extras']>rb['total_extras'],'Other29 analytic obstruction antecedents')
    check(not audit_results['candidate']['feasibility']['contemporary_primary_fixed025']['other29']['joint_improvement_attainable'],'Other29 frontier contradiction')
    fixtures=synthetic_checks()
    write(args.private,{'schema':'r153-independent-audit-private-v1','per_image':details,'results':audit_results,'direct_global_cutoffs_checked':global_checks,'direct_photo_cutoffs_checked':photo_checks})
    forbidden={'torch','ultralytics','cv2','PIL','analyze_score_frontier_r153','analyze_orientation_return_r151','pose_scoring'}
    check(not (forbidden&set(sys.modules)),'Audit imported forbidden analyzer/model/image module')
    receipt={'schema':'r153-independent-audit-receipt-v1','status':'passed','date':'2026-12-31','scope':'Independent saved-array mapping, suppression, greedy ownership, exact .25 full snapshots, every aggregate frontier state and feasibility union; no inference or cutoff adoption.',
             'bindings':{'protocol_sha256':PROTOCOL_SHA,'analyzer_sha256':ANALYZER_SHA,'audit_script_sha256':digest(__file__),'results_sha256':digest(EVIDENCE/'results.json'),'full_frontier_sha256':digest(EVIDENCE/'full-frontier.json.gz'),'private_ledger_sha256':digest(args.ledger),'audit_private_sha256':digest(args.private),'native_nms_sha256':NATIVE_SHA},
             'checks':{'authenticated_return_members_read':len(authenticated),'source_labels_authenticated':30,'primary_dense_arrays':60,'independently_mapped_saved_records':mapped_total,'invalid_top300_records_verified_zero_overlap':invalid_total,'exact_fixed025_full_snapshots':full_snapshots,'zero_cutoff_full_label_sequences':60,'aggregate_interval_states':interval_checks,'feasibility_comparisons':target_checks,'direct_global_cutoffs':global_checks,'direct_photo_cutoff_checks':photo_checks,'production_boundary_receipts_observed':sum(len(p['arms'][role]['boundary_validation']) for p in private['per_image'] for role in ['reference','candidate']),'synthetic_fixtures':fixtures},
             'results':{role:{'states':v['states'],'ties':v['ties'],'fixed025_counts':v['fixed025_counts'],'feasible_intervals':{name:{group:[s['cutoff'] for s in r['cutoff_intervals']] for group,r in g.items()} for name,g in v['feasibility'].items()}} for role,v in audit_results.items()},
             'other29_obstruction_verified':True,'execution':{'checkpoint_loads':0,'detector_forwards':0,'training_updates':0,'image_decodes':0,'labels_modified':0,'cutoffs_adopted':0},
             'limits':['The 17,704 production boundary checks were not all repeated; independent direct checks cover zero, .25, one, feasibility edges and their previous FP32 values, plus the observed score tie.','The original archive-wide training audit is inherited. This audit authenticates each returned member it reads, not every archived file.','Invalid top300 interleaving is unrecorded; verified zero overlap prevents effects on valid suppression/ownership, while invalid score counts remain present.','Intervals describe effective FP32 cutoffs on the frozen top300 family, not calibrated or independently evaluated operating points.','No independent human label adjudication, model retraining or deployment test is claimed.']}
    write(EVIDENCE/'independent-audit.json',receipt)
    print(json.dumps({'status':'passed','checks':receipt['checks'],'receipt_sha256':digest(EVIDENCE/'independent-audit.json')},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--return-dir',type=Path,required=True);p.add_argument('--labels',type=Path,required=True)
    p.add_argument('--ledger',type=Path,required=True);p.add_argument('--native',type=Path,required=True);p.add_argument('--private',type=Path,required=True)
    run(p.parse_args())


if __name__=='__main__':main()

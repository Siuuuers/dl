#!/usr/bin/env python3
"""Authenticate and diagnose saved R139 outputs without model execution.

Descriptive reused-development analysis. No threshold changes, fusion policy,
training, new recognition settings or checkpoint deserialization.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import importlib.abc
import json
from pathlib import Path
import sys
import zipfile

class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'ultralytics'}:
            raise RuntimeError('Model runtime import prohibited: ' + fullname)
sys.meta_path.insert(0, NoModels())
sys.dont_write_bytecode = True
import numpy as np

ARCHIVE_SHA = 'c34df53a6b33a3a917a475a1815a9218af04acf5585f471d7a2175d37ec3da13'
ROLES, HEADS = ('reference', 'candidate'), ('one2one', 'one2many')
CHECKS = Counter()

def need(condition, message, category='integrity'):
    CHECKS[category] += 1
    if not condition: raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''): h.update(part)
    return h.hexdigest()

def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith('.gz') else data)

def iou(a,b):
    a,b=[float(v) for v in a],[float(v) for v in b]
    area=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
    return float(area/union) if union>0 else 0.

def ious(boxes,target):
    boxes=np.asarray(boxes,dtype=np.float64); target=np.asarray(target,dtype=np.float64)
    area=np.maximum(np.minimum(boxes[:,2:],target[2:])-np.maximum(boxes[:,:2],target[:2]),0).prod(1)
    union=(boxes[:,2:]-boxes[:,:2]).prod(1)+np.prod(target[2:]-target[:2])-area
    return np.divide(area,union,out=np.zeros_like(area),where=union>0)

def dense_xyxy(decoded,head):
    v=decoded[0].T; b=v[:,:4].copy()
    if head=='one2many':
        b[:,:2]=v[:,:2]-v[:,2:4]/np.float32(2)
        b[:,2:4]=v[:,:2]+v[:,2:4]/np.float32(2)
    return b

def original_boxes(boxes):
    out=boxes.copy();out[:,[1,3]]-=np.float32(8)
    out[:,[0,2]]=np.clip(out[:,[0,2]],0,1280);out[:,[1,3]]=np.clip(out[:,[1,3]],0,720)
    return out

def mapped_rows(rows):
    v=rows.copy();v[:,[1,3,7,10]]-=np.float32(8)
    v[:,[0,2,6,9]]=np.clip(v[:,[0,2,6,9]],0,1280);v[:,[1,3,7,10]]=np.clip(v[:,[1,3,7,10]],0,720)
    return [{'class_id':int(r[5]),'bbox_xyxy':r[:4].tolist(),'confidence':float(r[4]),'keypoints':r[6:].reshape(2,3).tolist()} for r in v]

def native_nms(boxes,scores):
    """Independent FP32 NMS for fixed >.25 subset. Lower rows cannot suppress it."""
    order=np.flatnonzero(scores>np.float32(.25));order=order[np.argsort(-scores[order],kind='stable')];kept=[]
    while len(order) and len(kept)<300:
        j=int(order[0]);kept.append(j);rest=order[1:]
        if not len(rest):break
        area=np.maximum(np.minimum(boxes[rest,2:],boxes[j,2:])-np.maximum(boxes[rest,:2],boxes[j,:2]),np.float32(0)).prod(1)
        union=(boxes[rest,2:]-boxes[rest,:2]).prod(1)+np.prod(boxes[j,2:]-boxes[j,:2])-area
        order=rest[area/union<=np.float32(.7)]
    return kept

def suppress(records,indices,threshold):
    kept=[];removed={}
    for i in sorted(indices,key=lambda j:(-records[j]['confidence'],j)):
        winner=next((j for j in kept if records[i]['class_id']==records[j]['class_id'] and iou(records[i]['bbox_xyxy'],records[j]['bbox_xyxy'])>threshold),None)
        if winner is None:kept.append(i)
        else:removed[i]=winner
    return kept,removed

def match(gold,predictions):
    available=set(range(len(gold)));matches=[]
    for pi in sorted(range(len(predictions)),key=lambda i:(-predictions[i]['confidence'],i)):
        candidates=[(iou(predictions[pi]['bbox_xyxy'],gold[gi]['bbox_xyxy']),gi) for gi in available if predictions[pi]['class_id']==gold[gi]['class_id']]
        candidates=[x for x in candidates if x[0]>=.5]
        if candidates:
            overlap,gi=min(candidates,key=lambda x:(-x[0],x[1]));matches.append((gi,pi,overlap));available.remove(gi)
    matched_pi={p for _,p,_ in matches};matched_gi={g for g,_,_ in matches}
    extras=[i for i in range(len(predictions)) if i not in matched_pi]
    duplicates=[i for i in extras if any(iou(predictions[i]['bbox_xyxy'],gold[g]['bbox_xyxy'])>=.5 for g in matched_gi)]
    return matches,sorted(available),extras,duplicates

def maximum_joint_matching(gold,predictions):
    """Maximum bipartite cardinality, with no confidence-order or NMS rule."""
    edges=[[gi for gi,g in enumerate(gold) if g['class_id']==p['class_id'] and iou(g['bbox_xyxy'],p['bbox_xyxy'])>=.5] for p in predictions]
    assigned={}
    def augment(pi,seen):
        for gi in edges[pi]:
            if gi in seen:continue
            seen.add(gi)
            if gi not in assigned or augment(assigned[gi],seen):assigned[gi]=pi;return True
        return False
    for pi in range(len(predictions)):augment(pi,set())
    return sorted(assigned),edges

def main(args):
    repo,source=args.repo_root.resolve(),args.native_root.resolve();output=args.output.resolve()
    need(not output.exists(),'Existing diagnostic preserved. Use a new output path.')
    if args.public_output:need(not args.public_output.exists(),'Existing public diagnostic preserved. Use a new output path.')
    need(sha(args.archive)==ARCHIVE_SHA,'Native archive differs')
    staging=read(source/'staging.json');summary=read(source/'evaluation/summary.json')
    need(summary['staging_sha256']==sha(source/'staging.json'),'Staging binding differs')
    verified={n:sha(source/n) for n in ('staging.json','evaluation/summary.json')}
    for name,digest in summary['evidence_sha256'].items():
        relative='evaluation/'+name;need(sha(source/relative)==digest,'Evaluation bytes differ: '+relative);verified[relative]=digest
    sys.path.insert(0,str(repo/'scripts'))
    from evaluate_pose import parse_pose_labels
    from run_corner_average_r58 import report
    gold={}
    for reference,spec in staging['references'].items():
        path=source/'source'/spec['manifest_path'];need(sha(path)==spec['manifest_sha256'],'Reference manifest differs');verified['source/'+spec['manifest_path']]=sha(path)
        gold[reference]={}
        for image,row in spec['labels'].items():
            path=source/'source'/row['path'];need(sha(path)==row['sha256'],'Reference label differs');verified['source/'+row['path']]=row['sha256']
            gold[reference][image]=parse_pose_labels(path.read_text(),1280,720,image)
    modules={}
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if path and Path(path).resolve().is_relative_to(repo/'scripts'):
            relative=str(Path(path).resolve().relative_to(repo));expected=staging['source_files_sha256'][relative]
            need(sha(path)==expected,'Imported project source differs: '+relative);modules[relative]=expected
    with zipfile.ZipFile(args.archive) as z:
        for relative,digest in verified.items():need(hashlib.sha256(z.read(relative)).hexdigest()==digest,'Extracted member differs: '+relative)
    details=read(source/'evaluation/details.json.gz');native=read(source/'evaluation/native-predictions.json.gz');traces=read(source/'evaluation/traces.json')
    need(native['predictions']==details['native_predictions'] and native['anchor_ids']==details['native_anchor_ids'],'Duplicated native records disagree')
    arrays=np.load(source/'evaluation/native-stage-arrays.npz',allow_pickle=False)
    need(len(arrays.files)==400 and len(traces)==80,'Saved array inventory differs')
    stage_data={}
    for trace in traces:
        role,head,image,prefix=(trace[k] for k in ('role','head','image_id','array_prefix'))
        decoded,stage=arrays[prefix+'/decoded'],arrays[prefix+'/stage_input'];pool,selected=arrays[prefix+'/pool_anchor_ids'],arrays[prefix+'/selected_anchor_ids'];raw=arrays[prefix+'/preclip_rows']
        need(decoded.dtype==np.float32 and decoded.shape==(1,11,19320) and np.isfinite(decoded).all(),'Decoded format differs','array_replay')
        need(hashlib.sha256(decoded.tobytes()).hexdigest()==trace['full_decoded_sha256'],'Decoded hash differs','array_replay')
        values=decoded[0].T;boxes=dense_xyxy(decoded,head)
        if head=='one2one':
            reconstructed=np.concatenate((values[pool,:5],np.zeros((300,1),np.float32),values[pool,5:]),axis=1)
            need(np.array_equal(reconstructed,stage[0]),'Top300 map differs','array_replay')
            need(len(set(pool.tolist()))==300 and values[pool,4].min()>=np.delete(values[:,4],pool).max(),'Top300 membership differs','array_replay')
            need(np.all(np.diff(values[pool,4])<=0),'Top300 order differs','array_replay');replayed=pool[values[pool,4]>.25].tolist()
        else:
            need(np.array_equal(stage,decoded) and np.array_equal(pool,np.arange(19320)),'Dense pool differs','array_replay');replayed=native_nms(boxes,values[:,4])
        need(replayed==selected.tolist()==native['anchor_ids'][role][head][image],'Native admitted anchor IDs differ','array_replay')
        reconstructed=np.concatenate((boxes[selected],values[selected,4:5],np.zeros((len(selected),1),np.float32),values[selected,5:]),axis=1)
        need(np.array_equal(reconstructed,raw),'Native preclip rows differ','array_replay');records=mapped_rows(raw)
        need(records==native['predictions'][role][head][image],'Original-coordinate mapping differs','array_replay')
        first,removed70=suppress(records,range(len(records)),.7) if head=='one2many' else (list(range(len(records))),{})
        kept,removed50=suppress(records,first,.5);anchors=selected[kept].tolist()
        need(anchors==details['final_anchor_ids'][role][head][image],'Final anchor IDs differ','suppression_replay')
        need([records[i] for i in kept]==details['predictions'][role][head][image],'Final predictions differ','suppression_replay')
        need(kept==details['suppression'][role][head][image]['retained_native_prediction_indices'],'Suppression index map differs','suppression_replay')
        stage_data[(role,head,image)]={'values':values,'boxes':original_boxes(boxes),'preclip_boxes':boxes,'pool':pool.tolist(),'selected':selected.tolist(),'final':anchors,
            'removed70':{int(selected[k]):int(selected[v]) for k,v in removed70.items()},'removed50':{int(selected[k]):int(selected[v]) for k,v in removed50.items()}}
    measurements,detected={},{}
    for ref in gold:
        measurements[ref]={}
        for role in ROLES:
            measurements[ref][role]={}
            for head in HEADS:
                predictions=details['predictions'][role][head];measured,images,cases=report(gold[ref],predictions);recorded=details['references'][ref][role][head]
                need(images==recorded['per_image'],'Original scorer replay differs','matching_replay');measured['detection'].pop('endpoint_errors_px')
                need(measured['detection']==summary['measurement']['references'][ref][role][head]['detection'] and measured['pairs']==summary['measurement']['references'][ref][role][head]['pairs'],'Published totals differ','matching_replay')
                for image,targets in gold[ref].items():
                    matched,misses,extras,duplicates=match(targets,predictions[image]);saved=images[image]
                    need([(g,p) for g,p,_ in matched]==[(m['gold_index'],m['prediction_index']) for m in saved['matches']],'Independent matches differ','independent_matching')
                    need(misses==saved['unmatched_gold_indices'] and extras==saved['unmatched_prediction_indices'] and duplicates==saved['duplicate_prediction_indices'],'Independent unmatched identities differ','independent_matching')
                    need(all(abs(v-m['iou'])<=1e-12 for (_,_,v),m in zip(matched,saved['matches'])),'Independent IoU arithmetic differs','independent_matching')
                measurements[ref][role][head]=summary['measurement']['references'][ref][role][head]
                detected[(ref,role,head)]={c['reference_id'] for c in recorded['cases'] if c['detected']}
    primary=gold['r116']
    cases_by_key={(role,head):{c['reference_id']:c for c in details['references']['r116'][role][head]['cases']} for role in ROLES for head in HEADS}

    def diagnose(role,head,identity):
        case=cases_by_key[(role,head)][identity];image,gi=case['image'],case['reference_index'];target=primary[image][gi];data=stage_data[(role,head,image)]
        overlaps=ious(data['boxes'],target['bbox_xyxy']);eligible=np.flatnonzero(overlaps>=.5)
        scored=[int(a) for a in eligible if data['values'][a,4]>.25];pool=[a for a in scored if a in data['pool']]
        selected=[a for a in scored if a in data['selected']];final=[a for a in selected if a in data['final']]
        failure=None if case['detected'] else 'geometry' if not len(eligible) else 'score' if not scored else 'native_top300' if not pool else 'native_nms_or_cap' if not selected else 'postclip_suppression' if not final else 'matching_competition'
        best=int(eligible[np.argmax(data['values'][eligible,4])]) if len(eligible) else None;maximum=int(np.argmax(overlaps));box=target['bbox_xyxy']
        suppressed=[]
        native_removed=[]
        if head=='one2many':
            for anchor in scored:
                if anchor in data['selected']:continue
                winner=next((j for j in data['selected'] if data['values'][j,4]>=data['values'][anchor,4] and iou(data['preclip_boxes'][anchor],data['preclip_boxes'][j])>.7),None)
                if winner is not None:
                    owners=[c['reference_id'] for c in cases_by_key[(role,head)].values() if c['image']==image and c['anchor']==winner]
                    native_removed.append({'anchor':anchor,'suppressor_anchor':winner,'preclip_prediction_iou':iou(data['preclip_boxes'][anchor],data['preclip_boxes'][winner]),
                        'suppressor_confidence':float(data['values'][winner,4]),'suppressor_reference_iou':float(overlaps[winner]),'suppressor_matched_reference_ids':owners})
            if failure=='native_nms_or_cap' and len(native_removed)==len(scored):failure='native_nms'
        for anchor in selected:
            if anchor in final:continue
            stage='postclip_070' if anchor in data['removed70'] else 'postclip_050';winner=data['removed70'].get(anchor,data['removed50'].get(anchor))
            owners=[c['reference_id'] for c in cases_by_key[(role,head)].values() if c['image']==image and c['anchor']==winner]
            suppressed.append({'anchor':anchor,'stage':stage,'suppressor_anchor':winner,'prediction_iou':iou(data['boxes'][anchor],data['boxes'][winner]),
                'suppressor_bbox_xyxy':data['boxes'][winner].tolist(),'suppressor_confidence':float(data['values'][winner,4]),
                'suppressor_reference_iou':float(overlaps[winner]),'suppressor_matched_reference_ids':owners})
        return {'reference_id':identity,'image':image,'reference_index':gi,'reference':target,'known_corners':sum(p[2]==2 for p in target['keypoints']),
            'width_px':box[2]-box[0],'height_px':box[3]-box[1],'detected':case['detected'],'matched_anchor':case['anchor'],
            'border_edges':[edge for edge,close in [('left',abs(box[0])<=1e-4),('top',abs(box[1])<=1e-4),('right',abs(box[2]-1280)<=1e-4),('bottom',abs(box[3]-720)<=1e-4)] if close],
            'matched_prediction':details['predictions'][role][head][image][case['prediction_index']] if case['detected'] else None,
            'matched_confidence':float(data['values'][case['anchor'],4]) if case['detected'] else None,
            'matched_box_iou':float(overlaps[case['anchor']]) if case['detected'] else None,'earliest_failure':failure,
            'counts':{'dense_iou_at_least_050':int(len(eligible)),'eligible_above_025':len(scored),'eligible_above_025_in_native_pool':len(pool),'eligible_after_native_selection':len(selected),'eligible_after_postclip':len(final)},
            'best_eligible':None if best is None else {'anchor':best,'score':float(data['values'][best,4]),'iou':float(overlaps[best]),'bbox_xyxy':data['boxes'][best].tolist(),
                'in_native_pool':best in data['pool'],'after_native_selection':best in data['selected'],'after_postclip':best in data['final']},
            'maximum_dense_iou':float(overlaps[maximum]),'maximum_iou_anchor':maximum,'maximum_iou_anchor_score':float(data['values'][maximum,4]),
            'maximum_iou_bbox_xyxy':data['boxes'][maximum].tolist(),'eligible_after_native_anchor_ids':selected,'eligible_after_postclip_anchor_ids':final,
            'suppression_causes':suppressed,'native_suppression_causes':native_removed,'other_head_detected':identity in detected[('r116',role,'one2many' if head=='one2one' else 'one2one')]}
    missed,extras,per_image={},{},{}
    for role in ROLES:
        missed[role],extras[role],per_image[role]={},{},{}
        for head in HEADS:
            missed[role][head]=[diagnose(role,head,identity) for identity,case in cases_by_key[(role,head)].items() if not case['detected']]
            extras[role][head]=[];recorded=details['references']['r116'][role][head]
            per_image[role][head]={image:{k:v for k,v in score.items() if k in ('gold_count','prediction_count','tp','fn','fp','duplicate_fp','other_fp','visible_endpoints','returned_endpoints','missing_endpoints')} for image,score in recorded['per_image'].items()}
            for extra in recorded['unmatched']:
                image=extra['image'];overlaps=[iou(extra['prediction']['bbox_xyxy'],t['bbox_xyxy']) for t in primary[image]];maximum=max(overlaps,default=0.)
                nearest=image+'/R'+str(overlaps.index(maximum)+1).zfill(3) if maximum>0 else None
                owners=[image+'/R'+str(i+1).zfill(3) for i,v in enumerate(overlaps) if v>=.5 and image+'/R'+str(i+1).zfill(3) in detected[('r116',role,head)]]
                need(bool(owners)==(extra['category']=='duplicate'),'Duplicate ownership differs','extra_ownership')
                category='formal_duplicate' if owners else 'positive_overlap_below_matching_iou' if maximum>0 else 'zero_reference_overlap'
                extras[role][head].append({**extra,'output_id':image+'/A'+str(extra['anchor']),'geometry_category':category,'maximum_reference_iou':maximum,
                    'maximum_overlap_reference_id':nearest,'maximum_overlap_reference_detected':nearest in detected[('r116',role,head)] if nearest else None,'matched_reference_owners':owners})
    changes=summary['measurement']['paired_changes']['r116']
    primary_changes={kind:[{'reference_id':identity,**{role:diagnose(role,'one2one',identity) for role in ROLES}} for identity in changes['one2one'][kind+'_reference_ids']] for kind in ('gained','lost')}
    unions={}
    for role in ROLES:
        one,many=[detected[('r116',role,h)] for h in HEADS];joint_ids=[];joint_records=[]
        for image,targets in primary.items():
            combined=[p for h in HEADS for p in details['predictions'][role][h][image]]
            matched,edges=maximum_joint_matching(targets,combined)
            joint_ids.extend(image+'/R'+str(i+1).zfill(3) for i in matched)
            joint_records.append({'image':image,'maximum_joint_matched':len(matched),'prediction_pool_size':len(combined)})
        need(len(joint_ids)>=len(one|many),'Joint ceiling below observed union','union_bound')
        unions[role]={'one2one_only':sorted(one-many),'one2many_only':sorted(many-one),'matched_in_both':len(one&many),'matched_in_either':len(one|many),
            'missed_by_both':sorted(set(cases_by_key[(role,'one2one')])-one-many),'maximum_joint_matching':len(joint_ids),'maximum_joint_unmatched':666-len(joint_ids),
            'maximum_joint_per_image':joint_records,'scope':'Reference-aware maximum-cardinality matching on two already postprocessed fixed-threshold output sets. No fusion outputs or scores are produced.'}
    one_old,one_new=[detected[('r116',role,'one2one')] for role in ROLES]
    old_extras={(x['image'],x['anchor']):x for x in extras['reference']['one2one']};new_extras={(x['image'],x['anchor']):x for x in extras['candidate']['one2one']}
    extra_changes={'shared_anchor_keys':[old_extras[k]['output_id'] for k in sorted(old_extras.keys()&new_extras.keys())],
        'reference_only_anchor_keys':[old_extras[k]['output_id'] for k in sorted(old_extras.keys()-new_extras.keys())],
        'candidate_only_anchor_keys':[new_extras[k]['output_id'] for k in sorted(new_extras.keys()-old_extras.keys())],
        'interpretation':'Anchor identity is a fixed lattice index, not physical-object identity. Boxes and ownership may change between models.'}
    result={'schema':'r141-r139-saved-output-diagnosis-v1','status':'complete',
        'scope':{'new_model_forwards':0,'optimizer_updates':0,'threshold_search':False,'output_policy_changed':False,'development_only':True,
            'reference':'r116','alternate_reference':'r111','matching_iou_at_least':.5,'score_strictly_greater_than':.25,'native_one2many_nms_iou':.7,'final_postclip_nms_iou_strictly_greater_than':.5,
            'descriptive_image_border_tolerance_px':1e-4,'border_interpretation':'Reference-box edge within the declared TXT-roundoff tolerance of the image boundary. Post-hoc descriptor, not a causal failure label.',
            'native_replay':'Independent FP32 native above-.25 selection and original-coordinate rows. Below-cutoff .001 NMS pool is not independently rerun.',
            'union_interpretation':'Reference-aware identity union and maximum matching are descriptive ceilings, not a runnable fusion policy or evidence of zero-extra recovery.'},
        'sources':{'native_archive_sha256':ARCHIVE_SHA,'verified_members':verified,'imported_project_sources':modules,'diagnostic_script_sha256':sha(__file__),'numpy_version':np.__version__,'python_version':sys.version.split()[0]},
        'checks':dict(CHECKS),'check_count':sum(CHECKS.values()),'measurement':measurements,'per_image':per_image,'misses':missed,
        'miss_stage_counts':{r:{h:dict(Counter(x['earliest_failure'] for x in missed[r][h])) for h in HEADS} for r in ROLES},
        'primary_detection_changes':primary_changes,'paired_changes':changes,'extras':extras,
        'extra_geometry_counts':{r:{h:dict(Counter(x['geometry_category'] for x in extras[r][h])) for h in HEADS} for r in ROLES},
        'primary_extra_anchor_changes':extra_changes,'cross_head_identity_union':unions,
        'cross_arm_primary_identity_union':{'matched_in_both':len(one_old&one_new),'matched_in_either':len(one_old|one_new),'reference_only':sorted(one_old-one_new),'candidate_only':sorted(one_new-one_old)}}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    if args.public_output:
        public_path=args.public_output.resolve()
        excluded={'matched_prediction','prediction','bbox_xyxy','keypoints','suppressor_bbox_xyxy','maximum_iou_bbox_xyxy'}
        def public(value):
            if isinstance(value,list):return [public(x) for x in value]
            if isinstance(value,dict):return {k:public(v) for k,v in value.items() if k not in excluded and not (k=='reference' and isinstance(v,dict) and 'bbox_xyxy' in v)}
            return value
        redacted=public(result)
        redacted['scope']['privacy']='Original annotations and selected prediction coordinates omitted. Reproduce the private case ledger from the authenticated native archive.'
        public_path.parent.mkdir(parents=True,exist_ok=True);public_path.write_text(json.dumps(redacted,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'output':output.name,'checks':sum(CHECKS.values()),'miss_stage_counts':result['miss_stage_counts'],'cross_head_identity_union':unions},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,required=True);p.add_argument('--native-root',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--public-output',type=Path)
    main(p.parse_args())

#!/usr/bin/env python3
"""Independent R116 retained TRAIN-array review; no model/native assigner calls.

Reconstructs target packing, geometry/quality arithmetic, recorded-mask target
normalization and five loss components from saved NumPy arrays. Native choices
and summary counts are checked against the retained masks; RLE internals and
historical training/BN behavior are not re-executed or claimed independently
verified. Both original conditions are retained without new treatments.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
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
            raise RuntimeError('Model/native runtime import prohibited: '+fullname)
sys.meta_path.insert(0, NoModels())
sys.dont_write_bytecode = True
import numpy as np
from PIL import Image

ROLES=('candidate','reference')
KINDS=('mixed','nonempty')
CONDITIONS=('native_pose','single_corner_ciou')
HEADS=('one2many','one2one')
PROTOCOL_SHA='8f9d41f9a2566277432773e9ca290e0d7bbbca4e27a46f618687ac3c9753f610'
RUNNER_SHA='0d0eab4d0f41331dee607ff54604a6bec3cc801c5d1119975fbba99f20353e8d'
INPUT_SHA='0fe133a8545feb22b5889aa8b4c898dfa632af9b75903e4b3f29f01ac288a1dc'
PAIR_ATOL,PAIR_RTOL=2e-6,2e-5
LOSS_ATOL,LOSS_RTOL=2e-6,2e-5
MAX_ERRORS={}

def need(ok,message):
    if not ok: raise ValueError(message)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_bytes())
def array_sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def content_sha(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()

def close(actual,expected,name,atol=PAIR_ATOL,rtol=PAIR_RTOL):
    a,b=np.asarray(actual),np.asarray(expected)
    need(a.shape==b.shape,'Shape differs: '+name)
    delta=float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.
    MAX_ERRORS[name]=max(MAX_ERRORS.get(name,0.),delta)
    need(np.allclose(a,b,atol=atol,rtol=rtol),'Arithmetic differs: '+name+' maxdiff='+str(delta))
    return delta

def json_compare(actual,expected,path):
    if isinstance(expected,dict):
        need(isinstance(actual,dict) and set(actual)==set(expected),'JSON keys differ: '+path)
        for key in expected:json_compare(actual[key],expected[key],path+'/'+str(key))
    elif isinstance(expected,float):
        close(actual,expected,'summary_float',atol=1e-12,rtol=1e-12)
    else:
        need(actual==expected,'JSON value differs: '+path)

def ciou(first,second,clamp=True):
    # NumPy expression independently retained from the R106 scalar checker.
    eps=np.asarray(1e-7,dtype=first.dtype)
    a,b=first.T,second.T
    aw,ah,bw,bh=a[2]-a[0],a[3]-a[1]+eps,b[2]-b[0],b[3]-b[1]+eps
    inter=np.maximum(np.minimum(a[2],b[2])-np.maximum(a[0],b[0]),0)*np.maximum(np.minimum(a[3],b[3])-np.maximum(a[1],b[1]),0)
    iou=inter/(aw*ah+bw*bh-inter+eps)
    cw,ch=np.maximum(a[2],b[2])-np.minimum(a[0],b[0]),np.maximum(a[3],b[3])-np.minimum(a[1],b[1])
    rho=((b[0]+b[2]-a[0]-a[2])**2+(b[1]+b[3]-a[1]-a[3])**2)/4
    v=np.asarray(4/math.pi**2,dtype=first.dtype)*(np.arctan(bw/bh)-np.arctan(aw/ah))**2
    alpha=v/(1-iou+v+eps)
    value=iou-(rho/(cw*cw+ch*ch+eps)+v*alpha)
    return np.maximum(value,0) if clamp else value

def scalar_iou(a,b):
    intersection=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection) if intersection else 0.

def grid(width,height):
    centers,strides=[],[]
    for s in (8,16,32):
        yy,xx=np.meshgrid(np.arange(height//s,dtype=np.float32),np.arange(width//s,dtype=np.float32),indexing='ij')
        a=np.stack((xx,yy),-1).reshape(-1,2)+np.float32(.5)
        centers.append(a*np.float32(s));strides.append(np.full(len(a),s,np.float32))
    return np.concatenate(centers),np.concatenate(strides)

def packed_targets(batch):
    idx=batch['batch_idx'].astype(int);counts=np.bincount(idx,minlength=4);g=int(counts.max())
    boxes=np.zeros((4,g,4),np.float32);points=np.zeros((4,g,2,3),np.float32)
    size=np.asarray([batch['img'].shape[3],batch['img'].shape[2]]*2,np.float32)
    for bi in range(4):
        b=batch['bboxes'][idx==bi]*size
        boxes[bi,:len(b),:2]=b[:,:2]-b[:,2:]/np.float32(2)
        boxes[bi,:len(b),2:]=b[:,:2]+b[:,2:]/np.float32(2)
        points[bi,:len(b)]=batch['keypoints'][idx==bi]
    points[...,:2]*=size[:2]
    return counts,boxes,points

def verify_capture(v,batch,head,condition):
    counts,gt,points=packed_targets(batch)
    centers,strides=grid(batch['img'].shape[3],batch['img'].shape[2])
    need(np.array_equal(v['input_2'],centers),'Anchor lattice differs')
    need(np.array_equal(v['input_4'],gt) and np.array_equal(v['input_gt_kpts'],points),'Native GT packing differs')
    need(np.array_equal(v['input_5'][...,0]>0,np.arange(gt.shape[1])[None,:]<counts[:,None]),'GT padding mask differs')
    logits=v['raw_scores'].transpose(0,2,1).astype(float)
    sigmoid=1/(1+np.exp(-logits))
    close(sigmoid,v['input_0'],'sigmoid',atol=1e-7,rtol=1e-6)
    distances=v['raw_boxes'].transpose(0,2,1)
    feature_centers=centers/strides[:,None]
    decoded=np.concatenate((feature_centers[None]-distances[...,:2],feature_centers[None]+distances[...,2:]),axis=-1)*strides[None,:,None]
    need(np.array_equal(decoded,v['input_1']),'Native decoded box bytes differ')
    raw_points=v['raw_kpts'].transpose(0,2,1).reshape(4,-1,2,3)
    decoded_points=(raw_points[...,:2]+feature_centers[None,:,None,:])*strides[None,:,None,None]
    need(np.array_equal(decoded_points,v['input_pd_kpts']),'Native decoded keypoint bytes differ')
    search_size=np.maximum(gt[...,2:]-gt[...,:2],np.float32(16))
    search_center=(gt[...,:2]+gt[...,2:])/np.float32(2)
    lo,hi=search_center-search_size/np.float32(2),search_center+search_size/np.float32(2)
    eligible=(centers[None,None,:,0]-lo[:,:,None,0]>1e-9)&(centers[None,None,:,1]-lo[:,:,None,1]>1e-9)&(hi[:,:,None,0]-centers[None,None,:,0]>1e-9)&(hi[:,:,None,1]-centers[None,None,:,1]>1e-9)
    # Padding is excluded separately in native code; compare only valid rows.
    valid=v['input_5'][...,0]>0
    need(np.array_equal(eligible[valid],v['eligible'][valid]),'Center eligibility differs')
    bi,gi,ai=(v[k] for k in ('pair_batch','pair_gt','pair_anchor'))
    positions=np.nonzero(v['eligible']&valid[:,:,None])
    need(all(np.array_equal(a,b) for a,b in zip(positions,(bi,gi,ai))),'Sparse pair inventory differs')
    known=(points[bi,gi,:,2]>0).sum(-1)
    need(np.array_equal(known,v['pair_known']),'Pair known-corner stratum differs')
    c=ciou(gt[bi,gi],v['input_1'][bi,ai])
    vis=points[bi,gi,:,2]>0
    area=(gt[bi,gi,2:]-gt[bi,gi,:2]).prod(-1,keepdims=True)*np.float32(.53)
    d=((v['input_pd_kpts'][bi,ai]-points[bi,gi,:,:2])**2).sum(-1)
    oks=(np.exp(-d/((area+np.float32(1e-9))*np.float32(2)))*vis).sum(-1)/np.maximum(vis.sum(-1),1)
    mixed=np.where(vis.any(-1),(c+oks.astype(np.float32))/np.float32(2),c)
    close(c,v['pair_ciou'],'pair_ciou')
    close(mixed,v['native_pair_quality'],'native_pair_quality')
    expected=np.where(known==1,c,mixed) if head=='one2one' and condition=='single_corner_ciou' else mixed
    close(expected,v['pair_quality'],'intervened_pair_quality')
    mask=v['mask'];fg=mask.any(1);owner=mask.argmax(1)
    need(np.all(mask.sum(1)<=1),'Final anchor has multiple owners')
    need(np.array_equal(fg,v['fg']) and np.array_equal(owner,v['owner']),'Foreground/owner differs from retained final mask')
    need(np.array_equal(v['assigned_boxes'],gt[np.arange(4)[:,None],owner]),'Assigned boxes differ from retained owners')
    need(np.all(v['q'][~fg]==0),'Background has positive target')
    # Normalization is reconstructed on the recorded final mask, without
    # executing an assigner or creating an additional assignment condition.
    final_b,final_g,final_a=np.nonzero(mask)
    sparse_keys=(bi*gt.shape[1]+gi)*len(centers)+ai
    final_keys=(final_b*gt.shape[1]+final_g)*len(centers)+final_a
    slots=np.searchsorted(sparse_keys,final_keys)
    need(np.array_equal(sparse_keys[slots],final_keys),'Final positive is not a recorded eligible pair')
    quality=v['pair_quality'][slots]
    alignment=v['input_0'][final_b,final_a,0]**np.float32(.5)*quality**np.float32(6)
    max_align=np.zeros(gt.shape[:2],np.float32);max_quality=np.zeros_like(max_align)
    np.maximum.at(max_align,(final_b,final_g),alignment);np.maximum.at(max_quality,(final_b,final_g),quality)
    normalized=alignment*max_quality[final_b,final_g]/(max_align[final_b,final_g]+np.float32(1e-9))
    targets=np.zeros(v['q'].shape,np.float32);targets[final_b,final_a,0]=normalized
    close(targets,v['q'],'recorded_mask_q_normalization')
    # Recorded initial top-k sets must contain the highest positive alignment
    # values; zero ties are left unspecified, as in native topk.
    topk=7 if head=='one2one' else 10
    align_all=v['input_0'][bi,ai,0].astype(float)**.5*v['pair_quality'].astype(float)**6
    min_margin=None
    for b in range(4):
        for g in range(int(counts[b])):
            need(int(v['topk'][b,g].sum())==topk,'Initial top-k cardinality differs')
            rows=(bi==b)&(gi==g);a=ai[rows];values=align_all[rows];chosen=v['topk'][b,g,a]
            selected=values[chosen];outside=values[~chosen]
            if len(selected) and len(outside):
                margin=float(selected.min()-outside.max())
                min_margin=margin if min_margin is None else min(min_margin,margin)
                need(margin>=-2e-7,'Recorded top-k rank order differs')
    return {'foreground':int(fg.sum()),'positive_targets':int((v['q']>0).sum()),'q_sum_float64':float(v['q'].sum(dtype=np.float64)),
            'q_sum_float32':float(v['q'].sum()),'sparse_pairs':len(bi),'minimum_positive_topk_margin':min_margin}

def losses_from_arrays(v,batch):
    height,width=batch['img'].shape[2:];centers,stride=grid(width,height)
    fg=v['fg'];b,a=np.nonzero(fg);g=v['owner'][b,a]
    q=v['q'].astype(float);p=v['input_0'].astype(float)
    logits=v['raw_scores'].transpose(0,2,1).astype(float)
    term=(np.logaddexp(0,logits)-q*logits)*(p-q)**2
    normalizer=max(float(q.sum()),1.)
    classification=float(term.sum()/normalizer*.5*4)
    weight=q[b,a,0]
    gt=v['input_4'][b,g].astype(float)/stride[a,None]
    pred=v['input_1'][b,a].astype(float)/stride[a,None]
    box=float(((1-ciou(pred,gt,False))*weight).sum()/normalizer*7.5*4)
    # Normalized ltrb L1 equals normalized corner L1 at the same anchor.
    diff=np.abs(v['input_1'][b,a].astype(float)-v['input_4'][b,g].astype(float))/np.asarray([width,height,width,height])
    l1=float((diff.mean(-1)*weight).sum()/normalizer*1.5*4)
    target_points=v['input_gt_kpts'][b,g].astype(float)
    visibility=target_points[...,2]>0
    coords=v['input_pd_kpts'][b,a].astype(float)
    grid_d=((coords/stride[a,None,None]-target_points[...,:2]/stride[a,None,None])**2).sum(-1)
    area=(gt[:,2:]-gt[:,:2]).prod(-1,keepdims=True)
    pose=float(((2/(visibility.sum(-1)+1e-9))[:,None]*(-np.expm1(-grid_d/((area+1e-9)*2)))*visibility).mean()*12*4)
    raw=v['raw_kpts'].transpose(0,2,1).reshape(4,-1,2,3)[b,a,:,2].astype(float)
    kobj=float((np.logaddexp(0,raw)-visibility*raw).mean()*4)
    return [box,pose,kobj,classification,l1], {'normalizer_float64':normalizer,
       'QFL_numerator':float(term.sum()),'QFL_foreground_numerator':float(term[fg].sum()),
       'QFL_background_numerator':float(term[~fg].sum()),'weighted_one2one_classification_scale':1.8/normalizer}

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def stats(rows):
    return {'positives':len(rows),'p_gt_0_25':sum(r['p']>.25 for r in rows),'p_lt_q':sum(r['p']<r['q'] for r in rows),
      'p_gt_q':sum(r['p']>r['q'] for r in rows),'p_eq_q':sum(r['p']==r['q'] for r in rows),
      'IoU_ge_0_5':sum(r['box_iou']>=.5 for r in rows),'p_mean':statistics.fmean(r['p'] for r in rows),
      'q_mean':statistics.fmean(r['q'] for r in rows),'q_median':statistics.median(r['q'] for r in rows),
      'IoU_mean':statistics.fmean(r['box_iou'] for r in rows),'IoU_median':statistics.median(r['box_iou'] for r in rows)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--dataset-root',type=Path)
    a=p.parse_args();r=a.evidence
    dataset=a.dataset_root or r/'dataset'
    need(not a.output.exists(),'Use a fresh review output directory')
    protocol=read(r/'protocol.json');freeze=read(r/'freeze.json');iv=read(r/'input-validation.json');result=read(r/'results.json');synthesis=read(r/'synthesis.json')
    need(sha(r/'protocol.json')==freeze['protocol_sha256']==PROTOCOL_SHA,'Frozen protocol differs')
    runner=r/'probe_training_assignment_r116.py' if (r/'probe_training_assignment_r116.py').is_file() else r/'source/probe_training_assignment_r116.py'
    need(sha(runner)==freeze['runner_sha256']==RUNNER_SHA,'Frozen runner differs')
    need(sha(r/'input-validation.json')==freeze['input_validation_sha256']==INPUT_SHA,'Frozen inputs differ')
    need(sha(r/'intent.json')==freeze['intent_sha256'] and freeze['prepared_before_any_detector_load_forward_or_assignment'],'Input intent freeze differs')
    expected={'model_loads':2,'model_forwards_started':4,'model_forwards_completed':4,'native_E2E_calls':8,'native_PoseLoss26_calls':16,'native_assignment_calls':16,'backwards':0,'optimizer_updates':0}
    need(result['counters']==expected,'Recorded native budget differs')
    need(read(r/'execution.json')['status']=='complete','Execution not complete')
    # Verify all scientific original arrays against the lossless capsule map.
    map_path=r/'array-map.json' if (r/'array-map.json').is_file() else r/'capsule/array-map.json'
    array_map=read(map_path)
    array_refs=0;unique=set();input_hashes={}
    for name,entry in array_map.items():
        path=r/name;need(sha(path)==entry['sha256'] and path.stat().st_size==entry['bytes'],'Original array archive differs: '+name)
        input_hashes[name]=sha(path)
        with np.load(path,allow_pickle=False) as z:
            need(z.files==entry['array_order'],'Original array order differs')
            for key,meta in entry['arrays'].items():
                value=z[key];digest=content_sha(value)
                need(digest==meta['content_sha256'] and list(value.shape)==meta['shape'] and str(value.dtype)==meta['dtype'],'Array identity differs')
                need(np.isfinite(value).all(),'Nonfinite scientific array')
                unique.add(digest);array_refs+=1
    need(array_refs==442 and len(unique)==166,'Scientific tensor inventory differs')
    # Source label and augmentation identities, independent of detector outputs.
    source={row['id']:row for row in iv['source_images_and_labels']};aug={row['image']:row for row in iv['augmentation_audit']}
    need(len(source)==len(aug)==142,'TRAIN image cohort differs')
    source_counts=Counter();source_values={};source_sizes={}
    for identity,row in source.items():
        labels=dataset/row['label'];image=dataset/row['image']
        need(sha(labels)==row['label_sha256'] and sha(image)==row['image_sha256'],'TRAIN source bytes differ: '+identity)
        values=np.asarray([list(map(float,line.split())) for line in labels.read_text().splitlines() if line.strip()],float).reshape(-1,11)
        source_values[identity]=values
        with Image.open(image) as im:source_sizes[identity]=im.size
        known=(values[:,[7,10]]>0).sum(-1);source_counts.update(known.tolist())
        record=aug[identity];before=np.asarray(record['source_visibility']).reshape(-1,2);after=np.asarray(record['affine_visibility_all_source_rows']).reshape(-1,2)
        need(len(values)==record['source_rows'] and np.array_equal(before,values[:,[7,10]]),'Augmentation source visibility differs')
        need(not np.any((before==0)&(after>0)),'Augmentation invented a known corner')
    need(source_counts=={0:136,1:465,2:3397},'TRAIN census differs')
    selected_expected={}
    for record in iv['native_loader_pass']:
        count=np.asarray(record['target_counts']);group=np.asarray(record['known_corner_counts'])
        kind='mixed' if (count==0).any() else 'nonempty'
        if len(count)==4 and np.all(group>0) and kind not in selected_expected:selected_expected[kind]=record['batch_index']
    need({k:protocol['selected'][k]['batch_index'] for k in KINDS}==selected_expected,'Prediction-independent first-batch selection differs')
    observations=[];all_targets=defaultdict(list);transition=Counter();source_mapping={};selected_geometries=[]
    batches={}
    for kind in KINDS:
        batch=load_npz(r/f'batch-{kind}.npz');batches[kind]=batch;chosen=protocol['selected'][kind]
        for key,value in batch.items():
            need({'dtype':str(value.dtype),'shape':list(value.shape),'sha256':array_sha(value)}==chosen['arrays'][key],'Selected tensor differs')
        idx=batch['batch_idx'].astype(int)
        for b,identity in enumerate(chosen['image_ids']):
            keep=aug[identity]['retained_source_rows_zero_based'];known=(batch['keypoints'][idx==b,:,2]>0).sum(-1)
            post=np.asarray(aug[identity]['affine_visibility_all_source_rows']).reshape(-1,2)[keep]
            need(len(keep)==len(known) and np.array_equal(known,(post>0).sum(-1)),'Postaugmentation row/visibility mapping differs')
            for g,k in enumerate(known):
                original=source_values[identity][keep[g]];old_k=int((original[[7,10]]>0).sum())
                transition[f'{old_k}->{int(k)}']+=1;source_mapping[(kind,identity,g)]=keep[g]+1
                if k==1:
                    box=batch['bboxes'][idx==b][g].astype(float);w,h=box[2]*1280,box[3]*736
                    selected_geometries.append({'image':identity,'row':g,'min_side':min(w,h),'area':w*h,'source_known':old_k})
    for role in ROLES:
        for kind in KINDS:
            batch=batches[kind];selected=protocol['selected'][kind]
            summary=read(r/f'{role}-{kind}-summary.json')
            need(summary in result['results'],'Per-case result not retained in aggregate')
            need(summary['state_restored'] and summary['state_sha256_before']==summary['state_sha256_after'],'Recorded state restoration failed')
            captures={c:load_npz(r/f'{role}-{kind}-{c}.npz') for c in CONDITIONS}
            first,second=(captures[c] for c in CONDITIONS)
            for key,value in first.items():
                if key.startswith('one2many/') or '/input_' in key or '/raw_' in key or key.endswith(('/pair_batch','/pair_gt','/pair_anchor','/pair_known','/eligible','/native_pair_quality','/pair_ciou')):
                    need(np.array_equal(value,second[key]),'Untreated/input array changed: '+key)
            need(summary['losses']['native_pose']['one2many']==summary['losses']['single_corner_ciou']['one2many'],'Untreated branch loss differs')
            case_observation={'role':role,'batch':kind,'branches':{},'losses':{},'recorded_state_restored':True}
            for condition in CONDITIONS:
                case_observation['branches'][condition]={};case_observation['losses'][condition]={}
                for head in HEADS:
                    v={key.split('/',1)[1]:value for key,value in captures[condition].items() if key.startswith(head+'/')}
                    checked=verify_capture(v,batch,head,condition)
                    loss,diagnostic=losses_from_arrays(v,batch)
                    observed=summary['losses'][condition][head]
                    close(loss,observed[:5],'loss_'+head,atol=LOSS_ATOL,rtol=LOSS_RTOL)
                    need(observed[5]==0,'Unexpected reported RLE scalar')
                    case_observation['branches'][condition][head]=checked
                    case_observation['losses'][condition][head]={'independent_first_five':loss,'recorded_six_components':observed,**diagnostic}
                many=np.asarray(summary['losses'][condition]['one2many'],np.float32);one=np.asarray(summary['losses'][condition]['one2one'],np.float32)
                weighted=many*np.float32(.1)+one*np.float32(.9)
                need(np.array_equal(weighted,np.asarray(summary['losses'][condition]['weighted'],np.float32)),'Native E2E weighted FP32 aggregation differs')
                need(float(captures[condition]['one2one/q'].sum())==summary['one2one_target_sum'][condition],'Reported QFL target sum differs')
            need(np.array_equal(first['one2one/pair_quality'][first['one2one/pair_known']!=1],second['one2one/pair_quality'][first['one2one/pair_known']!=1]),'Untreated pair qualities changed')
            for row in summary['targets']:
                identity=row['image'];b=selected['image_ids'].index(identity);g=row['retained_target_row_zero_based']
                known=int((first['one2one/input_gt_kpts'][b,g,:,2]>0).sum());need(known==row['known_corners'],'Summary known-corner count differs')
                for condition in CONDITIONS:
                    v=captures[condition];anchors=np.flatnonzero(v['one2one/fg'][b]&(v['one2one/owner'][b]==g))
                    positives=[{'anchor':int(anchor),'p':float(v['one2one/input_0'][b,anchor,0]),'q':float(v['one2one/q'][b,anchor,0]),
                        'box_iou':scalar_iou(v['one2one/input_1'][b,anchor].astype(float),v['one2one/input_4'][b,g].astype(float))} for anchor in anchors]
                    need(len(positives)==row[condition]['positive_count']==1,'One2one positive coverage differs')
                    for actual,expected_row in zip(positives,row[condition]['positives']):
                        need(actual['anchor']==expected_row['anchor'] and actual['p']==expected_row['p'] and actual['q']==expected_row['q'],'Recorded positive values differ')
                        close(actual['box_iou'],expected_row['box_iou'],'scalar_assigned_iou',atol=1e-12,rtol=1e-12)
                changed=row['native_pose']['positives'][0]['anchor']!=row['single_corner_ciou']['positives'][0]['anchor']
                need(changed==row['anchor_changed'],'Anchor transition flag differs')
                if known!=1:
                    need(row['native_pose']==row['single_corner_ciou'],'Zero/two-known target changed unexpectedly')
                all_targets[role].append({**row,'batch':kind,'source_line_one_based':source_mapping[kind,identity,g]})
            observations.append(case_observation)
    groups={};changes={}
    for role,rows in all_targets.items():
        groups[role]={};changes[role]=[]
        for k in (0,1,2):
            subset=[x for x in rows if x['known_corners']==k];record={'targets':len(subset),'anchor_changes':sum(x['anchor_changed'] for x in subset)}
            record['quality_changes']={name:sum(op(x['single_corner_ciou']['quality_sum'],x['native_pose']['quality_sum']) for x in subset)
              for name,op in [('lower',lambda a,b:a<b),('equal',lambda a,b:a==b),('higher',lambda a,b:a>b)]}
            for condition in CONDITIONS:
                values=[x[condition]['positives'][0] for x in subset]
                record[condition]={'assigned_targets':len(values),**stats(values)}
            json_compare(record,synthesis['groups'][role][str(k)],'groups/'+role+'/'+str(k))
            groups[role][str(k)]=record
        changes[role]=[x for x in rows if x['anchor_changed']]
        for change in changes[role]:
            published=next(x for x in synthesis['changes'][role] if x['image']==change['image'] and x['retained_target_row_zero_based']==change['retained_target_row_zero_based'])
            need(change['source_line_one_based']==published['source_line_one_based'],'Changed target source line mapping differs')
            identity=change['image'];source_row=source_values[identity][change['source_line_one_based']-1]
            need(np.array_equal(source_row,np.asarray(list(map(float,published['source_label_line'].split())))),'Published source row differs')
    geometry=read(r/'geometry-coverage.json')
    minside=[x['min_side'] for x in selected_geometries]
    need(len(minside)==19 and min(minside)==geometry['selected_post_augmentation']['min_side_px']['min'],'Selected geometry coverage differs')
    source_minside=[]
    for identity,values in source_values.items():
        w,h=source_sizes[identity]
        source_minside.extend(min(row[3]*w,row[4]*h) for row in values if (row[[7,10]]>0).sum()==1)
    need(len(source_minside)==465 and sum(x<=12 for x in source_minside)==geometry['actual_train_source_unaugmented']['min_side_le_12px']==10,'Source thin-front inventory differs')
    for c in observations:
        role,kind=c['role'],c['batch']
        published=next(x for x in synthesis['cases'] if x['role']==role and x['batch']==kind)
        for condition in CONDITIONS:
            # Synthesis uses native captured np.float32 reduction; that is
            # explicitly distinct from the review's float64 arithmetic sum.
            qsum=c['branches'][condition]['one2one']['q_sum_float32']
            close(1.8/max(qsum,1),published['one2one_classification_scale'][condition],'published_classification_scale',atol=1e-12,rtol=1e-12)
    imported=sorted(k for k in sys.modules if k.split('.')[0] in {'torch','torchvision','ultralytics'})
    need(not imported,'Unexpected model runtime import')
    a.output.mkdir(parents=True)
    review={'schema':'r116-independent-training-array-review-v1','passed':True,
      'script_sha256':sha(Path(__file__)),'review_runtime':{'python':sys.version.split()[0],'numpy':np.__version__},'protocol_sha256':PROTOCOL_SHA,'runner_sha256':RUNNER_SHA,'input_validation_sha256':INPUT_SHA,
      'array_archive_hashes':input_hashes,'tensor_references_verified':array_refs,'unique_tensor_identities_verified':len(unique),
      'source_train_images_verified':142,'source_train_labels_verified':142,'source_train_counts':dict(source_counts),
      'selected_target_counts':{'0':11,'1':19,'2':171},'source_to_postaugmentation_known_count_transitions':dict(transition),
      'input_pair_and_raw_output_identity_across_conditions':True,'untreated_one2many_array_and_loss_exact':True,
      'five_loss_components_reconstructed':True,'E2E_weighted_FP32_aggregation_exact':True,
      'positive_target_records_checked':804,'groups':groups,'changes':changes,'case_arithmetic':observations,
      'maximum_absolute_arithmetic_errors':MAX_ERRORS,'pair_tolerances':{'absolute':PAIR_ATOL,'relative':PAIR_RTOL},
      'loss_tolerances':{'absolute':LOSS_ATOL,'relative':LOSS_RTOL},
      'selected_one_known_min_side_px':min(minside),'source_one_known_with_min_side_at_most12px':10,
      'source_results_sha256':sha(r/'results.json'),'source_synthesis_sha256':sha(r/'synthesis.json'),'source_geometry_coverage_sha256':sha(r/'geometry-coverage.json'),
      'review_model_imports':imported,'review_model_calls':0,'review_native_assigner_calls':0,'review_optimizer_updates':0,
      'recorded_original_execution_counters':expected,
      'limits':['Native top-k records are rank-checked; the retained final masks define this arithmetic audit, and no additional assigner condition is executed.',
        'Five reported loss components are independently recomputed. RLE pre-clamp and learned flow internals are not retained and are not reconstructed.',
        'State restoration is checked through the saved before/after hashes and original source assertions, not another model load.',
        'Both checkpoints see the same corrected TRAIN tensors; their output probabilities are fixed between the two assignment conditions.',
        'Changed mean positive confidence reflects different selected anchor identities, not learned score changes.',
        'Lower q changes the numerator and batch normalizer; an apparent scalar loss decrease is not a trained improvement.',
        'The selected19 one-known targets exclude the thin source regime of10 one-known fronts with min-side<=12px.',
        'Same source rows repeat across checkpoints; neither endpoints nor targets are independent experimental replications.']}
    (a.output/'saved-array-review.json').write_text(json.dumps(review,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'groups':{role:{k:{n:v[n] for n in ('targets','anchor_changes','quality_changes')} for k,v in values.items()} for role,values in groups.items()},'maximum_errors':MAX_ERRORS,'model_calls':0,'native_assigner_calls':0},indent=2))

if __name__=='__main__':main()
